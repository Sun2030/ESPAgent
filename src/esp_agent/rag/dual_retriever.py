"""双路并行检索、错业务剔除、冲突裁定与定向重检编排器（对齐方案第三章第 3 节与第五章指标 2/3）.

完整落地六大检索命中情形裁定：
1. 标准问答完整覆盖且条件匹配 -> `FAST_DIRECT_QA`（直出快通道，省去大模型生成与全文复审）
2. 两路互补需组合知识 -> `REGULAR_COMPOSE` (`v1_dual_compose`)
3. 同一条件下两路结论冲突 -> 标准问答优先采纳，冲突手册切片隔离记入 `conflict_evidences` (`v1_dual_conflict_std_wins`)；
   若差异源于角色或审批配置不同 -> 按条件分情况组合生成 (`v1_dual_branch_by_condition`)
4. 仅操作手册明确覆盖原问 -> `REGULAR_COMPOSE` (`v1_manual_only_compose`)
5. 仅命中相似错业务或未命中 -> 自动提取新限定词触发 `round_no=2` 定向重检 (`TARGETED_RE_SEARCH`)，收敛后如实说明缺口
6. 单路或双路检索接口故障 -> 严格区分 `ERROR` 与 `NO_HIT`，严禁将接口故障解释为“不支持该业务”
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import Protocol

from esp_agent.domain.enums import (
    CardLiabilityType,
    DispatchChannel,
    EvidenceUsageRole,
    KnowledgeDomainRoute,
    KnowledgeSourceKind,
    SearchStatus,
)
from esp_agent.domain.schemas import (
    EvidenceRef,
    PartExtraction,
    PartRetrievalDecision,
    SingleTrackSearchResult,
)
from esp_agent.rag.evidence_filter import (
    adjudicate_conflicts,
    build_targeted_research_query,
    covers_requested_action,
    filter_candidates_for_part,
    is_condition_compatible_for_direct_qa,
    requested_action,
    scope_evidence_for_answer,
)


class _TrackSearcher(Protocol):
    async def search_single_track(
        self,
        *,
        query: str,
        source_kind: KnowledgeSourceKind,
        route_key: KnowledgeDomainRoute,
        top_k: int | None = None,
    ) -> SingleTrackSearchResult: ...


@dataclass(slots=True)
class SearchRoundRecord:
    """单轮（`round_no`）双路检索原始返回快照，供 `t_agent_search` 按轮次追加落库."""

    round_no: int
    query_override: str | None
    std_result: SingleTrackSearchResult
    manual_result: SingleTrackSearchResult


@dataclass(slots=True)
class PartRetrievalExecution:
    """子问题检索与重检闭环完整执行结果."""

    decision: PartRetrievalDecision
    rounds: list[SearchRoundRecord] = field(default_factory=list)
    historical_conflicts: list[EvidenceRef] = field(default_factory=list)


def restore_retrieval(
    part: PartExtraction,
    rounds: list[SearchRoundRecord],
    checkpoint: dict | None,
    retriever: DualTrackRetriever,
) -> PartRetrievalExecution | None:
    """Recover the exact selected snippets. Older status-only logs require a new, numbered search."""
    if not rounds:
        return None
    if checkpoint:
        rounds = [r for r in rounds if r.round_no >= checkpoint["first_round"]]
    if not rounds:
        return None
    refs = {
        e.identity: e
        for r in rounds
        for track in (r.std_result, r.manual_result)
        for e in track.candidates
    }
    if not any(e.usage_role == EvidenceUsageRole.ADOPTED for e in refs.values()):
        return None
    if checkpoint:
        adopted = [refs[tuple(key)] for key in checkpoint["evidence_order"]]
        decision = PartRetrievalDecision.model_validate(
            {
                **checkpoint,
                "adopted_evidences": adopted,
                "conflict_evidences": [
                    e for e in refs.values() if e.usage_role == EvidenceUsageRole.CONFLICT
                ],
                "supplementary_evidences": [
                    e for e in refs.values() if e.usage_role == EvidenceUsageRole.SUPPLEMENTARY
                ],
            }
        )
        if decision.channel == DispatchChannel.FAST_DIRECT_QA:
            decision.direct_standard_answer = adopted[0].snippet
    else:
        last = rounds[-1]
        decision = retriever.adjudicate_dispatch(
            part=part, std_result=last.std_result, manual_result=last.manual_result
        )
    decision.exclude_conflicts(
        [e for e in refs.values() if e.usage_role == EvidenceUsageRole.CONFLICT]
    )
    return PartRetrievalExecution(decision, rounds)


class DualTrackRetriever:
    """子问题双路并行检索、选据过滤、冲突裁定与定向重检器."""

    def __init__(
        self,
        rag_client: _TrackSearcher,
        *,
        direct_qa_score_threshold: float = 0.85,
        max_search_rounds: int = 2,
    ) -> None:
        self._rag_client = rag_client
        self._direct_qa_threshold = direct_qa_score_threshold
        self._max_rounds = max(1, max_search_rounds)

    async def retrieve_both(
        self,
        part: PartExtraction,
        *,
        query_override: str | None = None,
        top_k: int = 5,
    ) -> tuple[SingleTrackSearchResult, SingleTrackSearchResult]:
        """针对单个子问题并行检索「标准问答库」与「用户操作手册」（默认各取前 5 条对齐指标 2）."""
        effective_query = query_override or part.rewrite_text or part.question_text
        std_task = self._rag_client.search_single_track(
            query=effective_query,
            source_kind=KnowledgeSourceKind.STANDARD_QA,
            route_key=part.domain_route,
            top_k=top_k,
        )
        manual_task = self._rag_client.search_single_track(
            query=effective_query,
            source_kind=KnowledgeSourceKind.USER_MANUAL,
            route_key=part.domain_route,
            top_k=top_k,
        )
        std_res, manual_res = await asyncio.gather(std_task, manual_task)
        return std_res, manual_res

    async def retrieve_and_adjudicate(
        self,
        part: PartExtraction,
        *,
        max_rounds: int | None = None,
    ) -> PartRetrievalExecution:
        """执行双路并行检索，若首轮被错业务干扰或未命中且可构造新检索词，自动触发定向重检并收敛."""
        limit_rounds = max_rounds or self._max_rounds
        tried_queries: set[str] = set()
        rounds: list[SearchRoundRecord] = []

        current_override: str | None = None
        final_decision: PartRetrievalDecision | None = None

        for round_no in range(1, limit_rounds + 1):
            effective_q = current_override or part.rewrite_text or part.question_text
            tried_queries.add(effective_q)

            std_res, manual_res = await self.retrieve_both(
                part,
                query_override=current_override,
            )
            rounds.append(
                SearchRoundRecord(
                    round_no=round_no,
                    query_override=current_override,
                    std_result=std_res,
                    manual_result=manual_res,
                )
            )

            can_retry_more = round_no < limit_rounds
            decision = self.adjudicate_dispatch(
                part=part,
                std_result=std_res,
                manual_result=manual_res,
                tried_queries=tried_queries,
                allow_re_search=can_retry_more,
            )

            if decision.channel != DispatchChannel.TARGETED_RE_SEARCH:
                final_decision = decision
                break

            next_query = build_targeted_research_query(part, tried_queries=tried_queries)
            if not next_query:
                # 已无新的高区分度检索词可用，立即收敛停止重检
                final_decision = self.adjudicate_dispatch(
                    part=part,
                    std_result=std_res,
                    manual_result=manual_res,
                    tried_queries=tried_queries,
                    allow_re_search=False,
                )
                break
            current_override = next_query

        assert final_decision is not None
        return PartRetrievalExecution(decision=final_decision, rounds=rounds)

    def adjudicate_dispatch(
        self,
        *,
        part: PartExtraction,
        std_result: SingleTrackSearchResult,
        manual_result: SingleTrackSearchResult,
        direct_qa_score_threshold: float | None = None,
        tried_queries: set[str] | None = None,
        allow_re_search: bool = False,
    ) -> PartRetrievalDecision:
        """执行证据选据过滤、两路冲突裁定与快慢分流决策."""
        threshold = (
            self._direct_qa_threshold
            if direct_qa_score_threshold is None
            else direct_qa_score_threshold
        )

        # 0. 超纲知识域：直接进入安全边界说明
        if part.domain_route == KnowledgeDomainRoute.UNSUPPORTED:
            return PartRetrievalDecision(
                part_seq=part.seq,
                channel=DispatchChannel.FALLBACK_CHANNEL,
                strategy_id="v1_unsupported_domain",
                missing_aspect_note="当前智能客服仅提供「商务卡企业服务平台」与「商务卡数据服务」相关咨询指引。",
            )

        # 1. 选据过滤：剔除表面词召回的异业务干扰项（如问临时额度却召回员工编号管理）与错卡种步骤
        valid_std, rejected_std = filter_candidates_for_part(part, std_result.candidates)
        valid_manual, rejected_manual = filter_candidates_for_part(part, manual_result.candidates)

        winners, compatible_manual, conflict_list, has_condition_branch = adjudicate_conflicts(
            valid_std + valid_manual
        )
        deciding_ids = {s.identity for s in winners}

        # 2. 检索接口故障（SearchStatus.ERROR）严格隔离处理——严禁误报为“不支持该业务”
        std_err = std_result.status == SearchStatus.ERROR
        man_err = manual_result.status == SearchStatus.ERROR
        if std_err or man_err:
            if not valid_std and not valid_manual:
                return PartRetrievalDecision(
                    part_seq=part.seq,
                    channel=DispatchChannel.FALLBACK_CHANNEL,
                    strategy_id="v1_rag_degraded_handoff",
                    missing_aspect_note=(
                        "部分知识检索服务暂时响应异常，暂无法核实完整规则（非不支持该业务），请通过人工客服进一步确认。"
                    ),
                )
            # 单路故障但另一路已有明确匹配证据：允许输出已确认部分，但禁走无复核快通道，并附未核实提示
            adopted_degraded = [
                c.model_copy(update={"usage_role": EvidenceUsageRole.ADOPTED})
                for c in ([s for s in valid_std if s in valid_std[:2] or s.identity in deciding_ids] + compatible_manual[:3])
            ]
            failed_source_label = "标准问答库" if std_err else "用户操作手册"
            return PartRetrievalDecision(
                part_seq=part.seq,
                channel=DispatchChannel.REGULAR_COMPOSE,
                strategy_id="v1_single_track_degraded_compose",
                adopted_evidences=adopted_degraded,
                conflict_evidences=conflict_list,
                missing_aspect_note=(
                    f"{failed_source_label}当前连接异常，以下仅展示已核实依据内容；未确认部分暂不下定论，可联系客服核实。"
                ),
            )

        # 3. 剔除错业务后若两路均无可用证据：检查是否可提取新限定词触发定向重检
        if not valid_std and not valid_manual:
            if allow_re_search:
                used_set = set(tried_queries or set())
                if std_result.query_used:
                    used_set.add(std_result.query_used)
                if build_targeted_research_query(part, tried_queries=used_set) is not None:
                    return PartRetrievalDecision(
                        part_seq=part.seq,
                        channel=DispatchChannel.TARGETED_RE_SEARCH,
                        strategy_id="v1_targeted_re_search",
                    )

            had_distractors = bool(rejected_std or rejected_manual)
            note = (
                f"本次检索取得的资料未能核实「{part.target_object}」在当前条件下的规则或步骤。"
                if had_distractors
                else f"本次检索未取得「{part.target_object}」的业务规则或操作步骤。"
            )
            return PartRetrievalDecision(
                part_seq=part.seq,
                channel=DispatchChannel.FALLBACK_CHANNEL,
                strategy_id="v1_no_evidence_fallback",
                missing_aspect_note=note,
            )

        # 5. 直出快通道判定：标准问答高分命中 + 动作与已知条件完全匹配 + 无需分情况展开补充
        if valid_std:
            top_std = valid_std[0]
            if (
                top_std.score >= threshold
                and not has_condition_branch
                and not conflict_list
                and is_condition_compatible_for_direct_qa(part, top_std)
            ):
                adopted_std = top_std.model_copy(update={"usage_role": EvidenceUsageRole.ADOPTED})
                supplements = [
                    m.model_copy(update={"usage_role": EvidenceUsageRole.SUPPLEMENTARY})
                    for m in compatible_manual[:2]
                ]
                return PartRetrievalDecision(
                    part_seq=part.seq,
                    channel=DispatchChannel.FAST_DIRECT_QA,
                    strategy_id="v1_fast_standard_qa",
                    direct_standard_answer=adopted_std.snippet,
                    adopted_evidences=[adopted_std],
                    supplementary_evidences=supplements,
                    conflict_evidences=conflict_list,
                )

        # 6. 常规组合生成通道：计算策略标识与部分覆盖缺口提示
        adopted_combined: list[EvidenceRef] = [
            s.model_copy(update={"usage_role": EvidenceUsageRole.ADOPTED}) for s in valid_std if s in valid_std[:2] or s.identity in deciding_ids
        ] + [
            m.model_copy(update={"usage_role": EvidenceUsageRole.ADOPTED})
            for m in compatible_manual[:3]
        ]

        if conflict_list:
            strategy = "v1_dual_conflict_std_wins"
        elif has_condition_branch:
            strategy = "v1_dual_branch_by_condition"
        elif valid_std and compatible_manual:
            strategy = "v1_dual_compose"
        elif valid_std:
            strategy = "v1_std_only_compose"
        else:
            strategy = "v1_manual_only_compose"

        gap_note = self._detect_partial_coverage_gap(part, adopted_combined)
        return PartRetrievalDecision(
            part_seq=part.seq,
            channel=DispatchChannel.REGULAR_COMPOSE,
            strategy_id=strategy,
            adopted_evidences=adopted_combined,
            conflict_evidences=conflict_list,
            missing_aspect_note=gap_note,
        )

    @staticmethod
    def _detect_partial_coverage_gap(
        part: PartExtraction,
        adopted: list[EvidenceRef],
    ) -> str | None:
        """检测已选证据是否存在条件或操作路径缺口（如问单位承债卡但现有证据仅提及个人承债卡）."""
        joined = "\n".join(f"{e.title} {e.snippet}" for e in adopted)

        requested = part.known_conditions.liability_type
        scopes = {ev.applicable_conditions.liability_type for ev in adopted}
        card_labels = {
            CardLiabilityType.CORPORATE: "单位承债商务卡",
            CardLiabilityType.PERSONAL: "个人承债商务卡",
        }
        if requested in card_labels and len(scopes) == 1 and requested not in scopes:
            covered = next(iter(scopes))
            if covered in card_labels:
                return f"本次取得的资料仅覆盖「{card_labels[covered]}」，「{card_labels[requested]}」的适用规则待核实。"

        # 典型实测案例：问“公司快到期积分如何查询”，若资料仅提功能存在却无任何具体菜单/按钮描述
        if requested_action(part) == "query" and not any(
            ui_kw in joined for ui_kw in ("进入", "点击", "页签", "页面", "菜单", "展开")
        ):
            return "本次取得的资料尚未说明该查询的具体操作入口。"

        if adopted and not any(scope_evidence_for_answer(part, ev, ev.snippet) for ev in adopted):
            return f"现有资料未能核实您所问「{part.question_text}」在当前条件下的办理规则。"
        if adopted and part.known_conditions.is_group_customer is None:
            groups = {ev.applicable_conditions.is_group_customer for ev in adopted}
            if groups in ({True}, {False}):
                missing = "非集团型" if groups == {True} else "集团型"
                return f"现有资料尚未说明{missing}客户在本问题下的适用规则。"
        if not any(covers_requested_action(part, ev.snippet) for ev in adopted):
            return f"现有依据尚未说明「{part.question_text}」所需的具体规则或办理步骤。"
        return None
