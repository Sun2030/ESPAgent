"""双路并行检索与快慢分流裁定器骨架（对齐方案第三章第 3 节）.

每个子问题同时并行检索：
1. 标准问答库 (`KnowledgeSourceKind.STANDARD_QA`) —— 权威成品标准话术，冲突时以此为准
2. 用户操作手册 (`KnowledgeSourceKind.USER_MANUAL`) —— 补充具体菜单路径与操作步骤
"""

from __future__ import annotations

import asyncio

from esp_agent.domain.enums import (
    DispatchChannel,
    EvidenceUsageRole,
    KnowledgeSourceKind,
    SearchStatus,
)
from esp_agent.domain.schemas import (
    PartExtraction,
    PartRetrievalDecision,
    SingleTrackSearchResult,
)
from esp_agent.rag.kplus_client import KPlusRAGClient


class DualTrackRetriever:
    """子问题双路并行检索与快慢通道分流器."""

    def __init__(self, rag_client: KPlusRAGClient) -> None:
        self._rag_client = rag_client

    async def retrieve_both(
        self,
        part: PartExtraction,
        *,
        query_override: str | None = None,
    ) -> tuple[SingleTrackSearchResult, SingleTrackSearchResult]:
        """针对单个子问题并行检索「标准问答库」与「用户操作手册」."""
        effective_query = (
            query_override
            or part.rewrite_text
            or part.question_text
        )
        std_task = self._rag_client.search_single_track(
            query=effective_query,
            source_kind=KnowledgeSourceKind.STANDARD_QA,
            route_key=part.domain_route,
        )
        manual_task = self._rag_client.search_single_track(
            query=effective_query,
            source_kind=KnowledgeSourceKind.USER_MANUAL,
            route_key=part.domain_route,
        )
        std_res, manual_res = await asyncio.gather(std_task, manual_task)
        return std_res, manual_res

    def adjudicate_dispatch(
        self,
        *,
        part: PartExtraction,
        std_result: SingleTrackSearchResult,
        manual_result: SingleTrackSearchResult,
        direct_qa_score_threshold: float = 0.88,
    ) -> PartRetrievalDecision:
        """双路覆盖度与条件核对分流裁定骨架.

        TODO(Phase-1 功能开发阶段细化)：
        - 深化“操作对象 + 具体动作 + 角色/承债类型”细粒度一致性过滤（剔除“员工编号管理”等表面词错业务干扰）
        - 完善两路结论冲突比对记录至 `conflict_evidences`
        """
        # 1. 接口异常分支：单路或双路检索故障，严禁误报“不支持该业务”
        if (
            std_result.status == SearchStatus.ERROR
            and manual_result.status != SearchStatus.HIT
        ) or (
            std_result.status == SearchStatus.ERROR
            and manual_result.status == SearchStatus.ERROR
        ):
            return PartRetrievalDecision(
                part_seq=part.seq,
                channel=DispatchChannel.FALLBACK_CHANNEL,
                strategy_id="v1_rag_degraded_handoff",
                missing_aspect_note="知识检索服务暂时响应异常，暂缓下定论，引导人工客服核实。",
            )

        # 2. 直出快通道：标准问答高置信完整覆盖且条件匹配 -> 直接复用标准答复，跳过大模型生成
        if std_result.status == SearchStatus.HIT and std_result.candidates:
            top_std = std_result.candidates[0]
            if top_std.score >= direct_qa_score_threshold:
                adopted = top_std.model_copy(update={"usage_role": EvidenceUsageRole.ADOPTED})
                supplements = [
                    c.model_copy(update={"usage_role": EvidenceUsageRole.SUPPLEMENTARY})
                    for c in manual_result.candidates[:2]
                ]
                return PartRetrievalDecision(
                    part_seq=part.seq,
                    channel=DispatchChannel.FAST_DIRECT_QA,
                    strategy_id="v1_fast_standard_qa",
                    direct_standard_answer=adopted.snippet,
                    adopted_evidences=[adopted],
                    supplementary_evidences=supplements,
                )

        # 3. 常规组合生成通道：两路互补或仅操作手册覆盖
        adopted_list = [
            c.model_copy(update={"usage_role": EvidenceUsageRole.ADOPTED})
            for c in (std_result.candidates[:2] + manual_result.candidates[:3])
        ]
        if adopted_list:
            strategy = (
                "v1_dual_compose"
                if std_result.candidates and manual_result.candidates
                else "v1_manual_only_compose"
            )
            return PartRetrievalDecision(
                part_seq=part.seq,
                channel=DispatchChannel.REGULAR_COMPOSE,
                strategy_id=strategy,
                adopted_evidences=adopted_list,
            )

        # 4. 均未命中：转入兜底通道（后续迭代补充提取新限定词触发 TARGETED_RE_SEARCH）
        return PartRetrievalDecision(
            part_seq=part.seq,
            channel=DispatchChannel.FALLBACK_CHANNEL,
            strategy_id="v1_no_evidence_fallback",
            missing_aspect_note="当前知识库暂无明确对应的业务规则或页面操作步骤依据。",
        )
