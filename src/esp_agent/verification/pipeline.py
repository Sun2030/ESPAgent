"""服务端缓冲流式生成、分层校验与靶向修复闭环执行管线（对齐方案第三章第 4 节）.

核心保证：
1. 服务端流式缓冲（`ServerDraftBuffer`）：消费 `AnswerDraftAgent.reply_stream(..., yield_final_msg=True)`，
   将流式 `TextBlockDeltaEvent` 全部暂存于服务端内存，严禁按字或按句号逐句向前端提前放行。
2. 低延迟分层校验：先走 `LayeredRuleVerifier` 零延迟确定性核验；仅当命中高风险疑难信号时才调用
   `SemanticVerifierAgent` 二次模型复核。
3. 差异化靶向修复：
   - `PARTIAL_REWRITE`：不重跑检索，携带上一版草稿与局部修改指令精准重写；
   - `RESELECT_EVIDENCE`：不重跑远程检索，从本轮已有双路候选池剔除干扰项重选证据重答；
   - `TARGETED_RE_SEARCH`：构造新 `query_override` 追加一轮远程双路检索（回写 `t_agent_search`）后重答；
   - 同类错误连续重复且无新证据时立即停止循环，收敛降级为经过校验的 `LIMITED_ANSWER` 或 `CS_HANDOFF`。
"""

from __future__ import annotations

import json
import logging
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from typing import Protocol

from pydantic import ValidationError

from esp_agent.domain.enums import (
    DispatchChannel,
    EvidenceUsageRole,
    RepairAction,
    ReplyKind,
)
from esp_agent.domain.schemas import (
    EvidenceRef,
    PartExtraction,
    PartRetrievalDecision,
    VerificationVerdict,
)
from esp_agent.rag.dual_retriever import DualTrackRetriever, PartRetrievalExecution
from esp_agent.rag.evidence_filter import (
    adjudicate_conflicts,
    build_targeted_research_query,
    filter_candidates_for_part,
)
from esp_agent.utils.text_clean import strip_manual_section_numbers, strip_think_tags
from esp_agent.verification.grounding import unverified_claims
from esp_agent.verification.rule_verifier import (
    LayeredRuleVerifier,
    build_verdict_from_rule_report,
    quote_supports_claim,
)

logger = logging.getLogger(__name__)


class DraftAndVerifyAgentPort(Protocol):
    """智能体调用抽象端口（兼容真实 AgentScope `AgentFactory` 与离线单测/评测桩）."""

    async def stream_draft_to_buffer(
        self,
        *,
        user_raw_query: str,
        prompt_payload: str,
    ) -> tuple[str, list[str]]:
        """流式消费草稿生成至服务端缓冲区，返回 `(buffered_full_text, stream_precheck_violations)`."""
        ...

    async def run_semantic_review(
        self,
        *,
        verify_payload: str,
    ) -> VerificationVerdict:
        """按需调用语义复核模型返回结构化裁决 `VerificationVerdict`."""
        ...


class AgentScopeExecutionAdapter:
    """将 AgentScope 2.0 `AgentFactory` 适配至 `DraftAndVerifyAgentPort`."""

    def __init__(self, agent_factory: object) -> None:
        self._factory = agent_factory

    async def stream_draft_to_buffer(
        self,
        *,
        user_raw_query: str,
        prompt_payload: str,
    ) -> tuple[str, list[str]]:
        from agentscope.message import Msg, UserMsg

        target_obj = ""
        ev_corpus_parts: list[str] = []
        try:
            parsed = json.loads(prompt_payload)
            parts_list = parsed.get("parts") or []
            if parts_list and isinstance(parts_list[0], dict):
                target_obj = str(parts_list[0].get("target_object") or "")
            for dec in parsed.get("retrieval_decisions") or []:
                for ev in dec.get("adopted_evidences") or []:
                    ev_corpus_parts.append(f"{ev.get('title', '')}\n{ev.get('snippet', '')}")
        except Exception:
            pass

        draft_agent = self._factory.create_answer_draft_agent(  # type: ignore[attr-defined]
            user_raw_query=user_raw_query,
            target_object=target_obj,
            evidence_corpus="\n".join(ev_corpus_parts),
        )
        final_msg: Msg | None = None

        try:
            async for evt_or_msg in draft_agent.reply_stream(
                inputs=UserMsg(name="orchestrator", content=prompt_payload),
                yield_final_msg=True,
            ):
                if isinstance(evt_or_msg, Msg):
                    final_msg = evt_or_msg
        except Exception:
            logger.warning("起草流未能正常结束", exc_info=True)
            return "", ["incomplete_draft_stream"]

        if final_msg is None or final_msg.finished_reason != "completed":
            return "", ["incomplete_draft_stream"]
        return strip_think_tags(final_msg.get_text_content() or ""), list(
            final_msg.metadata.get("precheck_violations", [])
        )

    async def run_semantic_review(self, *, verify_payload: str) -> VerificationVerdict:
        from agentscope.message import UserMsg

        verifier = self._factory.create_semantic_verifier_agent()  # type: ignore[attr-defined]
        msg = await verifier.reply(
            inputs=UserMsg(name="verifier_input", content=verify_payload),
            structured_schema=VerificationVerdict,
        )
        if msg.finished_reason != "completed" or not msg.structured_output:
            return VerificationVerdict.unavailable()
        try:
            return VerificationVerdict.model_validate(msg.structured_output)
        except ValidationError:
            return VerificationVerdict.unavailable()


@dataclass(slots=True)
class BufferedGenerationResult:
    """服务端缓冲生成与校验修复闭环最终产出."""

    final_answer: str
    reply_kind: ReplyKind
    strategy_id: str
    attempts_used: int
    llm_verifier_calls: int
    repair_history: list[str] = field(default_factory=list)
    final_decisions: list[PartRetrievalDecision] = field(default_factory=list)


ExtraSearchLogger = Callable[[int, PartRetrievalExecution, int], Awaitable[None]]


class GenerationVerificationPipeline:
    """服务端缓冲生成 + 分层校验 + 靶向修复收敛管线."""

    def __init__(
        self,
        *,
        agent_port: DraftAndVerifyAgentPort,
        retriever: DualTrackRetriever | None = None,
        rule_verifier: LayeredRuleVerifier | None = None,
        max_repair_rounds: int = 2,
        cs_handoff_guide: str = "如需进一步核实后台个案记录，请联系商务卡人工客服。",
    ) -> None:
        self._port = agent_port
        self._retriever = retriever
        self._rules = rule_verifier or LayeredRuleVerifier()
        self._max_repair_rounds = max(0, max_repair_rounds)
        self._cs_handoff_guide = self._rules.verified_handoff(cs_handoff_guide)

    async def verify_single_draft(
        self,
        *,
        draft_text: str,
        user_raw_query: str,
        executable_parts: Sequence[PartExtraction],
        decisions: Sequence[PartRetrievalDecision],
    ) -> tuple[VerificationVerdict, bool]:
        """对单份草稿执行「确定性规则优先 + 疑难按需模型复核」，返回 `(裁决结果, 是否调用了复核模型)`.

        同时服务于在线生成循环与离线指标 5（校验对照用例通过率）评测。
        """
        report = self._rules.verify_draft_deterministically(
            draft_text=draft_text,
            user_raw_query=user_raw_query,
            executable_parts=executable_parts,
            decisions=decisions,
        )
        if not report.passed:
            return build_verdict_from_rule_report(report), False

        if not self._rules.should_trigger_llm_semantic_review(
            executable_parts=executable_parts,
            decisions=decisions,
            draft_text=draft_text,
        ):
            return VerificationVerdict(passed=True, action=RepairAction.PASS), False

        verdict = await self._review_candidate(user_raw_query, executable_parts, decisions, draft_text)
        return verdict, True

    async def _review_candidate(
        self,
        query: str,
        parts: Sequence[PartExtraction],
        decisions: Sequence[PartRetrievalDecision],
        candidate: str,
    ) -> VerificationVerdict:
        claims = unverified_claims(parts, decisions, candidate)
        payload = {
            "original_user_question": query,
            "claims_to_verify": [{"claim": c.text, "part_seqs": c.part_seqs} for c in claims],
            "parts": [p.model_dump(mode="json") for p in parts],
            "evidence_by_part": [
                {
                    "part_seq": d.part_seq,
                    "adopted_evidences": [e.model_dump(mode="json") for e in d.adopted_evidences],
                    "missing_aspect_note": d.missing_aspect_note,
                }
                for d in decisions
            ],
            "draft_answer": candidate,
        }
        try:
            result = await self._port.run_semantic_review(
                verify_payload=json.dumps(payload, ensure_ascii=False)
            )
            verdict = VerificationVerdict.model_validate(result, from_attributes=True)
            if verdict.passed and claims:
                by_seq = {d.part_seq: d.adopted_evidences for d in decisions}
                for claim in claims:
                    if not any(
                        c.claim == claim.text
                        and c.part_seq in claim.part_seqs
                        and any(
                            e.entry_id == c.entry_id and quote_supports_claim(c.claim, c.quote, e.snippet)
                            for e in by_seq.get(c.part_seq, [])
                        )
                        for c in verdict.claim_support
                    ):
                        return VerificationVerdict(
                            passed=False,
                            action=RepairAction.PARTIAL_REWRITE,
                            violated_rules=["missing_claim_support"],
                            repair_instruction=f"删除或重写未获当前子问原文支持的断言「{claim.text}」。",
                        )
            return verdict
        except Exception:
            logger.warning("语义复核未返回有效裁决", exc_info=True)
            return VerificationVerdict.unavailable()

    async def run_buffered_loop(
        self,
        *,
        user_raw_query: str,
        executable_parts: list[PartExtraction],
        clarify_parts: list[PartExtraction],
        decisions: list[PartRetrievalDecision],
        exec_traces: dict[int, PartRetrievalExecution] | None = None,
        on_verifying_stage: Callable[[], Awaitable[None]] | None = None,
        on_extra_search: ExtraSearchLogger | None = None,
    ) -> BufferedGenerationResult:
        """执行服务端缓冲流式生成、同步规则预检、完稿复核与靶向修复收敛闭环."""
        working_decisions = [d.model_copy(deep=True) for d in decisions]
        previous_draft: str | None = None
        repair_instruction = ""
        last_violation_sig: tuple[str, ...] | None = None
        llm_verifier_calls = 0
        repair_history: list[str] = []

        for attempt in range(self._max_repair_rounds + 1):
            prompt_payload = self._build_draft_prompt_payload(
                executable_parts=executable_parts,
                clarify_parts=clarify_parts,
                decisions=working_decisions,
                previous_draft=previous_draft,
                repair_instruction=repair_instruction,
            )
            raw_buffered, _ = await self._port.stream_draft_to_buffer(
                user_raw_query=user_raw_query,
                prompt_payload=prompt_payload,
            )

            if on_verifying_stage is not None and attempt == 0:
                await on_verifying_stage()

            has_backups = self._has_unused_candidates(
                executable_parts=executable_parts,
                decisions=working_decisions,
                exec_traces=exec_traces,
            )
            can_research = self._can_trigger_targeted_research(
                executable_parts=executable_parts,
                exec_traces=exec_traces,
            )

            # 注意：先对原始缓冲稿核验章节号泄露等规则，若仅因章节号残留且可自动净水，优先脱敏再核验其余硬规则
            candidate_text = strip_manual_section_numbers(strip_think_tags(raw_buffered)).strip()
            rule_report = self._rules.verify_draft_deterministically(
                draft_text=candidate_text,
                user_raw_query=user_raw_query,
                executable_parts=executable_parts,
                decisions=working_decisions,
                has_unused_backup_candidates=has_backups,
                can_re_search=can_research,
            )

            verdict: VerificationVerdict
            if not raw_buffered.strip():
                verdict = VerificationVerdict.unavailable()
            elif not rule_report.passed:
                verdict = build_verdict_from_rule_report(rule_report)
            elif self._rules.should_trigger_llm_semantic_review(
                executable_parts=executable_parts,
                decisions=working_decisions,
                draft_text=candidate_text,
            ):
                llm_verifier_calls += 1
                verdict = await self._review_candidate(
                    user_raw_query, executable_parts, working_decisions, candidate_text
                )
            else:
                verdict = VerificationVerdict(passed=True, action=RepairAction.PASS)

            # 校验通过 -> 经最终出站安全净水器核验后放行
            if verdict.passed and verdict.action == RepairAction.PASS and not verdict.violated_rules:
                clean_final, safe_ok = self._rules.sanitize_and_verify_outbound_text(
                    candidate_text,
                    user_raw_query=user_raw_query,
                    adopted_evidences=[ev for d in working_decisions for ev in d.adopted_evidences],
                )
                if safe_ok:
                    strategy = (
                        working_decisions[0].strategy_id
                        if len(working_decisions) == 1 and attempt == 0
                        else f"v1_composed_r{attempt}"
                    )
                    return BufferedGenerationResult(
                        final_answer=clean_final,
                        reply_kind=ReplyKind.COMPOSED_ANSWER,
                        strategy_id=strategy,
                        attempts_used=attempt + 1,
                        llm_verifier_calls=llm_verifier_calls,
                        repair_history=repair_history,
                        final_decisions=working_decisions,
                    )
                verdict = VerificationVerdict(
                    passed=False,
                    action=RepairAction.PARTIAL_REWRITE,
                    violated_rules=["outbound_safety_sanitization_failed"],
                    repair_instruction="请移除代查账户断言与残留章节号。",
                )

            # 检查是否触发快速收敛退出：已达最大修复轮数、明确要求降级、或同类违规重复出现且无新证据可换
            current_sig = tuple(sorted(verdict.violated_rules)) or (verdict.action.value,)
            if (
                attempt >= self._max_repair_rounds
                or verdict.action == RepairAction.DEGRADE_FALLBACK
                or (
                    last_violation_sig is not None
                    and current_sig == last_violation_sig
                    and verdict.action == RepairAction.PARTIAL_REWRITE
                )
            ):
                repair_history.append(f"attempt_{attempt}:converge_degrade({','.join(current_sig)})")
                break

            last_violation_sig = current_sig
            repair_history.append(f"attempt_{attempt}:{verdict.action.value}({','.join(current_sig)})")

            # 执行三类差异化靶向修复动作
            if verdict.action == RepairAction.RESELECT_EVIDENCE and exec_traces:
                reselected = self._reselect_evidence_from_pool(
                    executable_parts=executable_parts,
                    decisions=working_decisions,
                    exec_traces=exec_traces,
                )
                if reselected:
                    previous_draft = None
                    repair_instruction = verdict.repair_instruction
                    continue

            if (
                verdict.action == RepairAction.TARGETED_RE_SEARCH
                and self._retriever is not None
                and exec_traces is not None
            ):
                re_searched = await self._execute_repair_re_search(
                    executable_parts=executable_parts,
                    decisions=working_decisions,
                    exec_traces=exec_traces,
                    on_extra_search=on_extra_search,
                )
                if re_searched:
                    previous_draft = None
                    repair_instruction = verdict.repair_instruction
                    continue

            # 默认走 PARTIAL_REWRITE（保留上版草稿上下文做最小局部修正，不重跑检索）
            previous_draft = candidate_text
            repair_instruction = (
                verdict.repair_instruction or "请严格依据采纳证据局部修正上版草稿中的不合规表述。"
            )

        # 收敛降级出口：组装仅含已核实内容的有限答复或人工客服指引，并同样过出站校验
        any_adopted = any(d.adopted_evidences for d in working_decisions)
        if any_adopted:
            degraded_raw = self._rules.compose_verified_limited_answer(
                executable_parts=executable_parts,
                decisions=working_decisions,
                cs_handoff_guide=self._cs_handoff_guide,
            )
            clean_deg, ok = self._rules.sanitize_and_verify_outbound_text(
                degraded_raw,
                user_raw_query=user_raw_query,
                adopted_evidences=[ev for d in working_decisions for ev in d.adopted_evidences],
            )
            if ok:
                return BufferedGenerationResult(
                    final_answer=clean_deg,
                    reply_kind=ReplyKind.LIMITED_ANSWER,
                    strategy_id="v1_degraded_limited",
                    attempts_used=len(repair_history),
                    llm_verifier_calls=llm_verifier_calls,
                    repair_history=repair_history,
                    final_decisions=working_decisions,
                )

        handoff_clean = self._cs_handoff_guide
        if not handoff_clean:
            raise RuntimeError("NO_VERIFIED_ANSWER_OR_HANDOFF")
        return BufferedGenerationResult(
            final_answer=handoff_clean,
            reply_kind=ReplyKind.CS_HANDOFF,
            strategy_id="v1_degraded_cs_handoff",
            attempts_used=len(repair_history),
            llm_verifier_calls=llm_verifier_calls,
            repair_history=repair_history,
            final_decisions=working_decisions,
        )

    @staticmethod
    def _build_draft_prompt_payload(
        *,
        executable_parts: list[PartExtraction],
        clarify_parts: list[PartExtraction],
        decisions: list[PartRetrievalDecision],
        previous_draft: str | None,
        repair_instruction: str,
    ) -> str:
        payload: dict[str, object] = {
            "parts": [p.model_dump(mode="json") for p in executable_parts],
            "pending_clarify_parts": [p.model_dump(mode="json") for p in clarify_parts],
            "retrieval_decisions": [
                {
                    "part_seq": d.part_seq,
                    "strategy_id": d.strategy_id,
                    "adopted_evidences": [e.model_dump(mode="json") for e in d.adopted_evidences],
                    "missing_aspect_note": d.missing_aspect_note,
                }
                for d in decisions
            ],
        }
        if previous_draft is not None:
            payload["previous_draft_for_partial_rewrite"] = previous_draft
        if repair_instruction:
            payload["targeted_repair_instruction"] = repair_instruction
        return json.dumps(payload, ensure_ascii=False)

    @staticmethod
    def _has_unused_candidates(
        *,
        executable_parts: Sequence[PartExtraction],
        decisions: Sequence[PartRetrievalDecision],
        exec_traces: dict[int, PartRetrievalExecution] | None,
    ) -> bool:
        if not exec_traces:
            return False
        used_by_seq = {d.part_seq: {e.identity for e in d.adopted_evidences + d.conflict_evidences} for d in decisions}
        part_by_seq = {p.seq: p for p in executable_parts}
        for seq, trace in exec_traces.items():
            part = part_by_seq.get(seq)
            if part is None:
                continue
            for rnd in trace.rounds:
                pool = rnd.std_result.candidates + rnd.manual_result.candidates
                valid_pool, _ = filter_candidates_for_part(part, pool)
                for cand in valid_pool:
                    if cand.identity not in used_by_seq.get(seq, set()):
                        return True
        return False

    @staticmethod
    def _reselect_evidence_from_pool(
        *,
        executable_parts: Sequence[PartExtraction],
        decisions: list[PartRetrievalDecision],
        exec_traces: dict[int, PartRetrievalExecution],
    ) -> bool:
        """从本轮已有候选池剔除混入的可疑切片并替换为干净的目标业务证据."""
        part_by_seq = {p.seq: p for p in executable_parts}
        changed = False

        for idx, dec in enumerate(decisions):
            part = part_by_seq.get(dec.part_seq)
            trace = exec_traces.get(dec.part_seq)
            if part is None or trace is None:
                continue

            current_ids = {e.identity for e in dec.adopted_evidences}
            all_raw = [
                cand
                for rnd in trace.rounds
                for cand in (rnd.std_result.candidates + rnd.manual_result.candidates)
            ]
            clean_valid, _ = filter_candidates_for_part(part, all_raw)
            winners, _, conflicts, _ = adjudicate_conflicts(clean_valid)
            dec.exclude_conflicts(conflicts)
            blocked = {e.identity for e in dec.conflict_evidences}

            fresh_adopted: list[EvidenceRef] = []
            seen = set()
            # 优先选用尚未用过的合规候选，再保留通过严格过滤的原合规候选
            for cand in [
                *winners,
                *sorted(
                    clean_valid,
                    key=lambda c: (c.identity in current_ids, -c.score),
                ),
            ]:
                if cand.identity in blocked or cand.identity in seen:
                    continue
                seen.add(cand.identity)
                fresh_adopted.append(cand.model_copy(update={"usage_role": EvidenceUsageRole.ADOPTED}))
                if len(fresh_adopted) >= max(3, len(winners)):
                    break

            if fresh_adopted and {e.identity for e in fresh_adopted} != current_ids:
                decisions[idx] = dec.model_copy(
                    update={
                        "adopted_evidences": fresh_adopted,
                        "direct_standard_answer": None,
                        "channel": DispatchChannel.REGULAR_COMPOSE,
                        "supplementary_evidences": [],
                        "strategy_id": "v1_reselected_evidence",
                    }
                )
                changed = True

        return changed

    @staticmethod
    def _can_trigger_targeted_research(
        *,
        executable_parts: Sequence[PartExtraction],
        exec_traces: dict[int, PartRetrievalExecution] | None,
    ) -> bool:
        if not exec_traces:
            return False
        for part in executable_parts:
            trace = exec_traces.get(part.seq)
            if trace is None or len(trace.rounds) >= 2:
                continue
            tried = {
                rnd.std_result.query_used
                for rnd in trace.rounds
                if rnd.std_result.query_used
            }
            if build_targeted_research_query(part, tried_queries=tried) is not None:
                return True
        return False

    async def _execute_repair_re_search(
        self,
        *,
        executable_parts: Sequence[PartExtraction],
        decisions: list[PartRetrievalDecision],
        exec_traces: dict[int, PartRetrievalExecution],
        on_extra_search: ExtraSearchLogger | None,
    ) -> bool:
        assert self._retriever is not None
        part_by_seq = {p.seq: p for p in executable_parts}
        updated_any = False

        for idx, dec in enumerate(decisions):
            part = part_by_seq.get(dec.part_seq)
            trace = exec_traces.get(dec.part_seq)
            if part is None or trace is None or len(trace.rounds) >= 2:
                continue

            tried = {
                rnd.std_result.query_used
                for rnd in trace.rounds
                if rnd.std_result.query_used
            }
            q_override = build_targeted_research_query(part, tried_queries=tried)
            if not q_override:
                continue

            next_round_no = max(r.round_no for r in trace.rounds) + 1
            std_res, man_res = await self._retriever.retrieve_both(part, query_override=q_override)
            from esp_agent.rag.dual_retriever import SearchRoundRecord

            trace.rounds.append(
                SearchRoundRecord(
                    round_no=next_round_no,
                    query_override=q_override,
                    std_result=std_res,
                    manual_result=man_res,
                )
            )

            # Re-adjudicate the union, including earlier binding rulings and rejected versions.
            def merged(track, previous):
                candidates = {e.identity: e for e in [*track.candidates, *previous]}
                return track.model_copy(update={"candidates": list(candidates.values())})

            previous = dec.adopted_evidences + dec.supplementary_evidences + dec.conflict_evidences
            new_dec = self._retriever.adjudicate_dispatch(
                part=part,
                std_result=merged(
                    std_res, [e for e in previous if e.source_kind == std_res.source_kind]
                ),
                manual_result=merged(
                    man_res, [e for e in previous if e.source_kind == man_res.source_kind]
                ),
                tried_queries=tried | {q_override},
                allow_re_search=False,
            )
            new_dec.exclude_conflicts(dec.conflict_evidences + trace.historical_conflicts)
            trace.decision = new_dec
            if on_extra_search is not None:
                await on_extra_search(part.seq, trace, next_round_no)

            decisions[idx] = new_dec
            updated_any |= bool(new_dec.adopted_evidences)

        return updated_any
