"""商务卡智能客服一期主链路编排器（基于 AgentScope 2.0 驱动）.

完整串联《商务卡智能客服一期改造技术方案》第三章与第四章核心流程：
1. 幂等受理并立即推送阶段进度（`accepted`），断线重连完整重放正式答复、`issue_ids` 与答后推荐；
2. 识别咨询事项、拆分子问题、提取四要素与克制澄清（`understanding`）；
3. 按子问题双路并行检索标准问答库 + 用户操作手册，执行快慢分流（`retrieving`）：
   - 标准问答完整覆盖且条件匹配并通过出站安全核验 -> 快通道直出（省去模型生成与全文复审）；
   - 需组合知识或仅手册覆盖 -> 常规通道服务端缓冲流式生成（`generating`）；
4. 发送前分层校验（规则优先 + 按需模型复核）与靶向修复收敛（`verifying`）；
5. 最终采纳/补充/冲突证据与子问题结果码落库 + TDSQL 短事务原子发布（`published`） + SSE 整轮下发。
"""

from __future__ import annotations

import json
import logging
from collections.abc import AsyncGenerator
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, Field

from esp_agent.config import Settings
from esp_agent.domain.enums import (
    DispatchChannel,
    ImpressionSurface,
    ReplyKind,
    TurnState,
)
from esp_agent.domain.exceptions import (
    RequestIdempotencyConflictError,
    SessionPermissionError,
    StaleWorkerTokenError,
    TurnExecutionError,
)
from esp_agent.domain.schemas import (
    ChatRequest,
    ChatSyncResponse,
    PartExtraction,
    PartRetrievalDecision,
    RecommendedItem,
    UnderstandingResult,
)
from esp_agent.ops import RecommendationFilterEngine
from esp_agent.rag.dual_retriever import (
    DualTrackRetriever,
    PartRetrievalExecution,
    restore_retrieval,
)
from esp_agent.sse.protocol import (
    SSEFrame,
    make_end_frame,
    make_error_frame,
    make_message_frame,
    make_progress_frame,
    make_recommendations_frame,
    make_session_frame,
)
from esp_agent.understanding import IssueContextManager, UnderstandingNormalizer
from esp_agent.understanding.normalizer import split_into_atomic_clauses
from esp_agent.utils.text_clean import compute_request_hash
from esp_agent.verification import (
    AgentScopeExecutionAdapter,
    DraftAndVerifyAgentPort,
    GenerationVerificationPipeline,
    LayeredRuleVerifier,
)

if TYPE_CHECKING:
    from esp_agent.agents.registry import AgentFactory
    from esp_agent.db.repositories import (
        IssueRepository,
        OpsRepository,
        TraceRepository,
        TurnRepository,
    )

logger = logging.getLogger(__name__)


class _FollowupCandidateList(BaseModel):
    """答后动态推荐结构化输出契约."""

    questions: list[str] = Field(default_factory=list, max_length=3)


_ERROR_CODE_TO_HTTP_STATUS: dict[str, int] = {
    "SESSION_FORBIDDEN": 403,
    "IDEMPOTENCY_CONFLICT": 409,
    "TURN_IN_PROGRESS": 409,
    "INTERNAL_TURN_ERROR": 500,
}


class CustomerServiceOrchestrator:
    """一期智能客服主链路编排器（外部 I/O 与数据库短事务严格解耦）."""

    def __init__(
        self,
        *,
        settings: Settings,
        agent_factory: AgentFactory | Any,
        dual_retriever: DualTrackRetriever,
        turn_repo: TurnRepository | Any,
        issue_repo: IssueRepository | Any,
        trace_repo: TraceRepository | Any,
        ops_repo: OpsRepository | Any,
        agent_port: DraftAndVerifyAgentPort | None = None,
    ) -> None:
        self._settings = settings
        self._agents = agent_factory
        self._retriever = dual_retriever
        self._turn_repo = turn_repo
        self._issue_repo = issue_repo
        self._trace_repo = trace_repo
        self._ops_repo = ops_repo
        self._understanding_normalizer = UnderstandingNormalizer()
        self._issue_context_mgr = IssueContextManager(issue_repo)
        self._rule_verifier = LayeredRuleVerifier()
        self._rec_filter = RecommendationFilterEngine()
        self._gen_verify_pipeline = GenerationVerificationPipeline(
            agent_port=agent_port or AgentScopeExecutionAdapter(agent_factory),
            retriever=dual_retriever,
            rule_verifier=self._rule_verifier,
            max_repair_rounds=settings.max_repair_rounds,
            cs_handoff_guide=settings.cs_handoff_guide,
        )

    async def stream_turn(self, req: ChatRequest) -> AsyncGenerator[SSEFrame, None]:
        """执行单轮对话并产出 SSE 帧流（进度实时推送 + 正文校验落库后整轮放行）."""
        req_hash = compute_request_hash(
            user_id=req.user_id,
            cornum=req.cornum,
            query=req.query,
            source=req.source.value,
            impression_id=req.impression_id,
        )

        # --- 阶段 0：短事务幂等受理 ---
        try:
            intake = await self._turn_repo.accept_turn(
                user_id=req.user_id,
                cornum=req.cornum,
                session_key=req.session_id,
                client_request_id=req.client_request_id,
                request_hash=req_hash,
                query=req.query,
                source=req.source,
                impression_id=req.impression_id,
                user_role=req.user_role,
            )
        except SessionPermissionError as exc:
            yield make_error_frame(code="SESSION_FORBIDDEN", message=str(exc))
            return
        except RequestIdempotencyConflictError as exc:
            yield make_error_frame(code="IDEMPOTENCY_CONFLICT", message=str(exc))
            return

        turn_id = intake.turn.id
        session_key = intake.session_key
        yield make_session_frame(
            session_id=session_key,
            turn_id=turn_id,
            replayed=intake.is_replayed,
        )

        # 同号同内容断线重发：完整回放已提交答复、关联事项与答后追问推荐（方案 3.4 / 4.2）
        if intake.is_replayed:
            current_state = TurnState(intake.turn.state)
            if intake.replayed_answer is not None:
                reply_kind = ReplyKind(
                    intake.turn.reply_kind or ReplyKind.COMPOSED_ANSWER.value
                )
                yield make_message_frame(
                    turn_id=turn_id,
                    reply_kind=reply_kind,
                    content=intake.replayed_answer,
                    issue_ids=intake.replayed_issue_ids,
                )
                if intake.replayed_recommendations:
                    yield make_recommendations_frame(items=intake.replayed_recommendations)
            else:
                yield make_progress_frame(
                    state=current_state,
                    display_text="该请求正在处理中，请稍候...",
                )
            yield make_end_frame(
                session_id=session_key,
                turn_id=turn_id,
                state=current_state,
            )
            return

        assert intake.worker_token is not None
        worker_token = intake.worker_token
        part_rows: list[Any] = []

        try:
            # --- 阶段 1：意图理解、事项识别、子问题拆解与克制澄清 ---
            await self._turn_repo.advance_state(
                turn_id=turn_id,
                worker_token=worker_token,
                new_state=TurnState.UNDERSTANDING,
            )
            yield make_progress_frame(
                state=TurnState.UNDERSTANDING,
                display_text="正在识别业务场景与关键操作条件...",
            )

            dialogue_window = await self._turn_repo.get_recent_dialogue_window(
                session_pk=intake.session_pk, exclude_message_id=intake.turn.user_message_id, max_messages=6,
            )
            saved = (
                await self._trace_repo.load_bound_parts(intake.session_pk, turn_id)
                if intake.is_takeover
                else []
            )
            # Older releases also wrote the whole parts batch atomically, without a count.
            legacy_count = len(split_into_atomic_clauses(req.query))
            if (
                saved
                and [row.seq for row, _ in saved] == list(range(1, len(saved) + 1))
                and all(
                    row.conditions_json.get("part_count", legacy_count) == len(saved)
                    for row, _ in saved
                )
            ):
                part_rows = [row for row, _ in saved]
                understanding = UnderstandingResult(parts=[part for _, part in saved])
            else:
                recent_issues = await self._issue_repo.list_recent_issues(
                    session_pk=intake.session_pk, limit=5
                )
                understanding = await self._run_understanding(
                    req=req, recent_issues=recent_issues, dialogue_window=dialogue_window
                )
                existing = {part.seq: (row, part) for row, part in saved}
                if set(existing) - {p.seq for p in understanding.parts}:
                    raise ValueError("历史子问与原请求拆分不一致")
                bound_topics = {part.topic: row.issue_id for row, part in saved}
                missing = []
                for idx, part in enumerate(understanding.parts):
                    if part.seq in existing:
                        row, bound = existing[part.seq]
                        if bound.topic != part.topic and bound.question_text != part.question_text:
                            raise ValueError("历史事项与待恢复子问不一致")
                        understanding.parts[idx] = bound
                    else:
                        if part.topic in bound_topics:
                            part.target_issue_id = bound_topics[part.topic]
                        missing.append(part)
                async with self._turn_repo.worker_transaction(turn_id, worker_token):
                    pairs, _ = await self._issue_context_mgr.bind_parts_for_turn(
                        session_pk=intake.session_pk,
                        turn_id=turn_id,
                        parts=missing,
                        recent_issues=recent_issues,
                        gateway_role=req.user_role,
                        gateway_permissions=req.permission_points,
                    )
                    new_rows = await self._trace_repo.save_parts(
                        session_pk=intake.session_pk,
                        turn_id=turn_id,
                        part_issue_pairs=pairs,
                        part_count=len(understanding.parts),
                    )
                    part_rows = sorted([*(row for row, _ in saved), *new_rows], key=lambda r: r.seq)
            issue_ids = list(dict.fromkeys(row.issue_id for row in part_rows))

            # 若全部子问题均需先澄清关键条件，直接走澄清收尾（澄清发送前同样需过出站校验）
            clarify_parts = [p for p in understanding.parts if p.needs_clarification]
            executable_parts = [p for p in understanding.parts if not p.needs_clarification]

            if clarify_parts and not executable_parts:
                raw_clarify = "\n".join(
                    p.clarification_question or f"请补充关于「{p.target_object}」的具体业务条件。"
                    for p in clarify_parts
                )
                clarify_text, ok = self._rule_verifier.sanitize_and_verify_outbound_text(
                    raw_clarify,
                    user_raw_query=req.query,
                )
                if not ok:
                    raise RuntimeError("CLARIFICATION_OUTBOUND_VERIFY_FAILED")

                await self._turn_repo.publish_turn_atomically(
                    session_pk=intake.session_pk,
                    turn_id=turn_id,
                    worker_token=worker_token,
                    answer_content=clarify_text,
                    reply_kind=ReplyKind.CLARIFICATION,
                    strategy_id="v1_clarification",
                )
                yield make_message_frame(
                    turn_id=turn_id,
                    reply_kind=ReplyKind.CLARIFICATION,
                    content=clarify_text,
                    issue_ids=issue_ids,
                )
                yield make_end_frame(
                    session_id=session_key,
                    turn_id=turn_id,
                    state=TurnState.PUBLISHED,
                )
                return

            # --- 阶段 2：按子问题双路并行检索与快慢分流（局部澄清子问互不阻塞） ---
            await self._turn_repo.advance_state(
                turn_id=turn_id,
                worker_token=worker_token,
                new_state=TurnState.RETRIEVING,
            )
            yield make_progress_frame(
                state=TurnState.RETRIEVING,
                display_text="正在查找相关标准问答与操作说明...",
            )

            part_row_by_seq = {row.seq: row for row in part_rows}
            decisions: list[PartRetrievalDecision] = []
            exec_traces: dict[int, PartRetrievalExecution] = {}

            async def checkpoint(seq: int, trace: PartRetrievalExecution, round_no: int) -> None:
                row = part_row_by_seq[seq]
                async with self._turn_repo.worker_transaction(turn_id, worker_token):
                    await self._persist_retrieval(row.id, trace)

            for part in executable_parts:
                row = part_row_by_seq[part.seq]
                exec_trace = None
                previous_max = 0
                historical_conflicts = []
                if intake.is_takeover:
                    (
                        rounds,
                        previous_max,
                        historical_conflicts,
                    ) = await self._trace_repo.load_search_rounds(
                        row.id,
                        part.rewrite_text or part.question_text,
                    )
                    if rounds and rounds[-1].round_no == previous_max:
                        exec_trace = restore_retrieval(
                            part,
                            rounds,
                            row.conditions_json.get("search_checkpoint"),
                            self._retriever,
                        )
                if exec_trace is None:
                    exec_trace = await self._retriever.retrieve_and_adjudicate(part)
                    for record in exec_trace.rounds:
                        record.round_no += previous_max
                exec_trace.historical_conflicts = historical_conflicts
                exec_trace.decision.exclude_conflicts(historical_conflicts)
                await checkpoint(part.seq, exec_trace, exec_trace.rounds[-1].round_no)
                exec_traces[part.seq] = exec_trace
                decisions.append(exec_trace.decision)

            # --- 阶段 3：直出快通道 vs 服务端缓冲生成 + 分层校验与靶向修复闭环 ---
            fast_direct_answer: str | None = None
            if decisions and all(
                d.channel == DispatchChannel.FAST_DIRECT_QA and bool(d.direct_standard_answer)
                for d in decisions
            ):
                part_by_seq = {p.seq: p for p in executable_parts}
                rendered_blocks: list[str] = []
                all_fast_clean = True
                for d in decisions:
                    raw_std = d.direct_standard_answer or ""
                    clean_std, std_ok = self._rule_verifier.sanitize_and_verify_outbound_text(
                        raw_std,
                        user_raw_query=req.query,
                        adopted_evidences=d.adopted_evidences,
                    )
                    verified = self._rule_verifier.verify_draft_deterministically(
                        draft_text=clean_std,
                        user_raw_query=req.query,
                        executable_parts=[part_by_seq[d.part_seq]],
                        decisions=[d],
                    )
                    if not std_ok or not verified.passed:
                        all_fast_clean = False
                        break
                    if len(decisions) > 1 and d.part_seq in part_by_seq:
                        rendered_blocks.append(
                            f"**{d.part_seq}. 关于「{part_by_seq[d.part_seq].target_object}」**\n{clean_std}"
                        )
                    else:
                        rendered_blocks.append(clean_std)
                if all_fast_clean:
                    fast_direct_answer = "\n\n".join(rendered_blocks)

            effective_decisions = decisions
            if fast_direct_answer is not None:
                final_answer = self._append_partial_clarifications(
                    fast_direct_answer, clarify_parts
                )
                final_reply_kind = (
                    ReplyKind.DIRECT_QA if not clarify_parts else ReplyKind.COMPOSED_ANSWER
                )
                final_strategy = decisions[0].strategy_id
            elif all(d.channel == DispatchChannel.FALLBACK_CHANNEL for d in decisions):
                final_answer = self._build_fallback_reply(decisions, clarify_parts)
                final_reply_kind = ReplyKind.CS_HANDOFF
                final_strategy = decisions[0].strategy_id if decisions else "v1_fallback"
            else:
                await self._turn_repo.advance_state(
                    turn_id=turn_id,
                    worker_token=worker_token,
                    new_state=TurnState.GENERATING,
                )
                yield make_progress_frame(
                    state=TurnState.GENERATING,
                    display_text="正在整理操作步骤与适用前提...",
                )

                async def _on_enter_verifying() -> None:
                    await self._turn_repo.advance_state(
                        turn_id=turn_id,
                        worker_token=worker_token,
                        new_state=TurnState.VERIFYING,
                    )

                buffered_out = await self._gen_verify_pipeline.run_buffered_loop(
                    user_raw_query=req.query,
                    executable_parts=executable_parts,
                    clarify_parts=clarify_parts,
                    decisions=decisions,
                    exec_traces=exec_traces,
                    on_verifying_stage=_on_enter_verifying,
                    on_extra_search=checkpoint,
                )
                if buffered_out.final_decisions:
                    effective_decisions = buffered_out.final_decisions
                final_answer = self._append_partial_clarifications(
                    buffered_out.final_answer, clarify_parts
                )
                final_reply_kind = buffered_out.reply_kind
                final_strategy = buffered_out.strategy_id

            # 所有出口统一经出站安全终检；连兜底都失败时记为技术失败
            final_answer, outbound_ok = self._rule_verifier.sanitize_and_verify_outbound_text(
                final_answer,
                user_raw_query=req.query,
                adopted_evidences=[ev for d in effective_decisions for ev in d.adopted_evidences],
            )
            if outbound_ok and final_reply_kind in (ReplyKind.DIRECT_QA, ReplyKind.COMPOSED_ANSWER):
                outbound_ok = self._rule_verifier.verify_draft_deterministically(
                    draft_text=final_answer,
                    user_raw_query=req.query,
                    executable_parts=executable_parts,
                    decisions=effective_decisions,
                ).passed
            if not outbound_ok:
                raise RuntimeError("OUTBOUND_FINAL_VERIFY_FAILED")

            # 统一落库最终检索轮次与采纳/补充/冲突证据（仅最终轮保存核心依据，不归档中间打回产物）
            decision_by_seq = {d.part_seq: d for d in effective_decisions}
            part_result_updates: dict[int, str] = {}
            async with self._turn_repo.worker_transaction(turn_id, worker_token):
                for part in executable_parts:
                    row = part_row_by_seq[part.seq]
                    decision = decision_by_seq[part.seq]
                    trace = exec_traces[part.seq]
                    trace.decision = decision
                    await self._persist_retrieval(row.id, trace)
                    part_result_updates[row.id] = self._resolve_part_result_code(
                        decision=decision,
                        turn_reply_kind=final_reply_kind,
                        used_fast_path=fast_direct_answer is not None,
                    )
                await self._trace_repo.update_part_result_codes(part_result_updates)
                await self._turn_repo.publish_turn_atomically(
                    session_pk=intake.session_pk,
                    turn_id=turn_id,
                    worker_token=worker_token,
                    answer_content=final_answer,
                    reply_kind=final_reply_kind,
                    strategy_id=final_strategy,
                )
            yield make_message_frame(
                turn_id=turn_id,
                reply_kind=final_reply_kind,
                content=final_answer,
                issue_ids=issue_ids,
            )

            # 动态答后追问推荐（异常不影响主答复已发布结果）
            recommendations = await self._generate_followup_recommendations(
                session_pk=intake.session_pk,
                turn_id=turn_id,
                req=req,
                worker_token=worker_token,
                parts=understanding.parts,
                decisions=effective_decisions,
                dialogue_window=dialogue_window,
            )
            if recommendations:
                yield make_recommendations_frame(items=recommendations)

            yield make_end_frame(
                session_id=session_key,
                turn_id=turn_id,
                state=TurnState.PUBLISHED,
            )

        except Exception as exc:
            logger.exception("轮次执行异常: turn_id=%s err=%s", turn_id, exc)
            try:
                async with self._turn_repo.worker_transaction(turn_id, worker_token):
                    await self._trace_repo.update_part_result_codes(
                        {row.id: "error" for row in part_rows if row.result_code != "clarify"}
                    )
                    await self._turn_repo.mark_turn_failed(
                        turn_id=turn_id,
                        worker_token=worker_token,
                        error_code=type(exc).__name__.upper(),
                    )
            except StaleWorkerTokenError:
                logger.info("轮次已接管或发布，忽略失效工作者的失败回写: %s", turn_id)
            yield make_error_frame(
                code="INTERNAL_TURN_ERROR",
                message="系统繁忙，暂时无法生成完整指引，请稍后重试或联系人工客服。",
                turn_id=turn_id,
            )

    async def execute_sync(self, req: ChatRequest) -> ChatSyncResponse:
        """同步对话入口（消费 `stream_turn` 聚合为完整 JSON 响应，保留精确 HTTP 状态码映射）."""
        session_id = req.session_id or ""
        turn_id = 0
        replayed = False
        reply_kind = ReplyKind.COMPOSED_ANSWER
        answer = ""
        has_message = False
        issue_ids: list[int] = []
        recommendations: list[RecommendedItem] = []
        state = TurnState.FAILED

        async for frame in self.stream_turn(req):
            if frame.event == "session_id":
                session_id = str(frame.data["session_id"])
                turn_id = int(frame.data["turn_id"])
                replayed = bool(frame.data.get("replayed", False))
            elif frame.event == "message":
                has_message = True
                reply_kind = ReplyKind(str(frame.data["reply_kind"]))
                answer = str(frame.data["content"])
                issue_ids = [int(x) for x in frame.data.get("issue_ids", [])]
            elif frame.event == "recommendations":
                recommendations = [
                    RecommendedItem.model_validate(item)
                    for item in frame.data.get("items", [])
                ]
            elif frame.event == "end":
                state = TurnState(str(frame.data["state"]))
            elif frame.event == "error":
                code = str(frame.data.get("code") or "INTERNAL_TURN_ERROR")
                msg = str(frame.data.get("message") or "请求执行失败")
                raise TurnExecutionError(
                    code=code,
                    message=msg,
                    status_code=_ERROR_CODE_TO_HTTP_STATUS.get(code, 500),
                )

        if replayed and not has_message and state != TurnState.PUBLISHED:
            raise TurnExecutionError(
                code="TURN_IN_PROGRESS",
                message="相同请求号正在处理中，请稍后重试获取结果",
                status_code=409,
            )

        return ChatSyncResponse(
            session_id=session_id,
            turn_id=turn_id,
            issue_ids=issue_ids,
            state=state,
            reply_kind=reply_kind,
            answer=answer,
            recommendations=recommendations,
            replayed=replayed,
        )

    @staticmethod
    def _resolve_part_result_code(
        *,
        decision: PartRetrievalDecision,
        turn_reply_kind: ReplyKind,
        used_fast_path: bool,
    ) -> str:
        """将子问题最终处理结果映射为 `t_agent_part.result_code` 标准枚举编码."""
        if turn_reply_kind == ReplyKind.LIMITED_ANSWER:
            return "limited"
        if turn_reply_kind == ReplyKind.CS_HANDOFF or decision.channel == DispatchChannel.FALLBACK_CHANNEL:
            return "handoff"
        if used_fast_path:
            return "direct_qa"
        return "composed"

    async def _persist_retrieval(self, part_id: int, trace: PartRetrievalExecution) -> None:
        decision = trace.decision
        retained = (
            decision.adopted_evidences
            + decision.supplementary_evidences
            + decision.conflict_evidences
        )
        by_id = {ev.identity: ev for ev in retained}
        if len(by_id) != len(retained):
            raise ValueError("同一依据不能多次采纳或同时作为冲突依据")
        seen = set()
        for rnd in reversed(trace.rounds):
            for track in (rnd.std_result, rnd.manual_result):
                refs = []
                for ev in track.candidates:
                    if ev.identity in by_id and ev.identity not in seen:
                        refs.append(by_id[ev.identity])
                        seen.add(ev.identity)
                await self._trace_repo.record_search(
                    part_id=part_id,
                    round_no=rnd.round_no,
                    source_kind=track.source_kind,
                    route_key=track.route_key,
                    status=track.status,
                    error_code=track.error_code,
                    query_override=rnd.query_override,
                    retained_evidences=refs,
                )
        if by_id.keys() - seen - {e.identity for e in trace.historical_conflicts}:
            raise ValueError("采纳或冲突依据缺少真实检索轮次")
        await self._trace_repo.save_search_checkpoint(part_id, decision, trace.rounds[0].round_no)

    async def _run_understanding(
        self,
        *,
        req: ChatRequest,
        recent_issues: list,
        dialogue_window: list[dict[str, str]],
    ) -> UnderstandingResult:
        """调用 AgentScope 2.0 `UnderstandingAgent` 并经确定性守卫校准（异常降级至规则拆题）."""
        issues_ctx = [
            {
                "issue_id": item.id,
                "topic": item.topic,
                "lifecycle": item.lifecycle,
                "confirmed_context": item.context_json,
            }
            for item in recent_issues
        ]
        prompt = json.dumps(
            {
                "user_query": req.query,
                "gateway_user_role": req.user_role.value,
                "gateway_permission_points": req.permission_points,
                "recent_dialogue_window": dialogue_window,
                "recent_issues": issues_ctx,
            },
            ensure_ascii=False,
        )
        if self._agents is not None:
            try:
                from agentscope.message import UserMsg

                agent = self._agents.create_understanding_agent()
                msg = await agent.reply(
                    inputs=UserMsg(name="user", content=prompt),
                    structured_schema=UnderstandingResult,
                )
                if msg.structured_output:
                    raw_parsed = UnderstandingResult.model_validate(msg.structured_output)
                    return self._understanding_normalizer.normalize_and_guard(
                        raw_result=raw_parsed,
                        user_raw_query=req.query,
                        gateway_role=req.user_role,
                        gateway_permissions=req.permission_points,
                        recent_issues=recent_issues,
                    )
            except Exception as exc:
                logger.warning("UnderstandingAgent 结构化调用降级至确定性拆题引擎: %s", exc)

        return self._understanding_normalizer.decompose_by_rules(
            query=req.query,
            gateway_role=req.user_role,
            gateway_permissions=req.permission_points,
            recent_issues=recent_issues,
        )

    @staticmethod
    def _append_partial_clarifications(
        answered_text: str,
        clarify_parts: list[PartExtraction],
    ) -> str:
        """当同轮既有可答子问题又有待澄清子问题时，互不阻塞合并输出."""
        if not clarify_parts:
            return answered_text
        questions = [
            p.clarification_question or f"请补充关于「{p.target_object}」的具体条件。"
            for p in clarify_parts
        ]
        missing = [q for q in questions if q not in answered_text]
        if not missing:
            return answered_text
        clarify_block = "\n".join(f"- {q}" for q in missing)
        return f"{answered_text.rstrip()}\n\n**另外，以下问题需请您补充确认**：\n{clarify_block}"

    def _build_fallback_reply(
        self,
        decisions: list[PartRetrievalDecision],
        clarify_parts: list[PartExtraction],
    ) -> str:
        """构建知识缺口、检索故障或收敛降级时的安全兜底指引."""
        notes = [d.missing_aspect_note for d in decisions if d.missing_aspect_note]
        segments: list[str] = []
        if notes:
            segments.append("；".join(dict.fromkeys(notes)))
        if clarify_parts:
            segments.extend(
                p.clarification_question or f"请补充「{p.target_object}」的具体条件。"
                for p in clarify_parts
            )
        guide = self._rule_verifier.verified_handoff(self._settings.cs_handoff_guide)
        if not guide:
            raise RuntimeError("NO_VERIFIED_ANSWER_OR_HANDOFF")
        segments.append(guide)
        return "\n\n".join(segments)

    async def _generate_followup_recommendations(
        self,
        *,
        session_pk: int,
        turn_id: int,
        worker_token: str,
        req: ChatRequest,
        parts: list[PartExtraction],
        decisions: list[PartRetrievalDecision],
        dialogue_window: list[dict[str, str]] | None = None,
    ) -> list[RecommendedItem]:
        """结合已上架运营题卡池与动态候选，经四类禁推过滤后登记曝光；无合适题目时返回空列表."""
        try:
            prior_user_queries = [
                m["content"]
                for m in (dialogue_window or [])
                if m.get("role") == "user" and m.get("content")
            ]
            answered_queries = [*prior_user_queries, req.query]
            active_topics = list(dict.fromkeys(p.topic for p in parts if p.topic))

            published_cards = await self._ops_repo.fetch_published_followup_cards(
                topics=active_topics,
                limit=10,
            )

            llm_questions: list[str] = []
            if self._agents is not None:
                try:
                    from agentscope.message import UserMsg

                    recommender = self._agents.create_followup_recommender_agent()
                    payload = json.dumps(
                        {
                            "answered_queries": answered_queries,
                            "topics": active_topics,
                            "known_conditions": [
                                p.known_conditions.model_dump(mode="json") for p in parts
                            ],
                            "available_evidence_titles": [
                                ev.title
                                for d in decisions
                                for ev in d.adopted_evidences
                                if ev.title
                            ],
                        },
                        ensure_ascii=False,
                    )
                    msg = await recommender.reply(
                        inputs=UserMsg(name="followup_ctx", content=payload),
                        structured_schema=_FollowupCandidateList,
                    )
                    if msg.structured_output:
                        parsed = _FollowupCandidateList.model_validate(msg.structured_output)
                        llm_questions = parsed.questions
                except Exception as llm_exc:
                    logger.warning("动态追问模型生成降级至纯运营题卡池筛选: %s", llm_exc)

            filtered = self._rec_filter.select_and_filter_followups(
                answered_queries=answered_queries,
                current_parts=parts,
                decisions=decisions,
                published_followup_cards=published_cards,
                llm_dynamic_questions=llm_questions,
                max_items=3,
            )
            if not filtered:
                return []

            async with self._turn_repo.worker_transaction(turn_id, worker_token, published=True):
                return await self._ops_repo.record_impressions(
                    session_pk=session_pk,
                    turn_id=turn_id,
                    surface=ImpressionSurface.FOLLOWUP,
                    request_token=f"turn_{turn_id}_followup",
                    items=[(cand.card_id, cand.display_text, cand.basis) for cand in filtered],
                )
        except Exception as exc:
            logger.warning("答后推荐过滤登记跳过: turn_id=%s err=%s", turn_id, exc)
            return []
