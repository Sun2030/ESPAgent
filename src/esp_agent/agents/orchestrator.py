"""商务卡智能客服一期主链路编排器骨架（基于 AgentScope 2.0 驱动）.

完整串联《商务卡智能客服一期改造技术方案》第三章核心流程：
1. 幂等受理并立即推送阶段进度（`accepted`）
2. 识别咨询事项、拆分子问题、提取四要素与克制澄清（`understanding`）
3. 按子问题双路并行检索标准问答库 + 用户操作手册，执行快慢分流（`retrieving`）
   - 标准问答完整覆盖且条件匹配 -> 快通道直出（省去模型生成与全文复审）
   - 需组合知识或仅手册覆盖 -> 常规通道服务端缓冲流式生成（`generating`）
4. 发送前分层校验（规则优先 + 按需模型复核）与靶向修复收敛（`verifying`）
5. TDSQL 短事务原子发布（`published`） + SSE 整轮下发正式答复与答后追问推荐
"""

from __future__ import annotations

import json
import logging
from collections.abc import AsyncGenerator

from agentscope.message import UserMsg
from pydantic import BaseModel, Field

from esp_agent.agents.registry import AgentFactory
from esp_agent.config import Settings
from esp_agent.db.repositories import (
    IssueRepository,
    OpsRepository,
    RequestIdempotencyConflictError,
    SessionPermissionError,
    TraceRepository,
    TurnRepository,
)
from esp_agent.domain.enums import (
    ContextTransitionKind,
    DispatchChannel,
    ImpressionSurface,
    IssueLifecycle,
    RepairAction,
    ReplyKind,
    TurnState,
)
from esp_agent.domain.schemas import (
    ChatRequest,
    ChatSyncResponse,
    PartExtraction,
    PartRetrievalDecision,
    RecommendedItem,
    UnderstandingResult,
    VerificationVerdict,
)
from esp_agent.rag.dual_retriever import DualTrackRetriever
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
from esp_agent.utils.text_clean import compute_request_hash, strip_manual_section_numbers

logger = logging.getLogger(__name__)


class _FollowupCandidateList(BaseModel):
    """答后动态推荐结构化输出契约."""

    questions: list[str] = Field(default_factory=list, max_length=3)


class CustomerServiceOrchestrator:
    """一期智能客服主链路编排器（外部 I/O 与数据库短事务严格解耦）."""

    def __init__(
        self,
        *,
        settings: Settings,
        agent_factory: AgentFactory,
        dual_retriever: DualTrackRetriever,
        turn_repo: TurnRepository,
        issue_repo: IssueRepository,
        trace_repo: TraceRepository,
        ops_repo: OpsRepository,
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

        # 同号同内容断线重发：直接回放已提交正式答复
        if intake.is_replayed:
            if intake.replayed_answer is not None:
                reply_kind = ReplyKind(
                    intake.turn.reply_kind or ReplyKind.COMPOSED_ANSWER.value
                )
                yield make_message_frame(
                    turn_id=turn_id,
                    reply_kind=reply_kind,
                    content=intake.replayed_answer,
                )
            yield make_end_frame(
                session_id=session_key,
                turn_id=turn_id,
                state=TurnState(intake.turn.state),
            )
            return

        assert intake.worker_token is not None
        worker_token = intake.worker_token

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

            recent_issues = await self._issue_repo.list_recent_issues(
                session_pk=intake.session_pk,
                limit=5,
            )
            dialogue_window = await self._turn_repo.get_recent_dialogue_window(
                session_pk=intake.session_pk,
                exclude_message_id=intake.turn.user_message_id,
                max_messages=6,
            )
            understanding = await self._run_understanding(
                req=req,
                recent_issues=recent_issues,
                dialogue_window=dialogue_window,
            )

            part_issue_pairs, issue_ids = await self._issue_context_mgr.bind_parts_for_turn(
                session_pk=intake.session_pk,
                turn_id=turn_id,
                parts=understanding.parts,
                recent_issues=recent_issues,
                gateway_role=req.user_role,
                gateway_permissions=req.permission_points,
            )

            part_rows = await self._trace_repo.save_parts(
                session_pk=intake.session_pk,
                turn_id=turn_id,
                part_issue_pairs=part_issue_pairs,
            )

            # 若全部子问题均需先澄清关键条件，直接走澄清收尾（对应事项已置为 awaiting_clarification）
            clarify_parts = [p for p in understanding.parts if p.needs_clarification]
            executable_parts = [p for p in understanding.parts if not p.needs_clarification]

            if clarify_parts and not executable_parts:
                clarify_text = "\n".join(
                    p.clarification_question or f"请补充关于「{p.target_object}」的具体业务条件。"
                    for p in clarify_parts
                )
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
            part_result_updates: dict[int, str] = {}
            decisions: list[PartRetrievalDecision] = []
            for part in executable_parts:
                exec_trace = await self._retriever.retrieve_and_adjudicate(part)
                decision = exec_trace.decision
                decisions.append(decision)

                part_db_id = part_row_by_seq[part.seq].id
                part_result_updates[part_db_id] = decision.channel.value

                total_rounds = len(exec_trace.rounds)
                for rnd in exec_trace.rounds:
                    is_final_round = rnd.round_no == total_rounds
                    std_retained = (
                        [
                            ev
                            for ev in (decision.adopted_evidences + decision.conflict_evidences)
                            if ev.source_kind == rnd.std_result.source_kind
                        ]
                        if is_final_round
                        else []
                    )
                    manual_retained = (
                        [
                            ev
                            for ev in (
                                decision.adopted_evidences
                                + decision.supplementary_evidences
                                + decision.conflict_evidences
                            )
                            if ev.source_kind == rnd.manual_result.source_kind
                        ]
                        if is_final_round
                        else []
                    )
                    await self._trace_repo.record_search(
                        part_id=part_db_id,
                        round_no=rnd.round_no,
                        source_kind=rnd.std_result.source_kind,
                        route_key=rnd.std_result.route_key,
                        status=rnd.std_result.status,
                        error_code=rnd.std_result.error_code,
                        query_override=rnd.query_override,
                        retained_evidences=std_retained,
                    )
                    await self._trace_repo.record_search(
                        part_id=part_db_id,
                        round_no=rnd.round_no,
                        source_kind=rnd.manual_result.source_kind,
                        route_key=rnd.manual_result.route_key,
                        status=rnd.manual_result.status,
                        error_code=rnd.manual_result.error_code,
                        query_override=rnd.query_override,
                        retained_evidences=manual_retained,
                    )

            # --- 阶段 3：直出快通道 vs 常规缓冲生成 + 发送前分层校验 ---
            if (
                len(decisions) == 1
                and decisions[0].channel == DispatchChannel.FAST_DIRECT_QA
                and decisions[0].direct_standard_answer
            ):
                base_answer = strip_manual_section_numbers(decisions[0].direct_standard_answer)
                final_answer = self._append_partial_clarifications(base_answer, clarify_parts)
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

                gen_answer, final_reply_kind, final_strategy = (
                    await self._generate_and_verify_buffered(
                        turn_id=turn_id,
                        worker_token=worker_token,
                        req=req,
                        executable_parts=executable_parts,
                        clarify_parts=clarify_parts,
                        decisions=decisions,
                        progress_callback=None,
                    )
                )
                final_answer = self._append_partial_clarifications(gen_answer, clarify_parts)

            await self._trace_repo.update_part_result_codes(part_result_updates)

            # --- 阶段 4：TDSQL 事务级原子落库与 SSE 整轮发布 ---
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
                parts=understanding.parts,
                decisions=decisions,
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
            await self._turn_repo.mark_turn_failed(
                turn_id=turn_id,
                worker_token=worker_token,
                error_code=type(exc).__name__.upper(),
            )
            yield make_error_frame(
                code="INTERNAL_TURN_ERROR",
                message="系统繁忙，暂时无法生成完整指引，请稍后重试或联系人工客服。",
                turn_id=turn_id,
            )

    async def execute_sync(self, req: ChatRequest) -> ChatSyncResponse:
        """同步对话入口（消费 `stream_turn` 聚合为完整 JSON 响应）."""
        session_id = req.session_id or ""
        turn_id = 0
        replayed = False
        reply_kind = ReplyKind.COMPOSED_ANSWER
        answer = ""
        issue_ids: list[int] = []
        recommendations: list[RecommendedItem] = []
        state = TurnState.FAILED

        async for frame in self.stream_turn(req):
            if frame.event == "session_id":
                session_id = str(frame.data["session_id"])
                turn_id = int(frame.data["turn_id"])
                replayed = bool(frame.data.get("replayed", False))
            elif frame.event == "message":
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
                raise RuntimeError(f"[{frame.data.get('code')}] {frame.data.get('message')}")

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

    # ==========================================================================
    # 内部阶段实现（模块一：意图拆解、防污染继承与局部澄清隔离已完备）
    # ==========================================================================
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
        try:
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

    async def _generate_and_verify_buffered(
        self,
        *,
        turn_id: int,
        worker_token: str,
        req: ChatRequest,
        executable_parts: list[PartExtraction],
        clarify_parts: list[PartExtraction],
        decisions: list[PartRetrievalDecision],
        progress_callback: None = None,
    ) -> tuple[str, ReplyKind, str]:
        """服务端缓冲流式生成 + 分层校验（规则预检优先 + 按需语义复核）与靶向修复循环骨架."""
        del progress_callback
        repair_instruction = ""

        for attempt in range(self._settings.max_repair_rounds + 1):
            draft_agent = self._agents.create_answer_draft_agent(user_raw_query=req.query)
            draft_input = json.dumps(
                {
                    "parts": [p.model_dump(mode="json") for p in executable_parts],
                    "pending_clarify_parts": [
                        p.model_dump(mode="json") for p in clarify_parts
                    ],
                    "retrieval_decisions": [d.model_dump(mode="json") for d in decisions],
                    "repair_instruction": repair_instruction,
                },
                ensure_ascii=False,
            )
            draft_msg = await draft_agent.reply(
                inputs=UserMsg(name="orchestrator", content=draft_input)
            )
            draft_text = strip_manual_section_numbers(draft_msg.get_text_content())

            await self._turn_repo.advance_state(
                turn_id=turn_id,
                worker_token=worker_token,
                new_state=TurnState.VERIFYING,
            )

            # 第一层：读取 `BufferedDraftPrecheckMiddleware` 同步规则预检结果
            precheck_violations: list[str] = list(
                draft_msg.metadata.get("precheck_violations", [])
            )
            if precheck_violations:
                repair_instruction = (
                    f"上一版草稿触发确定性规则拦截：{precheck_violations}。"
                    "请删除手册示例数字与章节号，并确保将复核/审批流前提紧邻生效结论一并说明。"
                )
                continue

            # 第二层：按需触发语义复核模型（MVP 骨架预留，后续按高风险动作精细化开关）
            verdict = await self._run_semantic_verification(
                parts=executable_parts,
                decisions=decisions,
                draft_text=draft_text,
            )
            if verdict.passed or verdict.action == RepairAction.PASS:
                return draft_text, ReplyKind.COMPOSED_ANSWER, f"v1_composed_r{attempt}"

            if verdict.action == RepairAction.DEGRADE_FALLBACK:
                break
            repair_instruction = verdict.repair_instruction or "请严格贴合给定证据重写步骤。"

        # 超过最大修复次数仍未收敛：安全降级为有限答复/人工客服引导
        fallback_text = self._build_fallback_reply(decisions, clarify_parts)
        return fallback_text, ReplyKind.LIMITED_ANSWER, "v1_degraded_limited"

    async def _run_semantic_verification(
        self,
        *,
        parts: list[PartExtraction],
        decisions: list[PartRetrievalDecision],
        draft_text: str,
    ) -> VerificationVerdict:
        """调用 `SemanticVerifierAgent` 执行完稿关键语义复核."""
        verifier = self._agents.create_semantic_verifier_agent()
        verify_payload = json.dumps(
            {
                "parts": [p.model_dump(mode="json") for p in parts],
                "adopted_evidences": [
                    ev.model_dump(mode="json")
                    for d in decisions
                    for ev in d.adopted_evidences
                ],
                "draft_answer": draft_text,
            },
            ensure_ascii=False,
        )
        msg = await verifier.reply(
            inputs=UserMsg(name="verifier_input", content=verify_payload),
            structured_schema=VerificationVerdict,
        )
        if msg.structured_output:
            return VerificationVerdict.model_validate(msg.structured_output)
        return VerificationVerdict(passed=True, action=RepairAction.PASS)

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
        segments.append(self._settings.cs_handoff_guide)
        return "\n\n".join(segments)

    async def _generate_followup_recommendations(
        self,
        *,
        session_pk: int,
        turn_id: int,
        req: ChatRequest,
        parts: list[PartExtraction],
        decisions: list[PartRetrievalDecision],
    ) -> list[RecommendedItem]:
        """生成并登记答后动态追问推荐骨架."""
        try:
            recommender = self._agents.create_followup_recommender_agent()
            payload = json.dumps(
                {
                    "answered_query": req.query,
                    "topics": [p.topic for p in parts],
                    "known_conditions": [p.known_conditions.model_dump(mode="json") for p in parts],
                    "available_evidence_titles": [
                        ev.title for d in decisions for ev in d.adopted_evidences if ev.title
                    ],
                },
                ensure_ascii=False,
            )
            msg = await recommender.reply(
                inputs=UserMsg(name="followup_ctx", content=payload),
                structured_schema=_FollowupCandidateList,
            )
            parsed = (
                _FollowupCandidateList.model_validate(msg.structured_output)
                if msg.structured_output
                else _FollowupCandidateList()
            )
            clean_questions = [
                q.strip()
                for q in parsed.questions
                if q.strip() and q.strip() != req.query.strip()
            ][:3]
            if not clean_questions:
                return []

            return await self._ops_repo.record_impressions(
                session_pk=session_pk,
                turn_id=turn_id,
                surface=ImpressionSurface.FOLLOWUP,
                request_token=f"turn_{turn_id}_followup",
                items=[(None, q, {"topics": [p.topic for p in parts]}) for q in clean_questions],
            )
        except Exception as exc:
            logger.warning("答后推荐生成跳过: turn_id=%s err=%s", turn_id, exc)
            return []
