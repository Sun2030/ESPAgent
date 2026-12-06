"""全量设计文档合规审查与 FastAPI + Orchestrator 端到端闭环验收测试套件.

覆盖范围：
1. 全量 HTTP / SSE 路由契约（`/health/*`、`/agent/chat/stream`、`/agent/chat`、`/agent/chat/reset`、
   `/agent/recommendations/*`、`/agent/feedback`、`/evaluate/run`）及精确状态码（200/201/403/404/409/422/503）；
2. 直出快通道（跳过生成/复审）与断线幂等重放（完整回传 `issue_ids` + `recommendations`）；
3. 服务端缓冲生成 + `RESELECT_EVIDENCE` 修复后 `t_agent_search` 最终证据同步 + `t_agent_part.result_code` 精确回写；
4. 真实三轮「员工办卡 + 临时额度 -> 申请进度在哪看」歧义澄清与补充消解、否定纠正条件提取、跨轮动作继承及会话重置隔离；
5. 首页曝光点击归因自动对齐 `home_card`、跨会话归因/评价越权拦截、双层评价追加与未解决分诊；
6. 检索源异常禁误报“不支持该业务”、直出快通道 `permission_points` 校验、《问答完整版.md》复杂并列章节号脱敏。
"""

from __future__ import annotations

import json
import unittest
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any

from pydantic import SecretStr

from esp_agent.agents.orchestrator import CustomerServiceOrchestrator
from esp_agent.api.deps import ServiceContainer
from esp_agent.config import Settings
from esp_agent.domain.enums import (
    CardStatus,
    DispatchChannel,
    FeedbackScope,
    ImpressionSurface,
    IssueLifecycle,
    KnowledgeDomainRoute,
    KnowledgeSourceKind,
    RepairAction,
    ReplyKind,
    SearchStatus,
    TurnSource,
    TurnState,
    UserRole,
)
from esp_agent.domain.exceptions import (
    OptimisticLockConflictError,
    RequestIdempotencyConflictError,
    SessionPermissionError,
)
from esp_agent.domain.schemas import (
    BusinessConditions,
    CardCreateRequest,
    CardStatusUpdateRequest,
    EvidenceRef,
    FeedbackSubmitRequest,
    PartExtraction,
    PartRetrievalDecision,
    RecommendedItem,
    SingleTrackSearchResult,
    TurnIntakeOutcome,
    VerificationVerdict,
)
from esp_agent.evaluation.historical_questions import HISTORICAL_17_QUESTIONS
from esp_agent.main import create_esp_app
from esp_agent.ops.card_governance import CardVerificationSpec, validate_card_transition_and_gate
from esp_agent.rag.dual_retriever import DualTrackRetriever
from esp_agent.rag.evidence_filter import is_condition_compatible_for_direct_qa
from esp_agent.understanding.normalizer import UnderstandingNormalizer
from esp_agent.utils.snowflake import SnowflakeGenerator
from esp_agent.utils.text_clean import has_manual_section_leak, strip_manual_section_numbers
from esp_agent.verification.rule_verifier import LayeredRuleVerifier


# ==============================================================================
# 轻量内存契约仓储桩（严格复刻 TDSQL 仓储的事务语义、锁校验与唯一约束）
# ==============================================================================
@dataclass
class _MemRow:
    def __init__(self, **kwargs: Any) -> None:
        for k, v in kwargs.items():
            setattr(self, k, v)


class _InMemoryState:
    def __init__(self) -> None:
        self.id_gen = SnowflakeGenerator(datacenter_id=1, worker_id=1)
        self.db_healthy = True
        self.sessions: dict[str, _MemRow] = {}
        self.messages: dict[int, _MemRow] = {}
        self.issues: dict[int, _MemRow] = {}
        self.turns: dict[int, _MemRow] = {}
        self.parts: dict[int, _MemRow] = {}
        self.searches: list[_MemRow] = []
        self.cards: dict[int, _MemRow] = {}
        self.impressions: list[_MemRow] = []
        self.feedbacks: list[_MemRow] = []


class _MemDB:
    def __init__(self, st: _InMemoryState) -> None:
        self._st = st

    async def ping(self) -> bool:
        if not self._st.db_healthy:
            raise ConnectionError("tdsql connection refused")
        return True

    async def close(self) -> None:
        return None


class _MemTurnRepo:
    def __init__(self, st: _InMemoryState, lease_seconds: int = 90) -> None:
        self._st = st
        self._lease = lease_seconds

    @staticmethod
    def _now() -> datetime:
        return datetime.now(UTC).replace(tzinfo=None)

    async def accept_turn(
        self,
        *,
        user_id: str,
        cornum: str,
        session_key: str | None,
        client_request_id: str,
        request_hash: str,
        query: str,
        source: TurnSource,
        impression_id: int | None,
        user_role: UserRole,
        strategy_id: str = "v1_default",
    ) -> TurnIntakeOutcome:
        now = self._now()
        key = session_key or uuid.uuid4().hex
        sess = self._st.sessions.get(key)
        if sess is None:
            sess = _MemRow(
                id=self._st.id_gen.next_id(),
                session_key=key,
                user_id=user_id,
                cornum=cornum,
                user_role=user_role.value,
                status="active",
                created_at=now,
                updated_at=now,
            )
            self._st.sessions[key] = sess
        else:
            if sess.user_id != user_id or (cornum and sess.cornum and sess.cornum != cornum):
                raise SessionPermissionError("当前账号无权访问目标会话")
            if sess.status == "reset":
                sess.status = "active"
            sess.updated_at = now

        effective_source = source
        if impression_id is not None:
            imp = next((i for i in self._st.impressions if i.id == impression_id), None)
            if imp is None or imp.session_id != sess.id:
                raise SessionPermissionError("推荐题曝光记录不存在或不属于当前会话")
            if effective_source == TurnSource.USER_INPUT:
                effective_source = (
                    TurnSource.HOME_CARD
                    if imp.surface == ImpressionSurface.HOME.value
                    else TurnSource.FOLLOWUP_CARD
                )

        existing = next(
            (
                t
                for t in self._st.turns.values()
                if t.session_id == sess.id and t.client_request_id == client_request_id
            ),
            None,
        )
        if existing is not None:
            if existing.request_hash != request_hash:
                raise RequestIdempotencyConflictError("client_request_id 幂等摘要冲突")
            replayed_ans = (
                self._st.messages[existing.reply_message_id].content
                if existing.reply_message_id in self._st.messages
                else None
            )
            part_rows = sorted(
                [p for p in self._st.parts.values() if p.turn_id == existing.id],
                key=lambda x: x.seq,
            )
            issue_ids = list(dict.fromkeys(p.issue_id for p in part_rows))
            recs = [
                RecommendedItem(
                    impression_id=imp.id,
                    card_id=imp.card_id,
                    position_no=imp.position_no,
                    display_text=imp.display_text,
                )
                for imp in sorted(
                    [
                        i
                        for i in self._st.impressions
                        if i.turn_id == existing.id
                        and i.surface == ImpressionSurface.FOLLOWUP.value
                    ],
                    key=lambda x: x.position_no,
                )
            ]
            return TurnIntakeOutcome(
                session_pk=sess.id,
                session_key=sess.session_key,
                turn=existing,  # type: ignore[arg-type]
                worker_token=None,
                is_replayed=True,
                replayed_answer=replayed_ans,
                replayed_issue_ids=issue_ids,
                replayed_recommendations=recs,
            )

        user_msg_id = self._st.id_gen.next_id()
        self._st.messages[user_msg_id] = _MemRow(
            id=user_msg_id,
            session_id=sess.id,
            role="user",
            content=query,
            created_at=now,
        )
        token = uuid.uuid4().hex
        turn = _MemRow(
            id=self._st.id_gen.next_id(),
            session_id=sess.id,
            client_request_id=client_request_id,
            request_hash=request_hash,
            user_message_id=user_msg_id,
            reply_message_id=None,
            source=effective_source.value,
            impression_id=impression_id,
            strategy_id=strategy_id,
            state=TurnState.ACCEPTED.value,
            reply_kind=None,
            worker_token=token,
            lease_until=now + timedelta(seconds=self._lease),
            error_code=None,
            created_at=now,
            updated_at=now,
        )
        self._st.turns[turn.id] = turn
        return TurnIntakeOutcome(
            session_pk=sess.id,
            session_key=sess.session_key,
            turn=turn,  # type: ignore[arg-type]
            worker_token=token,
            is_replayed=False,
        )

    @asynccontextmanager
    async def worker_transaction(self, turn_id, worker_token, *, published=False):
        assert self._st.turns[turn_id].worker_token == worker_token
        yield

    async def advance_state(
        self,
        *,
        turn_id: int,
        worker_token: str,
        new_state: TurnState,
        strategy_id: str | None = None,
    ) -> None:
        turn = self._st.turns[turn_id]
        assert turn.worker_token == worker_token
        turn.state = new_state.value
        if strategy_id:
            turn.strategy_id = strategy_id

    async def publish_turn_atomically(
        self,
        *,
        session_pk: int,
        turn_id: int,
        worker_token: str,
        answer_content: str,
        reply_kind: ReplyKind,
        strategy_id: str,
    ) -> int:
        turn = self._st.turns[turn_id]
        assert turn.worker_token == worker_token
        msg_id = self._st.id_gen.next_id()
        self._st.messages[msg_id] = _MemRow(
            id=msg_id,
            session_id=session_pk,
            role="assistant",
            content=answer_content,
            created_at=self._now(),
        )
        turn.reply_message_id = msg_id
        turn.reply_kind = reply_kind.value
        turn.strategy_id = strategy_id
        turn.state = TurnState.PUBLISHED.value
        return msg_id

    async def mark_turn_failed(
        self, *, turn_id: int, worker_token: str, error_code: str
    ) -> None:
        turn = self._st.turns[turn_id]
        if turn.worker_token == worker_token and turn.state != TurnState.PUBLISHED.value:
            turn.state = TurnState.FAILED.value
            turn.error_code = error_code

    async def get_recent_dialogue_window(
        self,
        *,
        session_pk: int,
        exclude_message_id: int | None = None,
        max_messages: int = 6,
    ) -> list[dict[str, str]]:
        closed_times = [
            iss.updated_at
            for iss in self._st.issues.values()
            if iss.session_id == session_pk and iss.lifecycle == IssueLifecycle.CLOSED.value
        ]
        cutoff = max(closed_times) if closed_times else None
        msgs = [
            m
            for m in self._st.messages.values()
            if m.session_id == session_pk
            and m.id != exclude_message_id
            and (cutoff is None or m.created_at > cutoff)
        ]
        msgs.sort(key=lambda x: x.id)
        return [{"role": m.role, "content": m.content} for m in msgs[-max_messages:]]

    async def reset_session(self, *, user_id: str, cornum: str, session_key: str) -> bool:
        sess = self._st.sessions.get(session_key)
        if sess is None:
            return False
        if sess.user_id != user_id or (cornum and sess.cornum and sess.cornum != cornum):
            raise SessionPermissionError("当前账号无权清空目标会话")
        now = self._now()
        sess.status = "reset"
        sess.updated_at = now
        for iss in self._st.issues.values():
            if iss.session_id == sess.id and iss.lifecycle != IssueLifecycle.CLOSED.value:
                iss.lifecycle = IssueLifecycle.CLOSED.value
                iss.updated_at = now
        return True


class _MemIssueRepo:
    def __init__(self, st: _InMemoryState) -> None:
        self._st = st

    @staticmethod
    def _now() -> datetime:
        return datetime.now(UTC).replace(tzinfo=None)

    async def list_recent_issues(self, *, session_pk: int, limit: int = 5) -> list[_MemRow]:
        active = [
            i
            for i in self._st.issues.values()
            if i.session_id == session_pk and i.lifecycle != IssueLifecycle.CLOSED.value
        ]
        active.sort(key=lambda x: x.updated_at, reverse=True)
        return active[:limit]

    async def create_issue(
        self,
        *,
        session_pk: int,
        topic: str,
        lifecycle: IssueLifecycle = IssueLifecycle.ACTIVE,
        confirmed_context: dict[str, Any] | None = None,
    ) -> _MemRow:
        now = self._now()
        iss = _MemRow(
            id=self._st.id_gen.next_id(),
            session_id=session_pk,
            topic=topic,
            lifecycle=lifecycle.value,
            context_json=confirmed_context or {},
            rev=1,
            created_at=now,
            updated_at=now,
        )
        self._st.issues[iss.id] = iss
        return iss

    async def update_issue_with_optimistic_lock(
        self,
        *,
        issue_id: int,
        expected_rev: int,
        lifecycle: IssueLifecycle,
        confirmed_context: dict[str, Any],
        topic: str | None = None,
    ) -> int:
        iss = self._st.issues[issue_id]
        if iss.rev != expected_rev:
            raise OptimisticLockConflictError("rev mismatch")
        iss.rev += 1
        iss.lifecycle = lifecycle.value
        iss.context_json = confirmed_context
        if topic:
            iss.topic = topic
        iss.updated_at = self._now()
        return iss.rev


class _MemTraceRepo:
    def __init__(self, st: _InMemoryState) -> None:
        self._st = st

    async def save_parts(
        self,
        *,
        session_pk: int,
        turn_id: int,
        part_issue_pairs: list[tuple[PartExtraction, int]],
        part_count: int,
    ) -> list[_MemRow]:
        rows: list[_MemRow] = []
        for part, issue_id in part_issue_pairs:
            row = _MemRow(
                id=self._st.id_gen.next_id(),
                session_id=session_pk,
                turn_id=turn_id,
                issue_id=issue_id,
                seq=part.seq,
                intent_code=part.intent_code,
                question_text=part.question_text,
                rewrite_text=part.rewrite_text,
                conditions_json={"part_count": part_count},
                result_code="clarify" if part.needs_clarification else "pending",
            )
            self._st.parts[row.id] = row
            rows.append(row)
        return rows

    async def update_part_result_codes(self, part_results: dict[int, str]) -> None:
        for pid, code in part_results.items():
            self._st.parts[pid].result_code = code

    async def save_search_checkpoint(self, part_id, decision, first_round):
        self._st.parts[part_id].conditions_json["search_checkpoint"] = decision.model_dump(
            mode="json"
        )

    async def record_search(
        self,
        *,
        part_id: int,
        round_no: int,
        source_kind: KnowledgeSourceKind,
        route_key: KnowledgeDomainRoute,
        status: SearchStatus,
        error_code: str | None = None,
        query_override: str | None = None,
        retained_evidences: list[EvidenceRef] | None = None,
    ) -> _MemRow:
        row = _MemRow(
            id=self._st.id_gen.next_id(),
            part_id=part_id,
            round_no=round_no,
            source_kind=source_kind.value,
            route_key=route_key.value,
            status=status.value,
            error_code=error_code,
            query_override=query_override,
            evidence_refs=[e.model_dump(mode="json") for e in (retained_evidences or [])],
        )
        for stored in self._st.searches:
            if (stored.part_id, stored.round_no, stored.source_kind) == (
                part_id,
                round_no,
                source_kind,
            ):
                stored.evidence_refs = row.evidence_refs
                return stored
        self._st.searches.append(row)
        return row


class _MemOpsRepo:
    def __init__(self, st: _InMemoryState) -> None:
        self._st = st

    @staticmethod
    def _now() -> datetime:
        return datetime.now(UTC).replace(tzinfo=None)

    async def ensure_session(
        self,
        *,
        user_id: str,
        cornum: str,
        session_key: str,
        user_role: UserRole = UserRole.UNKNOWN,
    ) -> int:
        sess = self._st.sessions.get(session_key)
        if sess is None:
            now = self._now()
            sess = _MemRow(
                id=self._st.id_gen.next_id(),
                session_key=session_key,
                user_id=user_id,
                cornum=cornum,
                user_role=user_role.value,
                status="active",
                created_at=now,
                updated_at=now,
            )
            self._st.sessions[session_key] = sess
        else:
            if sess.user_id != user_id or (cornum and sess.cornum and sess.cornum != cornum):
                raise SessionPermissionError("当前账号无权访问目标会话")
        return sess.id

    async def fetch_home_cards(self, *, limit: int = 12) -> list[_MemRow]:
        cards = [
            c
            for c in self._st.cards.values()
            if c.status == CardStatus.PUBLISHED.value and c.enable_home
        ]
        cards.sort(key=lambda c: -c.priority)
        return cards[:limit]

    async def fetch_published_followup_cards(
        self, *, topics: list[str] = [], limit: int = 15
    ) -> list[_MemRow]:
        cards = [
            c
            for c in self._st.cards.values()
            if c.status == CardStatus.PUBLISHED.value
            and c.enable_followup
            and (not topics or c.topic in topics)
        ]
        cards.sort(key=lambda c: -c.priority)
        return cards[:limit]

    async def create_card(self, req: CardCreateRequest) -> _MemRow:
        card = _MemRow(
            id=self._st.id_gen.next_id(),
            display_question=req.display_question,
            topic=req.topic,
            aliases_json=req.aliases,
            conditions_json=req.conditions.model_dump(mode="json"),
            source_refs_json=req.source_refs,
            enable_home=req.enable_home,
            enable_followup=req.enable_followup,
            priority=req.priority,
            status=CardStatus.CANDIDATE.value,
            rev=1,
            verification_json={},
        )
        self._st.cards[card.id] = card
        return card

    async def update_card_status_with_optimistic_lock(
        self, *, card_id: int, req: CardStatusUpdateRequest
    ) -> _MemRow:
        if card_id not in self._st.cards:
            raise KeyError(f"card {card_id} not found")
        card = self._st.cards[card_id]
        if card.rev != req.expected_rev:
            raise OptimisticLockConflictError("card rev conflict")
        refs = req.source_refs if req.source_refs is not None else card.source_refs_json
        ver_dict = req.verification if req.verification is not None else card.verification_json
        ver_spec = CardVerificationSpec.model_validate(ver_dict or {})
        validate_card_transition_and_gate(
            current_status=CardStatus(card.status),
            target_status=req.target_status,
            source_refs=refs,
            verification=ver_spec,
        )
        card.status = req.target_status.value
        card.source_refs_json = refs
        card.verification_json = ver_spec.model_dump(mode="json")
        card.rev += 1
        return card

    async def record_impressions(
        self,
        *,
        session_pk: int,
        turn_id: int | None,
        surface: ImpressionSurface,
        request_token: str,
        items: list[tuple[int | None, str, dict | None]],
    ) -> list[RecommendedItem]:
        existing = [
            i
            for i in self._st.impressions
            if i.session_id == session_pk and i.request_token == request_token
        ]
        if existing:
            return [
                RecommendedItem(
                    impression_id=r.id,
                    card_id=r.card_id,
                    position_no=r.position_no,
                    display_text=r.display_text,
                )
                for r in existing
            ]
        out: list[RecommendedItem] = []
        for idx, (cid, text, basis) in enumerate(items, start=1):
            imp = _MemRow(
                id=self._st.id_gen.next_id(),
                session_id=session_pk,
                turn_id=turn_id,
                surface=surface.value,
                card_id=cid,
                request_token=request_token,
                position_no=idx,
                display_text=text,
                generation_basis_json=basis,
            )
            self._st.impressions.append(imp)
            out.append(
                RecommendedItem(
                    impression_id=imp.id,
                    card_id=cid,
                    position_no=idx,
                    display_text=text,
                )
            )
        return out

    async def append_feedback(self, req: FeedbackSubmitRequest) -> _MemRow:
        sess = self._st.sessions.get(req.session_id)
        if (
            sess is None
            or sess.user_id != req.user_id
            or (req.cornum and sess.cornum and sess.cornum != req.cornum)
        ):
            raise SessionPermissionError("目标会话不存在或无权提交评价")
        target_id = req.turn_id if req.scope == FeedbackScope.TURN else req.issue_id
        assert target_id is not None
        if req.scope == FeedbackScope.TURN:
            t = self._st.turns.get(target_id)
            if t is None:
                raise KeyError("turn not found")
            if t.session_id != sess.id:
                raise SessionPermissionError("目标轮次不属于当前会话")
        else:
            iss = self._st.issues.get(target_id)
            if iss is None:
                raise KeyError("issue not found")
            if iss.session_id != sess.id:
                raise SessionPermissionError("目标事项不属于当前会话")

        idem = next(
            (
                f
                for f in self._st.feedbacks
                if f.session_id == sess.id and f.idempotency_key == req.idempotency_key
            ),
            None,
        )
        if idem is not None:
            return idem

        prev_vers = [
            f.version_no
            for f in self._st.feedbacks
            if f.session_id == sess.id
            and f.scope == req.scope.value
            and f.target_id == target_id
        ]
        fb = _MemRow(
            id=self._st.id_gen.next_id(),
            session_id=sess.id,
            scope=req.scope.value,
            target_id=target_id,
            turn_id=req.turn_id,
            issue_id=req.issue_id,
            feedback_value=req.feedback_value.value,
            reason_codes=req.reason_codes,
            raw_comment=req.raw_comment,
            version_no=(max(prev_vers) if prev_vers else 0) + 1,
            idempotency_key=req.idempotency_key,
            created_at=self._now(),
        )
        self._st.feedbacks.append(fb)
        return fb


class _FakeRAGClient:
    """按检索词与知识源返回可控候选证据的内网 KPlus 检索桩."""

    async def search_single_track(
        self,
        *,
        query: str,
        source_kind: KnowledgeSourceKind,
        route_key: KnowledgeDomainRoute,
        top_k: int | None = None,
    ) -> SingleTrackSearchResult:
        del top_k
        if "数据服务" in query and source_kind == KnowledgeSourceKind.STANDARD_QA:
            return SingleTrackSearchResult(
                source_kind=source_kind,
                route_key=route_key,
                status=SearchStatus.HIT,
                query_used=query,
                candidates=[
                    EvidenceRef(
                        source_kind=source_kind,
                        route_key=route_key,
                        entry_id="qa_ds_apply_01",
                        title="如何申请数据服务？",
                        snippet="集团型客户可在测试入口填写数据服务申请表并提交。",
                        score=0.95,
                    )
                ],
            )
        if "临时额度" in query and "进度" not in query and source_kind == KnowledgeSourceKind.USER_MANUAL:
            return SingleTrackSearchResult(
                source_kind=source_kind,
                route_key=route_key,
                status=SearchStatus.HIT,
                query_used=query,
                candidates=[
                    EvidenceRef(
                        source_kind=source_kind,
                        route_key=route_key,
                        entry_id="man_5_2_c1",
                        title="5.2 调整临时额度（概述）",
                        section_locator="5.2",
                        snippet="个人承债商务卡可在「业务办理-调整临时额度」设置临时额度（最高20,000元、默认30天）。",
                        score=0.93,
                    ),
                    EvidenceRef(
                        source_kind=source_kind,
                        route_key=route_key,
                        entry_id="man_5_2_c2",
                        title="5.2 调整临时额度（筛选）",
                        section_locator="5.2",
                        snippet="支持按姓名、员工编号或卡号筛选个人承债商务卡账户调整临时额度。",
                        score=0.91,
                    ),
                    EvidenceRef(
                        source_kind=source_kind,
                        route_key=route_key,
                        entry_id="man_5_2_c3",
                        title="5.2 调整临时额度（单笔）",
                        section_locator="5.2",
                        snippet="点击单笔调整输入临时额度后提交；若已配置复核审批流须经审批后生效，未配置审批流时授权人提交实时生效。",
                        score=0.89,
                    ),
                    EvidenceRef(
                        source_kind=source_kind,
                        route_key=route_key,
                        entry_id="man_5_2_backup_batch",
                        title="5.2 批量调整临时额度",
                        section_locator="5.2",
                        snippet="勾选多个个人承债商务卡账户点击「批量调整」统一设置临时额度（最高20,000元）；若已配置复核审批流须待审批通过后生效，未配置审批流时授权人提交实时生效。",
                        score=0.87,
                    ),
                ],
            )
        if ("办卡" in query or "进度" in query) and source_kind == KnowledgeSourceKind.USER_MANUAL:
            return SingleTrackSearchResult(
                source_kind=source_kind,
                route_key=route_key,
                status=SearchStatus.HIT,
                query_used=query,
                candidates=[
                    EvidenceRef(
                        source_kind=source_kind,
                        route_key=route_key,
                        entry_id="man_4_5_progress",
                        title="4.5 申请与复核进度查询",
                        section_locator="4.5",
                        snippet="新办卡进件可在「信息查询-申请进度查询」查看；临时额度调整审批进度可在「我的业务复核」查看。",
                        score=0.90,
                    )
                ],
            )
        return SingleTrackSearchResult(
            source_kind=source_kind,
            route_key=route_key,
            status=SearchStatus.NO_HIT,
            query_used=query,
            candidates=[],
        )


@dataclass
class _ScriptedDraftPort:
    """可控草稿生成与语义复核桩."""

    drafts: list[str] = field(default_factory=list)
    call_idx: int = 0

    async def stream_draft_to_buffer(
        self, *, user_raw_query: str, prompt_payload: str
    ) -> tuple[str, list[str]]:
        payload = json.loads(prompt_payload)
        if self.call_idx < len(self.drafts):
            out = self.drafts[self.call_idx]
            self.call_idx += 1
            return out, []
        if any(p["topic"] == "apply_progress_query" for p in payload["parts"]):
            return "新办卡进件可在「信息查询-申请进度查询」查看；临时额度调整审批进度可在「我的业务复核」查看。", []
        return (
            f"关于「{user_raw_query}」：登录商务卡企业服务平台进入对应菜单即可按指引自助查询办理。",
            [],
        )

    async def run_semantic_review(self, *, verify_payload: str) -> VerificationVerdict:
        payload = json.loads(verify_payload)
        selected = [ev for d in payload["evidence_by_part"] for ev in d["adopted_evidences"]]

        def source_for(claim):
            suffix = "backup_batch" if "批量" in claim else "c1"
            return next((ev for ev in selected if ev["entry_id"].endswith(suffix)), None)

        support = []
        for item in payload["claims_to_verify"]:
            ev = source_for(item["claim"])
            if ev:
                support.append(
                    dict(
                        part_seq=1,
                        claim=item["claim"],
                        entry_id=ev["entry_id"],
                        quote=ev["snippet"],
                    )
                )
        return VerificationVerdict(passed=True, action=RepairAction.PASS, claim_support=support)


async def _call_asgi(
    app: Any,
    method: str,
    path: str,
    body: dict[str, Any] | None = None,
) -> tuple[int, str]:
    raw_body = json.dumps(body, ensure_ascii=False).encode("utf-8") if body is not None else b""
    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": method,
        "scheme": "http",
        "path": path,
        "raw_path": path.encode("utf-8"),
        "query_string": b"",
        "headers": [(b"content-type", b"application/json")],
        "client": ("127.0.0.1", 50000),
        "server": ("esp-test", 8080),
    }
    import asyncio

    sent = False
    done_event = asyncio.Event()

    async def receive() -> dict[str, Any]:
        nonlocal sent
        if not sent:
            sent = True
            return {"type": "http.request", "body": raw_body, "more_body": False}
        await done_event.wait()
        return {"type": "http.disconnect"}

    status_code = 500
    chunks: list[bytes] = []

    async def send(msg: dict[str, Any]) -> None:
        nonlocal status_code
        if msg["type"] == "http.response.start":
            status_code = int(msg["status"])
        elif msg["type"] == "http.response.body":
            chunks.append(msg.get("body", b""))
            if not msg.get("more_body", False):
                done_event.set()

    await app(scope, receive, send)
    return status_code, b"".join(chunks).decode("utf-8")


def _parse_sse_events(raw_sse: str) -> list[tuple[str, dict[str, Any]]]:
    events: list[tuple[str, dict[str, Any]]] = []
    for block in raw_sse.strip().split("\n\n"):
        if not block.strip():
            continue
        lines = block.splitlines()
        evt = lines[0].removeprefix("event: ").strip()
        data = json.loads(lines[1].removeprefix("data: ").strip())
        events.append((evt, data))
    return events


class FullDesignComplianceAuditE2ETest(unittest.IsolatedAsyncioTestCase):
    """全链路设计文档一致性审查与修复回归测试."""

    def _build_test_app(
        self, scripted_drafts: list[str] | None = None, *, rag_client=None
    ) -> tuple[Any, _InMemoryState, _ScriptedDraftPort]:
        settings = Settings(
            db_dsn=SecretStr("mysql+asyncmy://u:p@tdsql.internal:6666/esp_db"),
            llm_base_url="http://llm.internal/v1",
            llm_api_key=SecretStr("sk-test"),
            rag_host="http://kplus.internal",
            rag_open_id=SecretStr("oid-test"),
            rag_service_id="svc-test",
        )
        st = _InMemoryState()
        turn_repo = _MemTurnRepo(st)
        issue_repo = _MemIssueRepo(st)
        trace_repo = _MemTraceRepo(st)
        ops_repo = _MemOpsRepo(st)
        retriever = DualTrackRetriever(rag_client or _FakeRAGClient())
        draft_port = _ScriptedDraftPort(drafts=list(scripted_drafts or []))

        orchestrator = CustomerServiceOrchestrator(
            settings=settings,
            agent_factory=None,
            dual_retriever=retriever,
            turn_repo=turn_repo,
            issue_repo=issue_repo,
            trace_repo=trace_repo,
            ops_repo=ops_repo,
            agent_port=draft_port,
        )
        app = create_esp_app(settings=settings, init_container_on_startup=False)
        app.state.container = ServiceContainer(
            settings=settings,
            id_gen=st.id_gen,
            db=_MemDB(st),
            rag_client=None,
            dual_retriever=retriever,
            model_factory=None,
            agent_factory=None,
            turn_repo=turn_repo,
            issue_repo=issue_repo,
            trace_repo=trace_repo,
            ops_repo=ops_repo,
            orchestrator=orchestrator,
        )
        return app, st, draft_port

    async def test_audit1_health_probes_and_evaluate_api_endpoint(self) -> None:
        """审查项 1：验证 `/health/liveness`、`/health/readiness`（含 503 降级）与 `/evaluate/run` 路由."""
        app, st, _ = self._build_test_app()

        code, body = await _call_asgi(app, "GET", "/health/liveness")
        self.assertEqual(code, 200)
        self.assertEqual(json.loads(body)["status"], "alive")

        code, body = await _call_asgi(app, "GET", "/health/readiness")
        self.assertEqual(code, 200)
        self.assertEqual(json.loads(body)["database"], "tdsql_ok")

        st.db_healthy = False
        code, _ = await _call_asgi(app, "GET", "/health/readiness")
        self.assertEqual(code, 503)

        code, eval_raw = await _call_asgi(
            app,
            "POST",
            "/evaluate/run",
            {"batch_tag": "historical_questions_smoke"},
        )
        self.assertEqual(code, 200)
        eval_json = json.loads(eval_raw)
        self.assertEqual(eval_json["status"], "not_scored")
        self.assertEqual(eval_json["metrics"], [])
        self.assertEqual(len(eval_json["questions"]), 17)

    async def test_historical_questions_with_empty_knowledge(self) -> None:
        """相同的双路无命中条件下，逐个原问检查客服出口与落库。"""

        class EmptyKnowledge:
            async def search_single_track(self, *, query, source_kind, route_key, top_k=None):
                return SingleTrackSearchResult(
                    source_kind=source_kind,
                    route_key=route_key,
                    status=SearchStatus.NO_HIT,
                    query_used=query,
                )

        app, state, _ = self._build_test_app(rag_client=EmptyKnowledge())
        for case in HISTORICAL_17_QUESTIONS:
            with self.subTest(case_id=case.case_id):
                code, body = await _call_asgi(
                    app,
                    "POST",
                    "/agent/chat",
                    {
                        "user_id": "replay",
                        "cornum": "test_replay",
                        "session_id": case.case_id,
                        "client_request_id": case.case_id,
                        "query": case.question,
                    },
                )
                self.assertEqual(code, 200)
                self.assertEqual(json.loads(body)["reply_kind"], ReplyKind.CS_HANDOFF.value)
        self.assertEqual(len(state.turns), len(HISTORICAL_17_QUESTIONS))
        self.assertTrue(all(t.state == TurnState.PUBLISHED.value for t in state.turns.values()))

    async def test_audit2_fast_direct_qa_sse_replay_completeness_and_http_403_409(self) -> None:
        """审查项 2：快通道直出跳过生成、断线重放完整携带 `issue_ids` + `recommendations`，异文冲突 409、越权 403."""
        app, st, _ = self._build_test_app()

        # 先创建并按三问法门禁上架 1 张同主题答后推荐卡
        code, card_raw = await _call_asgi(
            app,
            "POST",
            "/agent/recommendations/cards",
            {
                "display_question": "数据服务如何收费？",
                "topic": "data_service_apply_and_fee",
                "source_refs": [{"entry_id": "qa_ds_fee"}],
                "enable_home": True,
                "enable_followup": True,
            },
        )
        self.assertEqual(code, 201)
        card_id = json.loads(card_raw)["id"]

        # 候选直接上架 -> 422 拦截
        code, _ = await _call_asgi(
            app,
            "PATCH",
            f"/agent/recommendations/cards/{card_id}/status",
            {"expected_rev": 1, "target_status": "published"},
        )
        self.assertEqual(code, 422)

        # candidate -> pending_verify -> published
        code, _ = await _call_asgi(
            app,
            "PATCH",
            f"/agent/recommendations/cards/{card_id}/status",
            {"expected_rev": 1, "target_status": "pending_verify"},
        )
        self.assertEqual(code, 200)
        code, _ = await _call_asgi(
            app,
            "PATCH",
            f"/agent/recommendations/cards/{card_id}/status",
            {
                "expected_rev": 2,
                "target_status": "published",
                "verification": {
                    "standard_question": "数据服务如何收费？",
                    "standard_passed": True,
                    "synonym_question": "数据服务年费多少钱？",
                    "synonym_passed": True,
                    "confusable_question": "集团数据服务是否有优惠？",
                    "confusable_passed": True,
                },
            },
        )
        self.assertEqual(code, 200)

        # 首轮 SSE 调用：标准问答直出快通道
        req_payload = {
            "user_id": "u_alice",
            "cornum": "CORP_001",
            "session_id": "sess_audit_01",
            "client_request_id": "req_fast_01",
            "query": "集团型客户如何申请数据服务？",
        }
        code, sse_body = await _call_asgi(app, "POST", "/agent/chat/stream", req_payload)
        self.assertEqual(code, 200)
        events = _parse_sse_events(sse_body)
        event_names = [e[0] for e in events]
        self.assertEqual(
            event_names,
            ["session_id", "progress", "progress", "message", "recommendations", "end"],
        )
        # 确认快通道未进入 generating 进度事件
        progress_states = [d["state"] for name, d in events if name == "progress"]
        self.assertEqual(progress_states, ["understanding", "retrieving"])

        msg_data = next(d for name, d in events if name == "message")
        self.assertEqual(msg_data["reply_kind"], "direct_qa")
        self.assertEqual(len(msg_data["issue_ids"]), 1)
        rec_data = next(d for name, d in events if name == "recommendations")
        self.assertEqual(rec_data["items"][0]["display_text"], "数据服务如何收费？")
        first_imp_id = rec_data["items"][0]["impression_id"]

        # 检查 t_agent_part.result_code 精确写入 direct_qa
        only_part = next(iter(st.parts.values()))
        self.assertEqual(only_part.result_code, "direct_qa")

        # 断线重放同号请求：必须完整重放 issue_ids 与同一条 impression_id
        code, replay_sse = await _call_asgi(app, "POST", "/agent/chat/stream", req_payload)
        self.assertEqual(code, 200)
        replay_events = _parse_sse_events(replay_sse)
        self.assertTrue(replay_events[0][1]["replayed"])
        replay_msg = next(d for name, d in replay_events if name == "message")
        self.assertEqual(replay_msg["issue_ids"], msg_data["issue_ids"])
        replay_rec = next(d for name, d in replay_events if name == "recommendations")
        self.assertEqual(replay_rec["items"][0]["impression_id"], first_imp_id)

        # 同号异文 -> 同步接口精确返回 HTTP 409 Conflict
        conflict_payload = {**req_payload, "query": "完全不同的篡改问题"}
        code, _ = await _call_asgi(app, "POST", "/agent/chat", conflict_payload)
        self.assertEqual(code, 409)

        # 异企业号或异用户访问同一会话 -> 精确返回 HTTP 403 Forbidden
        forbidden_payload = {
            **req_payload,
            "cornum": "CORP_OTHER",
            "client_request_id": "req_fast_02",
        }
        code, _ = await _call_asgi(app, "POST", "/agent/chat", forbidden_payload)
        self.assertEqual(code, 403)

    async def test_audit3_buffered_reselect_syncs_search_trace_and_blocks_bad_draft_stream(
        self,
    ) -> None:
        """审查项 3：草稿跑偏触发 `RESELECT_EVIDENCE` 后，坏稿不外泄且 `t_agent_search` 落库最终重选证据."""
        bad_first = "进入「员工编号管理」模块点击批量更新下载员工编号模板。"
        good_second = (
            "1. 适用前提：个人承债商务卡可在「业务办理-调整临时额度」设置临时额度。2. 菜单入口：进入「业务办理-调整临时额度」。"
            "3. 操作动作：勾选多笔点击「批量调整」设置临时额度（最高20,000元）。"
            "4. 生效条件：若企业已配置复核审批流须待审批通过后生效；未配置审批流时授权人提交实时生效。"
        )
        app, st, _ = self._build_test_app(scripted_drafts=[bad_first, good_second])

        code, sse_raw = await _call_asgi(
            app,
            "POST",
            "/agent/chat/stream",
            {
                "user_id": "u_bob",
                "cornum": "CORP_002",
                "session_id": "sess_audit_02",
                "client_request_id": "req_temp_01",
                "query": "如何调整员工的临时额度？",
            },
        )
        self.assertEqual(code, 200)
        self.assertNotIn("员工编号管理", sse_raw)
        events = _parse_sse_events(sse_raw)
        msg_frames = [d for name, d in events if name == "message"]
        self.assertEqual(len(msg_frames), 1)
        self.assertEqual(msg_frames[0]["reply_kind"], "composed_answer")
        self.assertIn("批量调整", msg_frames[0]["content"])

        # 验证 t_agent_search 落库的是重选后的 man_5_2_backup_batch，而非首轮被打回前的状态
        manual_search = next(
            s for s in st.searches if s.source_kind == KnowledgeSourceKind.USER_MANUAL.value
        )
        adopted_ids = [e["entry_id"] for e in manual_search.evidence_refs]
        self.assertIn("man_5_2_backup_batch", adopted_ids)
        only_part = next(iter(st.parts.values()))
        self.assertEqual(only_part.result_code, "composed")

    async def test_audit4_live_3_turn_card_apply_clarification_negation_correction_and_reset(
        self,
    ) -> None:
        """审查项 4：真实三轮（员工办卡+临时额度->查申请进度）触发反问、否定纠正继承动作、清空会话隔离."""
        app, _, _ = self._build_test_app()

        # 第 1 轮：咨询给员工办卡 -> 命中新增注册的 card_apply 主题
        c1, r1 = await _call_asgi(
            app,
            "POST",
            "/agent/chat",
            {"user_id": "u_c", "cornum": "C1", "session_id": "s_multi", "query": "怎么给员工办卡？"},
        )
        self.assertEqual(c1, 200)

        # 第 2 轮：咨询调整临时额度 -> 命中 temp_limit_adjust 主题
        c2, _ = await _call_asgi(
            app,
            "POST",
            "/agent/chat",
            {"user_id": "u_c", "cornum": "C1", "session_id": "s_multi", "query": "如何调整临时额度？"},
        )
        self.assertEqual(c2, 200)

        # 第 3 轮：笼统问“申请进度在哪看？” -> 因同会话已有 card_apply + temp_limit_adjust 两类申请事项，精准触发澄清反问！
        c3, r3 = await _call_asgi(
            app,
            "POST",
            "/agent/chat",
            {"user_id": "u_c", "cornum": "C1", "session_id": "s_multi", "query": "申请进度在哪看？"},
        )
        self.assertEqual(c3, 200)
        res3 = json.loads(r3)
        self.assertEqual(res3["reply_kind"], "clarification")
        self.assertIn("新办商务卡申请进度", res3["answer"])

        # 第 4 轮：用户补充“临时额度” -> 解除待补充阻塞并正常作答
        c4, r4 = await _call_asgi(
            app,
            "POST",
            "/agent/chat",
            {"user_id": "u_c", "cornum": "C1", "session_id": "s_multi", "query": "临时额度"},
        )
        self.assertEqual(c4, 200)
        res4 = json.loads(r4)
        self.assertEqual(res4["reply_kind"], "composed_answer")

        # 清空会话后再次笼统问“申请进度在哪看？” -> 历史事项已关闭隔离，不再误触发反问！
        cr, _ = await _call_asgi(
            app,
            "POST",
            "/agent/chat/reset",
            {"user_id": "u_c", "cornum": "C1", "session_id": "s_multi"},
        )
        self.assertEqual(cr, 200)
        c5, r5 = await _call_asgi(
            app,
            "POST",
            "/agent/chat",
            {"user_id": "u_c", "cornum": "C1", "session_id": "s_multi", "query": "申请进度在哪看？"},
        )
        self.assertEqual(c5, 200)
        self.assertNotEqual(json.loads(r5)["reply_kind"], "clarification")

        # 核验否定句式条件纠正与跨轮动作继承（“不是普通用户，是授权人，我说的是固定额度”）
        norm = UnderstandingNormalizer()
        prior_issue = _MemRow(
            id=900,
            topic="temp_limit_adjust",
            lifecycle="active",
            context_json={
                "conditions": {"user_role": "ordinary", "is_group_customer": True},
                "condition_sources": {"user_role": 1, "is_group_customer": 1},
                "last_target_object": "临时额度",
                "last_action": "adjust",
            },
        )
        corrected = norm.decompose_by_rules(
            query="不对，我不是普通用户，我是授权人，也不是集团，是单家公司，我说的是固定额度",
            recent_issues=[prior_issue],
        )
        p = corrected.parts[0]
        self.assertEqual(p.topic, "fixed_limit_adjust")
        self.assertEqual(p.action, "adjust")
        self.assertEqual(p.known_conditions.user_role, UserRole.AUTHORIZER)
        self.assertFalse(p.known_conditions.is_group_customer)
        self.assertIn("企业授权人", p.rewrite_text or "")
        self.assertIn("调整流程与生效条件", p.rewrite_text or "")

    async def test_audit5_impression_click_attribution_and_feedback_security(self) -> None:
        """审查项 5：点击首页推荐自动将 `source` 对齐为 `home_card`；跨会话点击与跨会话评价拦截 403."""
        app, st, _ = self._build_test_app()

        # 创建并上架首页推荐题卡
        _, card_raw = await _call_asgi(
            app,
            "POST",
            "/agent/recommendations/cards",
            {
                "display_question": "如何申请数据服务？",
                "topic": "data_service_apply_and_fee",
                "source_refs": [{"entry_id": "qa_ds_apply_01"}],
                "enable_home": True,
                "enable_followup": False,
            },
        )
        cid = json.loads(card_raw)["id"]
        await _call_asgi(
            app,
            "PATCH",
            f"/agent/recommendations/cards/{cid}/status",
            {"expected_rev": 1, "target_status": "pending_verify"},
        )
        await _call_asgi(
            app,
            "PATCH",
            f"/agent/recommendations/cards/{cid}/status",
            {
                "expected_rev": 2,
                "target_status": "published",
                "verification": {
                    "standard_question": "如何申请数据服务？",
                    "standard_passed": True,
                    "synonym_question": "怎么开通商务卡数据服务？",
                    "synonym_passed": True,
                    "confusable_question": "数据服务如何收费？",
                    "confusable_passed": True,
                },
            },
        )

        code, home_raw = await _call_asgi(
            app,
            "POST",
            "/agent/recommendations/home",
            {
                "user_id": "u_d",
                "cornum": "C_D",
                "session_id": "s_home",
                "request_token": "home_tok_1",
            },
        )
        self.assertEqual(code, 200)
        imp_id = json.loads(home_raw)[0]["impression_id"]

        # 携带 impression_id 提问（未显式改 source），后端自动校正为 home_card
        code, chat_raw = await _call_asgi(
            app,
            "POST",
            "/agent/chat",
            {
                "user_id": "u_d",
                "cornum": "C_D",
                "session_id": "s_home",
                "impression_id": imp_id,
                "query": "如何申请数据服务？",
            },
        )
        self.assertEqual(code, 200)
        chat_res = json.loads(chat_raw)
        turn_id = chat_res["turn_id"]
        issue_id = chat_res["issue_ids"][0]
        self.assertEqual(st.turns[turn_id].source, TurnSource.HOME_CARD.value)

        # 另一会话盗用该 impression_id -> 403
        code, _ = await _call_asgi(
            app,
            "POST",
            "/agent/chat",
            {
                "user_id": "u_other",
                "cornum": "C_OTHER",
                "session_id": "s_other",
                "impression_id": imp_id,
                "query": "如何申请数据服务？",
            },
        )
        self.assertEqual(code, 403)

        # 双层评价追加版本与未解决分诊路由
        code, fb1 = await _call_asgi(
            app,
            "POST",
            "/agent/feedback",
            {
                "user_id": "u_d",
                "cornum": "C_D",
                "session_id": "s_home",
                "scope": "issue",
                "issue_id": issue_id,
                "feedback_value": "unresolved",
                "raw_comment": "那如果新增公司超过10家怎么收费？",
                "idempotency_key": "fb_1",
            },
        )
        self.assertEqual(code, 200)
        fb1_json = json.loads(fb1)
        self.assertEqual(fb1_json["version_no"], 1)
        self.assertEqual(fb1_json["next_action"], "continue_qa")

        code, fb2 = await _call_asgi(
            app,
            "POST",
            "/agent/feedback",
            {
                "user_id": "u_d",
                "cornum": "C_D",
                "session_id": "s_home",
                "scope": "issue",
                "issue_id": issue_id,
                "feedback_value": "resolved",
                "idempotency_key": "fb_2",
            },
        )
        self.assertEqual(code, 200)
        self.assertEqual(json.loads(fb2)["version_no"], 2)

        # 不存在的 turn_id -> 404
        code, _ = await _call_asgi(
            app,
            "POST",
            "/agent/feedback",
            {
                "user_id": "u_d",
                "cornum": "C_D",
                "session_id": "s_home",
                "scope": "turn",
                "turn_id": 99999999,
                "feedback_value": "useful",
                "idempotency_key": "fb_404",
            },
        )
        self.assertEqual(code, 404)

    def test_audit6_rag_error_unsupported_guard_permission_points_and_complex_section_strip(
        self,
    ) -> None:
        """审查项 6：检索故障严禁误报“不支持该业务”、直出核对权限资源点、真实并列章节号彻底脱敏."""
        verifier = LayeredRuleVerifier()
        part = PartExtraction(
            seq=1,
            topic="temp_limit_adjust",
            intent_code="temp_limit_adjust:adjust",
            question_text="如何调整临时额度？",
            target_object="临时额度",
            action="adjust",
            known_conditions=BusinessConditions(permission_points=["card_query_only"]),
        )
        degraded_dec = PartRetrievalDecision(
            part_seq=1,
            channel=DispatchChannel.REGULAR_COMPOSE,
            strategy_id="v1_single_track_degraded_compose",
            adopted_evidences=[
                EvidenceRef(
                    source_kind=KnowledgeSourceKind.USER_MANUAL,
                    route_key=KnowledgeDomainRoute.PLATFORM_MANUAL,
                    entry_id="m1",
                    snippet="进入调整临时额度页面筛选账户。",
                )
            ],
        )
        report = verifier.verify_draft_deterministically(
            draft_text="由于标准问答库连接异常，目前平台暂不支持该业务办理。",
            user_raw_query=part.question_text,
            executable_parts=[part],
            decisions=[degraded_dec],
        )
        self.assertFalse(report.passed)
        self.assertIn("rag_error_misinterpreted_as_unsupported", report.violations)

        # 权限资源点不匹配时禁止盲目走直出快通道
        std_with_perm = EvidenceRef(
            source_kind=KnowledgeSourceKind.STANDARD_QA,
            route_key=KnowledgeDomainRoute.PLATFORM_MANUAL,
            entry_id="qa_perm",
            title="如何调整临时额度？",
            snippet="进入调整临时额度菜单操作。",
            applicable_conditions=BusinessConditions(permission_points=["temp_limit_adjust"]),
        )
        self.assertFalse(is_condition_compatible_for_direct_qa(part, std_with_perm))

        # 《问答完整版.md》第 5 题与第 10 题真实复杂章节号脱敏验证
        q5_raw = "处理结果实时生效。如需详细操作，请参考知识库中「复核流程设置详见7.2」及「我的业务复核（5.6）」章节。"
        q10_raw = "此设计旨在防止误操作，保障账户安全（具体流程详见知识库5.3及5.6章节）。年费3.5万元。"
        self.assertTrue(has_manual_section_leak(q5_raw))
        self.assertTrue(has_manual_section_leak(q10_raw))

        q5_clean = strip_manual_section_numbers(q5_raw)
        q10_clean = strip_manual_section_numbers(q10_raw)
        self.assertFalse(has_manual_section_leak(q5_clean))
        self.assertFalse(has_manual_section_leak(q10_clean))
        self.assertIn("3.5万元", q10_clean)


if __name__ == "__main__":
    unittest.main()
