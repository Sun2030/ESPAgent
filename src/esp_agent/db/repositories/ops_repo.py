"""推荐运营题卡（`t_agent_card`）、推荐下发曝光（`t_agent_impression`）与双层反馈（`t_agent_feedback`）仓储."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime

from sqlalchemy import func, select, update

from esp_agent.db.engine import TDSQLDatabaseManager
from esp_agent.db.models import (
    AgentCardORM,
    AgentFeedbackORM,
    AgentImpressionORM,
    AgentIssueORM,
    AgentSessionORM,
    AgentTurnORM,
)
from esp_agent.domain.enums import CardStatus, FeedbackScope, ImpressionSurface, UserRole
from esp_agent.domain.exceptions import OptimisticLockConflictError, SessionPermissionError
from esp_agent.domain.schemas import (
    CardCreateRequest,
    CardStatusUpdateRequest,
    FeedbackSubmitRequest,
    RecommendedItem,
)
from esp_agent.ops.card_governance import CardVerificationSpec, validate_card_transition_and_gate
from esp_agent.utils.snowflake import SnowflakeGenerator


class OpsRepository:
    """推荐题池与双层评价追加仓储."""

    def __init__(self, db: TDSQLDatabaseManager, id_gen: SnowflakeGenerator) -> None:
        self._db = db
        self._id_gen = id_gen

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
        """核验或初始化会话并返回 `session_pk`（严格校验 `user_id` 与 `cornum` 归属）."""
        now = self._now()
        async with self._db.transaction() as tx:
            sess = (
                await tx.execute(
                    select(AgentSessionORM)
                    .where(AgentSessionORM.session_key == session_key)
                    .with_for_update()
                )
            ).scalar_one_or_none()
            if sess is None:
                sess = AgentSessionORM(
                    id=self._id_gen.next_id(),
                    session_key=session_key,
                    user_id=user_id,
                    cornum=cornum,
                    user_role=user_role.value,
                    title="",
                    status="active",
                    created_at=now,
                    updated_at=now,
                )
                tx.add(sess)
                await tx.flush()
            else:
                if sess.user_id != user_id or (cornum and sess.cornum and sess.cornum != cornum):
                    raise SessionPermissionError("当前账号无权访问目标会话")
            return sess.id

    async def fetch_home_cards(self, *, limit: int = 12) -> list[AgentCardORM]:
        """查询已上架（`published`）且开启首页展示位的推荐题卡（供角色兼容性进一步筛选）."""
        async with self._db.session() as db_sess:
            stmt = (
                select(AgentCardORM)
                .where(
                    AgentCardORM.status == CardStatus.PUBLISHED.value,
                    AgentCardORM.enable_home.is_(True),
                )
                .order_by(AgentCardORM.priority.desc(), AgentCardORM.id.asc())
                .limit(limit)
            )
            return list((await db_sess.execute(stmt)).scalars().all())

    async def fetch_published_followup_cards(
        self,
        *,
        topics: Sequence[str] = (),
        limit: int = 15,
    ) -> list[AgentCardORM]:
        """查询已上架（`published`）且开启答后推荐展示位的运营题卡池."""
        async with self._db.session() as db_sess:
            stmt = select(AgentCardORM).where(
                AgentCardORM.status == CardStatus.PUBLISHED.value,
                AgentCardORM.enable_followup.is_(True),
            )
            if topics:
                stmt = stmt.where(AgentCardORM.topic.in_(list(topics)))
            stmt = stmt.order_by(AgentCardORM.priority.desc(), AgentCardORM.id.asc()).limit(limit)
            return list((await db_sess.execute(stmt)).scalars().all())

    async def create_card(self, req: CardCreateRequest) -> AgentCardORM:
        """创建候选推荐题卡（初始状态强制为 `candidate`，版本号 `rev=1`）."""
        now = self._now()
        card = AgentCardORM(
            id=self._id_gen.next_id(),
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
            created_at=now,
            updated_at=now,
        )
        async with self._db.transaction() as tx:
            tx.add(card)
            await tx.flush()
        return card

    async def update_card_status_with_optimistic_lock(
        self,
        *,
        card_id: int,
        req: CardStatusUpdateRequest,
    ) -> AgentCardORM:
        """执行题卡上下架状态流转：强校验三问法复测门禁与 `rev` 乐观锁防并发覆盖."""
        now = self._now()
        async with self._db.transaction() as tx:
            stmt = select(AgentCardORM).where(AgentCardORM.id == card_id).with_for_update()
            card = (await tx.execute(stmt)).scalar_one_or_none()
            if card is None:
                raise KeyError(f"推荐题卡 {card_id} 不存在")
            if card.rev != req.expected_rev:
                raise OptimisticLockConflictError(
                    f"推荐题卡 {card_id} 版本冲突 (expected_rev={req.expected_rev}, actual={card.rev})"
                )

            effective_refs = (
                req.source_refs if req.source_refs is not None else card.source_refs_json
            )
            effective_ver_dict = (
                req.verification if req.verification is not None else card.verification_json
            )
            ver_spec = CardVerificationSpec.model_validate(effective_ver_dict or {})

            validate_card_transition_and_gate(
                current_status=CardStatus(card.status),
                target_status=req.target_status,
                source_refs=effective_refs,
                verification=ver_spec,
            )

            new_rev = req.expected_rev + 1
            res = await tx.execute(
                update(AgentCardORM)
                .where(AgentCardORM.id == card_id, AgentCardORM.rev == req.expected_rev)
                .values(
                    status=req.target_status.value,
                    source_refs_json=effective_refs,
                    verification_json=ver_spec.model_dump(mode="json"),
                    rev=new_rev,
                    updated_at=now,
                )
            )
            if res.rowcount == 0:
                raise OptimisticLockConflictError(f"推荐题卡 {card_id} 乐观锁更新失败")

            card.status = req.target_status.value
            card.source_refs_json = effective_refs
            card.verification_json = ver_spec.model_dump(mode="json")
            card.rev = new_rev
            card.updated_at = now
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
        """幂等记录推荐项下发（断线重放同 `request_token` 直接复用原记录）."""
        now = self._now()
        async with self._db.transaction() as tx:
            existing_stmt = (
                select(AgentImpressionORM)
                .where(
                    AgentImpressionORM.session_id == session_pk,
                    AgentImpressionORM.request_token == request_token,
                )
                .order_by(AgentImpressionORM.position_no.asc())
            )
            existing = list((await tx.execute(existing_stmt)).scalars().all())
            if existing:
                return [
                    RecommendedItem(
                        impression_id=row.id,
                        card_id=row.card_id,
                        position_no=row.position_no,
                        display_text=row.display_text,
                    )
                    for row in existing
                ]

            results: list[RecommendedItem] = []
            for idx, (card_id, text, basis) in enumerate(items, start=1):
                imp = AgentImpressionORM(
                    id=self._id_gen.next_id(),
                    session_id=session_pk,
                    turn_id=turn_id,
                    surface=surface.value,
                    card_id=card_id,
                    request_token=request_token,
                    position_no=idx,
                    display_text=text[:255],
                    generation_basis_json=basis,
                    offered_at=now,
                )
                tx.add(imp)
                results.append(
                    RecommendedItem(
                        impression_id=imp.id,
                        card_id=card_id,
                        position_no=idx,
                        display_text=imp.display_text,
                    )
                )
            await tx.flush()
            return results

    async def append_feedback(self, req: FeedbackSubmitRequest) -> AgentFeedbackORM:
        """只追加写入轮次/事项评价事件（改评时递增 `version_no`，绝不覆盖历史版本）."""
        now = self._now()
        target_id = req.turn_id if req.scope == FeedbackScope.TURN else req.issue_id
        assert target_id is not None

        async with self._db.transaction() as tx:
            sess_stmt = select(AgentSessionORM).where(AgentSessionORM.session_key == req.session_id)
            sess = (await tx.execute(sess_stmt)).scalar_one_or_none()
            if (
                sess is None
                or sess.user_id != req.user_id
                or (req.cornum and sess.cornum and sess.cornum != req.cornum)
            ):
                raise SessionPermissionError("目标会话不存在或无权提交评价")

            if req.scope == FeedbackScope.TURN:
                target_turn = (
                    await tx.execute(
                        select(AgentTurnORM).where(AgentTurnORM.id == target_id)
                    )
                ).scalar_one_or_none()
                if target_turn is None:
                    raise KeyError(f"目标轮次 {target_id} 不存在")
                if target_turn.session_id != sess.id:
                    raise SessionPermissionError("目标轮次不属于当前会话")
            else:
                target_issue = (
                    await tx.execute(
                        select(AgentIssueORM).where(AgentIssueORM.id == target_id)
                    )
                ).scalar_one_or_none()
                if target_issue is None:
                    raise KeyError(f"目标事项 {target_id} 不存在")
                if target_issue.session_id != sess.id:
                    raise SessionPermissionError("目标事项不属于当前会话")

            idem_stmt = select(AgentFeedbackORM).where(
                AgentFeedbackORM.session_id == sess.id,
                AgentFeedbackORM.idempotency_key == req.idempotency_key,
            )
            existing = (await tx.execute(idem_stmt)).scalar_one_or_none()
            if existing is not None:
                return existing

            max_ver_stmt = select(func.max(AgentFeedbackORM.version_no)).where(
                AgentFeedbackORM.session_id == sess.id,
                AgentFeedbackORM.scope == req.scope.value,
                AgentFeedbackORM.target_id == target_id,
            )
            current_max = (await tx.execute(max_ver_stmt)).scalar_one_or_none() or 0

            feedback = AgentFeedbackORM(
                id=self._id_gen.next_id(),
                session_id=sess.id,
                scope=req.scope.value,
                target_id=target_id,
                turn_id=req.turn_id,
                issue_id=req.issue_id,
                feedback_value=req.feedback_value.value,
                reason_codes=req.reason_codes,
                raw_comment=req.raw_comment,
                version_no=int(current_max) + 1,
                idempotency_key=req.idempotency_key,
                created_at=now,
            )
            tx.add(feedback)
            await tx.flush()
            return feedback
