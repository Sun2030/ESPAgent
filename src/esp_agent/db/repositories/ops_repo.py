"""推荐运营题卡（`t_agent_card`）、推荐下发曝光（`t_agent_impression`）与双层反馈（`t_agent_feedback`）仓储骨架."""

from __future__ import annotations

from datetime import UTC, datetime

from sqlalchemy import func, select

from esp_agent.db.engine import TDSQLDatabaseManager
from esp_agent.db.models import (
    AgentCardORM,
    AgentFeedbackORM,
    AgentImpressionORM,
    AgentSessionORM,
)
from esp_agent.domain.enums import CardStatus, FeedbackScope, ImpressionSurface
from esp_agent.domain.schemas import FeedbackSubmitRequest, RecommendedItem
from esp_agent.utils.snowflake import SnowflakeGenerator


class OpsRepository:
    """推荐题池与双层评价追加仓储."""

    def __init__(self, db: TDSQLDatabaseManager, id_gen: SnowflakeGenerator) -> None:
        self._db = db
        self._id_gen = id_gen

    @staticmethod
    def _now() -> datetime:
        return datetime.now(UTC).replace(tzinfo=None)

    async def fetch_home_cards(self, *, limit: int = 4) -> list[AgentCardORM]:
        """查询已上架（`published`）且开启首页展示位的通用推荐题卡."""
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
            if sess is None or sess.user_id != req.user_id:
                raise PermissionError("目标会话不存在或无权提交评价")

            # 幂等重放检查
            idem_stmt = select(AgentFeedbackORM).where(
                AgentFeedbackORM.session_id == sess.id,
                AgentFeedbackORM.idempotency_key == req.idempotency_key,
            )
            existing = (await tx.execute(idem_stmt)).scalar_one_or_none()
            if existing is not None:
                return existing

            # 计算下一评价版本号 version_no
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
