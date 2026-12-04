"""会话、消息与轮次（Session / Message / Turn）事务仓储.

核心职责（对齐方案第三章第 1 节、第四章第 2/3 节）：
1. 入口会话归属核验、曝光点击归因核验，并于同一短事务内原子写入用户原问 `t_agent_message` + 受理轮次 `t_agent_turn`。
2. 基于 `(session_id, client_request_id)` 与 `request_hash` 实现同号幂等复用（含 `issue_ids` 与答后推荐重放）、异文冲突拦截及过期租约恢复。
3. 基于 `worker_token` + `lease_until` 推进轮次状态并在校验通过后原子提交助手消息与 `published` 状态。
"""

from __future__ import annotations

import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta

from sqlalchemy import func, select, update

from esp_agent.db.engine import TDSQLDatabaseManager
from esp_agent.db.models import (
    AgentImpressionORM,
    AgentIssueORM,
    AgentMessageORM,
    AgentPartORM,
    AgentSessionORM,
    AgentTurnORM,
)
from esp_agent.domain.enums import (
    ImpressionSurface,
    IssueLifecycle,
    ReplyKind,
    TurnSource,
    TurnState,
    UserRole,
)
from esp_agent.domain.exceptions import (
    RequestIdempotencyConflictError,
    SessionPermissionError,
    StaleWorkerTokenError,
)
from esp_agent.domain.schemas import RecommendedItem, TurnIntakeOutcome
from esp_agent.utils.snowflake import SnowflakeGenerator


class TurnRepository:
    """轮次生命周期与会话消息持久层仓储."""

    def __init__(
        self,
        db: TDSQLDatabaseManager,
        id_gen: SnowflakeGenerator,
        lease_seconds: int = 90,
    ) -> None:
        self._db = db
        self._id_gen = id_gen
        self._lease_seconds = lease_seconds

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
        """在单一短事务内完成会话核验、曝光归因校验、幂等检查、用户原问落库与轮次受理."""
        now = self._now()
        effective_session_key = session_key or uuid.uuid4().hex

        async with self._db.transaction() as tx:
            stmt_sess = (
                select(AgentSessionORM)
                .where(AgentSessionORM.session_key == effective_session_key)
                .with_for_update()
            )
            sess = (await tx.execute(stmt_sess)).scalar_one_or_none()
            if sess is None:
                sess = AgentSessionORM(
                    id=self._id_gen.next_id(),
                    session_key=effective_session_key,
                    user_id=user_id,
                    cornum=cornum,
                    user_role=user_role.value,
                    title=query[:64],
                    status="active",
                    created_at=now,
                    updated_at=now,
                )
                tx.add(sess)
                await tx.flush()
            else:
                if sess.user_id != user_id or (cornum and sess.cornum and sess.cornum != cornum):
                    raise SessionPermissionError("当前账号无权访问目标会话")
                if sess.status == "reset":
                    sess.status = "active"
                if user_role != UserRole.UNKNOWN and sess.user_role == UserRole.UNKNOWN.value:
                    sess.user_role = user_role.value
                sess.updated_at = now

            # 校验推荐题曝光点击归属并对齐提问来源（防止点击推荐误计入主动输入）
            effective_source = source
            if impression_id is not None:
                imp = (
                    await tx.execute(
                        select(AgentImpressionORM).where(AgentImpressionORM.id == impression_id)
                    )
                ).scalar_one_or_none()
                if imp is None or imp.session_id != sess.id:
                    raise SessionPermissionError("推荐题曝光记录不存在或不属于当前会话")
                if effective_source == TurnSource.USER_INPUT:
                    effective_source = (
                        TurnSource.HOME_CARD
                        if imp.surface == ImpressionSurface.HOME.value
                        else TurnSource.FOLLOWUP_CARD
                    )

            # 幂等检查：(session_id, client_request_id)
            stmt_turn = (
                select(AgentTurnORM)
                .where(
                    AgentTurnORM.session_id == sess.id,
                    AgentTurnORM.client_request_id == client_request_id,
                )
                .with_for_update()
            )
            existing_turn = (await tx.execute(stmt_turn)).scalar_one_or_none()
            if existing_turn is not None:
                if existing_turn.request_hash != request_hash:
                    raise RequestIdempotencyConflictError(
                        "client_request_id 已存在但请求内容不一致，拒绝覆盖受理"
                    )

                # 若旧轮次尚未发布且已失败或租约已到期，刷新 worker_token 接管重试，旧任务自动失效
                lease_expired = (
                    existing_turn.lease_until is not None and existing_turn.lease_until < now
                )
                if existing_turn.state != TurnState.PUBLISHED.value and (
                    existing_turn.state == TurnState.FAILED.value or lease_expired
                ):
                    new_token = uuid.uuid4().hex
                    existing_turn.worker_token = new_token
                    existing_turn.lease_until = now + timedelta(seconds=self._lease_seconds)
                    existing_turn.state = TurnState.ACCEPTED.value
                    existing_turn.error_code = None
                    existing_turn.updated_at = now
                    await tx.flush()
                    return TurnIntakeOutcome(
                        session_pk=sess.id,
                        session_key=sess.session_key,
                        turn=existing_turn,
                        worker_token=new_token,
                        is_takeover=True,
                        is_replayed=False,
                    )

                replayed_answer: str | None = None
                if existing_turn.reply_message_id is not None:
                    msg_stmt = select(AgentMessageORM.content).where(
                        AgentMessageORM.id == existing_turn.reply_message_id
                    )
                    replayed_answer = (await tx.execute(msg_stmt)).scalar_one_or_none()

                part_issues = list(
                    (
                        await tx.execute(
                            select(AgentPartORM.issue_id)
                            .where(AgentPartORM.turn_id == existing_turn.id)
                            .order_by(AgentPartORM.seq.asc())
                        )
                    )
                    .scalars()
                    .all()
                )
                replayed_issue_ids = list(dict.fromkeys(int(x) for x in part_issues))

                imp_rows = list(
                    (
                        await tx.execute(
                            select(AgentImpressionORM)
                            .where(
                                AgentImpressionORM.turn_id == existing_turn.id,
                                AgentImpressionORM.surface == ImpressionSurface.FOLLOWUP.value,
                            )
                            .order_by(AgentImpressionORM.position_no.asc())
                        )
                    )
                    .scalars()
                    .all()
                )
                replayed_recs = [
                    RecommendedItem(
                        impression_id=r.id,
                        card_id=r.card_id,
                        position_no=r.position_no,
                        display_text=r.display_text,
                    )
                    for r in imp_rows
                ]

                return TurnIntakeOutcome(
                    session_pk=sess.id,
                    session_key=sess.session_key,
                    turn=existing_turn,
                    worker_token=None,
                    is_replayed=True,
                    replayed_answer=replayed_answer,
                    replayed_issue_ids=replayed_issue_ids,
                    replayed_recommendations=replayed_recs,
                )

            # 查找上一轮次 ID
            prev_turn_stmt = (
                select(AgentTurnORM.id)
                .where(AgentTurnORM.session_id == sess.id)
                .order_by(AgentTurnORM.id.desc())
                .limit(1)
            )
            parent_turn_id = (await tx.execute(prev_turn_stmt)).scalar_one_or_none()

            # 原子写入用户原始消息 + 本轮受理记录
            user_msg_id = self._id_gen.next_id()
            user_msg = AgentMessageORM(
                id=user_msg_id,
                session_id=sess.id,
                role="user",
                content=query,
                created_at=now,
            )
            worker_token = uuid.uuid4().hex
            turn = AgentTurnORM(
                id=self._id_gen.next_id(),
                session_id=sess.id,
                client_request_id=client_request_id,
                request_hash=request_hash,
                user_message_id=user_msg_id,
                source=effective_source.value,
                parent_turn_id=parent_turn_id,
                impression_id=impression_id,
                strategy_id=strategy_id,
                state=TurnState.ACCEPTED.value,
                worker_token=worker_token,
                lease_until=now + timedelta(seconds=self._lease_seconds),
                created_at=now,
                updated_at=now,
            )
            tx.add(user_msg)
            tx.add(turn)
            await tx.flush()

            return TurnIntakeOutcome(
                session_pk=sess.id,
                session_key=sess.session_key,
                turn=turn,
                worker_token=worker_token,
                is_replayed=False,
            )

    @asynccontextmanager
    async def worker_transaction(
        self, turn_id: int, worker_token: str, *, published: bool = False
    ) -> AsyncIterator[None]:
        """Fence all writes in this stage against concurrent lease takeover."""
        async with self._db.transaction() as tx:
            turn = (
                await tx.execute(
                    select(AgentTurnORM).where(AgentTurnORM.id == turn_id).with_for_update()
                )
            ).scalar_one()
            now = self._now()
            if (
                turn.worker_token != worker_token
                or turn.state == TurnState.FAILED
                or (turn.state == TurnState.PUBLISHED) != published
                or turn.lease_until is None
                or turn.lease_until < now
            ):
                raise StaleWorkerTokenError(f"轮次 {turn_id} 的写入租约已失效")
            turn.lease_until = now + timedelta(seconds=self._lease_seconds)
            await tx.flush()
            yield

    async def advance_state(
        self,
        *,
        turn_id: int,
        worker_token: str,
        new_state: TurnState,
        strategy_id: str | None = None,
    ) -> None:
        """在短事务中核验 `worker_token` 与有效租约，推进轮次阶段状态并续期租约."""
        async with self.worker_transaction(turn_id, worker_token):
            async with self._db.transaction() as tx:
                values = {"state": new_state.value, "updated_at": self._now()}
                if strategy_id is not None:
                    values["strategy_id"] = strategy_id
                await tx.execute(update(AgentTurnORM).where(AgentTurnORM.id == turn_id).values(**values))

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
        """发送前校验通过后，在同一短事务内锁行核验令牌与租约，原子写入助手正式消息并标为 `published`."""
        reply_msg_id = self._id_gen.next_id()

        async with self._db.transaction() as tx:
            stmt = (
                select(AgentTurnORM)
                .where(
                    AgentTurnORM.id == turn_id,
                    AgentTurnORM.worker_token == worker_token,
                )
                .with_for_update()
            )
            turn = (await tx.execute(stmt)).scalar_one_or_none()
            now = self._now()
            if (
                turn is None
                or turn.state == TurnState.PUBLISHED.value
                or (turn.lease_until is not None and turn.lease_until < now)
            ):
                raise StaleWorkerTokenError(f"轮次 {turn_id} 发布失败：worker_token 失效、租约已过期或已发布")

            reply_msg = AgentMessageORM(
                id=reply_msg_id,
                session_id=session_pk,
                role="assistant",
                content=answer_content,
                created_at=now,
            )
            tx.add(reply_msg)

            turn.reply_message_id = reply_msg_id
            turn.reply_kind = reply_kind.value
            turn.strategy_id = strategy_id
            turn.state = TurnState.PUBLISHED.value
            turn.published_at = now
            turn.updated_at = now
            await tx.flush()

        return reply_msg_id

    async def mark_turn_failed(
        self,
        *,
        turn_id: int,
        worker_token: str,
        error_code: str,
    ) -> None:
        """登记技术失败状态（与用户未评价离开严格区分，且绝不覆盖已发布结果）."""
        now = self._now()
        async with self._db.transaction() as tx:
            await tx.execute(
                update(AgentTurnORM)
                .where(
                    AgentTurnORM.id == turn_id,
                    AgentTurnORM.worker_token == worker_token,
                    AgentTurnORM.state != TurnState.PUBLISHED.value,
                    AgentTurnORM.lease_until >= now,
                )
                .values(
                    state=TurnState.FAILED.value,
                    error_code=error_code[:64],
                    updated_at=now,
                )
            )

    async def get_recent_dialogue_window(
        self,
        *,
        session_pk: int,
        exclude_message_id: int | None = None,
        max_messages: int = 6,
        max_total_chars: int = 3000,
    ) -> list[dict[str, str]]:
        """按受控窗口、字符预算与重置边界读取最近对话消息（解决旧版全量注入爆 Token 与重置残留问题）."""
        from esp_agent.utils.text_clean import strip_think_tags

        async with self._db.session() as db_sess:
            reset_cutoff = (
                await db_sess.execute(
                    select(func.max(AgentIssueORM.updated_at)).where(
                        AgentIssueORM.session_id == session_pk,
                        AgentIssueORM.lifecycle == IssueLifecycle.CLOSED.value,
                    )
                )
            ).scalar_one_or_none()

            stmt = select(AgentMessageORM).where(AgentMessageORM.session_id == session_pk)
            if reset_cutoff is not None:
                stmt = stmt.where(AgentMessageORM.created_at > reset_cutoff)
            stmt = stmt.order_by(AgentMessageORM.id.desc()).limit(max_messages + 1)
            rows = list((await db_sess.execute(stmt)).scalars().all())

        selected: list[dict[str, str]] = []
        used_chars = 0
        for row in rows:
            if exclude_message_id is not None and row.id == exclude_message_id:
                continue
            if len(selected) >= max_messages:
                break
            cleaned = strip_think_tags(row.content)[:800]
            if used_chars + len(cleaned) > max_total_chars and selected:
                break
            selected.append({"role": row.role, "content": cleaned})
            used_chars += len(cleaned)

        selected.reverse()
        return selected

    async def reset_session(self, *, user_id: str, cornum: str, session_key: str) -> bool:
        """重置指定会话状态并关闭名下活跃事项（兼容 `/agent/chat/reset`，杜绝清空后历史条件残留）."""
        now = self._now()
        async with self._db.transaction() as tx:
            stmt = (
                select(AgentSessionORM)
                .where(AgentSessionORM.session_key == session_key)
                .with_for_update()
            )
            sess = (await tx.execute(stmt)).scalar_one_or_none()
            if sess is None:
                return False
            if sess.user_id != user_id or (cornum and sess.cornum and sess.cornum != cornum):
                raise SessionPermissionError("当前账号无权清空目标会话")
            sess.status = "reset"
            sess.updated_at = now

            await tx.execute(
                update(AgentIssueORM)
                .where(
                    AgentIssueORM.session_id == sess.id,
                    AgentIssueORM.lifecycle != IssueLifecycle.CLOSED.value,
                )
                .values(lifecycle=IssueLifecycle.CLOSED.value, updated_at=now)
            )
            return True
