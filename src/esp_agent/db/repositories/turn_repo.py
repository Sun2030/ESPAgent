"""会话、消息与轮次（Session / Message / Turn）事务仓储骨架.

核心职责（对齐方案第三章第1节、第四章第3节）：
1. 入口会话归属核验与同一事务内原子写入用户原问 `t_agent_message` + 受理轮次 `t_agent_turn`。
2. 基于 `(session_id, client_request_id)` 与 `request_hash` 实现同号幂等复用与异文冲突拦截。
3. 基于 `worker_token` + `lease_until` 推进轮次状态并在校验通过后原子提交助手消息与 `published` 状态。
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from sqlalchemy import select, update

from esp_agent.db.engine import TDSQLDatabaseManager
from esp_agent.db.models import AgentMessageORM, AgentSessionORM, AgentTurnORM
from esp_agent.domain.enums import ReplyKind, TurnSource, TurnState, UserRole
from esp_agent.domain.exceptions import (
    RequestIdempotencyConflictError,
    SessionPermissionError,
    StaleWorkerTokenError,
)
from esp_agent.utils.snowflake import SnowflakeGenerator


@dataclass(slots=True)
class TurnIntakeOutcome:
    """入口幂等受理结果."""

    session_pk: int
    session_key: str
    turn: AgentTurnORM
    worker_token: str | None
    is_replayed: bool
    replayed_answer: str | None = None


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
        """在单一短事务内完成会话核验、幂等检查、用户原问落库与轮次受理."""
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
                sess.updated_at = now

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
                replayed_answer: str | None = None
                if existing_turn.reply_message_id is not None:
                    msg_stmt = select(AgentMessageORM.content).where(
                        AgentMessageORM.id == existing_turn.reply_message_id
                    )
                    replayed_answer = (await tx.execute(msg_stmt)).scalar_one_or_none()
                return TurnIntakeOutcome(
                    session_pk=sess.id,
                    session_key=sess.session_key,
                    turn=existing_turn,
                    worker_token=None,
                    is_replayed=True,
                    replayed_answer=replayed_answer,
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
                source=source.value,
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

    async def advance_state(
        self,
        *,
        turn_id: int,
        worker_token: str,
        new_state: TurnState,
        strategy_id: str | None = None,
    ) -> None:
        """在短事务中核验 `worker_token` 并推进轮次阶段状态与租约."""
        now = self._now()
        values: dict[str, object] = {
            "state": new_state.value,
            "lease_until": now + timedelta(seconds=self._lease_seconds),
            "updated_at": now,
        }
        if strategy_id is not None:
            values["strategy_id"] = strategy_id

        async with self._db.transaction() as tx:
            result = await tx.execute(
                update(AgentTurnORM)
                .where(
                    AgentTurnORM.id == turn_id,
                    AgentTurnORM.worker_token == worker_token,
                )
                .values(**values)
            )
            if result.rowcount == 0:
                raise StaleWorkerTokenError(f"轮次 {turn_id} 的 worker_token 已失效，中止推进")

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
        """发送前校验通过后，在同一短事务内原子写入助手正式消息并将轮次标为 `published`."""
        now = self._now()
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
            if turn is None:
                raise StaleWorkerTokenError(f"轮次 {turn_id} 发布失败：worker_token 不匹配")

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
        """登记技术失败状态（与用户未评价离开严格区分）."""
        now = self._now()
        async with self._db.transaction() as tx:
            await tx.execute(
                update(AgentTurnORM)
                .where(
                    AgentTurnORM.id == turn_id,
                    AgentTurnORM.worker_token == worker_token,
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
        """按受控窗口与字符预算读取最近对话消息（解决旧版全量注入爆 Token 问题）.

        注意：此窗口仅用于辅助指代消解与话题衔接，下层 `IssueContextManager`
        严禁将 `role='assistant'` 消息中的推测内容写入已确认业务条件。
        """
        from esp_agent.utils.text_clean import strip_think_tags

        async with self._db.session() as db_sess:
            stmt = (
                select(AgentMessageORM)
                .where(AgentMessageORM.session_id == session_pk)
                .order_by(AgentMessageORM.id.desc())
                .limit(max_messages + 1)
            )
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
        """重置指定会话状态（兼容 `/agent/chat/reset`）."""
        now = self._now()
        async with self._db.transaction() as tx:
            stmt = select(AgentSessionORM).where(AgentSessionORM.session_key == session_key)
            sess = (await tx.execute(stmt)).scalar_one_or_none()
            if sess is None:
                return False
            if sess.user_id != user_id or (cornum and sess.cornum and sess.cornum != cornum):
                raise SessionPermissionError("当前账号无权清空目标会话")
            sess.status = "reset"
            sess.updated_at = now
            return True
