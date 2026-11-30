"""咨询事项（`t_agent_issue`）仓储骨架.

支持同会话多话题切换、跨轮条件继承以及基于修订号 `rev` 的乐观锁条件更新。
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from sqlalchemy import select, update

from esp_agent.db.engine import TDSQLDatabaseManager
from esp_agent.db.models import AgentIssueORM
from esp_agent.domain.enums import IssueLifecycle
from esp_agent.domain.exceptions import OptimisticLockConflictError
from esp_agent.utils.snowflake import SnowflakeGenerator


class IssueRepository:
    """咨询事项持久层仓储."""

    def __init__(self, db: TDSQLDatabaseManager, id_gen: SnowflakeGenerator) -> None:
        self._db = db
        self._id_gen = id_gen

    @staticmethod
    def _now() -> datetime:
        return datetime.now(UTC).replace(tzinfo=None)

    async def list_recent_issues(self, *, session_pk: int, limit: int = 5) -> list[AgentIssueORM]:
        """按 `(session_id, updated_at)` 倒序读取当前会话最近活跃（未关闭）事项."""
        async with self._db.session() as db_sess:
            stmt = (
                select(AgentIssueORM)
                .where(
                    AgentIssueORM.session_id == session_pk,
                    AgentIssueORM.lifecycle != IssueLifecycle.CLOSED.value,
                )
                .order_by(AgentIssueORM.updated_at.desc())
                .limit(limit)
            )
            return list((await db_sess.execute(stmt)).scalars().all())

    async def create_issue(
        self,
        *,
        session_pk: int,
        topic: str,
        lifecycle: IssueLifecycle = IssueLifecycle.ACTIVE,
        confirmed_context: dict[str, Any] | None = None,
    ) -> AgentIssueORM:
        """新建一件咨询事项（`context_json` 仅允许写入用户明示或权威确认的条件）."""
        now = self._now()
        issue = AgentIssueORM(
            id=self._id_gen.next_id(),
            session_id=session_pk,
            topic=topic[:128],
            lifecycle=lifecycle.value,
            context_json=confirmed_context or {},
            rev=1,
            created_at=now,
            updated_at=now,
        )
        async with self._db.transaction() as tx:
            tx.add(issue)
            await tx.flush()
        return issue

    async def update_issue_with_optimistic_lock(
        self,
        *,
        issue_id: int,
        expected_rev: int,
        lifecycle: IssueLifecycle,
        confirmed_context: dict[str, Any],
        topic: str | None = None,
    ) -> int:
        """按 `rev` 乐观锁更新事项状态与已确认条件（用户纠正条件或对象时可同步更新 `topic`）."""
        now = self._now()
        new_rev = expected_rev + 1
        values: dict[str, Any] = {
            "lifecycle": lifecycle.value,
            "context_json": confirmed_context,
            "rev": new_rev,
            "updated_at": now,
        }
        if topic:
            values["topic"] = topic[:128]

        async with self._db.transaction() as tx:
            result = await tx.execute(
                update(AgentIssueORM)
                .where(
                    AgentIssueORM.id == issue_id,
                    AgentIssueORM.rev == expected_rev,
                )
                .values(**values)
            )
            if result.rowcount == 0:
                raise OptimisticLockConflictError(
                    f"事项 {issue_id} 乐观锁更新冲突 (expected_rev={expected_rev})"
                )
        return new_rev
