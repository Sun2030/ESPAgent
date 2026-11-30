"""子问题拆解（`t_agent_part`）与双路检索留痕（`t_agent_search`）仓储骨架.

严格遵循存储轻量化边界：
- 仅记录核心采纳、补充或关键冲突依据（`evidence_refs`），不归档全量 Top-K 原始候选与被打回草稿。
"""

from __future__ import annotations

from datetime import UTC, datetime

from sqlalchemy import update

from esp_agent.db.engine import TDSQLDatabaseManager
from esp_agent.db.models import AgentPartORM, AgentSearchORM
from esp_agent.domain.enums import KnowledgeDomainRoute, KnowledgeSourceKind, SearchStatus
from esp_agent.domain.schemas import EvidenceRef, PartExtraction
from esp_agent.utils.snowflake import SnowflakeGenerator


class TraceRepository:
    """子问题与检索归因留痕仓储."""

    def __init__(self, db: TDSQLDatabaseManager, id_gen: SnowflakeGenerator) -> None:
        self._db = db
        self._id_gen = id_gen

    @staticmethod
    def _now() -> datetime:
        return datetime.now(UTC).replace(tzinfo=None)

    async def save_parts(
        self,
        *,
        session_pk: int,
        turn_id: int,
        part_issue_pairs: list[tuple[PartExtraction, int]],
    ) -> list[AgentPartORM]:
        """批量保存单轮拆分出的子问题列表."""
        now = self._now()
        records: list[AgentPartORM] = []
        async with self._db.transaction() as tx:
            for part, issue_id in part_issue_pairs:
                rewrite = (
                    part.rewrite_text
                    if part.rewrite_text and part.rewrite_text.strip() != part.question_text.strip()
                    else None
                )
                row = AgentPartORM(
                    id=self._id_gen.next_id(),
                    session_id=session_pk,
                    turn_id=turn_id,
                    issue_id=issue_id,
                    seq=part.seq,
                    intent_code=part.intent_code[:64],
                    question_text=part.question_text,
                    rewrite_text=rewrite,
                    conditions_json={
                        "target_object": part.target_object,
                        "action": part.action,
                        "expected_outcome": part.expected_outcome,
                        "known_conditions": part.known_conditions.model_dump(mode="json"),
                        "user_uncertain": part.user_uncertain,
                    },
                    result_code="clarify" if part.needs_clarification else "pending",
                    created_at=now,
                )
                tx.add(row)
                records.append(row)
            await tx.flush()
        return records

    async def update_part_result_codes(self, part_results: dict[int, str]) -> None:
        """按子问题主键回写本轮各子问题的最终处理结果码 `result_code`."""
        if not part_results:
            return
        async with self._db.transaction() as tx:
            for part_id, code in part_results.items():
                await tx.execute(
                    update(AgentPartORM)
                    .where(AgentPartORM.id == part_id)
                    .values(result_code=code[:32])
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
    ) -> AgentSearchORM:
        """记录单路检索结果（重检时递增 `round_no` 追加，两路独立回写）."""
        now = self._now()
        row = AgentSearchORM(
            id=self._id_gen.next_id(),
            part_id=part_id,
            round_no=round_no,
            source_kind=source_kind.value,
            route_key=route_key.value,
            status=status.value,
            error_code=error_code,
            query_override=query_override,
            evidence_refs=[ev.model_dump(mode="json") for ev in (retained_evidences or [])],
            created_at=now,
        )
        async with self._db.transaction() as tx:
            tx.add(row)
            await tx.flush()
        return row
