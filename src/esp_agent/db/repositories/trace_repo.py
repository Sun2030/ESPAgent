"""子问题拆解（`t_agent_part`）与双路检索留痕（`t_agent_search`）仓储骨架.

严格遵循存储轻量化边界：
- 仅记录核心采纳、补充或关键冲突依据（`evidence_refs`），不归档全量 Top-K 原始候选与被打回草稿。
"""

from __future__ import annotations

from collections import defaultdict
from datetime import UTC, datetime

from sqlalchemy import select, update

from esp_agent.db.engine import TDSQLDatabaseManager
from esp_agent.db.models import AgentIssueORM, AgentPartORM, AgentSearchORM
from esp_agent.domain.enums import (
    EvidenceUsageRole,
    KnowledgeDomainRoute,
    KnowledgeSourceKind,
    SearchStatus,
)
from esp_agent.domain.schemas import (
    EvidenceRef,
    PartExtraction,
    PartRetrievalDecision,
    SingleTrackSearchResult,
)
from esp_agent.rag.dual_retriever import SearchRoundRecord
from esp_agent.understanding.taxonomy import TOPIC_REGISTRY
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
        part_count: int | None = None,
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
                        **part.model_dump(
                            mode="json",
                            exclude={"seq", "question_text", "rewrite_text", "intent_code"},
                        ),
                        "part_count": part_count or len(part_issue_pairs),
                    },
                    result_code="clarify" if part.needs_clarification else "pending",
                    created_at=now,
                )
                tx.add(row)
                records.append(row)
            await tx.flush()
        return records

    async def load_bound_parts(
        self,
        session_pk: int,
        turn_id: int,
    ) -> list[tuple[AgentPartORM, PartExtraction]]:
        async with self._db.session() as tx:
            records = (
                await tx.execute(
                    select(AgentPartORM, AgentIssueORM.topic)
                    .join(AgentIssueORM, AgentIssueORM.id == AgentPartORM.issue_id)
                    .where(
                        AgentPartORM.turn_id == turn_id,
                        AgentPartORM.session_id == session_pk,
                        AgentIssueORM.session_id == session_pk,
                    )
                    .order_by(AgentPartORM.seq)
                )
            ).all()
        result = []
        for row, issue_topic in records:
            fields = dict(row.conditions_json or {})
            topic = fields.setdefault("topic", issue_topic)
            spec = next((s for s in TOPIC_REGISTRY if s.topic == topic), None)
            fields.setdefault(
                "domain_route", spec.domain_route if spec else KnowledgeDomainRoute.PLATFORM_MANUAL
            )
            fields.setdefault("needs_clarification", row.result_code == "clarify")
            part = PartExtraction.model_validate(
                dict(
                    fields,
                    seq=row.seq,
                    question_text=row.question_text,
                    rewrite_text=row.rewrite_text,
                    intent_code=row.intent_code,
                )
            )
            result.append((row, part))
        return result

    async def save_search_checkpoint(
        self, part_id: int, decision: PartRetrievalDecision, first_round: int
    ) -> None:
        async with self._db.transaction() as tx:
            row = await tx.get(AgentPartORM, part_id)
            metadata = decision.model_dump(
                mode="json",
                exclude={
                    "adopted_evidences",
                    "supplementary_evidences",
                    "conflict_evidences",
                    "direct_standard_answer",
                },
            )
            metadata["first_round"] = first_round
            metadata["evidence_order"] = [e.identity for e in decision.adopted_evidences]
            row.conditions_json = {**row.conditions_json, "search_checkpoint": metadata}

    async def load_search_rounds(
        self, part_id: int, original_query: str
    ) -> tuple[list[SearchRoundRecord], int, list[EvidenceRef]]:
        async with self._db.session() as tx:
            rows = (
                await tx.scalars(
                    select(AgentSearchORM)
                    .where(AgentSearchORM.part_id == part_id)
                    .order_by(AgentSearchORM.round_no)
                )
            ).all()
        by_round = defaultdict(dict)
        rejected = {}
        for row in rows:
            for ref in row.evidence_refs or []:
                if ref.get("usage_role") == EvidenceUsageRole.CONFLICT:
                    ev = EvidenceRef.model_validate(ref)
                    rejected[ev.identity] = ev
            by_round[row.round_no][row.source_kind] = row

        def track(row: AgentSearchORM) -> SingleTrackSearchResult:
            return SingleTrackSearchResult(
                source_kind=row.source_kind,
                route_key=row.route_key,
                status=row.status,
                error_code=row.error_code,
                query_used=row.query_override or original_query,
                candidates=[EvidenceRef.model_validate(ref) for ref in row.evidence_refs or []],
            )

        rounds = []
        for n, pair in by_round.items():
            if len(pair) != 2:
                continue
            standard = pair[KnowledgeSourceKind.STANDARD_QA]
            manual = pair[KnowledgeSourceKind.USER_MANUAL]
            rounds.append(
                SearchRoundRecord(n, standard.query_override, track(standard), track(manual))
            )
        return rounds, max(by_round, default=0), list(rejected.values())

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
        refs = [ev.model_dump(mode="json") for ev in (retained_evidences or [])]
        async with self._db.transaction() as tx:
            row = (
                await tx.scalars(
                    select(AgentSearchORM).where(
                        AgentSearchORM.part_id == part_id,
                        AgentSearchORM.round_no == round_no,
                        AgentSearchORM.source_kind == source_kind,
                    )
                )
            ).one_or_none()
            if row is None:
                row = AgentSearchORM(
                    id=self._id_gen.next_id(),
                    part_id=part_id,
                    round_no=round_no,
                    source_kind=source_kind.value,
                    route_key=route_key.value,
                    status=status.value,
                    error_code=error_code,
                    query_override=query_override,
                    evidence_refs=refs,
                    created_at=self._now(),
                )
                tx.add(row)
            else:
                if (row.route_key, row.status, row.error_code, row.query_override) != (
                    route_key,
                    status,
                    error_code,
                    query_override,
                ):
                    raise ValueError("检索记录与本轮调用不一致")
                row.evidence_refs = refs
            await tx.flush()
        return row
