"""咨询事项（Issue）路由绑定、同轮同题归并与乐观锁条件继承管理器（对齐方案第三章第2/5节、第四章第2节）."""

from __future__ import annotations

from typing import Protocol, Sequence

from esp_agent.domain.exceptions import OptimisticLockConflictError
from esp_agent.domain.enums import (
    CardLiabilityType,
    ContextTransitionKind,
    IssueLifecycle,
    UserRole,
)
from esp_agent.domain.schemas import (
    BusinessConditions,
    IssueContextSnapshot,
    PartExtraction,
)
from esp_agent.understanding.normalizer import extract_explicit_user_conditions


class IssueStoreProtocol(Protocol):
    """解耦存储协议：既支持线上 `IssueRepository` (TDSQL)，也支持离线单测/评测内存桩."""

    async def list_recent_issues(self, *, session_pk: int, limit: int = 5) -> Sequence[object]: ...

    async def create_issue(
        self,
        *,
        session_pk: int,
        topic: str,
        lifecycle: IssueLifecycle = IssueLifecycle.ACTIVE,
        confirmed_context: dict | None = None,
    ) -> object: ...

    async def update_issue_with_optimistic_lock(
        self,
        *,
        issue_id: int,
        expected_rev: int,
        lifecycle: IssueLifecycle,
        confirmed_context: dict,
        topic: str | None = None,
    ) -> int: ...


class IssueContextManager:
    """管理会话内多事项路由、同轮多子问共享事项、跨轮条件继承与乐观锁更新."""

    def __init__(self, issue_store: IssueStoreProtocol, *, max_lock_retries: int = 2) -> None:
        self._store = issue_store
        self._max_lock_retries = max_lock_retries

    async def bind_parts_for_turn(
        self,
        *,
        session_pk: int,
        turn_id: int,
        parts: Sequence[PartExtraction],
        recent_issues: Sequence[object],
        gateway_role: UserRole = UserRole.UNKNOWN,
        gateway_permissions: Sequence[str] = (),
    ) -> tuple[list[tuple[PartExtraction, int]], list[int]]:
        """将本轮所有 `Part` 绑定到对应咨询事项 `Issue`.

        核心保障：
        1. 同轮同业务主题的多个子问题（如“数据服务怎么申请、要哪些材料、怎么收费”）归并至同一个 `issue_id`；
        2. 同轮跨主题混问（如“另外怎么改账单邮箱”）独立新建 `issue_id`；
        3. 更新已有事项条件时记录 `condition_sources[field] = turn_id`，并通过 `rev` 乐观锁并发重试。
        """
        in_turn_topic_map: dict[str, object] = {}
        issue_by_id: dict[int, object] = {
            int(getattr(iss, "id")): iss
            for iss in recent_issues
            if getattr(iss, "id", None) is not None
        }

        part_issue_pairs: list[tuple[PartExtraction, int]] = []
        ordered_issue_ids: list[int] = []

        for part in parts:
            explicit_conds, explicit_fields = extract_explicit_user_conditions(
                part.question_text,
                gateway_role=gateway_role,
                gateway_permissions=gateway_permissions,
            )
            if part.known_conditions.extra:
                explicit_conds.extra = {**explicit_conds.extra, **part.known_conditions.extra}
                explicit_fields.add("extra")

            target_issue: object | None = None
            if part.target_issue_id is not None and part.target_issue_id in issue_by_id:
                target_issue = issue_by_id[part.target_issue_id]
            elif part.topic in in_turn_topic_map:
                target_issue = in_turn_topic_map[part.topic]

            desired_lifecycle = (
                IssueLifecycle.AWAITING_CLARIFICATION
                if part.needs_clarification
                else IssueLifecycle.ACTIVE
            )

            if target_issue is None:
                snapshot = self._create_initial_snapshot(
                    turn_id=turn_id,
                    part=part,
                    explicit_conds=explicit_conds,
                    explicit_fields=explicit_fields,
                )
                created = await self._store.create_issue(
                    session_pk=session_pk,
                    topic=part.topic,
                    lifecycle=desired_lifecycle,
                    confirmed_context=snapshot.model_dump(mode="json"),
                )
                issue_id = int(getattr(created, "id"))
                in_turn_topic_map[part.topic] = created
                issue_by_id[issue_id] = created
            else:
                issue_id = int(getattr(target_issue, "id"))
                updated_snapshot = await self._merge_and_persist_issue(
                    session_pk=session_pk,
                    issue_obj=target_issue,
                    turn_id=turn_id,
                    part=part,
                    explicit_conds=explicit_conds,
                    explicit_fields=explicit_fields,
                    desired_lifecycle=desired_lifecycle,
                )
                setattr(target_issue, "context_json", updated_snapshot.model_dump(mode="json"))
                setattr(target_issue, "lifecycle", desired_lifecycle.value)
                if (
                    part.transition_kind == ContextTransitionKind.CORRECT_CONDITION
                    and part.topic
                    and part.topic != "general_consult"
                ):
                    setattr(target_issue, "topic", part.topic)
                in_turn_topic_map[part.topic] = target_issue
                part.known_conditions = updated_snapshot.conditions.model_copy(deep=True)

            part_issue_pairs.append((part, issue_id))
            if issue_id not in ordered_issue_ids:
                ordered_issue_ids.append(issue_id)

        return part_issue_pairs, ordered_issue_ids

    @staticmethod
    def _create_initial_snapshot(
        *,
        turn_id: int,
        part: PartExtraction,
        explicit_conds: BusinessConditions,
        explicit_fields: set[str],
    ) -> IssueContextSnapshot:
        sources = {field: turn_id for field in sorted(explicit_fields)}
        return IssueContextSnapshot(
            conditions=explicit_conds,
            condition_sources=sources,
            last_target_object=part.target_object,
            last_action=part.action,
            pending_clarification_slot=part.clarification_slot if part.needs_clarification else None,
        )

    async def _merge_and_persist_issue(
        self,
        *,
        session_pk: int,
        issue_obj: object,
        turn_id: int,
        part: PartExtraction,
        explicit_conds: BusinessConditions,
        explicit_fields: set[str],
        desired_lifecycle: IssueLifecycle,
    ) -> IssueContextSnapshot:
        issue_id = int(getattr(issue_obj, "id"))
        current_issue = issue_obj
        corrected_topic = (
            part.topic
            if (
                part.transition_kind == ContextTransitionKind.CORRECT_CONDITION
                and part.topic
                and part.topic != "general_consult"
            )
            else None
        )

        for attempt in range(self._max_lock_retries + 1):
            snap = IssueContextSnapshot.model_validate(
                getattr(current_issue, "context_json", {}) or {}
            )
            merged_conds = snap.conditions.model_copy(deep=True)
            merged_sources = dict(snap.condition_sources)

            if "user_role" in explicit_fields and explicit_conds.user_role != UserRole.UNKNOWN:
                merged_conds.user_role = explicit_conds.user_role
                merged_sources["user_role"] = turn_id

            if "permission_points" in explicit_fields:
                merged_conds.permission_points = list(
                    dict.fromkeys(merged_conds.permission_points + explicit_conds.permission_points)
                )
                merged_sources["permission_points"] = turn_id

            if (
                "liability_type" in explicit_fields
                and explicit_conds.liability_type != CardLiabilityType.UNKNOWN
            ):
                merged_conds.liability_type = explicit_conds.liability_type
                merged_sources["liability_type"] = turn_id

            if "is_group_customer" in explicit_fields:
                merged_conds.is_group_customer = explicit_conds.is_group_customer
                merged_sources["is_group_customer"] = turn_id

            if "has_approval_flow" in explicit_fields:
                merged_conds.has_approval_flow = explicit_conds.has_approval_flow
                merged_sources["has_approval_flow"] = turn_id

            if "extra" in explicit_fields and explicit_conds.extra:
                merged_conds.extra = {**merged_conds.extra, **explicit_conds.extra}
                merged_sources["extra"] = turn_id

            effective_lifecycle = desired_lifecycle
            if (
                getattr(current_issue, "lifecycle", "")
                == IssueLifecycle.AWAITING_CLARIFICATION.value
                and part.transition_kind == ContextTransitionKind.NEW_ISSUE
            ):
                effective_lifecycle = IssueLifecycle.AWAITING_CLARIFICATION

            new_snap = IssueContextSnapshot(
                conditions=merged_conds,
                condition_sources=merged_sources,
                last_target_object=part.target_object or snap.last_target_object,
                last_action=part.action or snap.last_action,
                pending_clarification_slot=(
                    part.clarification_slot
                    if effective_lifecycle == IssueLifecycle.AWAITING_CLARIFICATION
                    else None
                ),
            )
            expected_rev = int(getattr(current_issue, "rev", 1))
            try:
                new_rev = await self._store.update_issue_with_optimistic_lock(
                    issue_id=issue_id,
                    expected_rev=expected_rev,
                    lifecycle=effective_lifecycle,
                    confirmed_context=new_snap.model_dump(mode="json"),
                    topic=corrected_topic,
                )
                setattr(current_issue, "rev", new_rev)
                return new_snap
            except OptimisticLockConflictError:
                if attempt >= self._max_lock_retries:
                    raise
                refreshed_list = await self._store.list_recent_issues(
                    session_pk=session_pk, limit=10
                )
                matched = next(
                    (x for x in refreshed_list if int(getattr(x, "id")) == issue_id),
                    None,
                )
                if matched is None:
                    raise
                current_issue = matched

        raise RuntimeError(f"事项 {issue_id} 更新超出重试上限")
