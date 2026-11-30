"""推荐题卡准入、三问法复测门禁与状态流转管控（对齐方案第三章第 1 节与 `t_agent_card`）.

准入铁律：
1. 状态流转受控：`candidate(候选) → pending_verify(待核实) → published(已上架)`；线上异常随时可切 `paused(已暂停)`，修复复测后再恢复 `published`。
2. 上架硬门禁：流转为 `published` 前，必须绑定至少 1 条权威知识依据（`source_refs` 非空），且完成“标准问法 + 同义问法 + 1 个易混业务问法”三项复测全部通过。
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from pydantic import BaseModel, Field

from esp_agent.domain.enums import CardStatus
from esp_agent.domain.exceptions import CardPublishGateError


class CardVerificationSpec(BaseModel):
    """推荐题卡上架前复测核验记录（标准问法 + 同义问法 + 1 个易混业务问法）."""

    standard_question: str = Field(default="", description="标准问法测试句")
    standard_passed: bool = Field(default=False, description="标准问法是否核验通过")
    synonym_question: str = Field(default="", description="同义问法测试句")
    synonym_passed: bool = Field(default=False, description="同义问法是否核验通过")
    confusable_question: str = Field(
        default="",
        description="易混业务问法测试句（如调临额题卡需测‘调整员工的临时额度/员工编号维护’）",
    )
    confusable_passed: bool = Field(default=False, description="易混业务问法是否核验通过")
    verified_by: str = Field(default="", description="核验人标识")

    def is_all_verified(self) -> bool:
        return (
            bool(self.standard_question.strip())
            and self.standard_passed
            and bool(self.synonym_question.strip())
            and self.synonym_passed
            and bool(self.confusable_question.strip())
            and self.confusable_passed
        )


ALLOWED_CARD_TRANSITIONS: dict[CardStatus, frozenset[CardStatus]] = {
    CardStatus.CANDIDATE: frozenset({CardStatus.PENDING_VERIFY, CardStatus.PAUSED}),
    CardStatus.PENDING_VERIFY: frozenset(
        {CardStatus.PUBLISHED, CardStatus.CANDIDATE, CardStatus.PAUSED}
    ),
    CardStatus.PUBLISHED: frozenset({CardStatus.PAUSED, CardStatus.PENDING_VERIFY}),
    CardStatus.PAUSED: frozenset({CardStatus.PENDING_VERIFY, CardStatus.PUBLISHED}),
}


def validate_card_transition_and_gate(
    *,
    current_status: CardStatus,
    target_status: CardStatus,
    source_refs: Sequence[dict[str, Any]],
    verification: CardVerificationSpec,
) -> None:
    """校验题卡状态流转合法性及 `published` 上架硬门禁."""
    if current_status != target_status:
        allowed_targets = ALLOWED_CARD_TRANSITIONS.get(current_status, frozenset())
        if target_status not in allowed_targets:
            raise CardPublishGateError(
                f"非法题卡状态流转: {current_status.value} -> {target_status.value}（候选需先进入 pending_verify 核实后再上架）"
            )

    if target_status == CardStatus.PUBLISHED:
        if not source_refs:
            raise CardPublishGateError("推荐题卡缺少权威知识依据引用 (source_refs)，禁止上架")
        if not verification.is_all_verified():
            raise CardPublishGateError(
                "推荐题卡尚未通过「标准问法 + 同义问法 + 1 个易混业务问法」完整复测，禁止上架"
            )
