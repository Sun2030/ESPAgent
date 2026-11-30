"""一期质量度量体系数据结构（对齐方案第五章 8 项核心指标）.

统计通则：
- 所有指标同时记录分子件数 `numerator` 与分母基数 `denominator`；
- 分母为 0 时 `status="无适用样本"`，不强算百分比。
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, computed_field

from esp_agent.domain.enums import (
    CardLiabilityType,
    FailureRootCause,
    KnowledgeDomainRoute,
    UserRole,
)


class MetricRatio(BaseModel):
    """通用「分子 / 分母」指标统计单元."""

    metric_code: str
    metric_name: str
    numerator: int = Field(ge=0, description="分子件数")
    denominator: int = Field(ge=0, description="分母基数")
    note: str | None = Field(default=None, description="旁注信息（如指标7的“已评价数 / 可评价总数”）")

    @computed_field  # type: ignore[prop-decorator]
    @property
    def status(self) -> Literal["ok", "无适用样本"]:
        return "无适用样本" if self.denominator == 0 else "ok"

    @computed_field  # type: ignore[prop-decorator]
    @property
    def rate(self) -> float | None:
        if self.denominator == 0:
            return None
        return round(self.numerator / self.denominator, 4)


class ExpectedPartGold(BaseModel):
    """指标 1（理解与澄清正确率）单个子问题的离线评测金标."""

    topic: str
    target_object: str
    domain_route: KnowledgeDomainRoute
    needs_clarification: bool = False
    expected_user_role: UserRole | None = None
    expected_liability_type: CardLiabilityType | None = None
    expected_is_group: bool | None = None


class UnderstandingEvalSample(BaseModel):
    """指标 1 单轮离线隔离评测样本（含条件纠正与切题样本）."""

    sample_id: str
    query: str
    gateway_role: UserRole = UserRole.UNKNOWN
    expected_parts: list[ExpectedPartGold] = Field(min_length=1)


class OfflineEvalTriggerRequest(BaseModel):
    """触发离线单环节隔离评测（指标 1~5）请求体."""

    dataset_path: str = Field(description="离线标注基准集文件路径")
    stages: list[
        Literal[
            "m1_understanding",
            "m2_evidence_recall",
            "m3_evidence_selection",
            "m4_first_draft_pass",
            "m5_verifier_contrast",
        ]
    ] = Field(
        default_factory=lambda: [
            "m1_understanding",
            "m2_evidence_recall",
            "m3_evidence_selection",
            "m4_first_draft_pass",
            "m5_verifier_contrast",
        ]
    )
    batch_tag: str = Field(default="mvp_baseline")


class FailureDistributionReport(BaseModel):
    """指标 8：不合格答复唯一主因分布."""

    total_failed_turns: int = Field(ge=0)
    total_sampled_turns: int = Field(ge=0)
    breakdown: dict[FailureRootCause, MetricRatio] = Field(default_factory=dict)
