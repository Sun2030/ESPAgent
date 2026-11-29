"""一期 8 项核心质量指标计算器骨架（离线单环节 1~5 + 线上抽检 6~8）."""

from __future__ import annotations

from collections import Counter

from esp_agent.domain.enums import FailureRootCause
from esp_agent.evaluation.schemas import FailureDistributionReport, MetricRatio


class QualityMetricsCalculator:
    """严格按《商务卡智能客服一期改造技术方案》第五章口径构建指标报告."""

    @staticmethod
    def build_ratio(
        code: str,
        name: str,
        numerator: int,
        denominator: int,
        *,
        note: str | None = None,
    ) -> MetricRatio:
        return MetricRatio(
            metric_code=code,
            metric_name=name,
            numerator=numerator,
            denominator=denominator,
            note=note,
        )

    @classmethod
    def compute_issue_resolution_rate(
        cls,
        *,
        resolved_issues: int,
        evaluated_issues: int,
        total_eligible_issues: int,
    ) -> MetricRatio:
        """指标 7：咨询事项解决率（旁注“已评价数 / 可评价总数”）."""
        return cls.build_ratio(
            code="m7_issue_resolution",
            name="咨询事项解决率",
            numerator=resolved_issues,
            denominator=evaluated_issues,
            note=f"已评价数 / 可评价总数 = {evaluated_issues} / {total_eligible_issues}",
        )

    @classmethod
    def compute_failure_root_cause_distribution(
        cls,
        *,
        root_causes_of_failed_turns: list[FailureRootCause],
        total_sampled_turns: int,
    ) -> FailureDistributionReport:
        """指标 8：不合格答复主因分布（每轮唯一归入一个可证实主因）."""
        counts = Counter(root_causes_of_failed_turns)
        total_failed = len(root_causes_of_failed_turns)
        breakdown = {
            cause: cls.build_ratio(
                code=f"m8_{cause.value}",
                name=f"不合格主因-{cause.value}",
                numerator=counts.get(cause, 0),
                denominator=total_failed,
                note=f"总随机抽检基数={total_sampled_turns}",
            )
            for cause in FailureRootCause
        }
        return FailureDistributionReport(
            total_failed_turns=total_failed,
            total_sampled_turns=total_sampled_turns,
            breakdown=breakdown,
        )
