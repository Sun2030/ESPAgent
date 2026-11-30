"""一期 8 项核心质量指标计算器（离线单环节 1~5 + 线上抽检 6~8）."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence

from esp_agent.domain.enums import FailureRootCause
from esp_agent.domain.schemas import UnderstandingResult
from esp_agent.evaluation.schemas import (
    FailureDistributionReport,
    MetricRatio,
    UnderstandingEvalSample,
)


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
    def evaluate_m1_understanding(
        cls,
        pairs: Sequence[tuple[UnderstandingEvalSample, UnderstandingResult]],
    ) -> tuple[MetricRatio, list[str]]:
        """指标 1：理解与澄清正确率.

        口径：意图(topic/domain_route)、子问题拆分数量与核心对象、关键条件提取及“是否需澄清”
        全部正确的轮数 ÷ 已标注测试轮数；返回 `(MetricRatio, 失败 sample_id 列表)`。
        """
        passed = 0
        failed_ids: list[str] = []

        for sample, pred in pairs:
            if len(pred.parts) != len(sample.expected_parts):
                failed_ids.append(sample.sample_id)
                continue

            all_parts_ok = True
            for gold, actual in zip(sample.expected_parts, pred.parts, strict=True):
                if (
                    actual.topic != gold.topic
                    or actual.target_object != gold.target_object
                    or actual.domain_route != gold.domain_route
                    or actual.needs_clarification != gold.needs_clarification
                ):
                    all_parts_ok = False
                    break
                if (
                    gold.expected_user_role is not None
                    and actual.known_conditions.user_role != gold.expected_user_role
                ):
                    all_parts_ok = False
                    break
                if (
                    gold.expected_liability_type is not None
                    and actual.known_conditions.liability_type != gold.expected_liability_type
                ):
                    all_parts_ok = False
                    break
                if (
                    gold.expected_is_group is not None
                    and actual.known_conditions.is_group_customer != gold.expected_is_group
                ):
                    all_parts_ok = False
                    break

            if all_parts_ok:
                passed += 1
            else:
                failed_ids.append(sample.sample_id)

        ratio = cls.build_ratio(
            code="m1_understanding",
            name="理解与澄清正确率",
            numerator=passed,
            denominator=len(pairs),
        )
        return ratio, failed_ids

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
