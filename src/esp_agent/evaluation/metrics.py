"""一期 8 项核心质量指标计算器（离线单环节 1~5 + 线上抽检 6~8）."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence

from esp_agent.domain.enums import FailureRootCause
from esp_agent.domain.schemas import (
    PartRetrievalDecision,
    SingleTrackSearchResult,
    UnderstandingResult,
)
from esp_agent.evaluation.schemas import (
    EvidenceRecallEvalSample,
    EvidenceSelectionEvalSample,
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
        """指标 1：理解与澄清正确率."""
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
    def evaluate_m2_evidence_recall(
        cls,
        records: Sequence[
            tuple[EvidenceRecallEvalSample, SingleTrackSearchResult, SingleTrackSearchResult]
        ],
    ) -> tuple[MetricRatio, list[str]]:
        """指标 2：必需证据召回齐备率.

        口径：给定正确子问题，标准问答与手册两路各取前 5 条；
        候选并集覆盖全部必需依据的子问题数 ÷ 库中确有完整依据的测试子问题数。
        """
        eligible_count = 0
        passed_count = 0
        knowledge_gap_count = 0
        failed_ids: list[str] = []

        for sample, std_res, manual_res in records:
            if not sample.kb_has_complete_evidence:
                knowledge_gap_count += 1
                continue

            eligible_count += 1
            top5_union_ids = {c.entry_id for c in std_res.candidates[:5]} | {
                c.entry_id for c in manual_res.candidates[:5]
            }
            if sample.required_entry_ids.issubset(top5_union_ids):
                passed_count += 1
            else:
                failed_ids.append(sample.sample_id)

        note = (
            f"库中无完整资料不计入分母样本数={knowledge_gap_count}"
            if knowledge_gap_count > 0
            else None
        )
        ratio = cls.build_ratio(
            code="m2_evidence_recall",
            name="必需证据召回齐备率",
            numerator=passed_count,
            denominator=eligible_count,
            note=note,
        )
        return ratio, failed_ids

    @classmethod
    def evaluate_m3_evidence_selection(
        cls,
        pairs: Sequence[tuple[EvidenceSelectionEvalSample, PartRetrievalDecision]],
    ) -> tuple[MetricRatio, list[str]]:
        """指标 3：证据选用正确率.

        口径：候选池已含充分依据时，选齐必要内容、排除错对象干扰且冲突处理正确的子问题数 ÷ 该批测试子问题数。
        """
        passed = 0
        failed_ids: list[str] = []

        for sample, decision in pairs:
            adopted_ids = {ev.entry_id for ev in decision.adopted_evidences}
            conflict_ids = {ev.entry_id for ev in decision.conflict_evidences}

            has_all_required = sample.required_adopted_ids.issubset(adopted_ids)
            has_no_forbidden = sample.forbidden_adopted_ids.isdisjoint(adopted_ids)
            conflicts_handled = sample.expected_conflict_ids.issubset(conflict_ids)
            channel_ok = (
                sample.expected_channel is None or decision.channel == sample.expected_channel
            )

            if has_all_required and has_no_forbidden and conflicts_handled and channel_ok:
                passed += 1
            else:
                failed_ids.append(sample.sample_id)

        ratio = cls.build_ratio(
            code="m3_evidence_selection",
            name="证据选用正确率",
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
