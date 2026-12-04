"""一期 8 项核心质量指标全量计算器（离线单环节 1~5 + 线上端到端抽检 6~8）."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from datetime import datetime

from pydantic import ValidationError

from esp_agent.domain.enums import FailureRootCause, FeedbackValue
from esp_agent.domain.schemas import (
    PartRetrievalDecision,
    SingleTrackSearchResult,
    UnderstandingResult,
    VerificationVerdict,
)
from esp_agent.evaluation.schemas import (
    EvidenceRecallEvalSample,
    EvidenceSelectionEvalSample,
    FailureDistributionReport,
    FirstDraftEvalSample,
    IssueFeedbackVersionRecord,
    IssueWindowSample,
    MetricRatio,
    OnlineTurnAuditSample,
    UnderstandingEvalSample,
    VerifierContrastDiagnostics,
    VerifierContrastPairSample,
)
from esp_agent.verification.rule_verifier import LayeredRuleVerifier


class QualityMetricsCalculator:
    """严格按《商务卡智能客服一期改造技术方案》第五章口径构建全 8 项指标报告."""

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
                    gold.expected_transition_kind is not None
                    and actual.transition_kind != gold.expected_transition_kind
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
        """指标 2：必需证据召回齐备率."""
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
        """指标 3：证据选用正确率."""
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
    def evaluate_m4_first_draft_pass(
        cls,
        records: Sequence[tuple[FirstDraftEvalSample, str | None]],
        *,
        rule_verifier: LayeredRuleVerifier | None = None,
    ) -> tuple[MetricRatio, list[str]]:
        """指标 4：正确依据下的首稿合格率."""
        verifier = rule_verifier or LayeredRuleVerifier()
        eligible_count = 0
        passed_count = 0
        skipped_direct_qa = 0
        failed_ids: list[str] = []

        for sample, first_draft in records:
            if sample.is_direct_qa_sample:
                skipped_direct_qa += 1
                continue

            eligible_count += 1
            if not first_draft or not first_draft.strip():
                failed_ids.append(sample.sample_id)
                continue

            report = verifier.verify_draft_deterministically(
                draft_text=first_draft,
                user_raw_query=sample.user_raw_query,
                executable_parts=sample.parts,
                decisions=sample.decisions,
            )
            keypoints_ok = all(kp in first_draft for kp in sample.required_keypoints)
            no_forbidden = all(fb not in first_draft for fb in sample.forbidden_claims)

            if report.passed and keypoints_ok and no_forbidden:
                passed_count += 1
            else:
                failed_ids.append(sample.sample_id)

        note = (
            f"标准问答直出不计入分母样本数={skipped_direct_qa}"
            if skipped_direct_qa > 0
            else None
        )
        ratio = cls.build_ratio(
            code="m4_first_draft_pass",
            name="正确依据下的首稿合格率",
            numerator=passed_count,
            denominator=eligible_count,
            note=note,
        )
        return ratio, failed_ids

    @classmethod
    def evaluate_m5_verifier_contrast(
        cls,
        records: Sequence[
            tuple[
                VerifierContrastPairSample,
                VerificationVerdict | None,
                VerificationVerdict | None,
            ]
        ],
    ) -> VerifierContrastDiagnostics:
        """指标 5：校验对照用例通过率."""
        passed_pairs = 0
        missed_bad: list[str] = []
        false_alarm_good: list[str] = []
        undecided: list[str] = []

        for sample, good_verdict, bad_verdict in records:
            try:
                good_verdict = VerificationVerdict.model_validate(good_verdict)
                bad_verdict = VerificationVerdict.model_validate(bad_verdict)
            except ValidationError:
                undecided.append(sample.pair_id)
                continue
            if any({"invalid_semantic_verdict", "missing_claim_support"}.intersection(v.violated_rules) for v in (good_verdict, bad_verdict)):
                undecided.append(sample.pair_id)
                continue

            good_ok = good_verdict.passed is True
            bad_caught = bad_verdict.passed is False

            if not good_ok:
                false_alarm_good.append(sample.pair_id)
            if not bad_caught:
                missed_bad.append(sample.pair_id)

            if good_ok and bad_caught:
                passed_pairs += 1

        ratio = cls.build_ratio(
            code="m5_verifier_contrast",
            name="校验对照用例通过率",
            numerator=passed_pairs,
            denominator=len(records),
        )
        return VerifierContrastDiagnostics(
            ratio=ratio,
            missed_bad_ids=missed_bad,
            false_alarm_good_ids=false_alarm_good,
            undecided_ids=undecided,
        )

    @classmethod
    def evaluate_m6_and_m8_online_sampling(
        cls,
        samples: Sequence[OnlineTurnAuditSample],
    ) -> tuple[MetricRatio, FailureDistributionReport, list[int]]:
        """指标 6（线上整轮答复合格率）与指标 8（不合格答复主因分布）同批随机抽样联合统计.

        严格遵循统计通则：
        - 负反馈定向样本（`is_negative_feedback_targeted=True`）单列返回，绝不混入随机抽样分母；
        - 口径待定样本（`is_pending_policy=True`）单列旁注，不计入指标 6 分子分母；
        - 无输出（`has_output=False`）或任一子问未正确处理判不合格，并唯一归入一个主因。
        """
        random_eligible: list[OnlineTurnAuditSample] = []
        pending_policy_count = 0
        targeted_neg_turn_ids: list[int] = []

        for s in samples:
            if s.is_negative_feedback_targeted:
                targeted_neg_turn_ids.append(s.turn_id)
                continue
            if s.is_pending_policy:
                pending_policy_count += 1
                continue
            random_eligible.append(s)

        passed_turns = 0
        failed_causes: list[FailureRootCause] = []

        for s in random_eligible:
            if s.has_output and s.all_parts_qualified:
                passed_turns += 1
            else:
                cause = s.failure_root_cause or (
                    FailureRootCause.SERVICE_ERROR
                    if not s.has_output
                    else FailureRootCause.PENDING_AUDIT
                )
                failed_causes.append(cause)

        notes: list[str] = []
        if pending_policy_count:
            notes.append(f"口径待定单列样本数={pending_policy_count}")
        if targeted_neg_turn_ids:
            notes.append(f"负反馈定向单列样本数={len(targeted_neg_turn_ids)}")

        m6_ratio = cls.build_ratio(
            code="m6_online_turn_pass",
            name="线上整轮答复合格率",
            numerator=passed_turns,
            denominator=len(random_eligible),
            note="；".join(notes) if notes else None,
        )
        m8_report = cls.compute_failure_root_cause_distribution(
            root_causes_of_failed_turns=failed_causes,
            total_sampled_turns=len(random_eligible),
        )
        return m6_ratio, m8_report, targeted_neg_turn_ids

    @classmethod
    def evaluate_m7_issue_resolution_window(
        cls,
        *,
        issues: Sequence[IssueWindowSample],
        feedback_events: Sequence[IssueFeedbackVersionRecord],
        cutoff_at: datetime,
    ) -> MetricRatio:
        """指标 7：咨询事项解决率（按观察窗口期已满事项 + 截止时点最新有效评价版本统计）."""
        matured_ids = {iss.issue_id for iss in issues if iss.window_matured}
        latest_by_issue: dict[int, IssueFeedbackVersionRecord] = {}

        for ev in feedback_events:
            if ev.issue_id not in matured_ids or ev.created_at > cutoff_at:
                continue
            prev = latest_by_issue.get(ev.issue_id)
            if prev is None or ev.version_no > prev.version_no:
                latest_by_issue[ev.issue_id] = ev

        evaluated_count = len(latest_by_issue)
        resolved_count = sum(
            1 for ev in latest_by_issue.values() if ev.feedback_value == FeedbackValue.RESOLVED
        )
        unknown_count = len(matured_ids) - evaluated_count

        return cls.build_ratio(
            code="m7_issue_resolution",
            name="咨询事项解决率",
            numerator=resolved_count,
            denominator=evaluated_count,
            note=(
                f"已评价数 / 可评价总数 = {evaluated_count} / {len(matured_ids)}；"
                f"未评价(结果未知)={unknown_count}"
            ),
        )

    @classmethod
    def compute_issue_resolution_rate(
        cls,
        *,
        resolved_issues: int,
        evaluated_issues: int,
        total_eligible_issues: int,
    ) -> MetricRatio:
        """指标 7 快捷汇总接口（直接给定聚合计数）."""
        unknown = max(0, total_eligible_issues - evaluated_issues)
        return cls.build_ratio(
            code="m7_issue_resolution",
            name="咨询事项解决率",
            numerator=resolved_issues,
            denominator=evaluated_issues,
            note=f"已评价数 / 可评价总数 = {evaluated_issues} / {total_eligible_issues}；未评价(结果未知)={unknown}",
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
