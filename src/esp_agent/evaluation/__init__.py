"""质量度量体系（全 8 项核心指标）与 17 组黄金基准集导出."""

from .golden_dataset import (
    GOLDEN_17_QA_CASES,
    GoldenQACase,
    build_golden_m1_samples,
    build_golden_m2_and_m3_records,
    build_golden_m4_and_m5_samples,
)
from .metrics import QualityMetricsCalculator
from .runner import EvaluationRunner
from .schemas import (
    EvidenceRecallEvalSample,
    EvidenceSelectionEvalSample,
    ExpectedPartGold,
    FailureDistributionReport,
    FirstDraftEvalSample,
    IssueFeedbackVersionRecord,
    IssueWindowSample,
    MetricRatio,
    OfflineEvalTriggerRequest,
    OnlineTurnAuditSample,
    UnderstandingEvalSample,
    VerifierContrastDiagnostics,
    VerifierContrastPairSample,
)

__all__ = [
    "EvaluationRunner",
    "EvidenceRecallEvalSample",
    "EvidenceSelectionEvalSample",
    "ExpectedPartGold",
    "FailureDistributionReport",
    "FirstDraftEvalSample",
    "GOLDEN_17_QA_CASES",
    "GoldenQACase",
    "IssueFeedbackVersionRecord",
    "IssueWindowSample",
    "MetricRatio",
    "OfflineEvalTriggerRequest",
    "OnlineTurnAuditSample",
    "QualityMetricsCalculator",
    "UnderstandingEvalSample",
    "VerifierContrastDiagnostics",
    "VerifierContrastPairSample",
    "build_golden_m1_samples",
    "build_golden_m2_and_m3_records",
    "build_golden_m4_and_m5_samples",
]
