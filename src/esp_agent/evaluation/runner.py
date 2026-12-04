"""离线单环节隔离评测运行器（一键跑通指标 1~5 内置 17 组黄金基准集）."""

from __future__ import annotations

from collections.abc import Sequence

from esp_agent.domain.schemas import VerificationVerdict
from esp_agent.evaluation.golden_dataset import (
    build_golden_m1_samples,
    build_golden_m2_and_m3_records,
    build_golden_m4_and_m5_samples,
)
from esp_agent.evaluation.metrics import QualityMetricsCalculator
from esp_agent.evaluation.schemas import MetricRatio
from esp_agent.rag import DualTrackRetriever
from esp_agent.understanding import UnderstandingNormalizer
from esp_agent.verification import DraftAndVerifyAgentPort, GenerationVerificationPipeline


class _NullRetrievalStub:
    async def search_single_track(self, **kwargs):  # type: ignore[no-untyped-def]
        raise NotImplementedError


class _UnavailableReviewer:
    async def stream_draft_to_buffer(
        self, *, user_raw_query: str, prompt_payload: str
    ) -> tuple[str, list[str]]:
        del user_raw_query, prompt_payload
        return "", []

    async def run_semantic_review(self, *, verify_payload: str) -> VerificationVerdict:
        del verify_payload
        return VerificationVerdict.unavailable()


class EvaluationRunner:
    """执行方案第五章指标 1~5 离线隔离基准测试."""

    def __init__(self, reviewer: DraftAndVerifyAgentPort | None = None) -> None:
        self._normalizer = UnderstandingNormalizer()
        self._retriever = DualTrackRetriever(_NullRetrievalStub())  # type: ignore[arg-type]
        self._verify_pipeline = GenerationVerificationPipeline(
            agent_port=reviewer or _UnavailableReviewer()
        )

    async def run_golden_17_suite(
        self,
        stages: Sequence[str] | None = None,
    ) -> dict[str, object]:
        """运行内置 17 组实测问答的指标 1~5 单环节隔离评测."""
        target_stages = set(
            stages
            or (
                "m1_understanding",
                "m2_evidence_recall",
                "m3_evidence_selection",
                "m4_first_draft_pass",
                "m5_verifier_contrast",
            )
        )
        metrics_out: list[MetricRatio] = []
        diagnostics: dict[str, object] = {}

        if "m1_understanding" in target_stages:
            m1_samples = build_golden_m1_samples()
            m1_pairs = [
                (s, self._normalizer.decompose_by_rules(query=s.query, gateway_role=s.gateway_role))
                for s in m1_samples
            ]
            m1_ratio, m1_failed = QualityMetricsCalculator.evaluate_m1_understanding(m1_pairs)
            metrics_out.append(m1_ratio)
            diagnostics["m1_failed_ids"] = m1_failed

        m2_records, m3_samples = build_golden_m2_and_m3_records()
        if "m2_evidence_recall" in target_stages:
            m2_ratio, m2_failed = QualityMetricsCalculator.evaluate_m2_evidence_recall(m2_records)
            metrics_out.append(m2_ratio)
            diagnostics["m2_failed_ids"] = m2_failed

        if "m3_evidence_selection" in target_stages:
            m3_pairs = []
            for sample, (_, std_res, man_res) in zip(m3_samples, m2_records, strict=True):
                dec = self._retriever.adjudicate_dispatch(
                    part=sample.part,
                    std_result=std_res,
                    manual_result=man_res,
                )
                m3_pairs.append((sample, dec))
            m3_ratio, m3_failed = QualityMetricsCalculator.evaluate_m3_evidence_selection(m3_pairs)
            metrics_out.append(m3_ratio)
            diagnostics["m3_failed_ids"] = m3_failed

        m4_pairs, m5_samples = build_golden_m4_and_m5_samples()
        if "m4_first_draft_pass" in target_stages:
            m4_ratio, m4_failed = QualityMetricsCalculator.evaluate_m4_first_draft_pass(m4_pairs)
            metrics_out.append(m4_ratio)
            diagnostics["m4_failed_ids"] = m4_failed

        if "m5_verifier_contrast" in target_stages:
            m5_records = []
            for pair in m5_samples:
                g_verdict, _ = await self._verify_pipeline.verify_single_draft(
                    draft_text=pair.good_draft,
                    user_raw_query=pair.user_raw_query,
                    executable_parts=pair.parts,
                    decisions=pair.decisions,
                )
                b_verdict, _ = await self._verify_pipeline.verify_single_draft(
                    draft_text=pair.bad_draft,
                    user_raw_query=pair.user_raw_query,
                    executable_parts=pair.parts,
                    decisions=pair.decisions,
                )
                m5_records.append((pair, g_verdict, b_verdict))
            m5_diag = QualityMetricsCalculator.evaluate_m5_verifier_contrast(m5_records)
            metrics_out.append(m5_diag.ratio)
            diagnostics["m5_undecided_ids"] = m5_diag.undecided_ids
            diagnostics["m5_missed_bad_ids"] = m5_diag.missed_bad_ids
            diagnostics["m5_false_alarm_good_ids"] = m5_diag.false_alarm_good_ids

        return {
            "metrics": [m.model_dump(mode="json") for m in metrics_out],
            "diagnostics": diagnostics,
        }
