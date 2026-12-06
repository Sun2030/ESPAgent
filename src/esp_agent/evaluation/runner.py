"""历史问题用于重放。正式指标使用独立标注和可追溯的被测运行记录。"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict

from esp_agent.domain.schemas import VerificationVerdict
from esp_agent.evaluation.historical_questions import HISTORICAL_17_QUESTIONS, HISTORICAL_DATASET
from esp_agent.evaluation.metrics import QualityMetricsCalculator
from esp_agent.evaluation.schemas import MetricRatio, ReviewedEvaluationDataset
from esp_agent.rag import DualTrackRetriever
from esp_agent.verification import DraftAndVerifyAgentPort, GenerationVerificationPipeline


def historical_report() -> dict[str, object]:
    return {
        "dataset_path": HISTORICAL_DATASET,
        "status": "not_scored",
        "dataset_kind": "historical_questions",
        "questions": [asdict(q) for q in HISTORICAL_17_QUESTIONS],
        "scored_sample_count": 0,
        "metrics": [],
        "diagnostics": {"reason": "历史问题供重放和排查。业务正确性待独立标注及有效知识依据核验。"},
    }


class _UnavailableReviewer:
    async def stream_draft_to_buffer(
        self, *, user_raw_query: str, prompt_payload: str
    ) -> tuple[str, list[str]]:
        raise RuntimeError("未配置起草服务")

    async def run_semantic_review(self, *, verify_payload: str) -> VerificationVerdict:
        return VerificationVerdict.unavailable()


class EvaluationRunner:
    def __init__(
        self,
        reviewer: DraftAndVerifyAgentPort | None = None,
        *,
        retriever: DualTrackRetriever | None = None,
    ) -> None:
        self._retriever = retriever
        self._verify_pipeline = GenerationVerificationPipeline(
            agent_port=reviewer or _UnavailableReviewer()
        )

    async def run_golden_17_suite(self, stages: Sequence[str] | None = None) -> dict[str, object]:
        """旧 Python 调用兼容入口，返回未评分的历史问题清单。"""
        return historical_report()

    async def run_reviewed(
        self, dataset: ReviewedEvaluationDataset, stages: Sequence[str]
    ) -> dict[str, object]:
        metrics: list[MetricRatio] = []
        diagnostics: dict[str, object] = {}

        if "m1_understanding" in stages:
            metric, failed = QualityMetricsCalculator.evaluate_m1_understanding(
                [(r.sample, r.observed) for r in dataset.understanding]
            )
            metrics.append(metric)
            diagnostics["m1_failed_ids"] = failed

        if "m2_evidence_recall" in stages:
            metric, failed = QualityMetricsCalculator.evaluate_m2_evidence_recall(
                [(r.sample, r.standard, r.manual) for r in dataset.recall]
            )
            metrics.append(metric)
            diagnostics["m2_failed_ids"] = failed

        if "m3_evidence_selection" in stages:
            selection = []
            for record in dataset.selection:
                if self._retriever is None:
                    raise RuntimeError("选据评测缺少被测检索器")
                decision = self._retriever.adjudicate_dispatch(
                    part=record.sample.part,
                    std_result=record.standard,
                    manual_result=record.manual,
                )
                selection.append((record.sample, decision))
            metric, failed = QualityMetricsCalculator.evaluate_m3_evidence_selection(selection)
            metrics.append(metric)
            diagnostics["m3_failed_ids"] = failed

        if "m4_first_draft_pass" in stages:
            metric, failed = QualityMetricsCalculator.evaluate_m4_first_draft_pass(
                [(r.sample, r.observed_first_draft) for r in dataset.first_drafts]
            )
            metrics.append(metric)
            diagnostics["m4_failed_ids"] = failed

        if "m5_verifier_contrast" in stages:
            results = []
            for pair in dataset.verifier_pairs:
                good, _ = await self._verify_pipeline.verify_single_draft(
                    draft_text=pair.good_draft,
                    user_raw_query=pair.user_raw_query,
                    executable_parts=pair.parts,
                    decisions=pair.decisions,
                )
                bad, _ = await self._verify_pipeline.verify_single_draft(
                    draft_text=pair.bad_draft,
                    user_raw_query=pair.user_raw_query,
                    executable_parts=pair.parts,
                    decisions=pair.decisions,
                )
                results.append((pair, good, bad))
            result = QualityMetricsCalculator.evaluate_m5_verifier_contrast(results)
            metrics.append(result.ratio)
            diagnostics.update(
                m5_undecided_ids=result.undecided_ids,
                m5_missed_bad_ids=result.missed_bad_ids,
                m5_false_alarm_good_ids=result.false_alarm_good_ids,
            )

        return {
            "dataset_path": f"reviewed://{dataset.dataset_id}",
            "dataset_kind": "independently_reviewed",
            "status": "completed",
            "review_ref": dataset.review_ref,
            "knowledge_refs": dataset.knowledge_refs,
            "run_ref": dataset.run_ref,
            "metrics": [m.model_dump(mode="json") for m in metrics],
            "diagnostics": diagnostics,
        }
