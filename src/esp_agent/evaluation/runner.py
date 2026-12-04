"""离线单环节隔离评测运行器（支持外部经审核 JSON/JSONL 基准集与在线 RAG/Agent 端口接入）."""

from __future__ import annotations

import json
from collections.abc import Sequence

from esp_agent.domain.enums import RepairAction
from esp_agent.domain.schemas import SingleTrackSearchResult, VerificationVerdict
from esp_agent.evaluation.dataset_loader import (
    BUILTIN_MECHANISM_SMOKE_URI,
    load_benchmark_dataset,
)
from esp_agent.evaluation.metrics import QualityMetricsCalculator
from esp_agent.evaluation.schemas import MetricRatio, OfflineBenchmarkDataset
from esp_agent.rag import DualTrackRetriever
from esp_agent.understanding import UnderstandingNormalizer
from esp_agent.verification import DraftAndVerifyAgentPort, GenerationVerificationPipeline


class _NullRetrievalStub:
    async def search_single_track(self, **kwargs):  # type: ignore[no-untyped-def]
        raise RuntimeError(
            "当前评测样本未内置检索快照 (std_result/manual_result)，请为 EvaluationRunner 注入真实 KPlusRAGClient"
        )


class _PassSemanticPortStub:
    async def stream_draft_to_buffer(
        self, *, user_raw_query: str, prompt_payload: str
    ) -> tuple[str, list[str]]:
        del user_raw_query, prompt_payload
        raise RuntimeError(
            "当前指标 4 评测样本未提供预采首稿 (first_draft)，请为 EvaluationRunner 注入真实 Agent 执行端口"
        )

    async def run_semantic_review(self, *, verify_payload: str) -> VerificationVerdict:
        del verify_payload
        return VerificationVerdict(passed=True, action=RepairAction.PASS)


class EvaluationRunner:
    """执行方案第五章指标 1~5 离线单环节隔离评测."""

    def __init__(
        self,
        *,
        rag_client: object | None = None,
        agent_port: DraftAndVerifyAgentPort | None = None,
    ) -> None:
        self._normalizer = UnderstandingNormalizer()
        self._retriever = DualTrackRetriever(
            rag_client or _NullRetrievalStub()  # type: ignore[arg-type]
        )
        self._agent_port = agent_port or _PassSemanticPortStub()
        self._verify_pipeline = GenerationVerificationPipeline(
            agent_port=self._agent_port,
        )

    async def run_dataset(
        self,
        dataset: OfflineBenchmarkDataset | str = BUILTIN_MECHANISM_SMOKE_URI,
        *,
        stages: Sequence[str] | None = None,
    ) -> dict[str, object]:
        """运行指定的经审核评测数据集（或默认机制冒烟夹具）并返回指标 1~5 分子/分母报告."""
        loaded = (
            load_benchmark_dataset(dataset)
            if isinstance(dataset, str)
            else dataset
        )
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
            m1_pairs = [
                (
                    s,
                    self._normalizer.decompose_by_rules(
                        query=s.query, gateway_role=s.gateway_role
                    ),
                )
                for s in loaded.m1_samples
            ]
            m1_ratio, m1_failed = QualityMetricsCalculator.evaluate_m1_understanding(m1_pairs)
            metrics_out.append(m1_ratio)
            diagnostics["m1_failed_ids"] = m1_failed

        if "m2_evidence_recall" in target_stages:
            m2_tuples: list[
                tuple[object, SingleTrackSearchResult, SingleTrackSearchResult]
            ] = []
            for rec in loaded.m2_records:
                if rec.std_result is not None and rec.manual_result is not None:
                    std_res, man_res = rec.std_result, rec.manual_result
                else:
                    std_res, man_res = await self._retriever.retrieve_both(rec.sample.part)
                m2_tuples.append((rec.sample, std_res, man_res))
            m2_ratio, m2_failed = QualityMetricsCalculator.evaluate_m2_evidence_recall(
                m2_tuples  # type: ignore[arg-type]
            )
            metrics_out.append(m2_ratio)
            diagnostics["m2_failed_ids"] = m2_failed

        if "m3_evidence_selection" in target_stages:
            m3_pairs = []
            for rec in loaded.m3_records:
                dec = self._retriever.adjudicate_dispatch(
                    part=rec.sample.part,
                    std_result=rec.std_result,
                    manual_result=rec.manual_result,
                )
                m3_pairs.append((rec.sample, dec))
            m3_ratio, m3_failed = QualityMetricsCalculator.evaluate_m3_evidence_selection(m3_pairs)
            metrics_out.append(m3_ratio)
            diagnostics["m3_failed_ids"] = m3_failed

        if "m4_first_draft_pass" in target_stages:
            m4_pairs: list[tuple[object, str | None]] = []
            for rec in loaded.m4_records:
                draft = rec.first_draft
                if draft is None and not rec.sample.is_direct_qa_sample:
                    payload = json.dumps(
                        {
                            "parts": [p.model_dump(mode="json") for p in rec.sample.parts],
                            "retrieval_decisions": [
                                d.model_dump(mode="json") for d in rec.sample.decisions
                            ],
                        },
                        ensure_ascii=False,
                    )
                    draft, _ = await self._agent_port.stream_draft_to_buffer(
                        user_raw_query=rec.sample.user_raw_query,
                        prompt_payload=payload,
                    )
                m4_pairs.append((rec.sample, draft))
            m4_ratio, m4_failed = QualityMetricsCalculator.evaluate_m4_first_draft_pass(
                m4_pairs  # type: ignore[arg-type]
            )
            metrics_out.append(m4_ratio)
            diagnostics["m4_failed_ids"] = m4_failed

        if "m5_verifier_contrast" in target_stages:
            m5_records = []
            for pair in loaded.m5_pairs:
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
            diagnostics["m5_missed_bad_ids"] = m5_diag.missed_bad_ids
            diagnostics["m5_false_alarm_good_ids"] = m5_diag.false_alarm_good_ids

        return {
            "dataset_id": loaded.dataset_id,
            "is_business_audited": loaded.is_business_audited,
            "metrics": [m.model_dump(mode="json") for m in metrics_out],
            "diagnostics": diagnostics,
        }
