"""SSE 缓冲发布协议帧与 8 项核心指标口径单元测试."""

from __future__ import annotations

import json
import unittest

from esp_agent.domain.enums import FailureRootCause, ReplyKind, TurnState
from esp_agent.evaluation import QualityMetricsCalculator
from esp_agent.sse import (
    make_end_frame,
    make_message_frame,
    make_progress_frame,
    make_session_frame,
)


class SSEAndMetricsTest(unittest.TestCase):
    """验证 SSE 阶段进度/整轮发布协议格式及质量度量零分母边界."""

    def test_sse_frame_encoding(self) -> None:
        s_frame = make_session_frame(session_id="sess_abc", turn_id=42).encode()
        self.assertTrue(s_frame.startswith("event: session_id\ndata: "))
        self.assertTrue(s_frame.endswith("\n\n"))

        p_frame = make_progress_frame(
            state=TurnState.RETRIEVING,
            display_text="正在查找相关操作说明...",
        )
        encoded = p_frame.encode()
        payload = json.loads(encoded.splitlines()[1].removeprefix("data: "))
        self.assertEqual(payload["state"], "retrieving")

        m_frame = make_message_frame(
            turn_id=42,
            reply_kind=ReplyKind.DIRECT_QA,
            content="个人承债商务卡支持调整临时额度。",
            issue_ids=[99],
        )
        self.assertIn("direct_qa", m_frame.encode())

        e_frame = make_end_frame(
            session_id="sess_abc",
            turn_id=42,
            state=TurnState.PUBLISHED,
        )
        self.assertIn("published", e_frame.encode())

    def test_metrics_zero_denominator_and_root_cause_distribution(self) -> None:
        """验证分母为 0 时记为“无适用样本”，非零时同时保留分子分母与旁注."""
        zero_metric = QualityMetricsCalculator.compute_issue_resolution_rate(
            resolved_issues=0,
            evaluated_issues=0,
            total_eligible_issues=12,
        )
        self.assertEqual(zero_metric.status, "无适用样本")
        self.assertIsNone(zero_metric.rate)
        self.assertIn("0 / 12", zero_metric.note or "")

        dist = QualityMetricsCalculator.compute_failure_root_cause_distribution(
            root_causes_of_failed_turns=[
                FailureRootCause.RETRIEVAL_SELECTION,
                FailureRootCause.RETRIEVAL_SELECTION,
                FailureRootCause.GENERATION_VERIFICATION,
            ],
            total_sampled_turns=50,
        )
        self.assertEqual(dist.total_failed_turns, 3)
        sel_ratio = dist.breakdown[FailureRootCause.RETRIEVAL_SELECTION]
        self.assertEqual(sel_ratio.numerator, 2)
        self.assertEqual(sel_ratio.denominator, 3)
        self.assertAlmostEqual(sel_ratio.rate or 0.0, 0.6667, places=4)


if __name__ == "__main__":
    unittest.main()
