"""双层反馈未解决卡点分诊与线上复盘运行时动态聚合器（对齐方案第三章第 5.3 / 3.6 节与第四章第 4 节）.

设计准则：
1. 用户点【未解决】补充评论智能分诊：
   - 属规则/条件疑问（如“那如果是普通用户怎么弄？”） -> 返回 `continue_qa` 与规范化追问建议，继续在线解答；
   - 属已按标准流程操作仍异常需查后台个案记录（如“按步骤提交后一直没生效/页面报错/按钮置灰”） -> 返回 `cs_handoff` 并展示正式人工客服入口。
2. 轻量化运行时动态聚合（报表快照不落客服在线库）：
   - 按「业务模块 (`topic`) × 故障环节 (`FailureRootCause`)」动态聚合负反馈与抽检不合格项；
   - 提问热度统计将「用户主动输入 (`user_input`)」与「点击推荐题 (`home_card` / `followup_card`)」严格分开计数。
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from esp_agent.domain.enums import (
    FailureRootCause,
    FeedbackScope,
    FeedbackValue,
    TurnSource,
)
from esp_agent.understanding.normalizer import _has_interrogative

_CASE_ANOMALY_CUES: tuple[str, ...] = (
    "按步骤",
    "照着操作",
    "还是没生效",
    "一直没生效",
    "一直审批中",
    "报错",
    "失败",
    "系统异常",
    "置灰",
    "点不了",
    "查不到",
    "没收到验证码",
    "没收到邮件",
    "转人工",
)

_CASE_REASON_CODES: frozenset[str] = frozenset(
    {
        "operated_still_failed",
        "system_error",
        "need_human_check",
        "page_anomaly",
    }
)


@dataclass(slots=True)
class FeedbackTriageDecision:
    """【未解决】评价提交后的下一步服务引导裁定."""

    next_action: Literal["none", "continue_qa", "cs_handoff"]
    cs_handoff_guide: str | None = None
    suggested_followup_query: str | None = None


class FeedbackTriageService:
    """根据用户反馈层级、结果与补充卡点决定后续分流动作."""

    def triage(
        self,
        *,
        scope: FeedbackScope,
        feedback_value: FeedbackValue,
        raw_comment: str | None,
        reason_codes: Sequence[str],
        cs_handoff_guide: str,
    ) -> FeedbackTriageDecision:
        if scope != FeedbackScope.ISSUE or feedback_value != FeedbackValue.UNRESOLVED:
            return FeedbackTriageDecision(next_action="none")

        comment = (raw_comment or "").strip()
        reasons = {r.strip().lower() for r in reason_codes if r.strip()}

        # 1. 明确标记了个案异常原因码，或描述已按流程操作仍失败/报错 -> 展示人工客服入口查个案
        if reasons & _CASE_REASON_CODES or any(cue in comment for cue in _CASE_ANOMALY_CUES):
            return FeedbackTriageDecision(
                next_action="cs_handoff",
                cs_handoff_guide=cs_handoff_guide,
            )

        # 2. 用户在补充说明里提出了新的规则/条件疑问（含疑问词且非系统报错） -> 引导继续在线解答
        if comment and _has_interrogative(comment):
            return FeedbackTriageDecision(
                next_action="continue_qa",
                suggested_followup_query=comment,
            )

        # 3. 未填写具体规则追问，默认提供人工客服兜底核实渠道
        return FeedbackTriageDecision(
            next_action="cs_handoff",
            cs_handoff_guide=cs_handoff_guide,
        )


@dataclass(slots=True)
class TurnTrafficSample:
    """用于运行时动态热度与复盘聚合的轻量轮次摘要."""

    turn_id: int
    topic: str
    source: TurnSource
    root_cause: FailureRootCause | None = None
    has_negative_feedback: bool = False


class FeedbackReviewAggregator:
    """运行时动态聚合器（按业务模块×故障环节统计，且将主动输入与推荐点击分开计数）."""

    def aggregate(self, samples: Sequence[TurnTrafficSample]) -> dict[str, object]:
        # 1. 提问热度分开计数：主动输入 vs 点击推荐题
        active_input_by_topic: Counter[str] = Counter()
        card_click_by_topic: Counter[str] = Counter()

        # 2. 业务模块 × 故障环节 矩阵（优先暴露影响面最大的短板）
        module_stage_matrix: dict[str, Counter[str]] = defaultdict(Counter)
        negative_feedback_turn_ids: list[int] = []

        for item in samples:
            if item.source == TurnSource.USER_INPUT:
                active_input_by_topic[item.topic] += 1
            else:
                card_click_by_topic[item.topic] += 1

            if item.root_cause is not None:
                module_stage_matrix[item.topic][item.root_cause.value] += 1

            if item.has_negative_feedback:
                negative_feedback_turn_ids.append(item.turn_id)

        ranked_hotspots = sorted(
            (
                {
                    "topic": topic,
                    "root_cause": stage,
                    "failed_count": count,
                }
                for topic, counter in module_stage_matrix.items()
                for stage, count in counter.items()
            ),
            key=lambda x: (-int(x["failed_count"]), str(x["topic"])),  # type: ignore[arg-type]
        )

        return {
            "question_heat_by_source": {
                "user_active_input": dict(active_input_by_topic),
                "recommendation_card_click": dict(card_click_by_topic),
            },
            "module_x_root_cause": {
                topic: dict(counter) for topic, counter in module_stage_matrix.items()
            },
            "top_impact_hotspots": ranked_hotspots,
            "negative_feedback_turn_ids": negative_feedback_turn_ids,
        }
