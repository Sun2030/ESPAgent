"""SSE 阶段进度保活与整轮缓冲发布协议（对齐方案第三章第 4 节、第四章第 1 节）.

对现有 `/agent/chat/stream` 流式通道的核心改造：
- 保留 `text/event-stream` 长连接协议与 `session_id` / `message` / `end` / `error` 核心事件兼容。
- 取消原有的“模型吐字即直推前端”逻辑，改为：
  1. 受理后立即推送 `session_id` 与真实处理阶段进度事件 `progress`（消除等待期白屏焦虑）；
  2. 待服务端完成「标准问答直出核对」或「缓冲流式生成 + 分层校验」并完成 TDSQL 原子落库后，
     一次性发出正式 `message` 正文、可选 `recommendations` 答后追问推荐及 `end` 结束事件。
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Literal

from esp_agent.domain.enums import ReplyKind, TurnState
from esp_agent.domain.schemas import RecommendedItem

SSEEventType = Literal[
    "session_id",
    "progress",
    "message",
    "recommendations",
    "end",
    "error",
]


@dataclass(slots=True)
class SSEFrame:
    """单个标准 SSE 数据帧."""

    event: SSEEventType
    data: dict[str, Any]

    def encode(self) -> str:
        payload = json.dumps(self.data, ensure_ascii=False)
        return f"event: {self.event}\ndata: {payload}\n\n"


def make_session_frame(*, session_id: str, turn_id: int, replayed: bool = False) -> SSEFrame:
    return SSEFrame(
        event="session_id",
        data={"session_id": session_id, "turn_id": turn_id, "replayed": replayed},
    )


def make_progress_frame(*, state: TurnState, display_text: str) -> SSEFrame:
    return SSEFrame(
        event="progress",
        data={"state": state.value, "message": display_text},
    )


def make_message_frame(
    *,
    turn_id: int,
    reply_kind: ReplyKind,
    content: str,
    issue_ids: list[int] | None = None,
) -> SSEFrame:
    return SSEFrame(
        event="message",
        data={
            "turn_id": turn_id,
            "reply_kind": reply_kind.value,
            "content": content,
            "issue_ids": issue_ids or [],
        },
    )


def make_recommendations_frame(*, items: list[RecommendedItem]) -> SSEFrame:
    return SSEFrame(
        event="recommendations",
        data={"items": [item.model_dump(mode="json") for item in items]},
    )


def make_end_frame(*, session_id: str, turn_id: int, state: TurnState) -> SSEFrame:
    return SSEFrame(
        event="end",
        data={"session_id": session_id, "turn_id": turn_id, "state": state.value},
    )


def make_error_frame(*, code: str, message: str, turn_id: int | None = None) -> SSEFrame:
    return SSEFrame(
        event="error",
        data={"code": code, "message": message, "turn_id": turn_id},
    )
