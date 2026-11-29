"""AgentScope 2.0 服务端缓冲流式生成同步规则预检中间件（对齐方案第三章第 4 节）.

模型流式输出先进入服务端缓冲区（绝不逐字/逐句直推给前端），
流式消费完毕后立即调用确定性规则引擎 `evaluate_draft_rules` 并将诊断结果写入
`Msg.metadata["precheck_violations"]`，供完稿分层校验器零延迟裁定。
"""

from __future__ import annotations

from collections.abc import AsyncGenerator, Callable
from typing import TYPE_CHECKING

from agentscope.event import TextBlockDeltaEvent
from agentscope.message import Msg
from agentscope.middleware import MiddlewareBase

from .precheck_rules import evaluate_draft_rules

if TYPE_CHECKING:
    from agentscope.agent import Agent


class BufferedDraftPrecheckMiddleware(MiddlewareBase):
    """服务端缓冲流式生成同步规则预检中间件."""

    def __init__(self, *, user_raw_query: str = "", target_object: str = "") -> None:
        super().__init__()
        self._user_raw_query = user_raw_query
        self._target_object = target_object

    async def on_reply(
        self,
        agent: Agent,
        input_kwargs: dict,
        next_handler: Callable[..., AsyncGenerator],
    ) -> AsyncGenerator:
        buffer_chunks: list[str] = []
        async for event_or_msg in next_handler(**input_kwargs):
            if isinstance(event_or_msg, TextBlockDeltaEvent):
                if isinstance(event_or_msg.delta, str):
                    buffer_chunks.append(event_or_msg.delta)
            elif isinstance(event_or_msg, Msg):
                full_text = event_or_msg.get_text_content() or "".join(buffer_chunks)
                event_or_msg.metadata["precheck_violations"] = evaluate_draft_rules(
                    full_text,
                    user_raw_query=self._user_raw_query,
                    target_object=self._target_object,
                )
            yield event_or_msg
