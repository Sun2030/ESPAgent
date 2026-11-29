"""AgentScope 2.0 思考标签清洗与耗时审计中间件.

基于 `MiddlewareBase.on_reply` 洋葱模型钩子，确保即便底层内网兼容模型在普通 `TextBlock`
中混入了 `<think>...</think>` 字符串，也能在出链前彻底剥离，修复原仓库 `_strip_think` 正则失效缺陷。
"""

from __future__ import annotations

import time
from collections.abc import AsyncGenerator, Callable
from typing import TYPE_CHECKING

from agentscope.message import Msg, TextBlock
from agentscope.middleware import MiddlewareBase

from esp_agent.utils.text_clean import strip_think_tags

if TYPE_CHECKING:
    from agentscope.agent import Agent


class ThinkTagCleanMiddleware(MiddlewareBase):
    """拦截最终回复消息 `Msg`，清洗残留 `<think>` 片段并记录单次推理耗时."""

    async def on_reply(
        self,
        agent: Agent,
        input_kwargs: dict,
        next_handler: Callable[..., AsyncGenerator],
    ) -> AsyncGenerator:
        start_ts = time.perf_counter()
        async for event_or_msg in next_handler(**input_kwargs):
            if isinstance(event_or_msg, Msg):
                cleaned_blocks = [
                    TextBlock(text=strip_think_tags(block.text))
                    if block.type == "text"
                    else block
                    for block in event_or_msg.content
                ]
                event_or_msg.content = cleaned_blocks
                event_or_msg.metadata["elapsed_ms"] = round(
                    (time.perf_counter() - start_ts) * 1000, 2
                )
            yield event_or_msg
