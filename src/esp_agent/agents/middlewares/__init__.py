"""AgentScope 2.0 自定义中间件与确定性预检规则导出."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from .precheck_rules import evaluate_draft_rules

if TYPE_CHECKING:
    from .draft_precheck import BufferedDraftPrecheckMiddleware
    from .think_strip import ThinkTagCleanMiddleware

__all__ = [
    "BufferedDraftPrecheckMiddleware",
    "ThinkTagCleanMiddleware",
    "evaluate_draft_rules",
]


def __getattr__(name: str) -> Any:
    if name == "BufferedDraftPrecheckMiddleware":
        from .draft_precheck import BufferedDraftPrecheckMiddleware

        return BufferedDraftPrecheckMiddleware
    if name == "ThinkTagCleanMiddleware":
        from .think_strip import ThinkTagCleanMiddleware

        return ThinkTagCleanMiddleware
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
