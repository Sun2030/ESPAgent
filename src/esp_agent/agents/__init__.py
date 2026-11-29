"""AgentScope 2.0 核心智能体层导出（PEP 562 按需惰性导入，保持子模块解耦）."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .model_factory import InternalModelFactory
    from .orchestrator import CustomerServiceOrchestrator
    from .registry import AgentFactory

__all__ = [
    "AgentFactory",
    "CustomerServiceOrchestrator",
    "InternalModelFactory",
]


def __getattr__(name: str) -> Any:
    if name == "InternalModelFactory":
        from .model_factory import InternalModelFactory

        return InternalModelFactory
    if name == "CustomerServiceOrchestrator":
        from .orchestrator import CustomerServiceOrchestrator

        return CustomerServiceOrchestrator
    if name == "AgentFactory":
        from .registry import AgentFactory

        return AgentFactory
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
