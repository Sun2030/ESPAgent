"""持久层仓储统一导出（异常类直接来自领域层，仓储类按需惰性加载）."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from esp_agent.domain.exceptions import (
    OptimisticLockConflictError,
    RequestIdempotencyConflictError,
    SessionPermissionError,
    StaleWorkerTokenError,
)
from esp_agent.domain.schemas import TurnIntakeOutcome

if TYPE_CHECKING:
    from .issue_repo import IssueRepository
    from .ops_repo import OpsRepository
    from .trace_repo import TraceRepository
    from .turn_repo import TurnRepository

__all__ = [
    "IssueRepository",
    "OpsRepository",
    "OptimisticLockConflictError",
    "RequestIdempotencyConflictError",
    "SessionPermissionError",
    "StaleWorkerTokenError",
    "TraceRepository",
    "TurnIntakeOutcome",
    "TurnRepository",
]


def __getattr__(name: str) -> Any:
    if name == "IssueRepository":
        from .issue_repo import IssueRepository

        return IssueRepository
    if name == "OpsRepository":
        from .ops_repo import OpsRepository

        return OpsRepository
    if name == "TraceRepository":
        from .trace_repo import TraceRepository

        return TraceRepository
    if name == "TurnRepository":
        from .turn_repo import TurnRepository

        return TurnRepository
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
