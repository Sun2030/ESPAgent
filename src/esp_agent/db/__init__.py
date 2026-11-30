"""数据库模块统一导出（PEP 562 按需惰性导入，避免纯领域/接口测试期强耦合 ORM 驱动）."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .engine import TDSQLDatabaseManager
    from .models import (
        AgentCardORM,
        AgentFeedbackORM,
        AgentImpressionORM,
        AgentIssueORM,
        AgentMessageORM,
        AgentPartORM,
        AgentSearchORM,
        AgentSessionORM,
        AgentTurnORM,
        BaseORM,
    )

__all__ = [
    "AgentCardORM",
    "AgentFeedbackORM",
    "AgentImpressionORM",
    "AgentIssueORM",
    "AgentMessageORM",
    "AgentPartORM",
    "AgentSearchORM",
    "AgentSessionORM",
    "AgentTurnORM",
    "BaseORM",
    "TDSQLDatabaseManager",
]


def __getattr__(name: str) -> Any:
    if name == "TDSQLDatabaseManager":
        from .engine import TDSQLDatabaseManager

        return TDSQLDatabaseManager
    if name in __all__:
        from . import models

        return getattr(models, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
