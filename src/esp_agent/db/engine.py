"""TDSQL 异步数据库引擎与短事务会话管理.

架构红线（对齐方案第四章第 3 节）：
1. 严禁在模块 import 时建立数据库连接或因连接失败直接 `exit(1)`。
2. 严禁使用 SQLite；仅允许 TDSQL (MySQL 异步驱动 `mysql+asyncmy://` 或 `mysql+aiomysql://`)。
3. 外部调用出事务：RAG 检索与大模型推理必须置于 `transaction()` 块之外，仅在受理落库、状态推进、原子发布时开启毫秒级短事务。
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from contextvars import ContextVar

from sqlalchemy import text
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from esp_agent.config import Settings


class TDSQLDatabaseManager:
    """TDSQL 连接池与短事务生命周期管理器."""

    def __init__(self, settings: Settings) -> None:
        dsn = settings.db_dsn.get_secret_value()
        if "sqlite" in dsn.lower():
            raise ValueError("TDSQLDatabaseManager 严禁使用 SQLite 连接串")
        if dsn.startswith("mysql+pymysql://"):
            # 若环境变量沿用旧版同步前缀，自动平滑转换为 asyncmy 异步驱动前缀
            dsn = dsn.replace("mysql+pymysql://", "mysql+asyncmy://", 1)

        self._active: ContextVar[AsyncSession | None] = ContextVar("turn_write_session", default=None)
        self._engine: AsyncEngine = create_async_engine(
            dsn,
            echo=settings.db_echo_sql,
            pool_size=settings.db_pool_size,
            max_overflow=settings.db_max_overflow,
            pool_recycle=settings.db_pool_recycle_seconds,
            pool_pre_ping=True,
        )
        self._session_factory: async_sessionmaker[AsyncSession] = async_sessionmaker(
            bind=self._engine,
            class_=AsyncSession,
            expire_on_commit=False,
            autoflush=False,
        )

    @property
    def engine(self) -> AsyncEngine:
        return self._engine

    @asynccontextmanager
    async def session(self) -> AsyncIterator[AsyncSession]:
        """提供只读查询会话上下文."""
        active = self._active.get()
        if active is not None:
            yield active
            return
        async with self._session_factory() as db_session:
            yield db_session

    @asynccontextmanager
    async def transaction(self) -> AsyncIterator[AsyncSession]:
        """提供自动提交/回滚的短事务上下文（切勿在块内发起 LLM 或 RAG 网络请求）."""
        active = self._active.get()
        if active is not None:
            yield active
            return
        async with self._session_factory() as db_session:
            async with db_session.begin():
                token = self._active.set(db_session)
                try:
                    yield db_session
                finally:
                    self._active.reset(token)

    async def ping(self) -> bool:
        """用于 `/health/readiness` 探针检测 TDSQL 连通性."""
        async with self._engine.connect() as conn:
            await conn.execute(text("SELECT 1"))
        return True

    async def close(self) -> None:
        """应用优雅停机时释放连接池."""
        await self._engine.dispose()
