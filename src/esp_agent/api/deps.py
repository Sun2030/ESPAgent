"""应用依赖注入容器（集中管理 TDSQL、KPlus RAG、AgentScope 工厂与仓储生命周期）.

彻底消除原仓库在模块 import 期初始化全局单例及连接失败 `exit(1)` 的隐患。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from fastapi import HTTPException, Request, status

from esp_agent.config import Settings
from esp_agent.utils.snowflake import SnowflakeGenerator

if TYPE_CHECKING:
    from esp_agent.agents import AgentFactory, CustomerServiceOrchestrator, InternalModelFactory
    from esp_agent.db import TDSQLDatabaseManager
    from esp_agent.db.repositories import (
        IssueRepository,
        OpsRepository,
        TraceRepository,
        TurnRepository,
    )
    from esp_agent.rag import DualTrackRetriever, KPlusRAGClient


@dataclass
class ServiceContainer:
    """进程级服务依赖容器（在 FastAPI Lifespan 启动时构建、停机时优雅释放）."""

    settings: Settings
    id_gen: SnowflakeGenerator
    db: TDSQLDatabaseManager | Any
    rag_client: KPlusRAGClient | Any
    dual_retriever: DualTrackRetriever | Any
    model_factory: InternalModelFactory | Any
    agent_factory: AgentFactory | Any
    turn_repo: TurnRepository | Any
    issue_repo: IssueRepository | Any
    trace_repo: TraceRepository | Any
    ops_repo: OpsRepository | Any
    orchestrator: CustomerServiceOrchestrator | Any

    @classmethod
    def build(cls, settings: Settings) -> ServiceContainer:
        from esp_agent.agents import AgentFactory, CustomerServiceOrchestrator, InternalModelFactory
        from esp_agent.db import TDSQLDatabaseManager
        from esp_agent.db.repositories import (
            IssueRepository,
            OpsRepository,
            TraceRepository,
            TurnRepository,
        )
        from esp_agent.rag import DualTrackRetriever, KPlusRAGClient

        id_gen = SnowflakeGenerator(
            datacenter_id=settings.snowflake_datacenter_id,
            worker_id=settings.snowflake_worker_id,
        )
        db = TDSQLDatabaseManager(settings)
        rag_client = KPlusRAGClient(settings)
        dual_retriever = DualTrackRetriever(rag_client)
        model_factory = InternalModelFactory(settings)
        agent_factory = AgentFactory(model_factory=model_factory, rag_client=rag_client)

        turn_repo = TurnRepository(db=db, id_gen=id_gen, lease_seconds=settings.turn_lease_seconds)
        issue_repo = IssueRepository(db=db, id_gen=id_gen)
        trace_repo = TraceRepository(db=db, id_gen=id_gen)
        ops_repo = OpsRepository(db=db, id_gen=id_gen)

        orchestrator = CustomerServiceOrchestrator(
            settings=settings,
            agent_factory=agent_factory,
            dual_retriever=dual_retriever,
            turn_repo=turn_repo,
            issue_repo=issue_repo,
            trace_repo=trace_repo,
            ops_repo=ops_repo,
        )
        return cls(
            settings=settings,
            id_gen=id_gen,
            db=db,
            rag_client=rag_client,
            dual_retriever=dual_retriever,
            model_factory=model_factory,
            agent_factory=agent_factory,
            turn_repo=turn_repo,
            issue_repo=issue_repo,
            trace_repo=trace_repo,
            ops_repo=ops_repo,
            orchestrator=orchestrator,
        )

    async def aclose(self) -> None:
        if self.rag_client is not None and hasattr(self.rag_client, "close"):
            await self.rag_client.close()
        if self.db is not None and hasattr(self.db, "close"):
            await self.db.close()


def get_container(request: Request) -> ServiceContainer:
    """FastAPI 路由依赖获取函数."""
    container: ServiceContainer | None = getattr(request.app.state, "container", None)
    if container is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="ServiceContainer 尚未完成初始化",
        )
    return container
