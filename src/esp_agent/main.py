"""商务卡智能客服一期服务启动入口 (`esp_agent.main:app`).

采用 FastAPI Lifespan 管理外部连接池（TDSQL、KPlus HTTP Client），
确保模块在测试与静态检查 import 时零网络、零数据库副作用。
"""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI

from esp_agent import __version__
from esp_agent.api import api_router
from esp_agent.api.deps import ServiceContainer
from esp_agent.config import Settings, get_settings


def create_esp_app(
    *,
    settings: Settings | None = None,
    init_container_on_startup: bool = True,
) -> FastAPI:
    """构建 FastAPI 应用实例."""

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        if init_container_on_startup and getattr(application.state, "container", None) is None:
            cfg = settings or get_settings()
            logging.basicConfig(
                level=getattr(logging, cfg.log_level.upper(), logging.INFO),
                format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
            )
            application.state.container = ServiceContainer.build(cfg)
        try:
            yield
        finally:
            existing: ServiceContainer | None = getattr(application.state, "container", None)
            if existing is not None:
                await existing.aclose()
                application.state.container = None

    application = FastAPI(
        title="ESPAgent Service (Phase-1 MVP)",
        description="商务卡企业服务平台智能客服一期 MVP（基于 AgentScope 2.0 + FastAPI + TDSQL）",
        version=__version__,
        lifespan=lifespan,
    )
    application.include_router(api_router)
    return application


app = create_esp_app()


if __name__ == "__main__":
    cfg = get_settings()
    uvicorn.run(
        "esp_agent.main:app",
        host=cfg.host,
        port=cfg.port,
        reload=cfg.app_env == "dev",
    )
