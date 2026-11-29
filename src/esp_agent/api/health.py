"""PaaS 容器探针路由（兼容现有 `/health/liveness` 与 `/health/readiness`）."""

from __future__ import annotations

from fastapi import APIRouter, Request, Response, status

router = APIRouter(prefix="/health", tags=["health"])


@router.get("/liveness")
async def liveness() -> dict[str, str]:
    """存活探针：确认服务进程事件循环正常响应."""
    return {"status": "alive"}


@router.get("/readiness")
async def readiness(request: Request, response: Response) -> dict[str, str]:
    """就绪探针：核验依赖容器已挂载且 TDSQL 连接池可达."""
    container = getattr(request.app.state, "container", None)
    if container is None:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
        return {"status": "not_ready", "reason": "container_uninitialized"}

    try:
        await container.db.ping()
        return {"status": "ready", "database": "tdsql_ok"}
    except Exception as exc:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
        return {"status": "not_ready", "reason": f"tdsql_unreachable: {type(exc).__name__}"}
