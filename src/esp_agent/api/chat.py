"""核心多轮对话路由（对齐方案第四章第 1 节：复用 `/agent/chat/stream`、`/agent/chat`、`/agent/chat/reset`）."""

from __future__ import annotations

from collections.abc import AsyncGenerator

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.responses import StreamingResponse

from esp_agent.api.deps import ServiceContainer, get_container
from esp_agent.db.repositories import SessionPermissionError
from esp_agent.domain.schemas import ChatRequest, ChatSyncResponse, SessionResetRequest

router = APIRouter(prefix="/agent/chat", tags=["chat"])


@router.post("/stream")
async def chat_stream_endpoint(
    req: ChatRequest,
    container: ServiceContainer = Depends(get_container),
) -> StreamingResponse:
    """SSE 主对话入口：实时推送阶段进度 + 服务端缓冲校验落库后整轮下发正式正文."""

    async def _event_generator() -> AsyncGenerator[str, None]:
        async for frame in container.orchestrator.stream_turn(req):
            yield frame.encode()

    return StreamingResponse(
        _event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.post("", response_model=ChatSyncResponse)
async def chat_sync_endpoint(
    req: ChatRequest,
    container: ServiceContainer = Depends(get_container),
) -> ChatSyncResponse:
    """同步多轮对话入口."""
    try:
        return await container.orchestrator.execute_sync(req)
    except RuntimeError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc


@router.post("/reset")
async def chat_reset_endpoint(
    req: SessionResetRequest,
    container: ServiceContainer = Depends(get_container),
) -> dict[str, object]:
    """清空/重置会话状态入口."""
    try:
        reset_ok = await container.turn_repo.reset_session(
            user_id=req.user_id,
            cornum=req.cornum,
            session_key=req.session_id,
        )
        return {"session_id": req.session_id, "reset": reset_ok}
    except SessionPermissionError as exc:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc
