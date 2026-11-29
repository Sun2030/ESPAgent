"""双层评价（轮次有用/无用 + 事项已解决/未解决）提交路由骨架."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, status

from esp_agent.api.deps import ServiceContainer, get_container
from esp_agent.domain.enums import FeedbackScope, FeedbackValue
from esp_agent.domain.schemas import FeedbackSubmitRequest, FeedbackSubmitResponse

router = APIRouter(prefix="/agent/feedback", tags=["feedback"])


@router.post("", response_model=FeedbackSubmitResponse)
async def submit_feedback(
    req: FeedbackSubmitRequest,
    container: ServiceContainer = Depends(get_container),
) -> FeedbackSubmitResponse:
    """只追加记录轮次或咨询事项评价；若标记【未解决】同步返回人工客服核实入口引导."""
    try:
        record = await container.ops_repo.append_feedback(req)
    except PermissionError as exc:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc

    handoff_guide = (
        container.settings.cs_handoff_guide
        if req.scope == FeedbackScope.ISSUE and req.feedback_value == FeedbackValue.UNRESOLVED
        else None
    )
    return FeedbackSubmitResponse(
        feedback_id=record.id,
        version_no=record.version_no,
        cs_handoff_guide=handoff_guide,
        recorded_at=record.created_at,
    )
