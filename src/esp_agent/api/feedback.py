"""双层评价（轮次有用/无用 + 事项已解决/未解决）提交与未解决卡点智能分诊路由."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, status

from esp_agent.api.deps import ServiceContainer, get_container
from esp_agent.domain.exceptions import SessionPermissionError
from esp_agent.domain.schemas import FeedbackSubmitRequest, FeedbackSubmitResponse
from esp_agent.ops import FeedbackTriageService

router = APIRouter(prefix="/agent/feedback", tags=["feedback"])
_triage_service = FeedbackTriageService()


@router.post("", response_model=FeedbackSubmitResponse)
async def submit_feedback(
    req: FeedbackSubmitRequest,
    container: ServiceContainer = Depends(get_container),
) -> FeedbackSubmitResponse:
    """只追加记录轮次或事项评价；点【未解决】时区分规则追问继续解答与个案异常转人工."""
    try:
        record = await container.ops_repo.append_feedback(req)
    except (SessionPermissionError, PermissionError) as exc:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc
    except KeyError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc

    decision = _triage_service.triage(
        scope=req.scope,
        feedback_value=req.feedback_value,
        raw_comment=req.raw_comment,
        reason_codes=req.reason_codes,
        cs_handoff_guide=container.settings.cs_handoff_guide,
    )
    return FeedbackSubmitResponse(
        feedback_id=record.id,
        version_no=record.version_no,
        next_action=decision.next_action,
        suggested_followup_query=decision.suggested_followup_query,
        cs_handoff_guide=decision.cs_handoff_guide,
        recorded_at=record.created_at,
    )
