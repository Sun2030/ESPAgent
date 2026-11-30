"""首页通用推荐题拉取、曝光归因与运营题卡上下架管控路由（对齐方案第三章第 1 节、第四章第 2 节）."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, status

from esp_agent.api.deps import ServiceContainer, get_container
from esp_agent.domain.enums import CardStatus, ImpressionSurface
from esp_agent.domain.exceptions import (
    CardPublishGateError,
    OptimisticLockConflictError,
    SessionPermissionError,
)
from esp_agent.domain.schemas import (
    CardCreateRequest,
    CardResponse,
    CardStatusUpdateRequest,
    HomeRecommendationRequest,
    RecommendedItem,
)
from esp_agent.ops import RecommendationFilterEngine

router = APIRouter(prefix="/agent/recommendations", tags=["recommendations"])
_filter_engine = RecommendationFilterEngine()


@router.post("/home", response_model=list[RecommendedItem])
async def fetch_home_recommendations(
    req: HomeRecommendationRequest,
    container: ServiceContainer = Depends(get_container),
) -> list[RecommendedItem]:
    """拉取首页已上架且与当前角色兼容的通用推荐题，幂等登记 `t_agent_impression`."""
    try:
        session_pk = await container.ops_repo.ensure_session(
            user_id=req.user_id,
            cornum=req.cornum,
            session_key=req.session_id,
            user_role=req.user_role,
        )
    except SessionPermissionError as exc:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc

    raw_cards = await container.ops_repo.fetch_home_cards(limit=max(req.limit * 3, 12))
    compatible_cards = _filter_engine.filter_home_cards(
        raw_cards,
        user_role=req.user_role,
        limit=req.limit,
    )
    if not compatible_cards:
        return []

    return await container.ops_repo.record_impressions(
        session_pk=session_pk,
        turn_id=None,
        surface=ImpressionSurface.HOME,
        request_token=req.request_token,
        items=[
            (int(getattr(c, "id")), str(getattr(c, "display_question")), None)
            for c in compatible_cards
        ],
    )


@router.post("/cards", response_model=CardResponse, status_code=status.HTTP_201_CREATED)
async def create_recommendation_card(
    req: CardCreateRequest,
    container: ServiceContainer = Depends(get_container),
) -> CardResponse:
    """登记候选推荐题卡（初始状态为 `candidate`）."""
    card = await container.ops_repo.create_card(req)
    return CardResponse(
        id=card.id,
        display_question=card.display_question,
        topic=card.topic,
        status=CardStatus(card.status),
        enable_home=bool(card.enable_home),
        enable_followup=bool(card.enable_followup),
        priority=card.priority,
        rev=card.rev,
    )


@router.patch("/cards/{card_id}/status", response_model=CardResponse)
async def update_recommendation_card_status(
    card_id: int,
    req: CardStatusUpdateRequest,
    container: ServiceContainer = Depends(get_container),
) -> CardResponse:
    """流转题卡状态（上架前强制校验三问法复测记录与知识依据；异常可随时置为 `paused`）."""
    try:
        card = await container.ops_repo.update_card_status_with_optimistic_lock(
            card_id=card_id,
            req=req,
        )
    except KeyError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except CardPublishGateError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)
        ) from exc
    except OptimisticLockConflictError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc

    return CardResponse(
        id=card.id,
        display_question=card.display_question,
        topic=card.topic,
        status=CardStatus(card.status),
        enable_home=bool(card.enable_home),
        enable_followup=bool(card.enable_followup),
        priority=card.priority,
        rev=card.rev,
    )
