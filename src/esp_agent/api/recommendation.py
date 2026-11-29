"""首页通用推荐题拉取与曝光归因路由骨架（对齐方案第三章第 1 节、第四章第 2 节）."""

from __future__ import annotations

from datetime import UTC, datetime

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import select

from esp_agent.api.deps import ServiceContainer, get_container
from esp_agent.db.models import AgentSessionORM
from esp_agent.domain.enums import ImpressionSurface
from esp_agent.domain.schemas import HomeRecommendationRequest, RecommendedItem

router = APIRouter(prefix="/agent/recommendations", tags=["recommendations"])


@router.post("/home", response_model=list[RecommendedItem])
async def fetch_home_recommendations(
    req: HomeRecommendationRequest,
    container: ServiceContainer = Depends(get_container),
) -> list[RecommendedItem]:
    """拉取首页已上架通用推荐题并幂等记录 `t_agent_impression`."""
    now = datetime.now(UTC).replace(tzinfo=None)
    async with container.db.transaction() as tx:
        sess = (
            await tx.execute(
                select(AgentSessionORM).where(AgentSessionORM.session_key == req.session_id)
            )
        ).scalar_one_or_none()
        if sess is None:
            sess = AgentSessionORM(
                id=container.id_gen.next_id(),
                session_key=req.session_id,
                user_id=req.user_id,
                cornum=req.cornum,
                user_role=req.user_role.value,
                title="",
                status="active",
                created_at=now,
                updated_at=now,
            )
            tx.add(sess)
            await tx.flush()
        elif sess.user_id != req.user_id:
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="无权访问该会话")
        session_pk = sess.id

    cards = await container.ops_repo.fetch_home_cards(limit=req.limit)
    if not cards:
        return []

    return await container.ops_repo.record_impressions(
        session_pk=session_pk,
        turn_id=None,
        surface=ImpressionSurface.HOME,
        request_token=req.request_token,
        items=[(card.id, card.display_question, None) for card in cards],
    )
