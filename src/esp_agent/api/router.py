"""一期对外 HTTP 路由统一聚合（精简聚焦一期核心边界，不引入 Text-to-SQL 模块）."""

from __future__ import annotations

from fastapi import APIRouter

from esp_agent.api.chat import router as chat_router
from esp_agent.api.feedback import router as feedback_router
from esp_agent.api.health import router as health_router
from esp_agent.api.recommendation import router as recommendation_router
from esp_agent.evaluation.api import router as evaluation_router

api_router = APIRouter()
api_router.include_router(health_router)
api_router.include_router(chat_router)
api_router.include_router(recommendation_router)
api_router.include_router(feedback_router)
api_router.include_router(evaluation_router)
