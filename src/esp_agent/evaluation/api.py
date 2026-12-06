"""独立标注批次的离线评测入口。"""

from __future__ import annotations

import logging

from fastapi import APIRouter, HTTPException, Request
from pydantic import ValidationError
from starlette.concurrency import run_in_threadpool

from esp_agent.evaluation.historical_questions import HISTORICAL_DATASET, LEGACY_DATASET_ALIAS
from esp_agent.evaluation.runner import EvaluationRunner, historical_report
from esp_agent.evaluation.schemas import OfflineEvalTriggerRequest, ReviewedEvaluationDataset
from esp_agent.verification import AgentScopeExecutionAdapter

router = APIRouter(prefix="/evaluate", tags=["evaluation"])
logger = logging.getLogger(__name__)


@router.post("/run")
async def trigger_offline_evaluation(
    req: OfflineEvalTriggerRequest, request: Request
) -> dict[str, object]:
    if req.dataset_path in (HISTORICAL_DATASET, LEGACY_DATASET_ALIAS):
        return {"batch_tag": req.batch_tag, **historical_report()}
    if not req.dataset_path.startswith("reviewed://"):
        raise HTTPException(status_code=404, detail="未注册的评测数据集")

    from esp_agent.api.deps import get_container

    container = get_container(request)
    batch_file = container.settings.reviewed_evaluation_file
    if batch_file is None:
        raise HTTPException(status_code=404, detail="尚未配置独立标注的评测批次")
    try:
        dataset = await run_in_threadpool(
            lambda: ReviewedEvaluationDataset.model_validate_json(batch_file.read_bytes())
        )
    except (OSError, ValidationError) as exc:
        logger.warning("独立标注评测批次不可读取或格式无效 (%s)", type(exc).__name__)
        raise HTTPException(status_code=503, detail="已配置的评测批次暂不可用") from exc
    if req.dataset_path != f"reviewed://{dataset.dataset_id}":
        raise HTTPException(status_code=404, detail="未注册的评测数据集")

    reviewer = (
        AgentScopeExecutionAdapter(container.agent_factory) if container.agent_factory else None
    )
    runner = EvaluationRunner(reviewer, retriever=container.dual_retriever)
    return {"batch_tag": req.batch_tag, **await runner.run_reviewed(dataset, req.stages)}
