"""离线评测接口路由骨架（替代旧版 `/evaluate/search`，升级支持单环节隔离评测）."""

from __future__ import annotations

from fastapi import APIRouter, status

from esp_agent.evaluation.schemas import MetricRatio, OfflineEvalTriggerRequest

router = APIRouter(prefix="/evaluate", tags=["evaluation"])


@router.post("/run", status_code=status.HTTP_202_ACCEPTED)
async def trigger_offline_evaluation(req: OfflineEvalTriggerRequest) -> dict[str, object]:
    """接收离线单环节隔离评测任务请求（功能开发阶段接入评测集 Runner 异步落盘中间产物）."""
    placeholder_metrics = [
        MetricRatio(
            metric_code=stage,
            metric_name=stage,
            numerator=0,
            denominator=0,
            note="骨架阶段尚未挂载评测样本集",
        ).model_dump(mode="json")
        for stage in req.stages
    ]
    return {
        "batch_tag": req.batch_tag,
        "dataset_path": req.dataset_path,
        "status": "accepted_skeleton",
        "metrics_preview": placeholder_metrics,
    }
