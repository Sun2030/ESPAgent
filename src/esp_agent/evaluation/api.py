"""离线单环节隔离评测路由（支持直接执行内置 17 组实测问答黄金基准集）."""

from __future__ import annotations

from fastapi import APIRouter, status

from esp_agent.evaluation.runner import EvaluationRunner
from esp_agent.evaluation.schemas import OfflineEvalTriggerRequest

router = APIRouter(prefix="/evaluate", tags=["evaluation"])
_runner = EvaluationRunner()


@router.post("/run", status_code=status.HTTP_200_OK)
async def trigger_offline_evaluation(req: OfflineEvalTriggerRequest) -> dict[str, object]:
    """执行离线单环节隔离评测（指标 1~5），返回分子/分母双显指标报告与失败诊断列表."""
    report = await _runner.run_golden_17_suite(stages=req.stages)
    return {
        "batch_tag": req.batch_tag,
        "dataset_path": req.dataset_path,
        "status": "completed",
        **report,
    }
