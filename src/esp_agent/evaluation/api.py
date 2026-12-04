"""离线单环节隔离评测路由（加载外部经审核 JSON/JSONL 基准集或运行内置机制冒烟夹具）."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request, status
from pydantic import ValidationError

from esp_agent.evaluation.runner import EvaluationRunner
from esp_agent.evaluation.schemas import OfflineEvalTriggerRequest
from esp_agent.verification import AgentScopeExecutionAdapter

router = APIRouter(prefix="/evaluate", tags=["evaluation"])


@router.post("/run", status_code=status.HTTP_200_OK)
async def trigger_offline_evaluation(
    req: OfflineEvalTriggerRequest,
    request: Request,
) -> dict[str, object]:
    """执行离线单环节隔离评测（指标 1~5），支持指定外部经业务审核的 JSON/JSONL 数据集路径."""
    container = getattr(request.app.state, "container", None)
    rag_client = getattr(container, "rag_client", None) if container is not None else None
    agent_factory = getattr(container, "agent_factory", None) if container is not None else None
    agent_port = (
        AgentScopeExecutionAdapter(agent_factory) if agent_factory is not None else None
    )
    runner = EvaluationRunner(rag_client=rag_client, agent_port=agent_port)

    try:
        report = await runner.run_dataset(req.dataset_path, stages=req.stages)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except (ValueError, ValidationError, RuntimeError) as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)
        ) from exc

    return {
        "batch_tag": req.batch_tag,
        "dataset_path": req.dataset_path,
        "status": "completed",
        **report,
    }
