"""领域与应用层核心业务异常定义（与底层 ORM 驱动解耦）."""

from __future__ import annotations


class OptimisticLockConflictError(RuntimeError):
    """咨询事项或推荐题卡 `rev` 乐观锁版本冲突."""


class SessionPermissionError(PermissionError):
    """会话归属用户或企业号不匹配."""


class RequestIdempotencyConflictError(ValueError):
    """同一 `client_request_id` 携带了不同的请求内容摘要."""


class StaleWorkerTokenError(RuntimeError):
    """工作节点令牌失效或租约已被接管，阻止超时旧任务覆盖新结果."""


class CardPublishGateError(ValueError):
    """推荐题卡未满足上架门禁条件（缺少知识依据或未通过三类问法核验）."""


class TurnExecutionError(RuntimeError):
    """轮次执行或同步聚合错误（携带标准错误码与 HTTP 状态码映射）."""

    def __init__(self, code: str, message: str, status_code: int = 500) -> None:
        super().__init__(f"[{code}] {message}")
        self.code = code
        self.message = message
        self.status_code = status_code
