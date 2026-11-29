"""AgentScope 2.0 知识检索工具封装（`FunctionTool` + `Toolkit`）.

供智能体在靶向修复或自主定向重检（`TARGETED_RE_SEARCH`）场景下按需调用内网 KPlus 双路知识源。
"""

from __future__ import annotations

import json
from typing import Annotated, Literal

from agentscope.permission import PermissionBehavior, PermissionDecision
from agentscope.tool import FunctionTool, Toolkit
from pydantic import Field

from esp_agent.domain.enums import KnowledgeDomainRoute, KnowledgeSourceKind
from esp_agent.rag.kplus_client import KPlusRAGClient

_ALLOW_READONLY_DECISION = PermissionDecision(
    behavior=PermissionBehavior.ALLOW,
    message="服务端只读内网知识检索工具自动放行",
)


def build_knowledge_toolkit(rag_client: KPlusRAGClient) -> Toolkit:
    """构建包含「标准问答库检索」与「用户操作手册检索」的 AgentScope 2.0 `Toolkit`."""

    async def search_standard_qa(
        query: Annotated[str, Field(description="包含明确操作对象与动作的检索问句")],
        domain_route: Annotated[
            Literal["platform_manual", "data_service"],
            Field(description="目标知识域：platform_manual(企服平台) 或 data_service(数据服务)"),
        ] = "platform_manual",
    ) -> str:
        """检索经业务审核通过的「标准问答库」权威成品话术."""
        res = await rag_client.search_single_track(
            query=query,
            source_kind=KnowledgeSourceKind.STANDARD_QA,
            route_key=KnowledgeDomainRoute(domain_route),
        )
        return json.dumps(res.model_dump(mode="json"), ensure_ascii=False)

    async def search_user_manual(
        query: Annotated[str, Field(description="包含明确操作对象、角色或菜单关键词的检索问句")],
        domain_route: Annotated[
            Literal["platform_manual", "data_service"],
            Field(description="目标知识域：platform_manual(企服平台) 或 data_service(数据服务)"),
        ] = "platform_manual",
    ) -> str:
        """检索「用户操作手册」以获取具体页面菜单入口、前置权限与操作步骤."""
        res = await rag_client.search_single_track(
            query=query,
            source_kind=KnowledgeSourceKind.USER_MANUAL,
            route_key=KnowledgeDomainRoute(domain_route),
        )
        return json.dumps(res.model_dump(mode="json"), ensure_ascii=False)

    return Toolkit(
        tools=[
            FunctionTool(
                func=search_standard_qa,
                name="search_standard_qa",
                is_concurrency_safe=True,
                is_read_only=True,
                permission=_ALLOW_READONLY_DECISION,
            ),
            FunctionTool(
                func=search_user_manual,
                name="search_user_manual",
                is_concurrency_safe=True,
                is_read_only=True,
                permission=_ALLOW_READONLY_DECISION,
            ),
        ]
    )
