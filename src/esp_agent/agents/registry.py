"""基于 AgentScope 2.0 `Agent` 的职责智能体组装注册工厂.

关键工程实践（吸取旧版全局单例耦合教训）：
- 每次请求轮次按需实例化独立的无共享状态 `Agent` 对象，彻底杜绝高并发下不同会话串上下文（`Agent.state` 污染）。
- 统一挂载 `ContextConfig`（上下文窗口自动压缩保护）与 `ModelConfig`（主备模型自动降级容错）。
- 通过 `ThinkTagCleanMiddleware` 与 `BufferedDraftPrecheckMiddleware` 解耦横切治理逻辑。
"""

from __future__ import annotations

from agentscope.agent import Agent, ContextConfig, InjectionConfig, ModelConfig, ReActConfig

from esp_agent.agents.middlewares import (
    BufferedDraftPrecheckMiddleware,
    ThinkTagCleanMiddleware,
)
from esp_agent.agents.model_factory import InternalModelFactory
from esp_agent.agents.prompts import (
    ANSWER_DRAFT_SYSTEM_PROMPT,
    FOLLOWUP_RECOMMENDER_SYSTEM_PROMPT,
    SEMANTIC_VERIFIER_SYSTEM_PROMPT,
    UNDERSTANDING_SYSTEM_PROMPT,
)
from esp_agent.agents.tools import build_knowledge_toolkit
from esp_agent.rag.kplus_client import KPlusRAGClient


class AgentFactory:
    """一期四类专职 AgentScope 2.0 智能体构建工厂."""

    def __init__(
        self,
        model_factory: InternalModelFactory,
        rag_client: KPlusRAGClient,
    ) -> None:
        self._models = model_factory
        self._rag_client = rag_client
        self._default_context_cfg = ContextConfig(
            trigger_ratio=0.8,
            reserve_ratio=0.15,
            context_buffer_ratio=0.2,
        )
        self._stateless_injection_cfg = InjectionConfig(
            inject_runtime_state=False,
        )

    def create_understanding_agent(self) -> Agent:
        """构建「意图识别、子问题拆解与澄清判定」智能体."""
        return Agent(
            name="esp_understanding_agent",
            system_prompt=UNDERSTANDING_SYSTEM_PROMPT,
            model=self._models.create_main_model(stream=False),
            middlewares=[ThinkTagCleanMiddleware()],
            model_config=ModelConfig(
                max_retries=1,
                fallback_model=self._models.create_fast_model(stream=False),
            ),
            context_config=self._default_context_cfg,
            react_config=ReActConfig(max_iters=3),
            injection_config=self._stateless_injection_cfg,
        )

    def create_answer_draft_agent(
        self,
        *,
        user_raw_query: str,
        target_object: str = "",
        evidence_corpus: str = "",
        enable_agentic_search_tools: bool = False,
    ) -> Agent:
        """构建「服务端缓冲流式生成」智能体（内置同步规则预检中间件）."""
        toolkit = (
            build_knowledge_toolkit(self._rag_client) if enable_agentic_search_tools else None
        )
        return Agent(
            name="esp_answer_draft_agent",
            system_prompt=ANSWER_DRAFT_SYSTEM_PROMPT,
            model=self._models.create_main_model(stream=True),
            toolkit=toolkit,
            middlewares=[
                ThinkTagCleanMiddleware(),
                BufferedDraftPrecheckMiddleware(
                    user_raw_query=user_raw_query,
                    target_object=target_object,
                    evidence_corpus=evidence_corpus,
                ),
            ],
            context_config=self._default_context_cfg,
            react_config=ReActConfig(max_iters=6 if enable_agentic_search_tools else 2),
            injection_config=self._stateless_injection_cfg,
        )

    def create_semantic_verifier_agent(self) -> Agent:
        """构建「疑难结论按需语义复核」智能体（仅在确定性规则无法裁定时触发）."""
        return Agent(
            name="esp_semantic_verifier_agent",
            system_prompt=SEMANTIC_VERIFIER_SYSTEM_PROMPT,
            model=self._models.create_verifier_model(),
            middlewares=[ThinkTagCleanMiddleware()],
            context_config=self._default_context_cfg,
            react_config=ReActConfig(max_iters=2),
            injection_config=self._stateless_injection_cfg,
        )

    def create_followup_recommender_agent(self) -> Agent:
        """构建「答后动态追问推荐与四类禁推过滤」智能体."""
        return Agent(
            name="esp_followup_recommender_agent",
            system_prompt=FOLLOWUP_RECOMMENDER_SYSTEM_PROMPT,
            model=self._models.create_fast_model(stream=False),
            middlewares=[ThinkTagCleanMiddleware()],
            context_config=self._default_context_cfg,
            react_config=ReActConfig(max_iters=2),
            injection_config=self._stateless_injection_cfg,
        )
