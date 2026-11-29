"""AgentScope 2.0 模型适配工厂（对接内网 OpenAI Chat Completions 兼容网关）.

利用 AgentScope 2.0 原生 `OpenAICredential` 与 `OpenAIChatModel`：
- 消除原仓库对旧版 LangChain / `UnifiedChatModel` 的耦合
- 内置 `context_size` 与重试策略，配合 AgentScope `ContextConfig` 自动解决长会话爆 Token 问题
"""

from __future__ import annotations

from agentscope.credential import OpenAICredential
from agentscope.model import ChatModelBase, OpenAIChatModel

from esp_agent.config import Settings


class InternalModelFactory:
    """内网 OpenAI 兼容网关模型构建工厂."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._credential = OpenAICredential(
            api_key=settings.llm_api_key,
            base_url=settings.llm_base_url,
        )

    def _build_openai_model(
        self,
        *,
        model_name: str,
        temperature: float | None = None,
        stream: bool = True,
        thinking_enable: bool | None = None,
    ) -> OpenAIChatModel:
        params = OpenAIChatModel.Parameters(
            temperature=self._settings.llm_temperature if temperature is None else temperature,
            parallel_tool_calls=True,
            thinking_enable=thinking_enable,
        )
        return OpenAIChatModel(
            credential=self._credential,
            model=model_name,
            parameters=params,
            stream=stream,
            max_retries=self._settings.llm_max_retries,
            context_size=self._settings.llm_context_size,
            client_kwargs={"timeout": self._settings.llm_timeout_seconds},
        )

    def create_main_model(self, *, stream: bool = True) -> ChatModelBase:
        """创建主推理与生成模型（供拆题理解与常规缓冲生成使用）."""
        return self._build_openai_model(
            model_name=self._settings.llm_main_model,
            stream=stream,
        )

    def create_fast_model(self, *, stream: bool = False) -> ChatModelBase:
        """创建低延迟轻量模型（供动态追问推荐或快速分类使用）."""
        return self._build_openai_model(
            model_name=self._settings.llm_fast_model,
            temperature=0.2,
            stream=stream,
            thinking_enable=False,
        )

    def create_verifier_model(self) -> ChatModelBase:
        """创建疑难结论语义复核模型（低温度确定性裁决）."""
        return self._build_openai_model(
            model_name=self._settings.llm_verifier_model,
            temperature=0.0,
            stream=False,
        )
