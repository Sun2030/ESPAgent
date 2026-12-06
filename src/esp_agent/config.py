"""全局配置管理模块.

设计约束：
1. 严禁在源码中硬编码数据库密码、RAG openId 或大模型 API Key。
2. 数据库持久层强制要求使用 TDSQL（MySQL 协议驱动），显式拦截任何 SQLite 连接串。
3. 支持惰性按需加载，避免模块 import 阶段触发外部网络或数据库连接。
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, SecretStr, field_validator

ALLOWED_TDSQL_PREFIXES = (
    "mysql+asyncmy://",
    "mysql+aiomysql://",
    "mysql+pymysql://",
)


def _load_dotenv_file(dotenv_path: Path | None = None) -> dict[str, str]:
    """轻量读取 .env 文件键值（环境变量优先级高于 .env 文件）."""
    path = dotenv_path or Path(".env")
    loaded: dict[str, str] = {}
    if not path.is_file():
        return loaded
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, val = line.partition("=")
        loaded[key.strip()] = val.strip().strip("'\"")
    return loaded


class Settings(BaseModel):
    """应用运行配置（统一从环境变量 `ESP_*` 注入）."""

    # --- 基础服务配置 ---
    app_env: Literal["dev", "st", "uat", "prod", "test"] = Field(default="dev")
    app_name: str = Field(default="esp-agent-service")
    host: str = Field(default="0.0.0.0")
    port: int = Field(default=8080, ge=1, le=65535)
    log_level: str = Field(default="INFO")
    snowflake_datacenter_id: int = Field(default=1, ge=0, le=31)
    snowflake_worker_id: int = Field(default=1, ge=0, le=31)

    # --- TDSQL 数据库配置（禁用 SQLite） ---
    db_dsn: SecretStr = Field(
        description="TDSQL 异步连接串，例如 mysql+asyncmy://user:pwd@host:6666/dbname?charset=utf8mb4",
    )
    db_pool_size: int = Field(default=10, ge=1)
    db_max_overflow: int = Field(default=20, ge=0)
    db_pool_recycle_seconds: int = Field(default=1800, ge=60)
    db_echo_sql: bool = Field(default=False)

    # --- 内网大模型网关配置（OpenAI 兼容接口，供 AgentScope 2.0 OpenAIChatModel 使用） ---
    llm_base_url: str = Field(description="内网 OpenAI 兼容大模型网关 Base URL")
    llm_api_key: SecretStr = Field(description="内网大模型网关调用凭证")
    llm_main_model: str = Field(default="qwen-plus", description="理解拆题与答案生成主模型")
    llm_fast_model: str = Field(default="qwen-turbo", description="轻量路由与动态追问推荐模型")
    llm_verifier_model: str = Field(default="qwen-plus", description="疑难结论按需语义复核模型")
    llm_context_size: int = Field(default=65536, ge=4096)
    llm_temperature: float = Field(default=0.1, ge=0.0, le=2.0)
    llm_timeout_seconds: float = Field(default=45.0, gt=0)
    llm_max_retries: int = Field(default=2, ge=0)

    # --- 内网知识管理平台 KPlus RAG 双路检索配置 ---
    rag_host: str = Field(description="内网 KPlus 知识检索服务地址")
    rag_open_id: SecretStr = Field(description="KPlus 鉴权 openId")
    rag_service_id: str = Field(description="KPlus 鉴权 serviceId")
    rag_timeout_seconds: float = Field(default=10.0, gt=0)
    rag_token_ttl_seconds: int = Field(default=1800, ge=60)

    # 标准问答库（权威成品话术）知识库 ID
    rag_kb_standard_qa_platform: str = Field(default="")
    rag_kb_standard_qa_data_service: str = Field(default="")

    # 用户操作手册（具体菜单与步骤补充）知识库 ID
    rag_kb_manual_platform: str = Field(default="")
    rag_kb_manual_data_service: str = Field(default="")

    rag_recall_count: int = Field(default=8, ge=1)
    rag_sort_count: int = Field(default=5, ge=1)
    rag_sort_score: float = Field(default=0.5, ge=0.0, le=1.0)

    # --- 轮次治理、校验收敛与兜底话术配置 ---
    turn_lease_seconds: int = Field(default=90, ge=15)
    max_repair_rounds: int = Field(default=2, ge=0, le=5)
    cs_handoff_guide: str = Field(
        default="如需结合后台个案记录进一步排查，请拨打商务卡企业客户服务热线或在企业服务平台点击「联系人工客服」提交核实。",
    )

    # 由部署方挂载的独立标注评测批次，客户端仅按数据集 ID 选择。
    reviewed_evaluation_file: Path | None = None

    # --- 可观测性 ---
    otlp_endpoint: str = Field(default="")

    @field_validator("db_dsn")
    @classmethod
    def validate_tdsql_dsn(cls, value: SecretStr) -> SecretStr:
        """强制校验数据库协议必须为 TDSQL / MySQL，严禁使用 SQLite."""
        raw = value.get_secret_value().strip()
        if "sqlite" in raw.lower():
            raise ValueError("持久层明确禁止使用 SQLite，请配置 TDSQL (mysql+asyncmy://...) 连接串。")
        if not raw.startswith(ALLOWED_TDSQL_PREFIXES):
            allowed = ", ".join(ALLOWED_TDSQL_PREFIXES)
            raise ValueError(f"TDSQL 连接串必须以 [{allowed}] 开头。")
        return value

    @classmethod
    def from_env(cls, dotenv_path: Path | None = None) -> Settings:
        """从环境变量及可选 .env 文件组装配置."""
        file_vars = _load_dotenv_file(dotenv_path)

        def _get(name: str, default: str | None = None) -> str | None:
            env_key = f"ESP_{name.upper()}"
            if env_key in os.environ:
                return os.environ[env_key]
            if env_key in file_vars:
                return file_vars[env_key]
            return default

        payload: dict[str, object] = {}
        for field_name in cls.model_fields:
            raw_val = _get(field_name)
            if raw_val is not None:
                payload[field_name] = raw_val
        return cls(**payload)  # type: ignore[arg-type]


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """获取进程级缓存配置实例（仅在应用启动或依赖注入时调用，不在 import 期执行）."""
    return Settings.from_env()
