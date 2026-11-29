# ESPAgent — 商务卡企业服务平台智能客服一期 MVP

本项目基于 **AgentScope 2.0 + FastAPI + SQLAlchemy 2.0 Async + TDSQL** 重构商务卡企业服务平台智能客服服务，严格对齐《商务卡智能客服一期改造技术方案》。

一期核心目标：**优先解决答复可靠性问题，杜绝“答非所问”与“无据脑补”，向客户输出“有明确依据、可直接执行的下一步指引”。**

---

## 一、架构与模块概览

```text
ESPAgent/
├── pyproject.toml                       # 依赖声明（agentscope>=2.0.12、FastAPI、SQLAlchemy Async + asyncmy/pymysql）
├── .env.example                         # 内网 OpenAI 兼容网关、KPlus RAG、TDSQL 配置模板（零明文密钥入库）
├── Dockerfile                           # 非 root (ocpuser) 安全镜像构建，默认监听 8080 端口
├── sql/
│   └── 001_init_tdsql.sql               # TDSQL 建表脚本（存量复用 2 张表 + 一期新增 7 张核心表）
├── src/esp_agent/
│   ├── main.py                          # FastAPI 应用入口与 Lifespan 资源生命周期管理
│   ├── config.py                        # 环境变量配置加载与 TDSQL DSN 强校验（显式禁止 SQLite）
│   ├── domain/
│   │   ├── enums.py                     # 轮次状态机、事项生命周期、双路知识源、修复动作、8 项指标归因枚举
│   │   └── schemas.py                   # 四要素提取、双路证据引用、校验裁决、HTTP/SSE 请求响应契约
│   ├── utils/
│   │   ├── snowflake.py                 # 应用侧分配 BIGINT UNSIGNED 雪花 ID（适配 TDSQL 分布式主键）
│   │   └── text_clean.py                # <think> 标签清洗（修复旧版失效正则）、手册章节号脱敏、请求 SHA-256 摘要
│   ├── db/
│   │   ├── engine.py                    # TDSQL AsyncEngine 与毫秒级短事务上下文（外部 LLM/RAG I/O 严格出事务）
│   │   ├── models.py                    # 9 张表 SQLAlchemy 2.0 ORM 定义
│   │   └── repositories/                # 幂等受理、worker_token 租约锁、原子发布、事项乐观锁 rev、追加评价仓储
│   ├── rag/
│   │   ├── kplus_client.py              # 内网 KPlus 检索客户端（Token 缓存、401 自动续期、严格区分接口异常与无命中）
│   │   └── dual_retriever.py            # 标准问答库 + 用户操作手册 双路并行检索与快慢分流裁定器
│   ├── agents/                          # AgentScope 2.0 核心编排层
│   │   ├── model_factory.py             # 基于 OpenAICredential + OpenAIChatModel 接入内网 OpenAI 兼容大模型网关
│   │   ├── tools/knowledge_tools.py     # 基于 FunctionTool + Toolkit 封装只读并发安全的双路检索工具
│   │   ├── middlewares/                 # 基于 MiddlewareBase 实现 <think> 剥离与服务端缓冲流式同步规则预检
│   │   ├── prompts/templates.py         # 理解拆题、组合生成、语义复核、答后动态推荐系统提示词
│   │   ├── registry.py                  # 按轮次创建无共享状态 Agent 实例（内置 ContextConfig 自动压缩与主备降级）
│   │   └── orchestrator.py              # 一期端到端主链路编排器骨架
│   ├── sse/
│   │   └── protocol.py                  # 阶段进度实时保活 + 校验落库后整轮正文发布 SSE 帧协议
│   ├── api/                             # 对外 HTTP 路由层（聚焦一期边界，移除非一期的 Text-to-SQL 模块）
│   │   ├── health.py                    # /health/liveness, /health/readiness
│   │   ├── chat.py                      # /agent/chat/stream, /agent/chat, /agent/chat/reset
│   │   ├── recommendation.py            # /agent/recommendations/home
│   │   └── feedback.py                  # /agent/feedback（轮次有用/无用 + 事项已解决/未解决）
│   └── evaluation/                      # 第五章 8 项核心指标评测骨架（分子/分母双显，零分母记“无适用样本”）
└── tests/                               # 领域契约、工具净化、SSE 帧与指标口径单元测试
```

---

## 二、对旧版工程缺陷的治理对照

| 旧版 `ESPAgentService` 突出问题 | 本骨架治理方案 |
| :--- | :--- |
| 模块 `import` 期实例化全局单例与 DB Engine，连不上库直接 `exit(1)` | 改由 FastAPI `lifespan` 初始化 [`ServiceContainer`](src/esp_agent/api/deps.py)，每轮按需构建无共享状态 `Agent`，单测与冷启动零副作用 |
| 数据库密码与 RAG `openId` 明文写死在 `config.py` | 全面外移至 `ESP_*` 环境变量与 `SecretStr`（见 [`.env.example`](.env.example)），并对 TDSQL 协议做强校验 |
| `_strip_think` 正则写错（`r".*?"`），非流式路径泄漏 `<think>` | 在 [`text_clean.py`](src/esp_agent/utils/text_clean.py) 与 [`ThinkTagCleanMiddleware`](src/esp_agent/agents/middlewares/think_strip.py) 双重拦截剥离 |
| 边吐字边直推前端，答偏或漏掉审批前提无法撤回 | 改造为服务端缓冲流式生成 + [`BufferedDraftPrecheckMiddleware`](src/esp_agent/agents/middlewares/draft_precheck.py) 同步规则预检 + 完稿核对，短事务原子落库后再整轮 SSE 下发 |
| 历史消息全量塞入上下文，长会话必爆 Token | 启用 AgentScope 2.0 `ContextConfig` 自动窗口压缩，并由 `t_agent_issue.context_json` 维护已确认结构化条件 |
| `rag_client` 每次检索重复登录鉴权 | [`KPlusRAGClient`](src/esp_agent/rag/kplus_client.py) 内置并发安全 Token TTL 缓存与 401 自动刷新重试 |

---

## 三、快速启动（内网开发环境）

1. **初始化 TDSQL 表结构**：
   在目标 TDSQL 库执行 [`sql/001_init_tdsql.sql`](sql/001_init_tdsql.sql)。
2. **配置环境变量**：
   ```bash
   cp .env.example .env
   # 编辑 .env 填入内网 TDSQL、OpenAI 兼容大模型网关及 KPlus RAG 参数
   ```
3. **安装依赖并启动服务**：
   ```bash
   pip install -e ".[dev]"
   uvicorn esp_agent.main:app --host 0.0.0.0 --port 8080 --reload
   ```
4. **运行单元测试**：
   ```bash
   pytest
   ```
