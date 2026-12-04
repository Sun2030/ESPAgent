# ESPAgent — 商务卡企业服务平台智能客服一期 MVP

本项目基于 **AgentScope 2.0 + FastAPI + SQLAlchemy 2.0 Async + TDSQL** 构建商务卡企业服务平台智能客服一期 MVP，完整落地《商务卡智能客服一期改造技术方案》。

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
│   ├── domain/                          # 四层领域模型（Session/Issue/Turn/Part）、业务异常与请求响应契约
│   ├── understanding/                   # 【模块一】13类业务主题分类、表面词防带偏守卫、跨话题回跳、乐观锁继承与克制澄清
│   ├── rag/                             # 【模块二】KPlus 双路检索、元数据富化、错业务剔除、结论冲突裁定与二次定向重检
│   ├── verification/                    # 【模块三】服务端流式缓冲、低延迟分层规则核验、按需模型复核与三路靶向修复闭环
│   ├── ops/                             # 【模块四】推荐题卡三问法上架门禁、答后四类禁推过滤、未解决卡点分诊与动态复盘聚合
│   ├── agents/                          # AgentScope 2.0 核心编排层（OpenAIChatModel、Toolkit、Middleware、4类专职Agent）
│   ├── db/                              # TDSQL 异步连接池、9 张表 ORM 模型与毫秒级短事务仓储层
│   ├── sse/                             # 阶段进度实时保活 + 校验落库后整轮正文发布 SSE 帧协议
│   ├── api/                             # 对外 HTTP 路由层（健康检查、主对话、推荐题池管控、双层评价）
│   └── evaluation/                      # 全 8 项核心指标计算器、外部经审核 JSON/JSONL 评测集加载器与离线评测 Runner (/evaluate/run)
└── tests/                               # 骨架、四大核心功能模块与全链路设计合规 E2E 自动化验收套件
```

---

## 二、对旧版工程与业务痛点的治理闭环

| 实测/工程痛点 | 一期 MVP 解决机制 |
| :--- | :--- |
| **被表面词带偏（问“员工的临额”答成“员工编号管理”）** | [`UnderstandingNormalizer`](src/esp_agent/understanding/normalizer.py) 剥离定语强校准核心对象 + [`evidence_filter.py`](src/esp_agent/rag/evidence_filter.py) 剔除异业务切片 + 首轮落空自动触发 `round_no=2` 定向重检 |
| **混淆状态概念、缺乏依据时自行脑补“挂失/冻结”** | 选据层剔除纯工单流转切片；[`LayeredRuleVerifier`](src/esp_agent/verification/rule_verifier.py) 确定性拦截无出处状态词与“按常规逻辑推测”套话 |
| **照抄手册静态示例金额（如账户额度/使用率）、审批前提后置** | 原文数值对账 + 泛化静态账户数值拦截 + 75 字紧邻度核查强制将审批复核前提紧贴“实时生效”同句输出 |
| **边吐字边直推前端，错答无法撤回** | [`GenerationVerificationPipeline`](src/esp_agent/verification/pipeline.py) 服务端缓冲流式生成，经规则优先 + 疑难按需复核及靶向修复，TDSQL 原子落库后再整轮 SSE 下发 |
| **全局单例耦合、明文密码硬编码、`<think>` 正则失效** | Lifespan 容器管理、全环境变量 `SecretStr` 注入、每轮无共享状态 `Agent` 实例、双重 `<think>` 与章节号脱敏 |

---

## 三、快速启动与验收回归

1. **初始化 TDSQL 表结构**：执行 [`sql/001_init_tdsql.sql`](sql/001_init_tdsql.sql)。
2. **配置环境变量**：复制 `.env.example` 为 `.env`，填入内网 TDSQL、OpenAI 兼容大模型网关及 KPlus 检索参数。
3. **启动服务**：
   ```bash
   pip install -e ".[dev]"
   uvicorn esp_agent.main:app --host 0.0.0.0 --port 8080 --reload
   ```
4. **运行全量自动化验收测试（含外部经审核评测集加载与机制冒烟测试）**：
   ```bash
   PYTHONPATH=src python3 -m unittest discover -s tests -v
   ```
