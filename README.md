# ESPAgent — 商务卡企业服务平台智能客服一期 MVP

本项目基于 **AgentScope 2.0 + FastAPI + SQLAlchemy 2.0 Async + TDSQL** 构建商务卡企业服务平台智能客服一期 MVP。业务验收依据《商务卡智能客服一期操作方案 第二版》。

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
│   └── evaluation/                      # 8 项指标计算器、历史问题清单及独立标注批次评测 (/evaluate/run)
└── tests/                               # 骨架与四个模块的工程回归测试
```

---

## 二、对旧版工程与业务痛点的治理闭环

| 实测/工程痛点 | 一期 MVP 解决机制 |
| :--- | :--- |
| **被表面词带偏（问“员工的临额”答成“员工编号管理”）** | [`UnderstandingNormalizer`](src/esp_agent/understanding/normalizer.py) 剥离定语强校准核心对象 + [`evidence_filter.py`](src/esp_agent/rag/evidence_filter.py) 剔除异业务切片 + 首轮落空自动触发 `round_no=2` 定向重检 |
| **混淆状态概念、缺乏依据时自行脑补“挂失/冻结”** | 选据层剔除纯工单流转切片；[`LayeredRuleVerifier`](src/esp_agent/verification/rule_verifier.py) 确定性拦截无出处状态词与“按常规逻辑推测”套话 |
| **照抄手册静态示例金额（10,000元/0%）、审批前提后置** | 原文数值及适用规则对账 + 静态示例检查 + 75 字紧邻度核查强制将审批复核前提紧贴“实时生效”同句输出 |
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
4. **运行工程回归测试**
   ```bash
   python -m pytest -q
   ```

## 历史样例与业务验收

仓库保留旧版客服场景的 17 个题号和问句，供客服入口重放、故障复现和人工对照。旧答可以帮助发现待查问题。判断新版答复的卡种范围、角色、费用、步骤和时效，使用当期已审核标准问答或有效手册，并由业务独立标注。

`POST /evaluate/run` 默认返回 `builtin://historical_17_questions` 历史问题清单，`status` 为 `not_scored`，计分样本为 0，`metrics` 为空。旧调用中的 `builtin://golden_17_qa` 也返回这份清单。此前针对这 17 题公布的比例和“正例通过”结论已撤回。已记录的 HTTP 状态、直出或组合次数、数据库回放结果仅用于检查工程行为。

正式评测时，将独立标注批次的 JSON 文件挂载到服务端，在 `ESP_REVIEWED_EVALUATION_FILE` 中指定文件路径。请求的 `dataset_path` 填 `reviewed://<dataset_id>`。批次包含以下信息。

| 字段 | 内容 |
| --- | --- |
| `dataset_id`、`review_ref`、`knowledge_refs`、`run_ref` | 批次标识、独立业务标注记录、已审核知识的版本与定位、实际被测运行记录 |
| `understanding`、`recall` | 每条分别提供 `sample` 与实际理解结果 `observed`，或 `sample` 与实际双路召回 `standard`、`manual` |
| `selection` | 提供独立标注的 `sample` 及含必需依据的双路候选，在当前版本重跑选据 |
| `first_drafts` | 提供独立的必答要点和禁止断言（`sample`）以及被测运行的 `observed_first_draft`，缺稿填 `null` |
| `verifier_pairs` | 提供独立核定的好稿、错稿和对应证据，在当前版本重跑校验 |

请求可以通过 `stages` 选择指标。零分母的指标显示“无适用样本”，百分比为空。数据结构见 [评测模型](src/esp_agent/evaluation/schemas.py)。
