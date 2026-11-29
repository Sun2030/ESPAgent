-- =============================================================================
-- 商务卡智能客服一期改造 TDSQL 数据库建表脚本 (sql/001_init_tdsql.sql)
-- 数据库要求: TDSQL (MySQL 8.0 兼容协议, InnoDB, utf8mb4)
-- 设计准则:
--   1. 主键 id 统一采用应用侧分配的 BIGINT UNSIGNED（雪花 ID），适配 TDSQL 分布式表规范
--   2. 时间字段统一采用 DATETIME(6)，动态条件与证据引用采用受控 JSON
--   3. 不建跨表物理外键约束，关联完整性由应用层仓储事务强校验保障
--   4. 包含存量 2 张复用表（基线对齐）+ 一期新增 7 张核心表
-- =============================================================================

-- -----------------------------------------------------------------------------
-- 0. 存量复用表基线（若生产环境已存在，接入前仅最小化核对索引/缺失字段，不破坏历史可读性）
-- -----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS `t_agent_session` (
    `id` BIGINT UNSIGNED NOT NULL COMMENT '会话主键ID（应用分配或对齐存量会话ID）',
    `session_key` VARCHAR(64) NOT NULL COMMENT '对外会话业务标识 session_id',
    `user_id` VARCHAR(64) NOT NULL COMMENT '登录用户标识',
    `cornum` VARCHAR(64) NOT NULL DEFAULT '' COMMENT '企业/公司编号',
    `user_role` VARCHAR(32) NOT NULL DEFAULT 'unknown' COMMENT '用户角色快照: authorizer/ordinary/unknown',
    `title` VARCHAR(255) NOT NULL DEFAULT '' COMMENT '会话标题',
    `status` VARCHAR(32) NOT NULL DEFAULT 'active' COMMENT '会话状态: active/reset/archived',
    `created_at` DATETIME(6) NOT NULL DEFAULT CURRENT_TIMESTAMP(6),
    `updated_at` DATETIME(6) NOT NULL DEFAULT CURRENT_TIMESTAMP(6) ON UPDATE CURRENT_TIMESTAMP(6),
    PRIMARY KEY (`id`),
    UNIQUE KEY `uk_session_key` (`session_key`),
    KEY `idx_user_cornum_updated` (`user_id`, `cornum`, `updated_at`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT='智能客服会话表（存量复用）';

CREATE TABLE IF NOT EXISTS `t_agent_message` (
    `id` BIGINT UNSIGNED NOT NULL COMMENT '消息主键ID（应用分配雪花ID）',
    `session_id` BIGINT UNSIGNED NOT NULL COMMENT '关联 t_agent_session.id',
    `role` VARCHAR(32) NOT NULL COMMENT '消息角色: user / assistant / system',
    `content` TEXT NOT NULL COMMENT '消息正文（受理时写用户原问，发布时写助手正式答复，各存一次）',
    `created_at` DATETIME(6) NOT NULL DEFAULT CURRENT_TIMESTAMP(6),
    PRIMARY KEY (`id`),
    KEY `idx_session_created` (`session_id`, `created_at`, `id`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT='智能客服会话消息表（存量复用）';

-- -----------------------------------------------------------------------------
-- 1. 新增核心对话与检索链路表（4 张）
-- -----------------------------------------------------------------------------

-- (1) t_agent_issue: 一件咨询事项
CREATE TABLE IF NOT EXISTS `t_agent_issue` (
    `id` BIGINT UNSIGNED NOT NULL COMMENT '事项主键ID',
    `session_id` BIGINT UNSIGNED NOT NULL COMMENT '所属会话ID',
    `topic` VARCHAR(128) NOT NULL DEFAULT '' COMMENT '业务主题编码或摘要（如 temp_limit_adjust / data_service_fee）',
    `lifecycle` VARCHAR(32) NOT NULL DEFAULT 'active' COMMENT '系统流程状态: active / awaiting_clarification(待补充) / closed',
    `context_json` JSON NOT NULL COMMENT '仅存用户明示或权威依据确认的条件值及来源轮次（禁存模型猜测）',
    `rev` INT UNSIGNED NOT NULL DEFAULT 1 COMMENT '乐观锁修订号，条件更新时递增',
    `created_at` DATETIME(6) NOT NULL DEFAULT CURRENT_TIMESTAMP(6),
    `updated_at` DATETIME(6) NOT NULL DEFAULT CURRENT_TIMESTAMP(6) ON UPDATE CURRENT_TIMESTAMP(6),
    PRIMARY KEY (`id`),
    KEY `idx_session_updated` (`session_id`, `updated_at`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT='咨询事项表（同一业务主题的多轮问答集合）';

-- (2) t_agent_turn: 一次逻辑交互轮次
CREATE TABLE IF NOT EXISTS `t_agent_turn` (
    `id` BIGINT UNSIGNED NOT NULL COMMENT '轮次主键ID',
    `session_id` BIGINT UNSIGNED NOT NULL COMMENT '所属会话ID',
    `client_request_id` VARCHAR(64) NOT NULL COMMENT '客户端幂等请求号',
    `request_hash` CHAR(64) NOT NULL COMMENT '请求内容 SHA-256 摘要（同号不同内容按冲突拦截）',
    `user_message_id` BIGINT UNSIGNED NOT NULL COMMENT '关联用户原始提问消息ID',
    `reply_message_id` BIGINT UNSIGNED DEFAULT NULL COMMENT '关联助手正式发布答复消息ID（校验发布时原子回填）',
    `source` VARCHAR(32) NOT NULL DEFAULT 'user_input' COMMENT '提问来源: user_input / home_card / followup_card',
    `parent_turn_id` BIGINT UNSIGNED DEFAULT NULL COMMENT '上一逻辑轮次ID',
    `impression_id` BIGINT UNSIGNED DEFAULT NULL COMMENT '若通过点击推荐题发起，关联 t_agent_impression.id',
    `strategy_id` VARCHAR(64) NOT NULL DEFAULT 'v1_default' COMMENT '本轮采用的处理/口径策略标识',
    `state` VARCHAR(32) NOT NULL DEFAULT 'accepted' COMMENT '轮次状态机: accepted/understanding/retrieving/generating/verifying/published/failed',
    `reply_kind` VARCHAR(32) DEFAULT NULL COMMENT '正式回复类型: direct_qa/composed_answer/clarification/limited_answer/cs_handoff',
    `worker_token` VARCHAR(64) DEFAULT NULL COMMENT '当前执行工作节点令牌（防超时旧任务覆盖新结果）',
    `lease_until` DATETIME(6) DEFAULT NULL COMMENT '工作节点执行租约到期时间',
    `error_code` VARCHAR(64) DEFAULT NULL COMMENT '技术失败或拦截错误码',
    `published_at` DATETIME(6) DEFAULT NULL COMMENT '正式答复发布时间',
    `created_at` DATETIME(6) NOT NULL DEFAULT CURRENT_TIMESTAMP(6) COMMENT '受理时间（线上抽检基准时间）',
    `updated_at` DATETIME(6) NOT NULL DEFAULT CURRENT_TIMESTAMP(6) ON UPDATE CURRENT_TIMESTAMP(6),
    PRIMARY KEY (`id`),
    UNIQUE KEY `uk_session_client_req` (`session_id`, `client_request_id`),
    UNIQUE KEY `uk_user_message` (`user_message_id`),
    UNIQUE KEY `uk_reply_message` (`reply_message_id`),
    KEY `idx_created_state` (`created_at`, `state`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT='交互轮次表（幂等控制、状态流转与发送前校验基本单元）';

-- (3) t_agent_part: 轮内一个子问题
CREATE TABLE IF NOT EXISTS `t_agent_part` (
    `id` BIGINT UNSIGNED NOT NULL COMMENT '子问题主键ID',
    `session_id` BIGINT UNSIGNED NOT NULL COMMENT '所属会话ID（强校验事项与轮次同属一会话）',
    `turn_id` BIGINT UNSIGNED NOT NULL COMMENT '所属轮次ID',
    `issue_id` BIGINT UNSIGNED NOT NULL COMMENT '归属咨询事项ID',
    `seq` INT UNSIGNED NOT NULL COMMENT '轮内子问题序号（从 1 开始）',
    `intent_code` VARCHAR(64) NOT NULL DEFAULT '' COMMENT '识别出的意图/动作编码（新开事项/延续追问/补充条件/纠正前文）',
    `question_text` TEXT DEFAULT NULL COMMENT '拆题后的独立子问题表述',
    `rewrite_text` TEXT DEFAULT NULL COMMENT '补齐简称与指代后的检索改写文本（仅改写有实质变化时写入）',
    `conditions_json` JSON NOT NULL COMMENT '四要素提取结构（操作对象、具体动作、期望结果、已知条件）',
    `result_code` VARCHAR(32) NOT NULL DEFAULT 'pending' COMMENT '子问题处理结果码: pending/direct_qa/composed/clarify/limited/handoff/error',
    `created_at` DATETIME(6) NOT NULL DEFAULT CURRENT_TIMESTAMP(6),
    PRIMARY KEY (`id`),
    UNIQUE KEY `uk_turn_seq` (`turn_id`, `seq`),
    KEY `idx_issue_turn` (`issue_id`, `turn_id`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT='轮内子问题拆解表';

-- (4) t_agent_search: 子问题的单路检索记录
CREATE TABLE IF NOT EXISTS `t_agent_search` (
    `id` BIGINT UNSIGNED NOT NULL COMMENT '检索记录主键ID',
    `part_id` BIGINT UNSIGNED NOT NULL COMMENT '所属子问题ID',
    `round_no` INT UNSIGNED NOT NULL DEFAULT 1 COMMENT '检索轮号（定向重检时递增追加）',
    `source_kind` VARCHAR(32) NOT NULL COMMENT '知识源类型: standard_qa(标准问答库) / user_manual(用户操作手册)',
    `route_key` VARCHAR(64) NOT NULL COMMENT '业务知识域路由键: platform_manual / data_service',
    `status` VARCHAR(32) NOT NULL COMMENT '检索状态: hit / no_hit / error（严格区分接口异常与无命中）',
    `error_code` VARCHAR(64) DEFAULT NULL COMMENT '检索接口异常码',
    `query_override` TEXT DEFAULT NULL COMMENT '定向重检调整检索词时记录覆盖查询词',
    `evidence_refs` JSON NOT NULL COMMENT '核心证据引用列表（仅存采纳/补充/关键冲突依据及不可变条目ID、章节号与必要摘录）',
    `created_at` DATETIME(6) NOT NULL DEFAULT CURRENT_TIMESTAMP(6),
    PRIMARY KEY (`id`),
    UNIQUE KEY `uk_part_round_source` (`part_id`, `round_no`, `source_kind`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT='子问题双路检索留痕表';

-- -----------------------------------------------------------------------------
-- 2. 新增推荐运营与双层反馈表（3 张）
-- -----------------------------------------------------------------------------

-- (5) t_agent_card: 运营推荐题卡
CREATE TABLE IF NOT EXISTS `t_agent_card` (
    `id` BIGINT UNSIGNED NOT NULL COMMENT '题卡主键ID',
    `display_question` VARCHAR(255) NOT NULL COMMENT '前端展示问句',
    `topic` VARCHAR(128) NOT NULL COMMENT '归属业务主题',
    `aliases_json` JSON NOT NULL COMMENT '同义问法列表',
    `conditions_json` JSON NOT NULL COMMENT '适用条件约束（角色/承债类型等）',
    `source_refs_json` JSON NOT NULL COMMENT '绑定权威知识依据引用',
    `enable_home` TINYINT(1) NOT NULL DEFAULT 0 COMMENT '首页推荐展示位开关',
    `enable_followup` TINYINT(1) NOT NULL DEFAULT 1 COMMENT '答后推荐展示位开关',
    `priority` INT NOT NULL DEFAULT 100 COMMENT '推荐排序优先级（数值越大越靠前）',
    `status` VARCHAR(32) NOT NULL DEFAULT 'candidate' COMMENT '生命周期: candidate(候选)/pending_verify(待核实)/published(已上架)/paused(已暂停)',
    `rev` INT UNSIGNED NOT NULL DEFAULT 1 COMMENT '乐观锁修订号',
    `verification_json` JSON NOT NULL COMMENT '上架前复测核验记录（标准问法+同义问法+易混业务问法）',
    `created_at` DATETIME(6) NOT NULL DEFAULT CURRENT_TIMESTAMP(6),
    `updated_at` DATETIME(6) NOT NULL DEFAULT CURRENT_TIMESTAMP(6) ON UPDATE CURRENT_TIMESTAMP(6),
    PRIMARY KEY (`id`),
    KEY `idx_status_surface_priority` (`status`, `enable_home`, `enable_followup`, `priority`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT='运营推荐题池表';

-- (6) t_agent_impression: 单次下发的推荐项记录
CREATE TABLE IF NOT EXISTS `t_agent_impression` (
    `id` BIGINT UNSIGNED NOT NULL COMMENT '推荐下发记录ID',
    `session_id` BIGINT UNSIGNED NOT NULL COMMENT '所属会话ID',
    `turn_id` BIGINT UNSIGNED DEFAULT NULL COMMENT '答后推荐关联来源轮次ID；首页推荐为 NULL',
    `surface` VARCHAR(32) NOT NULL COMMENT '下发位置: home(首页推荐) / followup(答后推荐)',
    `card_id` BIGINT UNSIGNED DEFAULT NULL COMMENT '命中运营题卡ID；动态生成追问可为 NULL',
    `request_token` VARCHAR(64) NOT NULL COMMENT '当次推荐请求幂等令牌（断线重放复用原记录）',
    `position_no` INT UNSIGNED NOT NULL COMMENT '展示顺位号（从 1 开始）',
    `display_text` VARCHAR(255) NOT NULL COMMENT '实际下发问句文本',
    `generation_basis_json` JSON DEFAULT NULL COMMENT '动态追问题生成依据（无 card_id 时记录）',
    `offered_at` DATETIME(6) NOT NULL DEFAULT CURRENT_TIMESTAMP(6),
    PRIMARY KEY (`id`),
    UNIQUE KEY `uk_session_req_pos` (`session_id`, `request_token`, `position_no`),
    KEY `idx_turn_surface` (`turn_id`, `surface`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT='推荐题下发归因表';

-- (7) t_agent_feedback: 双层评价或改评事件表（仅追加不覆盖）
CREATE TABLE IF NOT EXISTS `t_agent_feedback` (
    `id` BIGINT UNSIGNED NOT NULL COMMENT '评价事件主键ID',
    `session_id` BIGINT UNSIGNED NOT NULL COMMENT '所属会话ID',
    `scope` VARCHAR(16) NOT NULL COMMENT '评价层级: turn(绑定答复轮次) / issue(绑定咨询事项)',
    `target_id` BIGINT UNSIGNED NOT NULL COMMENT '目标ID（scope=turn 时等于 turn_id，scope=issue 时等于 issue_id）',
    `turn_id` BIGINT UNSIGNED DEFAULT NULL COMMENT '轮次ID（scope=turn 时必填）',
    `issue_id` BIGINT UNSIGNED DEFAULT NULL COMMENT '事项ID（scope=issue 时必填）',
    `feedback_value` VARCHAR(32) NOT NULL COMMENT '评价结果: useful/useless (轮次) 或 resolved/unresolved (事项)',
    `reason_codes` JSON NOT NULL COMMENT '结构化原因标签列表',
    `raw_comment` TEXT DEFAULT NULL COMMENT '用户补充主观卡点说明',
    `version_no` INT UNSIGNED NOT NULL DEFAULT 1 COMMENT '同一会话同一目标的评价版本号（改评递增追加）',
    `idempotency_key` VARCHAR(64) NOT NULL COMMENT '客户端提交幂等键',
    `created_at` DATETIME(6) NOT NULL DEFAULT CURRENT_TIMESTAMP(6),
    PRIMARY KEY (`id`),
    UNIQUE KEY `uk_session_idempotency` (`session_id`, `idempotency_key`),
    UNIQUE KEY `uk_session_scope_target_ver` (`session_id`, `scope`, `target_id`, `version_no`),
    KEY `idx_created_scope_val` (`created_at`, `scope`, `feedback_value`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT='双层用户反馈追加事件表';
