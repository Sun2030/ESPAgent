"""一期核心领域数据结构与 API 契约模型（Pydantic v2 Schemas）.

同时作为 AgentScope 2.0 `Agent.reply(..., structured_schema=...)` 的结构化输出契约底座。
"""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .enums import (
    CardLiabilityType,
    CardStatus,
    ContextTransitionKind,
    DispatchChannel,
    EvidenceUsageRole,
    FeedbackScope,
    FeedbackValue,
    KnowledgeDomainRoute,
    KnowledgeSourceKind,
    RepairAction,
    ReplyKind,
    SearchStatus,
    TurnSource,
    TurnState,
    UserRole,
)


# ==============================================================================
# 1. 业务条件与四要素提取结构（理解与拆题阶段）
# ==============================================================================
class BusinessConditions(BaseModel):
    """影响商务卡操作路径的核心业务限定条件（仅记录用户明示或权威依据，禁存猜测）."""

    user_role: UserRole = Field(default=UserRole.UNKNOWN, description="企业授权人 vs 普通用户")
    permission_points: list[str] = Field(
        default_factory=list,
        description="账号被分配的菜单或操作权限资源点",
    )
    liability_type: CardLiabilityType = Field(
        default=CardLiabilityType.UNKNOWN,
        description="卡片承债类型：个人承债卡 vs 单位承债卡",
    )
    is_group_customer: bool | None = Field(
        default=None,
        description="是否为集团型客户（单家公司与集团客户流程差异判定）",
    )
    has_approval_flow: bool | None = Field(
        default=None,
        description="企业是否配置了复核/二级复核审批流",
    )
    extra: dict[str, Any] = Field(default_factory=dict, description="其他明示限定条件")


class IssueContextSnapshot(BaseModel):
    """持久化在 `t_agent_issue.context_json` 中的受控上下文结构.

    严格遵循事实防污染原则：
    - `conditions` 仅保存用户明示或网关透传确认的业务条件，绝不写入上一轮模型的猜测；
    - `condition_sources` 记录每个已确认条件字段对应的来源 `turn_id`，支撑审计溯源与条件纠正覆盖；
    - `pending_clarification_slot` 记录当事项处于 `awaiting_clarification` 时等待用户补充的槽位标识。
    """

    conditions: BusinessConditions = Field(default_factory=BusinessConditions)
    condition_sources: dict[str, int] = Field(
        default_factory=dict,
        description="条件字段名 -> 确认该条件值的来源 turn_id",
    )
    last_target_object: str = Field(default="", description="该事项最近一次确认的核心操作对象")
    last_action: str = Field(default="", description="该事项最近一次确认的具体业务动作")
    pending_clarification_slot: str | None = Field(
        default=None,
        description="待补充的关键条件槽位（如 application_type / liability_type）",
    )


class PartExtraction(BaseModel):
    """单轮拆解出的独立子问题（Part）及其四要素提取结果."""

    seq: int = Field(ge=1, description="轮内子问题序号（从 1 开始）")
    transition_kind: ContextTransitionKind = Field(
        default=ContextTransitionKind.NEW_ISSUE,
        description="上下文关联类型：新开事项/延续追问/补充条件/纠正前文",
    )
    target_issue_id: int | None = Field(
        default=None,
        description="当延续追问、补充或纠正历史事项时，显式指向的目标活跃事项 ID",
    )
    topic: str = Field(description="归属业务主题标识，如 temp_limit_adjust / bill_email_update")
    intent_code: str = Field(description="业务意图编码")
    question_text: str = Field(description="独立子问题原义表述")
    rewrite_text: str | None = Field(
        default=None,
        description="补齐简称与指代后的检索改写问句（无实质变化时置空）",
    )
    # 四要素：操作对象、具体动作、期望结果、已知条件
    target_object: str = Field(
        description="核心操作对象（如问'如何调整员工的临时额度'，必须提取为'临时额度'而非'员工'）",
    )
    action: str = Field(description="具体业务动作（如申请、调整、查询、配置复核、更改邮箱）")
    expected_outcome: str = Field(default="", description="用户期望达成的业务结果")
    known_conditions: BusinessConditions = Field(default_factory=BusinessConditions)
    domain_route: KnowledgeDomainRoute = Field(
        default=KnowledgeDomainRoute.PLATFORM_MANUAL,
        description="目标知识域：platform_manual 或 data_service",
    )
    needs_clarification: bool = Field(
        default=False,
        description="仅当缺失关键条件且会改变下一步操作路径时为 True",
    )
    clarification_slot: str | None = Field(
        default=None,
        description="触发澄清时对应的缺失条件槽位名称",
    )
    clarification_question: str | None = Field(
        default=None,
        description="需向用户发起的克制澄清反问话术",
    )
    user_uncertain: bool = Field(
        default=False,
        description="用户是否明示'不清楚/不知道'待澄清条件（为 True 时解除阻塞并分情况作答）",
    )


class UnderstandingResult(BaseModel):
    """理解与拆题智能体（UnderstandingAgent）结构化输出契约."""

    parts: list[PartExtraction] = Field(min_length=1, description="拆分后的子问题列表")


# ==============================================================================
# 2. 双路检索与快慢分流结构
# ==============================================================================
class EvidenceRef(BaseModel):
    """单条知识证据引用（用于落库 `t_agent_search.evidence_refs` 与生成溯源）."""

    source_kind: KnowledgeSourceKind = Field(description="知识源类型：标准问答库 / 用户操作手册")
    route_key: KnowledgeDomainRoute = Field(description="业务知识域")
    entry_id: str = Field(description="知识条目不可变 ID")
    version: str | None = Field(default=None, description="知识库提供的原文版本")
    title: str = Field(default="", description="标准问句或手册章节标题")
    section_locator: str | None = Field(
        default=None,
        description="手册章节号定位（仅供后台留痕归因，严禁外露至用户正文）",
    )
    snippet: str = Field(description="核心原文摘录或已审核标准答复正文")
    score: float = Field(default=0.0, description="检索相关性得分")
    applicable_conditions: BusinessConditions = Field(default_factory=BusinessConditions)
    usage_role: EvidenceUsageRole = Field(default=EvidenceUsageRole.ADOPTED)

    @property
    def identity(self) -> tuple[str, str, str, str | None]:
        return self.source_kind.value, self.route_key.value, self.entry_id, self.version


class SingleTrackSearchResult(BaseModel):
    """子问题的单路（标准问答 或 操作手册）检索返回结构."""

    source_kind: KnowledgeSourceKind
    route_key: KnowledgeDomainRoute
    status: SearchStatus
    error_code: str | None = None
    query_used: str = ""
    candidates: list[EvidenceRef] = Field(default_factory=list)


class PartRetrievalDecision(BaseModel):
    """子问题双路检索后的覆盖度核对与快慢分流裁定结果."""

    part_seq: int
    channel: DispatchChannel
    strategy_id: str = Field(default="v1_default")
    direct_standard_answer: str | None = Field(
        default=None,
        description="命中直出快通道时可直接复用的已审核标准答复正文",
    )
    adopted_evidences: list[EvidenceRef] = Field(default_factory=list)
    supplementary_evidences: list[EvidenceRef] = Field(default_factory=list)
    conflict_evidences: list[EvidenceRef] = Field(default_factory=list)
    missing_aspect_note: str | None = Field(
        default=None,
        description="部分覆盖时明确指出的规则或步骤缺口说明",
    )

    def exclude_conflicts(self, previous: list[EvidenceRef]) -> None:
        blocked = {e.identity: e for e in previous + self.conflict_evidences}
        self.conflict_evidences = list(blocked.values())
        self.adopted_evidences = [e for e in self.adopted_evidences if e.identity not in blocked]
        self.supplementary_evidences = [
            e for e in self.supplementary_evidences if e.identity not in blocked
        ]
        if blocked and self.channel == DispatchChannel.FAST_DIRECT_QA:
            self.channel = DispatchChannel.REGULAR_COMPOSE
            self.direct_standard_answer = None


# ==============================================================================
# 3. 服务端缓冲生成与分层校验结构
# ==============================================================================
class ClaimSupport(BaseModel):
    part_seq: int = Field(ge=1)
    claim: str = Field(min_length=1)
    entry_id: str = Field(min_length=1)
    quote: str = Field(min_length=1)


class VerificationVerdict(BaseModel):
    """发送前分层校验（规则预检 + 按需语义复核）裁决结果."""

    model_config = ConfigDict(revalidate_instances="always")

    claim_support: list[ClaimSupport] = Field(default_factory=list)
    passed: bool = Field(strict=True, description="是否通过发送前校验")
    action: RepairAction = Field( description="下一步修复或放行动作")
    violated_rules: list[str] = Field(
        default_factory=list,
        description="命中的确定性违规项（如 leaked_section_no / copied_example_amount / missing_approval_premise）",
    )
    repair_instruction: str = Field(
        default="",
        description="供局部重写或重选证据使用的具体修正指令",
    )

    @model_validator(mode="after")
    def consistent_decision(self) -> VerificationVerdict:
        if self.passed != (self.action == RepairAction.PASS) or (
            self.passed and self.violated_rules
        ):
            raise ValueError("放行须同时明确通过、动作为 pass 且无未解决违规")
        return self

    @classmethod
    def unavailable(cls) -> VerificationVerdict:
        return cls(
            passed=False,
            action=RepairAction.DEGRADE_FALLBACK,
            violated_rules=["invalid_semantic_verdict"],
        )


class RecommendedItem(BaseModel):
    """对外下发的单条推荐题（首页通用推荐 或 答后动态追问推荐）."""

    impression_id: int | None = None
    card_id: int | None = None
    position_no: int = Field(ge=1)
    display_text: str


class TurnIntakeOutcome(BaseModel):
    """入口幂等受理结果契约（解耦仓储实现与主编排器）."""

    model_config = {"arbitrary_types_allowed": True}

    session_pk: int
    session_key: str
    turn: Any
    worker_token: str | None = None
    is_takeover: bool = False
    is_replayed: bool = False
    replayed_answer: str | None = None
    replayed_issue_ids: list[int] = Field(default_factory=list)
    replayed_recommendations: list[RecommendedItem] = Field(default_factory=list)


# ==============================================================================
# 4. 对外 HTTP / SSE 接口请求与响应契约
# ==============================================================================
class ChatRequest(BaseModel):
    """对话受理请求体（兼容原 `/agent/chat/stream` 与 `/agent/chat` 并扩展幂等与归因字段）."""

    user_id: str = Field(min_length=1, description="当前登录用户 ID")
    cornum: str = Field(default="", description="所属企业/公司编号")
    session_id: str | None = Field(default=None, description="会话标识，为空则新建会话")
    client_request_id: str = Field(
        default_factory=lambda: uuid.uuid4().hex,
        min_length=1,
        max_length=64,
        description="客户端请求幂等号（同一 session_id 下唯一防重；兼容旧前端缺省自动生成）",
    )
    query: str = Field(min_length=1, max_length=2000, description="用户提问内容")
    source: TurnSource = Field(default=TurnSource.USER_INPUT, description="提问入口来源")
    impression_id: int | None = Field(
        default=None,
        description="若通过点击推荐题发起，传入对应推荐项曝光 ID",
    )
    user_role: UserRole = Field(
        default=UserRole.UNKNOWN,
        description="前端/网关透传的当前登录账号角色（授权人/普通用户）",
    )
    permission_points: list[str] = Field(
        default_factory=list,
        description="前端/网关透传的账号菜单与操作权限资源点列表",
    )


class ChatSyncResponse(BaseModel):
    """同步对话接口 `/agent/chat` 响应体."""

    session_id: str
    turn_id: int
    issue_ids: list[int] = Field(default_factory=list)
    state: TurnState
    reply_kind: ReplyKind
    answer: str
    recommendations: list[RecommendedItem] = Field(default_factory=list)
    replayed: bool = Field(default=False, description="是否为幂等重放已有轮次结果")


class SessionResetRequest(BaseModel):
    """清空/重置会话请求体 `/agent/chat/reset`."""

    user_id: str = Field(min_length=1)
    cornum: str = Field(default="")
    session_id: str = Field(min_length=1)


class HomeRecommendationRequest(BaseModel):
    """拉取首页通用推荐题请求参数."""

    user_id: str = Field(min_length=1)
    cornum: str = Field(default="")
    session_id: str = Field(min_length=1)
    request_token: str = Field(min_length=1, max_length=64, description="推荐曝光幂等请求令牌")
    user_role: UserRole = Field(default=UserRole.UNKNOWN)
    limit: int = Field(default=4, ge=1, le=10)


class FeedbackSubmitRequest(BaseModel):
    """双层评价提交请求体（支持初次评价与改评追加）."""

    user_id: str = Field(min_length=1)
    cornum: str = Field(default="")
    session_id: str = Field(min_length=1)
    scope: FeedbackScope = Field(description="turn(轮次有用/无用) 或 issue(事项已解决/未解决)")
    turn_id: int | None = Field(default=None)
    issue_id: int | None = Field(default=None)
    feedback_value: FeedbackValue
    reason_codes: list[str] = Field(default_factory=list)
    raw_comment: str | None = Field(default=None, max_length=2000)
    idempotency_key: str = Field(min_length=1, max_length=64)

    @model_validator(mode="after")
    def validate_scope_binding(self) -> FeedbackSubmitRequest:
        """强校验评价层级与目标 ID、评价枚举值严格对齐."""
        if self.scope == FeedbackScope.TURN:
            if self.turn_id is None or self.issue_id is not None:
                raise ValueError("scope='turn' 时必须且只能提供 turn_id")
            if self.feedback_value not in (FeedbackValue.USEFUL, FeedbackValue.USELESS):
                raise ValueError("scope='turn' 时 feedback_value 仅允许 useful 或 useless")
        elif self.scope == FeedbackScope.ISSUE:
            if self.issue_id is None or self.turn_id is not None:
                raise ValueError("scope='issue' 时必须且只能提供 issue_id")
            if self.feedback_value not in (FeedbackValue.RESOLVED, FeedbackValue.UNRESOLVED):
                raise ValueError("scope='issue' 时 feedback_value 仅允许 resolved 或 unresolved")
        return self


class FeedbackSubmitResponse(BaseModel):
    """评价提交响应体（点【未解决】时区分继续规则解答 `continue_qa` 与转人工查个案 `cs_handoff`）."""

    feedback_id: int
    version_no: int
    next_action: Literal["none", "continue_qa", "cs_handoff"] = Field(default="none")
    suggested_followup_query: str | None = Field(default=None)
    cs_handoff_guide: str | None = None
    recorded_at: datetime


class CardCreateRequest(BaseModel):
    """新建运营推荐题卡请求体（初始状态默认为 `candidate`）."""

    display_question: str = Field(min_length=2, max_length=255)
    topic: str = Field(min_length=1, max_length=128)
    aliases: list[str] = Field(default_factory=list)
    conditions: BusinessConditions = Field(default_factory=BusinessConditions)
    source_refs: list[dict[str, Any]] = Field(default_factory=list)
    enable_home: bool = Field(default=False)
    enable_followup: bool = Field(default=True)
    priority: int = Field(default=100)


class CardStatusUpdateRequest(BaseModel):
    """推荐题卡状态流转与复测记录更新请求体（带 `expected_rev` 乐观锁保护）."""

    expected_rev: int = Field(ge=1)
    target_status: CardStatus
    source_refs: list[dict[str, Any]] | None = Field(default=None)
    verification: dict[str, Any] | None = Field(
        default=None,
        description="标准问法 + 同义问法 + 1 个易混业务问法复测记录",
    )


class CardResponse(BaseModel):
    """推荐题卡详情响应体."""

    id: int
    display_question: str
    topic: str
    status: CardStatus
    enable_home: bool
    enable_followup: bool
    priority: int
    rev: int

