"""一期核心领域枚举定义（对齐《商务卡智能客服一期改造技术方案》）."""

from __future__ import annotations

from enum import StrEnum


class UserRole(StrEnum):
    """商务卡企业服务平台用户角色."""

    AUTHORIZER = "authorizer"  # 企业授权人
    ORDINARY = "ordinary"  # 普通用户
    UNKNOWN = "unknown"  # 尚未确认


class CardLiabilityType(StrEnum):
    """卡片承债类型（决定可办业务范围，如个人承债卡可调临额、单位承债卡可调固额）."""

    PERSONAL = "personal_liability"  # 个人承债卡
    CORPORATE = "corporate_liability"  # 单位承债卡
    UNKNOWN = "unknown"


class IssueLifecycle(StrEnum):
    """咨询事项（Issue）系统流程状态（与用户主观评价“已解决”解耦）."""

    ACTIVE = "active"
    AWAITING_CLARIFICATION = "awaiting_clarification"  # 待补充
    CLOSED = "closed"


class TurnState(StrEnum):
    """交互轮次（Turn）状态机：已受理 → 理解中 → 检索中 → 生成中 → 校验中 → 已发布."""

    ACCEPTED = "accepted"
    UNDERSTANDING = "understanding"
    RETRIEVING = "retrieving"
    GENERATING = "generating"
    VERIFYING = "verifying"
    PUBLISHED = "published"
    FAILED = "failed"


class TurnSource(StrEnum):
    """轮次提问入口来源（区分用户主动输入与点击推荐题计数）."""

    USER_INPUT = "user_input"
    HOME_CARD = "home_card"
    FOLLOWUP_CARD = "followup_card"


class ContextTransitionKind(StrEnum):
    """多轮上下文判定类型."""

    NEW_ISSUE = "new_issue"  # 新开事项
    FOLLOWUP = "followup"  # 延续追问
    SUPPLEMENT_CONDITION = "supplement_condition"  # 补充条件
    CORRECT_CONDITION = "correct_condition"  # 纠正前文条件


class ReplyKind(StrEnum):
    """正式发布答复类型."""

    DIRECT_QA = "direct_qa"  # 标准问答直出快通道
    COMPOSED_ANSWER = "composed_answer"  # 常规组合生成通道
    CLARIFICATION = "clarification"  # 澄清反问（事项置为待补充）
    LIMITED_ANSWER = "limited_answer"  # 收敛降级：仅含已证实内容的有限答复
    CS_HANDOFF = "cs_handoff"  # 兜底通道：人工客服指引


class KnowledgeDomainRoute(StrEnum):
    """保留现有两大核心业务知识域."""

    PLATFORM_MANUAL = "platform_manual"  # 商务卡企业服务平台
    DATA_SERVICE = "data_service"  # 商务卡数据服务
    UNSUPPORTED = "unsupported"  # 超出两大知识域范围


class KnowledgeSourceKind(StrEnum):
    """双路并行检索知识源类型."""

    STANDARD_QA = "standard_qa"  # 已审核标准问答库（权威成品话术）
    USER_MANUAL = "user_manual"  # 用户操作手册（补充菜单与操作步骤）


class SearchStatus(StrEnum):
    """单路检索状态（严格将接口异常与无命中分开登记）."""

    HIT = "hit"
    NO_HIT = "no_hit"
    ERROR = "error"


class EvidenceUsageRole(StrEnum):
    """落库核心证据引用的用途分类."""

    ADOPTED = "adopted"  # 最终采纳依据
    SUPPLEMENTARY = "supplementary"  # 补充细节依据
    CONFLICT = "conflict"  # 关键冲突留存备查依据


class DispatchChannel(StrEnum):
    """双路检索后的快慢分流裁定结果."""

    FAST_DIRECT_QA = "fast_direct_qa"  # 直出快通道（省去模型生成与全文复审）
    REGULAR_COMPOSE = "regular_compose"  # 常规服务端缓冲生成通道
    TARGETED_RE_SEARCH = "targeted_re_search"  # 提取新条件定向重检
    FALLBACK_CHANNEL = "fallback_channel"  # 证据缺口或检索源异常兜底通道


class RepairAction(StrEnum):
    """完稿语义校验不通过时的靶向修复动作."""

    PASS = "pass"  # 校验通过，允许原子发布
    PARTIAL_REWRITE = "partial_rewrite"  # 证据正确但遗漏前提（如审批流）：局部重写
    RESELECT_EVIDENCE = "reselect_evidence"  # 候选池另有正确业务证据：重选证据重答
    TARGETED_RE_SEARCH = "targeted_re_search"  # 候选池缺依据且可提取新词：定向重检
    DEGRADE_FALLBACK = "degrade_fallback"  # 同类错误重复且无新证据：收敛降级为有限答复/客服指引


class CardStatus(StrEnum):
    """推荐题卡运营状态：候选 → 待核实 → 已上架（异常可暂停）."""

    CANDIDATE = "candidate"
    PENDING_VERIFY = "pending_verify"
    PUBLISHED = "published"
    PAUSED = "paused"


class ImpressionSurface(StrEnum):
    """推荐题下发展示位."""

    HOME = "home"  # 首页通用推荐
    FOLLOWUP = "followup"  # 答后动态追问推荐


class FeedbackScope(StrEnum):
    """双层评价绑定层级."""

    TURN = "turn"  # 【有用 / 无用】绑定具体答复轮次
    ISSUE = "issue"  # 【已解决 / 未解决】绑定咨询事项


class FeedbackValue(StrEnum):
    """评价枚举值."""

    USEFUL = "useful"
    USELESS = "useless"
    RESOLVED = "resolved"
    UNRESOLVED = "unresolved"


class FailureRootCause(StrEnum):
    """质量指标 8：不合格答复唯一可证实主因分类."""

    UNDERSTANDING_BIAS = "understanding_bias"  # 理解偏差
    KNOWLEDGE_GAP = "knowledge_gap"  # 知识缺口
    RETRIEVAL_SELECTION = "retrieval_selection"  # 检索选据
    GENERATION_VERIFICATION = "generation_verification"  # 生成校验
    SERVICE_ERROR = "service_error"  # 服务异常
    PENDING_AUDIT = "pending_audit"  # 待核
