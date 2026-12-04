"""商务卡智能客服业务主题分类与知识域路由规则表.

覆盖「商务卡企业服务平台」(`platform_manual`) 与「商务卡数据服务」(`data_service`)
两大核心知识域的 14 类标准业务主题，提供表面词消歧与核心宾语校准底座。
"""

from __future__ import annotations

from dataclasses import dataclass

from esp_agent.domain.enums import KnowledgeDomainRoute


@dataclass(frozen=True, slots=True)
class TopicSpec:
    """标准业务主题元数据定义."""

    topic: str
    canonical_object: str
    default_intent: str
    domain_route: KnowledgeDomainRoute
    keywords: tuple[str, ...]


# 按匹配优先级排列：越具体、越易被表面词干扰的主题越靠前
TOPIC_REGISTRY: tuple[TopicSpec, ...] = (
    # --- 1. 易受“员工”表面词干扰的高危主题（优先匹配核心宾语） ---
    TopicSpec(
        topic="temp_limit_adjust",
        canonical_object="临时额度",
        default_intent="adjust_temp_limit",
        domain_route=KnowledgeDomainRoute.PLATFORM_MANUAL,
        keywords=("临时额度", "临额"),
    ),
    TopicSpec(
        topic="fixed_limit_adjust",
        canonical_object="固定额度",
        default_intent="adjust_fixed_limit",
        domain_route=KnowledgeDomainRoute.PLATFORM_MANUAL,
        keywords=("固定额度", "固额", "永久额度"),
    ),
    TopicSpec(
        topic="employee_id_manage",
        canonical_object="员工编号",
        default_intent="maintain_employee_id",
        domain_route=KnowledgeDomainRoute.PLATFORM_MANUAL,
        keywords=("员工编号", "员工工号", "批量更新员工编号", "维护员工编号"),
    ),
    # --- 2. 商务卡数据服务域 (`data_service`) ---
    TopicSpec(
        topic="data_service_integration",
        canonical_object="数据服务系统对接",
        default_intent="consult_data_integration",
        domain_route=KnowledgeDomainRoute.DATA_SERVICE,
        keywords=("concur", "vcf4", "cdf3", "egmis", "卡组织数据文件", "汇联易", "云简", "sap对接", "系统对接"),
    ),
    TopicSpec(
        topic="data_service_apply_and_fee",
        canonical_object="商务卡数据服务",
        default_intent="consult_data_service",
        domain_route=KnowledgeDomainRoute.DATA_SERVICE,
        keywords=("数据服务", "出账主体", "收费的数据服务申请函", "免费的数据服务申请函", "战略减免"),
    ),
    # --- 3. 商务卡企业服务平台其他核心业务域 (`platform_manual`) ---
    TopicSpec(
        topic="bill_email_update",
        canonical_object="账单接收人邮箱",
        default_intent="update_bill_email",
        domain_route=KnowledgeDomainRoute.PLATFORM_MANUAL,
        keywords=("账单接收人", "接收人邮箱", "账单邮箱"),
    ),
    TopicSpec(
        topic="bill_detail_query",
        canonical_object="已出账单明细交易",
        default_intent="query_bill_details",
        domain_route=KnowledgeDomainRoute.PLATFORM_MANUAL,
        keywords=("已出账单", "账单明细", "员工账单明细", "交易明细"),
    ),
    TopicSpec(
        topic="points_query",
        canonical_object="公司积分",
        default_intent="query_company_points",
        domain_route=KnowledgeDomainRoute.PLATFORM_MANUAL,
        keywords=("快到期积分", "公司积分", "积分查询", "积分余额"),
    ),
    TopicSpec(
        topic="card_cancel",
        canonical_object="商务卡注销",
        default_intent="cancel_card",
        domain_route=KnowledgeDomainRoute.PLATFORM_MANUAL,
        keywords=("注销卡片", "卡片注销", "销卡"),
    ),
    TopicSpec(
        topic="approval_flow_config",
        canonical_object="审批复核流程",
        default_intent="configure_approval_flow",
        domain_route=KnowledgeDomainRoute.PLATFORM_MANUAL,
        keywords=("二级复核", "审批流程", "复核流程", "我的业务复核", "流程设置", "配置流程"),
    ),
    TopicSpec(
        topic="apply_progress_query",
        canonical_object="申请进度",
        default_intent="query_application_progress",
        domain_route=KnowledgeDomainRoute.PLATFORM_MANUAL,
        keywords=("申请进度", "办卡进度", "进件进度"),
    ),
    TopicSpec(
        topic="card_apply",
        canonical_object="商务卡办卡申请",
        default_intent="apply_new_card",
        domain_route=KnowledgeDomainRoute.PLATFORM_MANUAL,
        keywords=(
            "申请办卡",
            "办理商务卡",
            "申请商务卡",
            "新办卡",
            "新办商务卡",
            "员工办卡",
            "给员工办卡",
            "开卡申请",
            "申请新卡",
            "办卡流程",
        ),
    ),
    TopicSpec(
        topic="user_password_manage",
        canonical_object="登录密码与用户管理",
        default_intent="manage_user_or_password",
        domain_route=KnowledgeDomainRoute.PLATFORM_MANUAL,
        keywords=("修改密码", "修改用户密码", "重置登录密码", "管理普通用户", "配置用户"),
    ),
    TopicSpec(
        topic="card_query_and_status",
        canonical_object="员工与卡片信息",
        default_intent="query_cards_or_status",
        domain_route=KnowledgeDomainRoute.PLATFORM_MANUAL,
        keywords=("卡片有哪些状态", "卡片状态", "全部卡片", "员工与卡片", "导出卡片"),
    ),
)

OUT_OF_DOMAIN_KEYWORDS: tuple[str, ...] = (
    "今天天气",
    "股票推荐",
    "基金定投",
    "房贷利率",
    "写一首诗",
)

# 属于「业务申请/办理类」的主题集合：当同一会话同时存在 >=2 类此类事项且用户笼统问“申请进度/审批进度”时需澄清
APPLICATION_CAPABLE_TOPICS: frozenset[str] = frozenset(
    {
        "temp_limit_adjust",
        "fixed_limit_adjust",
        "card_cancel",
        "employee_id_manage",
        "data_service_apply_and_fee",
        "card_apply",
    }
)


def match_topic_spec(text: str) -> TopicSpec | None:
    """按优先级匹配文本对应的标准业务主题规格."""
    lowered = text.lower()
    for spec in TOPIC_REGISTRY:
        if any(kw in lowered for kw in spec.keywords):
            return spec
    return None


def is_explicitly_out_of_domain(text: str) -> bool:
    """检测明显超出商务卡企服平台与数据服务范围的无关请求."""
    lowered = text.lower()
    return any(kw in lowered for kw in OUT_OF_DOMAIN_KEYWORDS)
