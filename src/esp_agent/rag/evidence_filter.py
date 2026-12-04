"""双路检索证据富化、错业务过滤、结论冲突检测与定向重检词生成引擎（对齐方案第三章第 3 节与指标 3）.

本模块保持纯领域逻辑（零 HTTP / ORM 依赖），既服务于在线 `DualTrackRetriever`，
也可直接用于离线单环节指标 3（证据选用正确率）隔离评测。
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Literal

from esp_agent.domain.enums import CardLiabilityType, UserRole
from esp_agent.domain.schemas import BusinessConditions, EvidenceRef, PartExtraction
from esp_agent.understanding.normalizer import detect_action_label
from esp_agent.understanding.taxonomy import TOPIC_REGISTRY, match_topic_spec

_SECTION_EXTRACT_RE = re.compile(r"(?:第\s*)?(\d+(?:\.\d+)+)\s*(?:章节|节)?")

# 明确否定 vs 明确肯定词组（用于检测同一业务条件下的结论冲突）
_NEGATIVE_ASSERTIONS: tuple[str, ...] = (
    "不支持",
    "无法办理",
    "不可调整",
    "不能调整",
    "无法传输",
    "仅支持个人承债",
    "仅适用于国内系统",
)
_POSITIVE_ASSERTIONS: tuple[str, ...] = (
    "支持单位承债卡调整临时额度",
    "可调整单位承债临时额度",
    "支持concur",
    "适用于concur",
)


def enrich_evidence_metadata(ev: EvidenceRef) -> EvidenceRef:
    """从证据标题与正文中补全缺失的章节定位号 `section_locator` 与适用业务条件."""
    combined_text = f"{ev.title}\n{ev.snippet}"
    section = ev.section_locator
    if not section:
        match = _SECTION_EXTRACT_RE.search(combined_text)
        if match:
            section = match.group(1)

    conds = ev.applicable_conditions.model_copy(deep=True)
    if conds.liability_type == CardLiabilityType.UNKNOWN:
        has_personal = "个人承债" in combined_text or "个承卡" in combined_text
        has_corp = "单位承债" in combined_text or "公司承债" in combined_text or "公承卡" in combined_text
        if has_personal and not has_corp:
            conds.liability_type = CardLiabilityType.PERSONAL
        elif has_corp and not has_personal:
            conds.liability_type = CardLiabilityType.CORPORATE

    if conds.user_role == UserRole.UNKNOWN:
        only_auth = any(
            kw in combined_text
            for kw in ("仅限授权人", "仅授权人", "授权人用户可", "由公司授权人操作")
        ) and "普通用户" not in combined_text
        only_ord = "普通用户发起" in combined_text and "授权人" not in combined_text
        if only_auth:
            conds.user_role = UserRole.AUTHORIZER
        elif only_ord:
            conds.user_role = UserRole.ORDINARY

    if conds.is_group_customer is None:
        has_group = any(kw in combined_text for kw in ("集团型", "关联公司", "成员公司", "子公司"))
        has_single = "单家公司" in combined_text
        if has_group and not has_single:
            conds.is_group_customer = True
        elif has_single and not has_group:
            conds.is_group_customer = False

    if conds.has_approval_flow is None:
        has_flow_true = any(kw in combined_text for kw in ("已设置复核", "配置了审批", "启用复核流程后"))
        has_flow_false = any(kw in combined_text for kw in ("未设置复核", "未配置审批", "未启用复核流程时"))
        if has_flow_true and not has_flow_false:
            conds.has_approval_flow = True
        elif has_flow_false and not has_flow_true:
            conds.has_approval_flow = False

    return ev.model_copy(
        update={
            "section_locator": section,
            "applicable_conditions": conds,
        }
    )


def _find_spec_by_topic(topic: str):
    for spec in TOPIC_REGISTRY:
        if spec.topic == topic:
            return spec
    return None


def is_wrong_business_distractor(part: PartExtraction, ev: EvidenceRef) -> bool:
    """判定候选切片是否属于表面词召回的「异业务干扰项」或「概念混淆项」."""
    combined = f"{ev.title} {ev.snippet}".lower()

    # 1. 核心防跑偏：核对切片标题归属及正文中是否覆盖目标主题自身核心词
    if part.topic and part.topic not in ("general_consult", "unsupported_out_of_domain"):
        part_spec = _find_spec_by_topic(part.topic)
        part_has_own_kw = bool(
            part_spec and any(kw.lower() in combined for kw in part_spec.keywords)
        )
        title_has_own_kw = bool(
            part_spec and ev.title and any(kw.lower() in ev.title.lower() for kw in part_spec.keywords)
        )
        title_spec = match_topic_spec(ev.title) if ev.title else None
        body_spec = match_topic_spec(combined)

        def _is_allowed_approval_supplement(other_topic: str) -> bool:
            return other_topic == "approval_flow_config" and part.action in (
                "adjust",
                "cancel",
                "update",
                "apply",
                "explain_rule",
            )

        # (a) 章节标题明确属于其他业务模块（如标题为“5.4 员工编号管理”），且标题不含当前目标主题词 -> 剔除
        if (
            title_spec is not None
            and title_spec.topic != part.topic
            and not title_has_own_kw
            and not _is_allowed_approval_supplement(title_spec.topic)
        ):
            return True

        # (b) 正文完全未提及当前目标主题关键词，却命中了其他业务主题（如无标题切片纯讲员工编号模板） -> 剔除
        if (
            not part_has_own_kw
            and body_spec is not None
            and body_spec.topic != part.topic
            and not _is_allowed_approval_supplement(body_spec.topic)
        ):
            return True

    # 2. 防状态概念混淆（方案痛点 2）：问“员工与卡片页面的卡片有哪些状态”时，
    # 剔除仅描述“调额申请单审批中/处理中”而不涉及卡片自身状态的流程切片
    if part.topic == "card_query_and_status" and "状态" in part.question_text:
        mentions_card_status = any(
            kw in combined
            for kw in ("卡片状态", "卡片列表", "员工与卡片", "状态说明", "状态栏")
        )
        only_workflow_status = any(
            kw in combined for kw in ("案件提交成功后", "进入审批流程", "待办案件")
        )
        if only_workflow_status and not mentions_card_status:
            return True

    return False


def is_condition_compatible_for_direct_qa(part: PartExtraction, std_ev: EvidenceRef) -> bool:
    """严格核验标准问答切片是否满足「直出快通道」的动作一致性与条件完全匹配要求."""
    if part.user_uncertain:
        # 用户回复“不清楚”时需组合各分支自查路径，不走单一口径快通道直出
        return False

    combined = f"{std_ev.title} {std_ev.snippet}"
    # 1. 核对核心动作一致性：如用户问“怎么收费”，不能拿只讲“怎么对接系统”的标准问答直出
    if std_ev.title:
        ev_action = detect_action_label(std_ev.title)
        if (
            part.action != "consult"
            and ev_action != "consult"
            and part.action != ev_action
            and part.target_object not in std_ev.title
        ):
            return False

    p_cond = part.known_conditions
    e_cond = std_ev.applicable_conditions

    # 2. 核对卡片承债类型（如用户明确问“单位承债卡”，不能直接把仅写“个人承债卡操作步骤”的话术当直出答案）
    if (
        p_cond.liability_type != CardLiabilityType.UNKNOWN
        and e_cond.liability_type != CardLiabilityType.UNKNOWN
        and p_cond.liability_type != e_cond.liability_type
    ):
        # 除非该标准问答本身就是在回答“单位承债卡是否支持...”的规则判定话术
        if "单位承债" not in combined and "公司承债" not in combined:
            return False

    # 3. 核对用户角色（如用户明确问“普通用户”，不能用“仅限授权人”且未说明普通用户限制的操作话术盲目直出）
    if (
        p_cond.user_role != UserRole.UNKNOWN
        and e_cond.user_role != UserRole.UNKNOWN
        and p_cond.user_role != e_cond.user_role
    ):
        if "普通用户" not in combined or "授权人" not in combined:
            return False

    # 4. 核对集团 vs 单家公司
    if (
        p_cond.is_group_customer is not None
        and e_cond.is_group_customer is not None
        and p_cond.is_group_customer != e_cond.is_group_customer
    ):
        return False

    # 5. 核对审批流配置状态
    if (
        p_cond.has_approval_flow is not None
        and e_cond.has_approval_flow is not None
        and p_cond.has_approval_flow != e_cond.has_approval_flow
    ):
        return False

    # 6. 核对权限资源点（方案 3.3：承债类型、角色、权限资源点完全匹配才可直出）
    if (
        p_cond.permission_points
        and e_cond.permission_points
        and not set(e_cond.permission_points).issubset(set(p_cond.permission_points))
    ):
        return False

    return True


def filter_candidates_for_part(
    part: PartExtraction,
    candidates: Sequence[EvidenceRef],
) -> tuple[list[EvidenceRef], list[EvidenceRef]]:
    """对单路召回候选列表执行元数据富化与错业务剔除.

    返回 `(valid_candidates, rejected_distractors)`。
    """
    valid: list[EvidenceRef] = []
    rejected: list[EvidenceRef] = []

    for raw_ev in candidates:
        ev = enrich_evidence_metadata(raw_ev)
        if is_wrong_business_distractor(part, ev):
            rejected.append(ev)
            continue

        # 若用户已明示承债类型（如单位承债卡），而手册切片纯属另一承债类型操作步骤且不涉及当前卡种规则，降权剔除防止误导生成
        p_liab = part.known_conditions.liability_type
        e_liab = ev.applicable_conditions.liability_type
        if (
            p_liab != CardLiabilityType.UNKNOWN
            and e_liab != CardLiabilityType.UNKNOWN
            and p_liab != e_liab
            and "单位承债" not in ev.snippet
            and part.action != "check_eligibility"
        ):
            rejected.append(ev)
            continue

        valid.append(ev)

    return valid, rejected


ConflictKind = Literal["none", "condition_branch", "direct_conflict"]


def detect_cross_source_conflict(std_ev: EvidenceRef, manual_ev: EvidenceRef) -> ConflictKind:
    """检测标准问答与操作手册切片之间是否存在结论冲突，并区分「条件差异分支」与「同条件直接矛盾」."""
    s_cond = std_ev.applicable_conditions
    m_cond = manual_ev.applicable_conditions

    # 若两者的适用角色或审批配置本就不同（如一个讲授权人直接生效，一个讲普通用户需复核），属于按条件分情况作答
    role_differs = (
        s_cond.user_role != UserRole.UNKNOWN
        and m_cond.user_role != UserRole.UNKNOWN
        and s_cond.user_role != m_cond.user_role
    )
    flow_differs = (
        s_cond.has_approval_flow is not None
        and m_cond.has_approval_flow is not None
        and s_cond.has_approval_flow != m_cond.has_approval_flow
    )
    group_differs = (
        s_cond.is_group_customer is not None
        and m_cond.is_group_customer is not None
        and s_cond.is_group_customer != m_cond.is_group_customer
    )
    if role_differs or flow_differs or group_differs:
        return "condition_branch"

    s_text = std_ev.snippet.lower()
    m_text = manual_ev.snippet.lower()

    # 冲突模式 1：生效时效直接冲突——手册片面断言“实时生效/立即生效”（无审批/复核前提），而标准问答明确“需复核/审批通过后生效”
    manual_unconditional_immediate = (
        ("实时生效" in m_text or "立即生效" in m_text)
        and "审批" not in m_text
        and "复核" not in m_text
    )
    std_requires_approval = any(
        kw in s_text for kw in ("需经复核", "需审批通过后生效", "须待审批", "复核后方可生效", "审批流")
    )
    if manual_unconditional_immediate and std_requires_approval:
        return "direct_conflict"

    # 冲突模式 2：准入/支持性正反直接矛盾（如一方写“不支持/无法办理/仅支持个人承债”，另一方写“支持单位承债/可办理”）
    s_neg = any(neg in s_text for neg in _NEGATIVE_ASSERTIONS)
    m_pos = any(pos in m_text for pos in _POSITIVE_ASSERTIONS)
    s_pos = any(pos in s_text for pos in _POSITIVE_ASSERTIONS)
    m_neg = any(neg in m_text for neg in _NEGATIVE_ASSERTIONS)
    if (s_neg and m_pos) or (s_pos and m_neg):
        return "direct_conflict"

    return "none"


_ACTION_DISPLAY_MAP: dict[str, str] = {
    "adjust": "调整操作步骤与审批生效条件",
    "apply": "申请开通流程与办理条件",
    "prepare_materials": "申请材料与签署文件要求",
    "consult_fee_and_discount": "收费标准与减免优惠规则",
    "integrate_system": "系统对接方式与数据文件格式",
    "configure": "配置方法与操作路径",
    "update": "修改维护步骤与权限要求",
    "cancel": "注销办理步骤与复核规则",
    "export": "数据导出步骤与角色权限",
    "query": "查询菜单入口与筛选步骤",
    "check_eligibility": "业务支持范围与适用卡种规则",
    "explain_rule": "业务规则与流转原因说明",
}


def build_targeted_research_query(
    part: PartExtraction,
    *,
    tried_queries: set[str],
) -> str | None:
    """当首轮召回仅命中错业务干扰或未命中时，提取核心对象+动作+限定词构造定向重检词 `query_override`."""
    if part.domain_route.value == "unsupported" or part.topic == "unsupported_out_of_domain":
        return None

    canonical_keywords: list[str] = []
    for spec in TOPIC_REGISTRY:
        if spec.topic == part.topic:
            canonical_keywords.append(spec.canonical_object)
            if spec.keywords:
                canonical_keywords.append(spec.keywords[0])
            break
    if not canonical_keywords and part.target_object:
        canonical_keywords.append(part.target_object)

    cond_terms: list[str] = []
    conds = part.known_conditions
    if conds.liability_type == CardLiabilityType.PERSONAL:
        cond_terms.append("个人承债商务卡")
    elif conds.liability_type == CardLiabilityType.CORPORATE:
        cond_terms.append("单位承债商务卡")

    if conds.user_role == UserRole.AUTHORIZER:
        cond_terms.append("授权人")
    elif conds.user_role == UserRole.ORDINARY:
        cond_terms.append("普通用户")

    if conds.is_group_customer is True:
        cond_terms.append("集团客户")

    action_phrase = _ACTION_DISPLAY_MAP.get(part.action, "操作指引与业务规则")
    domain_prefix = (
        "商务卡数据服务" if part.domain_route.value == "data_service" else "商务卡企业服务平台"
    )

    dedup_obj = " ".join(dict.fromkeys(canonical_keywords))
    parts_str = " ".join(x for x in (domain_prefix, *cond_terms, dedup_obj, action_phrase) if x)
    candidate = parts_str.strip()

    normalized_tried = {q.strip().lower() for q in tried_queries if q.strip()}
    if not candidate or candidate.lower() in normalized_tried:
        return None
    return candidate
