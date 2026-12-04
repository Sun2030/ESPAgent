"""双路检索证据富化、错业务过滤、结论冲突检测与定向重检词生成引擎（对齐方案第三章第 3 节与指标 3）.

本模块保持纯领域逻辑（零 HTTP / ORM 依赖），既服务于在线 `DualTrackRetriever`，
也可直接用于离线单环节指标 3（证据选用正确率）隔离评测。
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Literal

from esp_agent.domain.enums import (
    CardLiabilityType,
    EvidenceUsageRole,
    KnowledgeSourceKind,
    UserRole,
)
from esp_agent.domain.schemas import EvidenceRef, PartExtraction
from esp_agent.understanding.normalizer import detect_action_label
from esp_agent.understanding.taxonomy import TOPIC_REGISTRY, match_topic_spec

_SECTION_EXTRACT_RE = re.compile(r"(?:第\s*)?(\d+(?:\.\d+)+)\s*(?:章节|节)?")

# Verify the requested result against the answer body. A FAQ title alone is insufficient.
_ACTION_ANSWERS = {
    "consult_fee_and_discount": r"收费|费用|免费|优惠|减免|[元万]/年|计费|费率",
    "prepare_materials": r"申请函|协议|签署|盖章|身份证|材料清单|提供.{0,12}(证明|文件)",
    "integrate_system": r"对接|卡组织数据文件|VCF4|CDF3|eGmis|接口",
    "effect_time": r"生效|到账|完成时间",
    "list_status": r"正常|已注销|管制|卡片状态包括",
    "check_eligibility": r"可以|可在|可通过|允许|支持|适用|不能|不可|无法|仅限|仅能|可调",
    "explain_rule": r"因为|由于|原因|取决于|需|若|如|权限|仅",
}
_STEP_CUE = re.compile(
    r"可在|在「|进入|点击|登录|打开|选择|通过.{0,18}(菜单|平台|联系)|菜单|页面|路径|填写|签署|发送至|提交至|联系.{0,10}(客户经理|银行|客服)"
)
_PROCEDURAL = {"apply", "adjust", "configure", "update", "query", "cancel", "export"}


def requested_action(part: PartExtraction) -> str:
    q = part.question_text
    for pattern, action in (
        (r"如何收费|怎么收费|多少钱|费用|计费|费率|优惠|减免", "consult_fee_and_discount"),
        (
            r"哪些材料|什么材料|要.{0,3}材料|哪些资料|什么文件|签.{0,4}(协议|申请函)",
            "prepare_materials",
        ),
        (r"何时生效|什么时候.{0,3}生效|多久.{0,4}生效", "effect_time"),
        (r"哪些状态|什么状态|状态有哪些", "list_status"),
        (r"为什么|为何|什么原因", "explain_rule"),
        (r"能否|能不能|是否支持|可以.{0,24}吗|支持.{0,14}吗", "check_eligibility"),
    ):
        if re.search(pattern, q):
            return action
    return part.action if part.action != "consult" else detect_action_label(q)


def covers_requested_action(part: PartExtraction, answer: str) -> bool:
    action = requested_action(part)
    if action == "consult_fee_and_discount" and not re.search(r"优惠|减免", part.question_text):
        return bool(
            re.search(
                r"(?:按|每).{0,10}(?:收费|计费)|免费(?!申请函)|收费标准|费用为|年费|免收|[元万]/年|元|费率|不收费|收费.{0,6}(?:未|待).{0,6}(?:核实|确认)",
                answer,
            )
        )
    if action in _PROCEDURAL:
        # A capability statement containing only the word "页面" is not an instruction.
        return bool(
            _STEP_CUE.search(answer)
            and re.search(
                r"进入|点击|登录|打开|选择|通过|在.{1,20}(?:查看|操作|申请|设置|调整|修改)|填写|签署|提交至|联系|寄送|勾选",
                answer,
            )
        )
    pattern = _ACTION_ANSWERS.get(action)
    return bool(re.search(pattern, answer, re.I)) if pattern else bool(answer.strip())


def mentions_target(part: PartExtraction, text: str) -> bool:
    spec = _find_spec_by_topic(part.topic)
    terms = [part.target_object, *(spec.keywords if spec else ())]
    if part.topic == "card_cancel" and "注销" in text:
        return True
    return any(t and t.lower() in text.lower() for t in terms)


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
        only_ord = any(kw in combined_text for kw in ("普通用户发起", "仅普通用户", "仅限普通用户")) and "授权人" not in combined_text
        if only_auth:
            conds.user_role = UserRole.AUTHORIZER
        elif only_ord:
            conds.user_role = UserRole.ORDINARY

    if conds.is_group_customer is None:
        group_text = re.sub(r"非集团(?:型|客户)?", "", combined_text)
        has_group = any(
            kw in group_text for kw in ("集团型", "集团客户", "关联公司", "成员公司", "子公司")
        )
        has_single = any(kw in combined_text for kw in ("单家公司", "非集团"))
        if has_group and not has_single:
            conds.is_group_customer = True
        elif has_single and not has_group:
            conds.is_group_customer = False

    if conds.has_approval_flow is None:
        # A late branch in a general guide is not a restriction on the entire chapter.
        scope = ev.title + "\n" + re.split(r"[。；;]", ev.snippet, maxsplit=1)[0]
        enabled = r"(?:已配置|配置了|已设置|已启用)(?:审批|复核)"
        disabled = r"(?:未配置|未设置|未启用)(?:审批|复核)"
        if re.search(enabled, scope) and not re.search(disabled, combined_text):
            conds.has_approval_flow = True
        elif re.search(disabled, scope) and not re.search(enabled, combined_text):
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

    # 2. 防状态概念混淆（实测痛点 2）：问“员工与卡片页面的卡片有哪些状态”时，
    # 剔除仅描述“调额申请单审批中/处理中”而不涉及卡片自身状态的流程切片
    if part.topic == "card_query_and_status" and "状态" in part.question_text:
        mentions_card_status = any(
            kw in combined for kw in ("卡片状态", "已注销", "管制状态", "员工与卡片")
        )
        only_workflow_status = any(
            kw in combined for kw in ("案件提交成功后", "进入审批流程", "待办案件")
        )
        if only_workflow_status and not mentions_card_status:
            return True

    return False


def is_condition_compatible_for_direct_qa(part: PartExtraction, std_ev: EvidenceRef) -> bool:
    """严格核验标准问答切片是否满足「直出快通道」的动作一致性与条件完全匹配要求."""
    if part.user_uncertain or not part.target_object or std_ev.entry_id.startswith(("unknown", "content-sha256:")):
        # 用户回复“不清楚”时需组合各分支自查路径，不走单一口径快通道直出
        return False

    text = f"{std_ev.title} {std_ev.snippet}"
    if std_ev.route_key != part.domain_route or not mentions_target(part, text):
        return False
    if not covers_requested_action(part, std_ev.snippet):
        return False
    title_action = detect_action_label(std_ev.title)
    action = requested_action(part)
    if action in _PROCEDURAL and title_action in _PROCEDURAL and title_action != action:
        return False
    result_verbs = {
        "adjust": "调整|调额|调高|设置额度",
        "apply": "申请|签署|开通|提交|寄送",
        "update": "修改|编辑|更改|重置|维护|更新|保存|设置新",
        "cancel": "注销|销卡",
        "export": "导出|下载",
        "configure": "配置|设置|保存",
        "query": "查询|查看|筛选|展示",
    }
    if action in result_verbs and not re.search(result_verbs[action], std_ev.snippet):
        return False

    p, e = part.known_conditions, std_ev.applicable_conditions
    for name, unspecified in (
        ("liability_type", CardLiabilityType.UNKNOWN),
        ("user_role", UserRole.UNKNOWN),
        ("is_group_customer", None),
        ("has_approval_flow", None),
    ):
        required = getattr(e, name)
        if required != unspecified and getattr(p, name) != required:
            return False
    return set(e.permission_points).issubset(p.permission_points)


def scope_evidence_for_answer(part: PartExtraction, ev: EvidenceRef, text: str) -> str:
    """Attach restricted applicability before publishing a verbatim excerpt."""
    conditions = enrich_evidence_metadata(ev).applicable_conditions
    p = part.known_conditions
    labels = []
    for name, unknown, names in (
        (
            "user_role",
            UserRole.UNKNOWN,
            {UserRole.AUTHORIZER: "授权人", UserRole.ORDINARY: "普通用户"},
        ),
        (
            "liability_type",
            CardLiabilityType.UNKNOWN,
            {CardLiabilityType.PERSONAL: "个人承债卡", CardLiabilityType.CORPORATE: "单位承债卡"},
        ),
        ("is_group_customer", None, {True: "集团型客户", False: "非集团型客户"}),
        ("has_approval_flow", None, {True: "已配置审批流程", False: "未配置审批流程"}),
    ):
        bound, wanted = getattr(conditions, name), getattr(p, name)
        if bound == unknown:
            continue
        if wanted != unknown and bound != wanted:
            return ""
        if wanted == unknown:
            labels.append(names[bound])
    if conditions.permission_points:
        if p.permission_points and not set(conditions.permission_points).issubset(
            p.permission_points
        ):
            return ""
        labels.append("具备权限 " + "、".join(conditions.permission_points))
    return ("适用条件为" + "、".join(labels) + "。" if labels else "") + text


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
        if (
            ev.route_key != part.domain_route
            or not ev.snippet.strip()
            or is_wrong_business_distractor(part, ev)
        ):
            rejected.append(ev)
            continue

        # 若用户已明示承债类型（如单位承债卡），而手册切片纯属另一承债类型操作步骤且不涉及当前卡种规则，降权剔除防止误导生成
        p_liab = part.known_conditions.liability_type
        e_liab = ev.applicable_conditions.liability_type
        if (
            p_liab != CardLiabilityType.UNKNOWN
            and e_liab != CardLiabilityType.UNKNOWN
            and p_liab != e_liab
            and requested_action(part) != "check_eligibility"
        ):
            rejected.append(ev)
            continue

        valid.append(ev)

    unique = {}
    for ev in sorted(valid, key=lambda candidate: -candidate.score):
        unique.setdefault(ev.identity, ev)
    return list(unique.values()), rejected


ConflictKind = Literal["none", "condition_branch", "direct_conflict"]


def detect_cross_source_conflict(std_ev: EvidenceRef, manual_ev: EvidenceRef) -> ConflictKind:
    """检测标准问答与操作手册切片之间是否存在结论冲突，并区分「条件差异分支」与「同条件直接矛盾」."""
    s_cond = std_ev.applicable_conditions
    m_cond = manual_ev.applicable_conditions

    # 若两者的适用角色或审批配置本就不同（如一个讲授权人直接生效，一个讲普通用户需复核），属于按条件分情况作答
    for name, unspecified in (
        ("user_role", UserRole.UNKNOWN),
        ("has_approval_flow", None),
        ("is_group_customer", None),
        ("liability_type", CardLiabilityType.UNKNOWN),
    ):
        left, right = getattr(s_cond, name), getattr(m_cond, name)
        if left != unspecified and right != unspecified and left != right:
            # An explicit exclusive eligibility rule also makes a claim about the other card type.
            if name == "liability_type" and any(re.search(r"(?:仅|只)支持(?:个人|单位|公司)承债", ev.snippet)
                                                for ev in (std_ev, manual_ev)):
                continue
            return "condition_branch"

    def claims(ev: EvidenceRef) -> dict[tuple[str, str], set[bool]]:
        result: dict[tuple[str, str], set[bool]] = {}
        for clause in re.split(r"[。；;\n]", ev.snippet.lower()):
            scope = ""
            if re.search(r"(未|无|没)(?:设置|配置|启用)?(?:复核|审批)", clause):
                scope = "no_flow"
            elif re.search(r"(?:若|如|已)(?:企业)?(?:已)?(?:设置|配置|启用)(?:复核|审批)", clause):
                scope = "flow"
            for only_type, other_type in (("个人承债", "单位承债"), ("单位承债", "个人承债")):
                if re.search(r"(?:仅|只)支持" + only_type, clause):
                    result.setdefault((other_type, scope), set()).add(False)
            for subject in ("concur", "实时同步", "单位承债", "个人承债", "国内系统"):
                if subject in clause:
                    # 一个支持谓词仅支配它所在的短句。
                    for item in re.split(r"[，,、]|但|而", clause):
                        if subject in item and re.search(
                            r"支持|适用|可调整|可办理|无法|不能", item
                        ):
                            negative = re.search(r"不支持|不适用|不可|不能|无法", item)
                            result.setdefault((subject, scope), set()).add(not bool(negative))
            if re.search(r"(?:立即|实时|即时)生效|无需.{0,5}(审批|复核)", clause):
                result.setdefault(("approval", scope), set()).add(False)
            if re.search(
                r"(?:需经?|须待?|待).{0,12}(审批|复核)|(?:审批|复核)(?:通过)?后.{0,5}生效", clause
            ) and not re.search(r"无需|不需|不必", clause):
                result.setdefault(("approval", scope), set()).add(True)
        return result

    manual_claims = claims(manual_ev)
    for (subject, scope), left in claims(std_ev).items():
        for (other, other_scope), right in manual_claims.items():
            if subject == other and (scope == other_scope or not scope or not other_scope):
                if left.isdisjoint(right):
                    return "direct_conflict"
    return "none"


def adjudicate_conflicts(
    candidates: Sequence[EvidenceRef],
) -> tuple[list[EvidenceRef], list[EvidenceRef], list[EvidenceRef], bool]:
    """Compare every manual with every relevant ruling before selection, including during repairs."""
    standards = [e for e in candidates if e.source_kind == KnowledgeSourceKind.STANDARD_QA]
    manuals = [e for e in candidates if e.source_kind == KnowledgeSourceKind.USER_MANUAL]
    winners, compatible, rejected = {}, [], []
    branch = False
    for manual in manuals:
        results = [(s, detect_cross_source_conflict(s, manual)) for s in standards]
        ruling = [s for s, result in results if result == "direct_conflict"]
        if ruling:
            winners.update((s.identity, s) for s in ruling)
            rejected.append(manual.model_copy(update={"usage_role": EvidenceUsageRole.CONFLICT}))
        else:
            compatible.append(manual)
            branch |= any(result == "condition_branch" for _, result in results)
    return list(winners.values()), compatible, rejected, branch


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
