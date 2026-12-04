"""意图拆解规范化、表面词防带偏校准、事实防污染清洗与克制澄清守卫（对齐方案第三章第 2 节）.

核心能力：
1. 表面词防带偏校准：确保“如何调整员工的临时额度”稳定提取 `target_object='临时额度'`、`topic='temp_limit_adjust'`，绝不落入 `employee_id_manage`。
2. 多诉求智能切分：仅在前后子句均为独立疑问诉求时拆分（避免把“如果配了复核，怎么查进度”的条件状语误拆成独立子问）。
3. 事实防污染清洗：仅保留用户当前文本明示、网关透传或已确认事项快照中的条件，剔除模型自行脑补的条件。
4. 克制追问与“不清楚”破环：简单两分支问题直接抑制反问；多申请事项并存问“查进度”时触发反问；用户补充槽位或回答“不清楚/不知道”时解除阻塞。
"""

from __future__ import annotations

import re
from collections.abc import Sequence

from esp_agent.domain.enums import (
    CardLiabilityType,
    ContextTransitionKind,
    IssueLifecycle,
    KnowledgeDomainRoute,
    UserRole,
)
from esp_agent.domain.schemas import (
    BusinessConditions,
    IssueContextSnapshot,
    PartExtraction,
    UnderstandingResult,
)
from esp_agent.understanding.taxonomy import (
    APPLICATION_CAPABLE_TOPICS,
    is_explicitly_out_of_domain,
    match_topic_spec,
)

_SENTENCE_SPLIT_RE = re.compile(r"[？?；;！!\n]+|(?:另外|顺便问下|顺便问一下|还有就是)[，,：:\s]*")
_SUB_CLAUSE_SPLIT_RE = re.compile(r"[、，,]\s*")
_INTERROGATIVE_CUES: tuple[str, ...] = (
    "怎么",
    "如何",
    "哪些",
    "什么",
    "多少",
    "多久",
    "能否",
    "是否",
    "能不能",
    "可以吗",
    "为什么",
    "在哪",
    "哪儿",
    "谁",
    "几级",
    "几个",
    "有优惠吗",
)
_CONDITIONAL_PREFIXES: tuple[str, ...] = (
    "如果",
    "若是",
    "假如",
    "当",
    "不对",
    "说错了",
    "不是",
    "更正",
    "作为",
)

_UNCERTAIN_PATTERNS: tuple[str, ...] = (
    "不清楚",
    "不知道",
    "不确定",
    "不太清楚",
    "没注意",
    "都说说",
    "都告诉我",
    "分情况说",
)

_CORRECTION_CUES: tuple[str, ...] = (
    "不对",
    "说错了",
    "不是个人承债",
    "不是单位承债",
    "不是公司承债",
    "不是普通用户",
    "不是授权人",
    "不是集团",
    "不是临额",
    "不是临时额度",
    "我说的是",
    "我是想问",
    "更正一下",
    "改成",
)

_FOLLOWUP_CUES: tuple[str, ...] = (
    "那",
    "那么",
    "如果",
    "若是",
    "它",
    "这个",
    "这项",
    "上述",
    "刚才",
    "普通用户呢",
    "授权人呢",
    "集团呢",
    "还有优惠吗",
    "有优惠吗",
    "有减免吗",
    "怎么收费",
    "要哪些材料",
    "多久生效",
)


def _has_interrogative(clause: str) -> bool:
    return any(cue in clause for cue in _INTERROGATIVE_CUES)


def split_into_atomic_clauses(query: str) -> list[str]:
    """将复合输入切分为独立诉求子句，同时保护“如果...，怎么...”与“不对，我说的是...”不被拆散."""
    raw_segments = [s.strip() for s in _SENTENCE_SPLIT_RE.split(query) if s.strip()]
    atomic: list[str] = []

    for seg in raw_segments:
        pieces = [p.strip() for p in _SUB_CLAUSE_SPLIT_RE.split(seg) if p.strip()]
        if len(pieces) <= 1:
            atomic.append(seg)
            continue

        merged: list[str] = []
        buffer = pieces[0]
        for nxt in pieces[1:]:
            left_is_cond_prefix = buffer.startswith(_CONDITIONAL_PREFIXES) and not _has_interrogative(
                buffer
            )
            both_are_questions = _has_interrogative(buffer) and _has_interrogative(nxt)
            if not left_is_cond_prefix and both_are_questions:
                merged.append(buffer)
                buffer = nxt
            else:
                buffer = f"{buffer}，{nxt}"
        merged.append(buffer)
        atomic.extend(merged)

    return atomic or [query.strip()]


def detect_action_label(text: str) -> str:
    """从子问题文本提取规范化动作短语."""
    mapping = (
        (("调整", "调额", "调高", "修改额度"), "adjust"),
        (("申请", "开通", "办理"), "apply"),
        (("材料", "资料", "申请函"), "prepare_materials"),
        (("收费", "费用", "年费", "多少钱", "优惠", "减免"), "consult_fee_and_discount"),
        (("对接", "文件格式"), "integrate_system"),
        (("设置", "配置"), "configure"),
        (("更改", "修改", "重置", "更新", "批量维护", "维护"), "update"),
        (("注销", "销卡"), "cancel"),
        (("导出", "下载"), "export"),
        (("查询", "查看", "在哪看", "怎么看", "有哪些状态"), "query"),
        (("支持", "能否", "可以吗", "能不能"), "check_eligibility"),
        (("为什么", "原因"), "explain_rule"),
    )
    for keywords, action_code in mapping:
        if any(k in text for k in keywords):
            return action_code
    return "consult"


def extract_explicit_user_conditions(
    user_text: str,
    *,
    gateway_role: UserRole = UserRole.UNKNOWN,
    gateway_permissions: Sequence[str] = (),
) -> tuple[BusinessConditions, set[str]]:
    """仅从「用户原始表述 + 网关可信上下文」提取明确业务条件及本次命中字段集合.

    绝不读取上一轮助手回复文本，从源头杜绝把模型猜测继承为已知事实。
    """
    explicit_fields: set[str] = set()
    role = gateway_role
    if gateway_role != UserRole.UNKNOWN:
        explicit_fields.add("user_role")

    pos_ordinary = (
        ("普通用户" in user_text and "不是普通用户" not in user_text and "并非普通用户" not in user_text)
        or ("经办人" in user_text and "不是经办人" not in user_text)
    )
    pos_auth = (
        "授权人" in user_text
        and "不是授权人" not in user_text
        and "并非授权人" not in user_text
    )
    if pos_ordinary and not pos_auth:
        role = UserRole.ORDINARY
        explicit_fields.add("user_role")
    elif pos_auth and not pos_ordinary:
        role = UserRole.AUTHORIZER
        explicit_fields.add("user_role")
    elif pos_auth and pos_ordinary:
        if user_text.rfind("授权人") > max(user_text.rfind("普通用户"), user_text.rfind("经办人")):
            role = UserRole.AUTHORIZER
        else:
            role = UserRole.ORDINARY
        explicit_fields.add("user_role")

    liability = CardLiabilityType.UNKNOWN
    # 处理纠正句式（如“不是个人承债，是单位承债卡”）优先取未被否定的肯定目标
    pos_corp = any(k in user_text for k in ("单位承债", "公司承债", "公承卡")) and not any(
        neg in user_text for neg in ("不是单位承债", "不是公司承债", "不是公承卡")
    )
    pos_pers = any(k in user_text for k in ("个人承债", "个承卡")) and not any(
        neg in user_text for neg in ("不是个人承债", "不是个承卡")
    )
    if pos_corp and not pos_pers:
        liability = CardLiabilityType.CORPORATE
        explicit_fields.add("liability_type")
    elif pos_pers and not pos_corp:
        liability = CardLiabilityType.PERSONAL
        explicit_fields.add("liability_type")

    is_group: bool | None = None
    pos_group = any(
        k in user_text
        for k in ("集团", "子公司", "成员公司", "关联公司", "10家", "多家公司", "世界500强", "两战客户")
    ) and not any(neg in user_text for neg in ("不是集团", "非集团"))
    pos_single = any(k in user_text for k in ("单家公司", "单一公司", "只有一家公司", "非集团", "不是集团"))
    if pos_single:
        is_group = False
        explicit_fields.add("is_group_customer")
    elif pos_group:
        is_group = True
        explicit_fields.add("is_group_customer")

    has_approval: bool | None = None
    if any(
        k in user_text
        for k in (
            "未设置复核",
            "未设置二级复核",
            "没配审批",
            "没配二级复核",
            "未配置审批",
            "没有审批流",
            "未启用复核",
            "未开启复核",
            "没有复核",
        )
    ):
        has_approval = False
        explicit_fields.add("has_approval_flow")
    elif any(
        k in user_text for k in ("设置了复核", "配了审批", "配置了审批", "已设置复核", "有审批流", "二级复核")
    ):
        has_approval = True
        explicit_fields.add("has_approval_flow")

    perms = list(dict.fromkeys(p.strip() for p in gateway_permissions if p.strip()))
    if perms:
        explicit_fields.add("permission_points")

    return (
        BusinessConditions(
            user_role=role,
            permission_points=perms,
            liability_type=liability,
            is_group_customer=is_group,
            has_approval_flow=has_approval,
        ),
        explicit_fields,
    )


def is_user_expressing_uncertainty(user_text: str) -> bool:
    """判断用户是否在回复澄清反问时明确表示“不清楚/不知道/都说说”."""
    stripped = user_text.strip()
    return any(pat in stripped for pat in _UNCERTAIN_PATTERNS)


class UnderstandingNormalizer:
    """意图理解结果的确定性校准、拆题兜底与澄清守卫器."""

    def decompose_by_rules(
        self,
        *,
        query: str,
        gateway_role: UserRole = UserRole.UNKNOWN,
        gateway_permissions: Sequence[str] = (),
        recent_issues: Sequence[object] = (),
    ) -> UnderstandingResult:
        """确定性规则多诉求拆解与四要素提取（亦作为 LLM 结构化输出降级底座）."""
        clauses = split_into_atomic_clauses(query)
        parts: list[PartExtraction] = []
        carry_topic_spec = None

        for idx, clause in enumerate(clauses, start=1):
            spec = match_topic_spec(clause)
            # 同轮连续并列子句继承前一句明确主题（如“数据服务怎么申请、要哪些材料、怎么收费”）
            if spec is None and carry_topic_spec is not None and idx > 1:
                spec = carry_topic_spec
            elif spec is not None:
                carry_topic_spec = spec

            explicit_conds, explicit_fields = extract_explicit_user_conditions(
                clause,
                gateway_role=gateway_role,
                gateway_permissions=gateway_permissions,
            )
            transition = self._infer_transition_kind(
                clause=clause,
                explicit_fields=explicit_fields,
                has_explicit_topic=match_topic_spec(clause) is not None,
                recent_issues=recent_issues,
            )

            if is_explicitly_out_of_domain(clause):
                topic = "unsupported_out_of_domain"
                target_obj = clause[:24]
                intent = "out_of_domain"
                route = KnowledgeDomainRoute.UNSUPPORTED
            elif spec is not None:
                topic = spec.topic
                target_obj = spec.canonical_object
                intent = f"{spec.topic}:{detect_action_label(clause)}"
                route = spec.domain_route
            elif recent_issues and transition != ContextTransitionKind.NEW_ISSUE:
                latest_issue = recent_issues[0]
                topic = getattr(latest_issue, "topic", "general_consult") or "general_consult"
                snap = IssueContextSnapshot.model_validate(
                    getattr(latest_issue, "context_json", {}) or {}
                )
                target_obj = snap.last_target_object or topic
                intent = f"{topic}:{detect_action_label(clause)}"
                matched_hist_spec = match_topic_spec(target_obj)
                route = (
                    matched_hist_spec.domain_route
                    if matched_hist_spec
                    else (
                        KnowledgeDomainRoute.DATA_SERVICE
                        if topic.startswith("data_service")
                        else KnowledgeDomainRoute.PLATFORM_MANUAL
                    )
                )
            else:
                topic = "general_consult"
                target_obj = clause[:32]
                intent = f"general:{detect_action_label(clause)}"
                route = KnowledgeDomainRoute.PLATFORM_MANUAL

            parts.append(
                PartExtraction(
                    seq=idx,
                    transition_kind=transition,
                    topic=topic,
                    intent_code=intent,
                    question_text=clause,
                    target_object=target_obj,
                    action=detect_action_label(clause),
                    known_conditions=explicit_conds,
                    domain_route=route,
                )
            )

        raw = UnderstandingResult(parts=parts)
        return self.normalize_and_guard(
            raw_result=raw,
            user_raw_query=query,
            gateway_role=gateway_role,
            gateway_permissions=gateway_permissions,
            recent_issues=recent_issues,
        )

    def normalize_and_guard(
        self,
        *,
        raw_result: UnderstandingResult,
        user_raw_query: str,
        gateway_role: UserRole = UserRole.UNKNOWN,
        gateway_permissions: Sequence[str] = (),
        recent_issues: Sequence[object] = (),
    ) -> UnderstandingResult:
        """对 `UnderstandingAgent` 输出执行表面词防带偏、事实防污染清洗与克制追问校准."""
        normalized_parts: list[PartExtraction] = []
        uncertain_flag = is_user_expressing_uncertainty(user_raw_query)

        for seq_idx, part in enumerate(raw_result.parts, start=1):
            clause_text = part.question_text.strip() or user_raw_query.strip()
            spec = match_topic_spec(clause_text)

            topic = part.topic
            target_object = part.target_object
            domain_route = part.domain_route
            intent_code = part.intent_code or f"{topic}:{part.action}"

            # 检查是否在回答上一轮「待补充申请类型 (application_type)」澄清提问
            answering_pending_app_type = False
            pending_issue = recent_issues[0] if recent_issues else None
            if (
                pending_issue is not None
                and len(raw_result.parts) == 1
                and getattr(pending_issue, "lifecycle", "")
                == IssueLifecycle.AWAITING_CLARIFICATION.value
            ):
                pending_snap = IssueContextSnapshot.model_validate(
                    getattr(pending_issue, "context_json", {}) or {}
                )
                if pending_snap.pending_clarification_slot == "application_type" and not _has_interrogative(
                    clause_text
                ):
                    answering_pending_app_type = True
                    topic = "apply_progress_query"
                    target_object = "申请进度"
                    domain_route = KnowledgeDomainRoute.PLATFORM_MANUAL
                    intent_code = "apply_progress_query:query"

            # 1. 表面词防带偏强校准（如“如何调整员工的临时额度”禁止被“员工”带偏到员工编号管理）
            if not answering_pending_app_type:
                if spec is not None:
                    topic = spec.topic
                    target_object = spec.canonical_object
                    domain_route = spec.domain_route
                    if "employee_id" in intent_code and spec.topic != "employee_id_manage":
                        intent_code = f"{spec.topic}:{detect_action_label(clause_text)}"
                elif is_explicitly_out_of_domain(clause_text):
                    topic = "unsupported_out_of_domain"
                    domain_route = KnowledgeDomainRoute.UNSUPPORTED

            # 2. 匹配历史咨询事项（支持 A -> B -> A 跨话题回跳）
            matched_issue = (
                pending_issue
                if answering_pending_app_type
                else self._match_issue_for_part(
                    part=part,
                    resolved_topic=topic,
                    clause_text=clause_text,
                    recent_issues=recent_issues,
                )
            )
            explicit_conds, explicit_fields = extract_explicit_user_conditions(
                clause_text,
                gateway_role=gateway_role,
                gateway_permissions=gateway_permissions,
            )
            if answering_pending_app_type and not uncertain_flag:
                explicit_conds.extra["application_type"] = clause_text
                explicit_fields.add("extra")

            transition = part.transition_kind
            if any(cue in clause_text for cue in _CORRECTION_CUES) and recent_issues:
                transition = ContextTransitionKind.CORRECT_CONDITION
                if matched_issue is None:
                    matched_issue = recent_issues[0]
            elif answering_pending_app_type:
                transition = ContextTransitionKind.SUPPLEMENT_CONDITION
            elif matched_issue is not None and transition == ContextTransitionKind.NEW_ISSUE:
                if getattr(matched_issue, "lifecycle", "") == IssueLifecycle.AWAITING_CLARIFICATION.value:
                    transition = ContextTransitionKind.SUPPLEMENT_CONDITION
                elif explicit_fields and len(clause_text) <= 20 and spec is None:
                    transition = ContextTransitionKind.SUPPLEMENT_CONDITION
                else:
                    transition = ContextTransitionKind.FOLLOWUP
            elif matched_issue is None and transition != ContextTransitionKind.NEW_ISSUE:
                transition = ContextTransitionKind.NEW_ISSUE

            # 3. 事实防污染条件合并：仅允许（历史事项已确认快照 + 本轮用户/网关明示条件）
            sanitized_conditions = self._build_non_polluted_conditions(
                matched_issue=matched_issue,
                explicit_conds=explicit_conds,
                explicit_fields=explicit_fields,
                transition=transition,
            )

            # 若该子问是简短追问或纠正（无显式新动作或无显式新业务名词）且命中了历史事项，继承该事项的上下文
            clause_action = detect_action_label(clause_text)
            effective_action = (
                part.action
                if (part.action and part.action != "consult")
                else clause_action
            )
            if (
                matched_issue is not None
                and transition != ContextTransitionKind.NEW_ISSUE
            ):
                snap = IssueContextSnapshot.model_validate(
                    getattr(matched_issue, "context_json", {}) or {}
                )
                if effective_action == "consult" and snap.last_action and snap.last_action != "consult":
                    effective_action = snap.last_action
                if not answering_pending_app_type and spec is None:
                    hist_topic = getattr(matched_issue, "topic", "")
                    if hist_topic:
                        topic = hist_topic
                    if snap.last_target_object:
                        target_object = snap.last_target_object
                    hist_spec = match_topic_spec(target_object)
                    if hist_spec is not None:
                        domain_route = hist_spec.domain_route
                    elif topic.startswith("data_service"):
                        domain_route = KnowledgeDomainRoute.DATA_SERVICE

            # 4. 克制追问原则与“不清楚”破环守卫
            needs_clarify, clarify_slot, clarify_q = self._evaluate_restrained_clarification(
                part=part,
                topic=topic,
                domain_route=domain_route,
                clause_text=clause_text,
                answering_pending_app_type=answering_pending_app_type,
                recent_issues=recent_issues,
                user_uncertain=uncertain_flag,
            )

            # 5. 补齐指代与跨轮动作改写（仅当存在实质补全时才保留 rewrite_text）
            rewrite = self._build_clean_rewrite(
                clause_text=clause_text,
                llm_rewrite=part.rewrite_text,
                target_object=target_object,
                effective_action=effective_action,
                clause_has_explicit_action=(clause_action != "consult"),
                conditions=sanitized_conditions,
                matched_issue=matched_issue,
                transition=transition,
                answering_pending_app_type=answering_pending_app_type,
            )

            normalized_parts.append(
                PartExtraction(
                    seq=seq_idx,
                    transition_kind=transition,
                    target_issue_id=getattr(matched_issue, "id", None)
                    if transition != ContextTransitionKind.NEW_ISSUE
                    else None,
                    topic=topic,
                    intent_code=intent_code,
                    question_text=clause_text,
                    rewrite_text=rewrite,
                    target_object=target_object,
                    action=effective_action,
                    expected_outcome=part.expected_outcome,
                    known_conditions=sanitized_conditions,
                    domain_route=domain_route,
                    needs_clarification=needs_clarify,
                    clarification_slot=clarify_slot,
                    clarification_question=clarify_q,
                    user_uncertain=uncertain_flag
                    and matched_issue is not None
                    and getattr(matched_issue, "lifecycle", "")
                    == IssueLifecycle.AWAITING_CLARIFICATION.value,
                )
            )

        return UnderstandingResult(parts=normalized_parts)

    @staticmethod
    def _infer_transition_kind(
        *,
        clause: str,
        explicit_fields: set[str],
        has_explicit_topic: bool,
        recent_issues: Sequence[object],
    ) -> ContextTransitionKind:
        if not recent_issues:
            return ContextTransitionKind.NEW_ISSUE
        if any(cue in clause for cue in _CORRECTION_CUES):
            return ContextTransitionKind.CORRECT_CONDITION
        latest_lifecycle = getattr(recent_issues[0], "lifecycle", "")
        if latest_lifecycle == IssueLifecycle.AWAITING_CLARIFICATION.value and not _has_interrogative(
            clause
        ):
            return ContextTransitionKind.SUPPLEMENT_CONDITION
        if not has_explicit_topic and explicit_fields and not _has_interrogative(clause):
            return ContextTransitionKind.SUPPLEMENT_CONDITION
        if any(cue in clause for cue in _FOLLOWUP_CUES):
            return ContextTransitionKind.FOLLOWUP
        return ContextTransitionKind.NEW_ISSUE

    @staticmethod
    def _match_issue_for_part(
        *,
        part: PartExtraction,
        resolved_topic: str,
        clause_text: str,
        recent_issues: Sequence[object],
    ) -> object | None:
        if not recent_issues:
            return None

        if part.target_issue_id is not None:
            for issue in recent_issues:
                if getattr(issue, "id", None) == part.target_issue_id:
                    return issue

        top_issue = recent_issues[0]
        if getattr(top_issue, "lifecycle", "") == IssueLifecycle.AWAITING_CLARIFICATION.value:
            explicit_spec = match_topic_spec(clause_text)
            if (
                explicit_spec is None
                or explicit_spec.topic in APPLICATION_CAPABLE_TOPICS
                or is_user_expressing_uncertainty(clause_text)
            ):
                return top_issue

        if resolved_topic and resolved_topic not in (
            "general_consult",
            "unsupported_out_of_domain",
            "apply_progress_query",
        ):
            for issue in recent_issues:
                if getattr(issue, "topic", "") == resolved_topic:
                    return issue
            if resolved_topic.startswith("data_service"):
                for issue in recent_issues:
                    if str(getattr(issue, "topic", "")).startswith("data_service"):
                        return issue

        if match_topic_spec(clause_text) is None and (
            part.transition_kind != ContextTransitionKind.NEW_ISSUE
            or any(cue in clause_text for cue in _FOLLOWUP_CUES)
            or is_user_expressing_uncertainty(clause_text)
        ):
            return top_issue

        return None

    @staticmethod
    def _build_non_polluted_conditions(
        *,
        matched_issue: object | None,
        explicit_conds: BusinessConditions,
        explicit_fields: set[str],
        transition: ContextTransitionKind,
    ) -> BusinessConditions:
        if matched_issue is None or transition == ContextTransitionKind.NEW_ISSUE:
            return explicit_conds

        snap = IssueContextSnapshot.model_validate(
            getattr(matched_issue, "context_json", {}) or {}
        )
        base = snap.conditions.model_copy(deep=True)

        if "user_role" in explicit_fields:
            base.user_role = explicit_conds.user_role
        if "permission_points" in explicit_fields:
            base.permission_points = list(
                dict.fromkeys(base.permission_points + explicit_conds.permission_points)
            )
        if "liability_type" in explicit_fields:
            base.liability_type = explicit_conds.liability_type
        if "is_group_customer" in explicit_fields:
            base.is_group_customer = explicit_conds.is_group_customer
        if "has_approval_flow" in explicit_fields:
            base.has_approval_flow = explicit_conds.has_approval_flow
        if "extra" in explicit_fields and explicit_conds.extra:
            base.extra = {**base.extra, **explicit_conds.extra}
        return base

    @staticmethod
    def _evaluate_restrained_clarification(
        *,
        part: PartExtraction,
        topic: str,
        domain_route: KnowledgeDomainRoute,
        clause_text: str,
        answering_pending_app_type: bool,
        recent_issues: Sequence[object],
        user_uncertain: bool,
    ) -> tuple[bool, str | None, str | None]:
        """执行克制追问判定：仅缺失会改变操作路径的关键歧义条件时才返回 True."""
        if user_uncertain or answering_pending_app_type:
            return False, None, None

        # 库内无明确对应主题或超纲时直接进入检索/知识不足兜底，避免无效反问（方案 3.2 第 4 条）
        if domain_route == KnowledgeDomainRoute.UNSUPPORTED or topic in (
            "unsupported_out_of_domain",
            "general_consult",
        ):
            return False, None, None

        # 同会话上文同时存在 >=2 个不同申请/办理类事项，用户笼统问“申请进度在哪看”
        if topic == "apply_progress_query" and not any(
            specific in clause_text
            for specific in (
                "员工卡片",
                "办卡",
                "开卡",
                "临时额度",
                "临额",
                "固定额度",
                "固额",
                "注销",
                "数据服务",
            )
        ):
            distinct_app_topics = {
                str(getattr(iss, "topic", ""))
                for iss in recent_issues
                if str(getattr(iss, "topic", "")) in APPLICATION_CAPABLE_TOPICS
            }
            if len(distinct_app_topics) >= 2:
                return (
                    True,
                    "application_type",
                    "请问您要查询的是「新办商务卡申请进度」，还是「额度调整/业务办理的复核审批进度」？（不同业务在平台的查询菜单不同）",
                )

        if part.needs_clarification and part.clarification_question:
            if part.clarification_slot in ("application_type", "ambiguous_referent"):
                question = (
                    "请问您要查询哪一类申请的进度？"
                    if part.clarification_slot == "application_type"
                    else "请问您指的是前面提到的哪一项业务？"
                )
                return True, part.clarification_slot, question

        return False, None, None

    @staticmethod
    def _build_clean_rewrite(
        *,
        clause_text: str,
        llm_rewrite: str | None,
        target_object: str,
        effective_action: str,
        clause_has_explicit_action: bool,
        conditions: BusinessConditions,
        matched_issue: object | None,
        transition: ContextTransitionKind,
        answering_pending_app_type: bool = False,
    ) -> str | None:
        """仅在需要补齐跨轮指代、动作或前置条件时生成实质性 `rewrite_text`，否则返回 `None`."""
        if answering_pending_app_type:
            app_type = conditions.extra.get("application_type", clause_text)
            return f"在商务卡企业服务平台如何查询「{app_type}」的申请或复核进度？"

        if llm_rewrite:
            candidate = llm_rewrite.strip()
            if candidate and candidate.rstrip("？?。.") != clause_text.rstrip("？?。."):
                return candidate

        if matched_issue is None or transition == ContextTransitionKind.NEW_ISSUE:
            return None

        action_label_cn = {
            "adjust": "调整流程与生效条件",
            "apply": "申请办理流程",
            "prepare_materials": "申请材料要求",
            "consult_fee_and_discount": "收费与减免规则",
            "integrate_system": "系统对接方式",
            "configure": "配置方法",
            "update": "修改维护步骤",
            "cancel": "注销办理与复核规则",
            "export": "导出操作步骤",
            "query": "查询路径",
            "check_eligibility": "支持范围与适用规则",
            "explain_rule": "规则原因说明",
        }.get(effective_action, "")

        cond_tags: list[str] = []
        if conditions.user_role == UserRole.ORDINARY:
            cond_tags.append("普通用户")
        elif conditions.user_role == UserRole.AUTHORIZER:
            cond_tags.append("企业授权人")
        if conditions.liability_type == CardLiabilityType.PERSONAL:
            cond_tags.append("个人承债商务卡")
        elif conditions.liability_type == CardLiabilityType.CORPORATE:
            cond_tags.append("单位承债商务卡")
        if conditions.is_group_customer is True:
            cond_tags.append("集团客户")
        elif conditions.is_group_customer is False:
            cond_tags.append("单家公司")

        needs_obj = bool(target_object and target_object not in clause_text)
        needs_inherited_action = bool(not clause_has_explicit_action and action_label_cn)
        needs_inherited_cond = any(tag not in clause_text for tag in cond_tags)

        if needs_obj or needs_inherited_action or (
            transition in (ContextTransitionKind.CORRECT_CONDITION, ContextTransitionKind.SUPPLEMENT_CONDITION)
            and needs_inherited_cond
        ):
            prefix = f"（{'、'.join(cond_tags)}）" if cond_tags else ""
            action_part = f"的{action_label_cn}" if needs_inherited_action else ""
            return f"针对{target_object}{prefix}{action_part}：{clause_text}"

        return None
