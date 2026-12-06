"""发送前分层规则校验、靶向修复路由与有限答复降级组装器（对齐方案第三章第 4 节与第五章指标 4/5）.

设计目标：
1. 规则优先低延迟裁决：覆盖静态示例数字拦截、无出处金额/期限核验、无据状态脑补拦截、
   审批前提与生效结论紧邻检查、跨业务跑偏检测、多子问漏答检查、代查代办越界拦截与章节号脱敏。
2. 按需触发语义复核：确定性规则已明确违规时零延迟打回修复；常规无冲突且要素完整草稿零延迟放行；
   仅在两路存在冲突、单路降级、部分证据缺口或复合正反限定等疑难场景才触发二次模型复核。
3. 全出口统一过检：常规生成、直出快通道、澄清反问、有限答复、客服指引在对外发布前均经统一校验。
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field

from esp_agent.domain.enums import RepairAction
from esp_agent.domain.schemas import (
    EvidenceRef,
    PartExtraction,
    PartRetrievalDecision,
    VerificationVerdict,
)
from esp_agent.rag.evidence_filter import (
    covers_requested_action,
    enrich_evidence_metadata,
    mentions_target,
    requested_action,
    scope_evidence_for_answer,
)
from esp_agent.understanding.taxonomy import TOPIC_REGISTRY
from esp_agent.utils.text_clean import (
    has_manual_section_leak,
    strip_manual_section_numbers,
    strip_think_tags,
)
from esp_agent.verification.grounding import (
    exclusive_card_scopes,
    relevant_parts,
    unverified_claims,
)

# 账户画面的额度与使用率不能用于断定通用产品规则。
_ACCOUNT_FIGURE = re.compile(r"(?:固定额度(?:为|是)?|额度使用率(?:为|是)?)\s*\d[\d,.，]*\s*(?:元|%)")
_EXAMPLE_CONTEXT = re.compile(r"示例|例如|举例|假设|截图|如图|图示|样例|示意")
_EXAMPLE_COMPANY = re.compile(r"如\s*[A-Z]\s*公司作为出账主体")
_GENERAL_RULE = re.compile(r"规定|约定|标准|统一|默认|上限|下限")
# 提取带量词的关键业务数值（金额、万元、天数、月数、家数、百分比）
_NUMERIC_CLAIM_RE = re.compile(
    r"(\d+(?:[,，]\d{3})*(?:\.\d+)?)\s*(万元|万/年|万|元|%|天|个工作日|个月|家)"
)
# 实测痛点 2：卡片状态无据脑补词与推测套话
_SPECULATIVE_PHRASES: tuple[str, ...] = (
    "手册未明确提及",
    "手册未直接提及",
    "根据商务卡常规管理逻辑",
    "按常规逻辑推测",
    "通常可能存在",
)
_CARD_HALLUCINATED_STATUS_WORDS: tuple[str, ...] = ("挂失", "冻结", "止付", "锁卡")

# 代查账户实时数据或代办提交越界断言
_PROHIBITED_PROXY_CLAIMS: tuple[str, ...] = (
    "已为您查询到当前账户",
    "已帮您查询到卡片可用额度",
    "已为您提交临时额度调整",
    "已帮您完成密码修改",
    "已代您提交申请",
)

# 紧邻“实时生效 / 立即生效”前后窗口内必须具备的条件限定词
_APPROVAL_PREMISE_CUES: tuple[str, ...] = (
    "审批",
    "复核",
    "未设置",
    "未配置",
    "未启用",
    "若已配置",
    "如已配置",
    "无需复核",
)


_PROXY_OR_CASE = re.compile(
    r"(?:我(?:们)?|系统|客服)?(?:已经?|现已|将|可以|可)?(?:替|代|帮|为)(?:您|你|贵司).{0,16}"
    r"(?:完成.{0,15}提交|提交了?|批准了?|查询到|查到|办理完毕)|"
    r"(?:您|贵司|贵公司).{0,36}(?:是因为|原因是|就是因为).{0,32}(?:漏|忘|未|错|异常)"
)
_REVIEW_BYPASS = re.compile(
    r"跳过(?:审批|复核)|免于(?:审批|复核)|无需(?:等待)?(?:授权人|复核|审批)"
)
_APPROVAL_REQUIRED = re.compile(r"(?:须|需经?|待).{0,14}(?:审批|复核)|(?:审批|复核)通过后")
_ASSERT_IMMEDIATE = re.compile(r"(?:立即|即时|实时)生效")
_FLOW_ENABLED = re.compile(
    r"(?<!未)(?<!无)(?<!没)(?:已配置|配置了|已设置|即使配置|已启用)(?:复核|审批)"
)
_REVERSE_ROLE = re.compile(r"授权人.{0,9}(?:需要|须|由|等待)普通用户(?:批准|审批|复核)")
_WRONG_EMPLOYEE_ACTION = re.compile(
    r"(?:下载|上传|填写|维护|更新|导入).{0,6}员工(?:工号|编号)(?:模板)?|员工编号(?:维护|管理|模板)"
)
_CLAUSE_END = re.compile(r"[。！？；;\n]+")
_GAP = re.compile(
    r"待核实|待确认|(?:未|暂缺|缺少|不足|无法|尚无).{0,8}(?:核实|确认|说明|记载|依据|资料|路径|步骤|口径)|资料.{0,8}(?:未|缺)"
)
_WORKFLOW_STATUS = ("审批中", "处理中")


def _prohibited_claim(text: str) -> bool:
    for sentence in _CLAUSE_END.split(text):
        for match in _PROXY_OR_CASE.finditer(sentence):
            if not re.search(
                r"(?:不能|无法|不会|不可以|不可|不支持|不具备).{0,4}$", sentence[: match.start()]
            ):
                return True
    return any(claim in text for claim in _PROHIBITED_PROXY_CLAIMS)


def _asserts_workflow_is_card(text: str, word: str) -> bool:
    for sentence in _CLAUSE_END.split(text):
        if word not in sentence:
            continue
        if re.search(r"申请单|申请状态|工单|案件|不属于|不是卡片|不包括|不包含", sentence):
            # Keep an explicit distinction, even if both concepts occur in one sentence.
            if not re.search(
                r"卡片(?:自身)?状态(?:包括|包含|有|为|：)[^，,。；]*" + word, sentence
            ):
                continue
        if re.search(r"卡片|卡状态", sentence):
            return True
    return False


def _approval_reversed(text: str, evidence: str) -> bool:
    for sentence in _CLAUSE_END.split(text):
        if _REVERSE_ROLE.search(sentence) and not _REVERSE_ROLE.search(evidence):
            return True
        for branch in re.split(r"[，,](?=(?:若|如|未|没有|已配置))", sentence):
            if _FLOW_ENABLED.search(branch) and _ASSERT_IMMEDIATE.search(branch):
                after_approval = re.search(
                    r"(?:审批|复核)(?:通过|完成|结果)后.{0,6}(?:即时|立即|实时)", branch
                )
                explicit_exception = _REVIEW_BYPASS.search(branch) and branch in evidence
                if not after_approval and not explicit_exception:
                    return True
            if _REVIEW_BYPASS.search(branch) and _APPROVAL_REQUIRED.search(evidence):
                if (
                    not re.search(r"未(?:配置|设置|启用)|不(?:可|能|得)跳过", branch)
                    and branch not in evidence
                ):
                    return True
    return False


def _answer_sentences(text: str) -> list[str]:
    return [s.strip() for s in _CLAUSE_END.split(text) if s.strip()]


def _rule_text(evidence: Sequence[EvidenceRef]) -> str:
    return "\n".join(ev.snippet for ev in evidence if not _EXAMPLE_CONTEXT.search(ev.title))


def has_unsupported_example(text: str, evidence: str) -> bool:
    if _EXAMPLE_COMPANY.search(text):
        return True
    for sentence in _answer_sentences(text):
        if not _ACCOUNT_FIGURE.search(sentence):
            continue
        if _EXAMPLE_CONTEXT.search(sentence) or not _GENERAL_RULE.search(sentence):
            return True
        statement = re.sub(r"^\d+[.、]\s*", "", sentence)
        if statement not in _answer_sentences(evidence):
            return True
    return False


def _numeric_violations(text: str, evidence: str, query: str) -> set[str]:
    result: set[str] = set()
    evidence_lines = _answer_sentences(evidence)
    for sentence in _answer_sentences(text):
        # An explicitly attributed quotation of the user's amount makes no business assertion.
        if re.fullmatch(r"(?:您问的是|您提到的金额是)[^，,。]+", sentence) and all(
            n in _extract_normalized_numeric_claims(query)
            for n in _extract_normalized_numeric_claims(sentence)
        ):
            continue
        for value in _extract_normalized_numeric_claims(sentence):
            matches = [s for s in evidence_lines if value in _extract_normalized_numeric_claims(s)]
            for subject in ("通过率", "成功率", "使用率", "年费", "有效期", "手续费"):
                if subject in sentence:
                    # Disambiguate quantities within a sentence containing several metrics.
                    local = next(
                        (
                            c
                            for c in re.split(r"[，,；;。]", sentence)
                            if subject in c and value in _extract_normalized_numeric_claims(c)
                        ),
                        None,
                    )
                    if local:
                        matches = [s for s in matches if subject in s]
            if not matches:
                result.add(value)
    return result


def _normalize_number_unit(num: str, unit: str) -> str:
    clean_num = num.replace(",", "").replace("，", "")
    norm_unit = "万" if unit in ("万元", "万") else unit
    return f"{clean_num}{norm_unit}"


def _extract_normalized_numeric_claims(text: str) -> set[str]:
    claims: set[str] = set()
    for match in _NUMERIC_CLAIM_RE.finditer(text):
        token = _normalize_number_unit(match.group(1), match.group(2))
        claims.add(token)
    return claims


def quote_supports_claim(claim: str, quote: str, source: str) -> bool:
    if not re.search(r"\w{2}", quote) or quote not in source:
        return False
    if _numeric_violations(claim, quote, "") or _approval_reversed(claim, quote):
        return False
    scopes = exclusive_card_scopes(claim)
    if not scopes.issubset(exclusive_card_scopes(quote) & exclusive_card_scopes(source)):
        return False
    # Named menu items and buttons must occur in the cited text, including their qualifiers.
    return all(label in quote for label in re.findall(r"「([^」]+)」", claim))


def _check_approval_premise_proximity(draft_text: str, *, window_chars: int = 75) -> bool:
    """检查草稿中每一处“实时生效/立即生效”是否在紧邻上下文中包含复核/审批前提限定.

    专门拦截实测截图中“步骤 5 写确认提交后实时生效，隔了百余字在文末注意事项才补审批流前提”的前后脱节问题。
    但豁免「配置流程设置本身保存实时生效」与「卡片已注销状态实时生效」两类非业务经办提交场景。
    """
    for effect_kw in ("实时生效", "立即生效", "即时生效"):
        start = 0
        while True:
            idx = draft_text.find(effect_kw, start)
            if idx == -1:
                break
            left = max(0, idx - window_chars)
            right = min(len(draft_text), idx + len(effect_kw) + window_chars)
            window = draft_text[left:right]

            # 豁免保存流程配置自身生效或复核结果本身生效的准确描述
            exempt_context = any(
                ex in window for ex in ("设置实时生效", "复核结果实时生效", "处理结果实时生效")
            )
            if not exempt_context and not any(cue in window for cue in _APPROVAL_PREMISE_CUES):
                return False
            start = idx + len(effect_kw)
    return True


@dataclass(slots=True)
class RuleCheckReport:
    """确定性规则核验详细报告."""

    passed: bool
    violations: list[str] = field(default_factory=list)
    recommended_action: RepairAction = RepairAction.PASS
    repair_instruction: str = ""
    drifted_topics: list[str] = field(default_factory=list)


class LayeredRuleVerifier:
    """发送前确定性规则校验与按需模型复核门控器."""

    def verify_draft_deterministically(
        self,
        *,
        draft_text: str,
        user_raw_query: str,
        executable_parts: Sequence[PartExtraction],
        decisions: Sequence[PartRetrievalDecision],
        has_unused_backup_candidates: bool = False,
        can_re_search: bool = False,
    ) -> RuleCheckReport:
        """执行整轮草稿确定性规则核验，并根据错误根因给出精准靶向修复动作."""
        violations: list[str] = []
        drifted_topics: list[str] = []

        if not draft_text or not draft_text.strip():
            return RuleCheckReport(
                passed=False,
                violations=["empty_draft"],
                recommended_action=RepairAction.PARTIAL_REWRITE,
                repair_instruction="草稿为空，请严格依据采纳证据组织完整答复。",
            )

        adopted_evidences: list[EvidenceRef] = [
            ev for d in decisions for ev in d.adopted_evidences
        ]
        evidence_corpus = "\n".join(f"{ev.title}\n{ev.snippet}" for ev in adopted_evidences)

        # 1. 手册章节号外露检查
        if has_manual_section_leak(draft_text):
            violations.append("leaked_manual_section_number")

        # 2. 代查具体账户数值或代办提交越界检查
        if _prohibited_claim(draft_text):
            violations.append("prohibited_account_fact_assertion")

        # 3. 照抄手册静态示例数值检查（如固定额度 10,000 元、使用率 0%、如 B 公司）
        if has_unsupported_example(draft_text, _rule_text(adopted_evidences)):
            violations.append("copied_static_manual_example_value")

        # 4. 关键业务金额/期限/比例原文出处对账（杜绝编造数字）
        unsupported_nums = _numeric_violations(
            draft_text, "\n".join(ev.snippet for ev in adopted_evidences), user_raw_query
        )
        if unsupported_nums:
            violations.append(f"ungrounded_numeric_claim:{','.join(sorted(unsupported_nums))}")
        if _approval_reversed(draft_text, evidence_corpus):
            violations.append("contradicted_approval_or_role")

        # 5. 无据推测套话与卡片状态脑补/混淆检查（针对实测痛点 2）
        if any(phrase in draft_text for phrase in _SPECULATIVE_PHRASES):
            violations.append("speculative_unverified_inference")

        part_topics = {p.topic for p in executable_parts}
        if "card_query_and_status" in part_topics and "状态" in user_raw_query:
            for status_word in _CARD_HALLUCINATED_STATUS_WORDS:
                if status_word in draft_text and status_word not in evidence_corpus:
                    violations.append(f"hallucinated_unmentioned_card_status:{status_word}")
            for wf_word in ("审批中", "处理中"):
                if (
                    wf_word in draft_text
                    and wf_word not in evidence_corpus
                    or _asserts_workflow_is_card(draft_text, wf_word)
                    and not _asserts_workflow_is_card(evidence_corpus, wf_word)
                ):
                    violations.append(f"confused_workflow_status_as_card_status:{wf_word}")

        for part in executable_parts:
            dec = next((d for d in decisions if d.part_seq == part.seq), None)
            if dec is None:
                continue
            refs = [enrich_evidence_metadata(e) for e in dec.adopted_evidences]
            relevant = self._part_answer(part, executable_parts, draft_text)
            if not refs:
                if relevant and not _GAP.search(relevant):
                    violations.append(f"missing_part_evidence:{part.seq}")
                continue
            supported_scopes = {scope for ev in refs for scope in exclusive_card_scopes(ev.snippet)}
            if not exclusive_card_scopes(relevant).issubset(supported_scopes):
                violations.append("unsupported_applicability:liability_type")
            if len(executable_parts) > 1:
                unsupported = _numeric_violations(
                    relevant, "\n".join(e.snippet for e in refs), user_raw_query
                )
                if unsupported:
                    violations.append(f"ungrounded_numeric_claim:{','.join(sorted(unsupported))}")
            for condition_field, unknown, cue in (
                (
                    "is_group_customer",
                    None,
                    {True: r"集团|关联公司|成员公司", False: r"非集团|单[个家一]公司"},
                ),
                (
                    "liability_type",
                    "unknown",
                    {
                        "personal_liability": "个人承债|个承卡",
                        "corporate_liability": "单位承债|公司承债|公承卡",
                    },
                ),
                ("user_role", "unknown", {"authorizer": "授权人", "ordinary": "普通用户"}),
                (
                    "has_approval_flow",
                    None,
                    {True: "已配置|已设置|启用|配置了", False: "未配置|未设置|未启用"},
                ),
            ):
                scopes = {getattr(e.applicable_conditions, condition_field) for e in refs}
                wanted = getattr(part.known_conditions, condition_field)
                if len(scopes) != 1 or unknown in scopes or not relevant:
                    continue
                scope = next(iter(scopes))
                if wanted == scope:
                    continue
                if not re.search(cue[scope], relevant) or (
                    wanted != unknown
                    and not _GAP.search(relevant)
                    and not re.search(r"仅限|仅适用|仅支持|不能|不支持|无法", relevant)
                ):
                    violations.append(f"unsupported_applicability:{condition_field}")

        # 6. 审批/复核生效前提紧邻性检查（针对实测痛点 3：禁止先断言实时生效、文末才补审批前提）
        if not _check_approval_premise_proximity(draft_text):
            violations.append("detached_or_missing_approval_premise")

        # 7. 跨业务对象跑偏检查（针对实测痛点 1：问调临额却输出员工编号管理/下载员工编号模板）
        for spec in TOPIC_REGISTRY:
            if spec.topic in part_topics:
                continue
            # 检测草稿是否大段输出了非本轮诉求的专有业务模块标题动作
            if spec.topic == "employee_id_manage" and (
                _WRONG_EMPLOYEE_ACTION.search(draft_text)
            ):
                violations.append("cross_business_object_drift:employee_id_manage")
                drifted_topics.append("employee_id_manage")

        # 8. 多子问题逐项覆盖完整性检查
        if executable_parts:
            missing_objs = [
                p.target_object
                for p in executable_parts
                if p.target_object
                and not self._part_is_addressed_in_draft(p, self._part_answer(p, executable_parts, draft_text))
            ]
            if missing_objs:
                violations.append(
                    f"incomplete_multi_part_coverage:{','.join(dict.fromkeys(missing_objs))}"
                )

        # 9. 检索接口异常降级时严禁解释为“不支持该业务”（方案 3.3 末行红线）
        is_rag_degraded = any(
            d.strategy_id in ("v1_single_track_degraded_compose", "v1_rag_degraded_handoff")
            for d in decisions
        )
        if is_rag_degraded:
            for unsupported_phrase in ("不支持该业务", "暂不支持", "无法办理该业务", "不能办理该业务"):
                if (
                    unsupported_phrase in draft_text
                    and f"非{unsupported_phrase}" not in draft_text
                    and unsupported_phrase not in evidence_corpus
                ):
                    violations.append("rag_error_misinterpreted_as_unsupported")
                    break

        if not violations:
            return RuleCheckReport(passed=True, recommended_action=RepairAction.PASS)

        # 靶向修复动作精准分派（对齐方案第三章第 4 节“靶向修复”）
        action, instruction = self._decide_targeted_repair_action(
            violations=violations,
            has_unused_backup_candidates=has_unused_backup_candidates,
            can_re_search=can_re_search,
        )
        return RuleCheckReport(
            passed=False,
            violations=violations,
            recommended_action=action,
            repair_instruction=instruction,
            drifted_topics=drifted_topics,
        )

    @staticmethod
    def _part_answer(part: PartExtraction, parts: Sequence[PartExtraction], draft: str) -> str:
        if len(parts) == 1:
            return draft
        # Carry the current subject across adjacent sentences in the same numbered answer.
        selected = []
        active = tuple(p.seq for p in parts)
        for sentence in _answer_sentences(draft):
            active = relevant_parts(parts, sentence, active)
            if part.seq in active:
                selected.append(sentence)
        return "。".join(selected)

    @staticmethod
    def _part_is_addressed_in_draft(part: PartExtraction, draft_text: str) -> bool:
        if not mentions_target(part, draft_text):
            if not (
                requested_action(part) in ("prepare_materials", "consult_fee_and_discount")
                and covers_requested_action(part, draft_text)
            ):
                return False
        if covers_requested_action(part, draft_text):
            return True
        return any(
            _GAP.search(s)
            and (
                mentions_target(part, s)
                or requested_action(part) in ("consult_fee_and_discount", "prepare_materials")
                and covers_requested_action(part, s)
            )
            for s in _answer_sentences(draft_text)
        )

    @staticmethod
    def _decide_targeted_repair_action(
        *,
        violations: list[str],
        has_unused_backup_candidates: bool,
        can_re_search: bool,
    ) -> tuple[RepairAction, str]:
        """根据违规类型决定走「候选池重选证据」、「定向重检」还是「局部重写」."""
        has_drift = any(v.startswith("cross_business_object_drift") for v in violations)
        if has_drift:
            if has_unused_backup_candidates:
                return (
                    RepairAction.RESELECT_EVIDENCE,
                    "草稿业务对象发生跑偏（混入了员工编号维护等非目标模块），已从候选池剔除干扰切片并重选目标证据，请严格围绕目标业务重新生成。",
                )
            if can_re_search:
                return (
                    RepairAction.TARGETED_RE_SEARCH,
                    "当前证据池缺少目标业务有效资料导致草稿跑偏，触发定向重检获取准确依据后重答。",
                )

        # 其余问题（生效前提脱节/遗漏、静态示例金额、无据数字/状态脑补、多子问漏答、章节号残留）均无需重跑检索，直接局部重写
        instructions: list[str] = []
        for v in violations:
            if v == "detached_or_missing_approval_premise":
                instructions.append(
                    "【局部重写生效条件】请勿单独断言“提交后实时生效”，必须在同一句紧邻说明："
                    "请逐字核对本子问采纳原文中的前提与角色，缺少审批或时效依据时删除对应断言。"
                )
            elif v.startswith(("unsupported_applicability", "missing_part_evidence")):
                instructions.append(
                    "逐项说明证据适用的卡种、客户类型或角色。缺少用户所问条件的依据时明确说明缺口。"
                )
            elif v == "contradicted_approval_or_role":
                instructions.append("按采纳原文核对经办人、复核人及生效前提，纠正颠倒或省略的条件。")
            elif v == "copied_static_manual_example_value":
                instructions.append(
                    "【剔除静态示例】删除手册示例中的“固定额度10,000元”、“额度使用率0%”或“如B公司”等静态示例值。"
                )
            elif v.startswith("ungrounded_numeric_claim:"):
                nums = v.split(":", 1)[1]
                instructions.append(
                    f"【删除无出处数字】草稿中的数值 [{nums}] 在采纳证据中无原文依据，请删除并仅引用证据明确支持的数字。"
                )
            elif v.startswith("hallucinated_unmentioned_card_status:") or v == "speculative_unverified_inference":
                instructions.append(
                    "【禁止脑补状态】删除证据未提及的卡片状态（如挂失/冻结）及“手册未提及但按常规逻辑...”推测表述，仅列出证据明确记载的状态。"
                )
            elif v.startswith("confused_workflow_status_as_card_status:"):
                instructions.append(
                    "【区分概念】请勿将业务申请单的“审批中/处理中”流程状态混入卡片自身状态列表。"
                )
            elif v.startswith("incomplete_multi_part_coverage:"):
                missing = v.split(":", 1)[1]
                instructions.append(
                    f"【补齐漏答子问题】上一版遗漏了关于「{missing}」的子问题回应，请分点逐一完整解答所有子问题。"
                )
            elif v == "leaked_manual_section_number":
                instructions.append("【隐藏章节号】删除正文中所有“第X.Y节/详见X.Y章节”字样。")
            elif v == "prohibited_account_fact_assertion":
                instructions.append("【服务边界】不得声称已查询客户账户余额或已代为提交办理，请改为平台自助操作路径指引。")
            elif v == "rag_error_misinterpreted_as_unsupported":
                instructions.append(
                    "【严禁误报不支持】知识源暂时异常不等同于不支持该业务，请删除“不支持/无法办理”定论，仅陈述已确认依据并引导联系人工客服核实。"
                )

        return RepairAction.PARTIAL_REWRITE, " ".join(instructions)

    @staticmethod
    def should_trigger_llm_semantic_review(
        *,
        executable_parts: Sequence[PartExtraction],
        decisions: Sequence[PartRetrievalDecision],
        draft_text: str,
    ) -> bool:
        """判定在确定性规则通过后，是否仍需调用 `SemanticVerifierAgent` 执行二次模型复核.

        严格落实“优先通过规则判定，仅对规则无法裁定的关键结论才触发二次模型复核”。
        """
        # 1. 存在两路结论冲突记录，或单路检索异常降级组合 -> 触发模型复核确保未受残余干扰
        for d in decisions:
            if d.conflict_evidences:
                return True
            if d.strategy_id == "v1_single_track_degraded_compose":
                return True
            if d.missing_aspect_note:
                return True

        # 2. 多子问题复合生成（>=2 个可执行子问），需核实跨子问逻辑无矛盾
        if len(executable_parts) >= 2:
            return True

        # 3. 同一草稿内同时出现“支持”与“不支持”（如按角色或卡种分情况作答），复核条件归属未颠倒
        if "不支持" in draft_text and ("支持" in draft_text.replace("不支持", "")):
            return True

        return bool(unverified_claims(executable_parts, decisions, draft_text))

    @staticmethod
    def sanitize_and_verify_outbound_text(
        text: str,
        *,
        user_raw_query: str = "",
        adopted_evidences: Sequence[EvidenceRef] = (),
    ) -> tuple[str, bool]:
        """对直出答复、澄清反问、有限答复与客服指引执行统一出站净化与安全终检."""
        cleaned = strip_manual_section_numbers(strip_think_tags(text)).strip()
        if not cleaned:
            return "", False
        if _prohibited_claim(cleaned):
            return cleaned, False
        if has_manual_section_leak(cleaned):
            return cleaned, False
        source = _rule_text(adopted_evidences)
        if has_unsupported_example(cleaned, source):
            return cleaned, False
        if any(phrase in cleaned for phrase in _SPECULATIVE_PHRASES):
            return cleaned, False
        if _approval_reversed(cleaned, source) or not _check_approval_premise_proximity(cleaned):
            return cleaned, False
        return cleaned, True

    @staticmethod
    def verified_handoff(guide: str) -> str:
        clean, safe = LayeredRuleVerifier.sanitize_and_verify_outbound_text(guide)
        contact = re.search(r"客服|人工|客户经理|管理员|热线|拨打|致电|联系|https?://", clean)
        if not safe or not contact or _NUMERIC_CLAIM_RE.search(clean):
            return ""
        return clean

    @staticmethod
    def compose_verified_limited_answer(
        *,
        executable_parts: Sequence[PartExtraction],
        decisions: Sequence[PartRetrievalDecision],
        cs_handoff_guide: str,
    ) -> str:
        """当模型生成多次修复仍未收敛时，基于已核实权威证据片段安全组装「有限答复」."""
        lines: list[str] = []
        part_by_seq = {p.seq: p for p in executable_parts}

        for d in decisions:
            part = part_by_seq.get(d.part_seq)
            header = f"**关于「{part.target_object}」**：" if part and len(decisions) > 1 else ""
            if part is None:
                continue
            for ev in d.adopted_evidences:
                if ev.identity in {bad.identity for bad in d.conflict_evidences}:
                    continue
                summary, safe = LayeredRuleVerifier.sanitize_and_verify_outbound_text(
                    ev.snippet, adopted_evidences=[ev]
                )
                if not safe:
                    continue
                # Keep complete source passages, including conditions that qualify an earlier step.
                summary = scope_evidence_for_answer(part, ev, summary)
                if (
                    summary
                    and mentions_target(part, ev.title)
                    and not mentions_target(part, summary)
                ):
                    summary = f"关于{part.target_object}，{summary}"
                if not summary or not covers_requested_action(part, summary):
                    continue
                report = LayeredRuleVerifier().verify_draft_deterministically(
                    draft_text=summary,
                    user_raw_query=part.question_text,
                    executable_parts=[part],
                    decisions=[d],
                )
                if report.passed:
                    lines.append(f"{header}{summary}")
                    break
            else:
                continue
        if not lines:
            return ""
        notes = [
            d.missing_aspect_note
            or f"现有资料尚无法完整核实「{part_by_seq[d.part_seq].question_text}」。"
            for d in decisions
            if d.part_seq in part_by_seq
            and (
                d.missing_aspect_note
                or not any(
                    mentions_target(part_by_seq[d.part_seq], line)
                    and covers_requested_action(part_by_seq[d.part_seq], line)
                    for line in lines
                )
            )
        ]
        return "\n\n".join(dict.fromkeys(line for line in [*lines, *notes, cs_handoff_guide] if line))


def build_verdict_from_rule_report(report: RuleCheckReport) -> VerificationVerdict:
    """将 `RuleCheckReport` 转换为标准 `VerificationVerdict` 结构."""
    return VerificationVerdict(
        passed=report.passed,
        action=report.recommended_action,
        violated_rules=list(report.violations),
        repair_instruction=report.repair_instruction,
    )
