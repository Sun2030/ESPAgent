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
from esp_agent.understanding.taxonomy import TOPIC_REGISTRY, match_topic_spec
from esp_agent.utils.text_clean import (
    has_manual_section_leak,
    strip_manual_section_numbers,
    strip_think_tags,
)

# 手册配图/示例中静态账户额度与使用率断言模式（区分政策上限“最高X元”与账户静态事实“固定额度/可用额度为X元、额度使用率X%”）
_STATIC_MANUAL_EXAMPLE_RE = re.compile(
    r"(?:(?:账户|当前|卡片)?固定额度(?:为|是)?\s*(\d+(?:[,，]\d{3})*(?:\.\d+)?)\s*(?:万元|万|元)"
    r"|(?:账户|当前|卡片)?可用额度(?:为|是|剩余)?\s*(\d+(?:[,，]\d{3})*(?:\.\d+)?)\s*(?:万元|万|元)"
    r"|(?:当前)?额度使用率(?:为|是)?\s*(\d+(?:\.\d+)?)%)"
)


def _has_copied_static_manual_example(draft_text: str, user_raw_query: str = "") -> bool:
    """检测草稿是否将手册配图或示例中的静态账户额度/使用率数值当作当前客户事实输出."""
    norm_query = user_raw_query.replace(",", "").replace("，", "")
    for match in _STATIC_MANUAL_EXAMPLE_RE.finditer(draft_text):
        raw_num = next((g for g in match.groups() if g is not None), "")
        clean_num = raw_num.replace(",", "").replace("，", "")
        if clean_num and clean_num not in norm_query:
            return True
    return False


# 提取带量词的关键业务数值（金额、万元、天数、月数、家数、百分比）
_NUMERIC_CLAIM_RE = re.compile(
    r"(\d+(?:[,，]\d{3})*(?:\.\d+)?)\s*(万元|万/年|万|元|%|天|个工作日|个月|家)"
)
# 常见结构序号或无实质业务断言的数字豁免集合
_BENIGN_NUM_TOKENS: frozenset[str] = frozenset({"100%"})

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


def _normalize_number_unit(num: str, unit: str) -> str:
    clean_num = num.replace(",", "").replace("，", "")
    norm_unit = "万" if unit in ("万元", "万/年", "万") else unit
    return f"{clean_num}{norm_unit}"


def _extract_normalized_numeric_claims(text: str) -> set[str]:
    claims: set[str] = set()
    for match in _NUMERIC_CLAIM_RE.finditer(text):
        token = _normalize_number_unit(match.group(1), match.group(2))
        if token not in _BENIGN_NUM_TOKENS:
            claims.add(token)
    return claims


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
        if any(claim in draft_text for claim in _PROHIBITED_PROXY_CLAIMS):
            violations.append("prohibited_account_fact_assertion")

        # 3. 照抄手册静态账户示例数值检查（如配图中的账户固定额度、可用额度、额度使用率百分比）
        if _has_copied_static_manual_example(draft_text, user_raw_query):
            violations.append("copied_static_manual_example_value")

        # 4. 关键业务金额/期限/比例原文出处对账（杜绝编造数字）
        if adopted_evidences:
            allowed_nums = _extract_normalized_numeric_claims(
                f"{user_raw_query}\n{evidence_corpus}"
            )
            draft_nums = _extract_normalized_numeric_claims(draft_text)
            ungrounded_nums = sorted(draft_nums - allowed_nums)
            if ungrounded_nums:
                violations.append(f"ungrounded_numeric_claim:{','.join(ungrounded_nums)}")

        # 5. 无据推测套话与卡片状态脑补/混淆检查（针对实测痛点 2）
        if any(phrase in draft_text for phrase in _SPECULATIVE_PHRASES):
            violations.append("speculative_unverified_inference")

        part_topics = {p.topic for p in executable_parts}
        if "card_query_and_status" in part_topics and "状态" in user_raw_query:
            for status_word in _CARD_HALLUCINATED_STATUS_WORDS:
                if status_word in draft_text and status_word not in evidence_corpus:
                    violations.append(f"hallucinated_unmentioned_card_status:{status_word}")
            for wf_word in ("审批中", "处理中"):
                if wf_word in draft_text and wf_word not in evidence_corpus:
                    violations.append(f"confused_workflow_status_as_card_status:{wf_word}")

        # 6. 审批/复核生效前提紧邻性检查（针对实测痛点 3：禁止先断言实时生效、文末才补审批前提）
        if not _check_approval_premise_proximity(draft_text):
            violations.append("detached_or_missing_approval_premise")

        # 7. 跨业务对象跑偏检查（针对实测痛点 1：问调临额却输出员工编号管理/下载员工编号模板）
        for spec in TOPIC_REGISTRY:
            if spec.topic in part_topics:
                continue
            # 检测草稿是否大段输出了非本轮诉求的专有业务模块标题动作
            if spec.topic == "employee_id_manage" and (
                "员工编号管理" in draft_text or "更新员工编号" in draft_text
            ):
                violations.append("cross_business_object_drift:employee_id_manage")
                drifted_topics.append("employee_id_manage")

        # 8. 多子问题逐项覆盖完整性检查
        if len(executable_parts) >= 2:
            missing_objs = [
                p.target_object
                for p in executable_parts
                if p.target_object
                and not self._part_is_addressed_in_draft(p, draft_text)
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
    def _part_is_addressed_in_draft(part: PartExtraction, draft_text: str) -> bool:
        if part.target_object in draft_text:
            return True
        spec = match_topic_spec(part.question_text)
        if spec and any(kw in draft_text.lower() for kw in spec.keywords):
            return True
        return False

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
                    "“若企业已配置复核/二级复核审批流，须待审批通过后生效；未配置审批流时授权人提交实时生效（普通用户发起默认需授权人复核）”。"
                )
            elif v == "copied_static_manual_example_value":
                instructions.append(
                    "【剔除静态示例】删除手册配图或示例中的静态账户固定额度、可用额度或额度使用率百分比等示例数值，不得将其作为当前客户事实输出。"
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

        return False

    @staticmethod
    def sanitize_and_verify_outbound_text(
        text: str,
        *,
        user_raw_query: str = "",
    ) -> tuple[str, bool]:
        """对直出答复、澄清反问、有限答复与客服指引执行统一出站净化与安全终检."""
        cleaned = strip_manual_section_numbers(strip_think_tags(text)).strip()
        if not cleaned:
            return "", False
        if any(claim in cleaned for claim in _PROHIBITED_PROXY_CLAIMS):
            return cleaned, False
        if has_manual_section_leak(cleaned):
            return cleaned, False
        if _has_copied_static_manual_example(cleaned, user_raw_query):
            return cleaned, False
        if any(phrase in cleaned for phrase in _SPECULATIVE_PHRASES):
            return cleaned, False
        if not _check_approval_premise_proximity(cleaned):
            return cleaned, False
        return cleaned, True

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
            if d.adopted_evidences:
                top_snippet = strip_manual_section_numbers(d.adopted_evidences[0].snippet)
                # 剔除静态示例、推测套话或缺失审批前提的孤立实时生效断言句
                safe_sentences = [
                    s.strip()
                    for s in re.split(r"[。\n]+", top_snippet)
                    if s.strip()
                    and not _has_copied_static_manual_example(s)
                    and not any(p in s for p in _SPECULATIVE_PHRASES)
                    and _check_approval_premise_proximity(s)
                ]
                summary = "。".join(safe_sentences[:3])
                if summary and not summary.endswith("。"):
                    summary += "。"
                if summary:
                    lines.append(f"{header}根据现有平台规则与操作说明：{summary}")
            if d.missing_aspect_note:
                lines.append(f"{header}{d.missing_aspect_note}")

        lines.append(cs_handoff_guide)
        return "\n\n".join(lines)


def build_verdict_from_rule_report(report: RuleCheckReport) -> VerificationVerdict:
    """将 `RuleCheckReport` 转换为标准 `VerificationVerdict` 结构."""
    return VerificationVerdict(
        passed=report.passed,
        action=report.recommended_action,
        violated_rules=list(report.violations),
        repair_instruction=report.repair_instruction,
    )
