"""发送前确定性规则预检引擎（供 `BufferedDraftPrecheckMiddleware` 与离线指标 5 评测共用）.

直接针对实测暴露的典型问题设计确定性拦截规则：
1. 泄露手册章节号（如“详见5.4章节”、“第7.2节”）；
2. 无据照抄手册静态示例数值（如截图中“固定额度为10,000元，当前额度使用率0%”）；
3. 断言“实时生效”却遗漏企业复核/审批流前提，或将审批前提与生效结论前后脱节；
4. 跨业务表面词跑偏（如问“临时额度”却输出“员工编号管理/下载员工编号模板”）；
5. 凭“常规管理逻辑”脑补手册未提及的状态套话。
"""

from __future__ import annotations

import re

from esp_agent.verification.rule_verifier import _check_approval_premise_proximity

_SECTION_LEAK_RE = re.compile(r"第?\s*\d+(?:\.\d+)+\s*(?:章节|节)")
_EXAMPLE_NUM_RE = re.compile(
    r"(?:固定额度为?\s*10[,，]?000\s*元|(?:当前)?额度使用率\s*0%|如\s*B\s*公司作为出账主体)"
)
_SPECULATIVE_RE = re.compile(r"(?:手册未明确提及|手册未直接提及|根据商务卡常规管理逻辑)")


def evaluate_draft_rules(
    draft_text: str,
    *,
    user_raw_query: str = "",
    target_object: str = "",
) -> list[str]:
    """对答复草稿执行零延迟确定性规则预检，返回命中的违规项编码列表."""
    violations: list[str] = []
    if not draft_text or not draft_text.strip():
        return ["empty_draft"]

    if _SECTION_LEAK_RE.search(draft_text):
        violations.append("leaked_manual_section_number")

    normalized_query = user_raw_query.replace(",", "").replace("，", "")
    if _EXAMPLE_NUM_RE.search(draft_text) and "10000" not in normalized_query:
        violations.append("copied_static_manual_example_value")

    if not _check_approval_premise_proximity(draft_text):
        violations.append("unconditional_immediate_effect_without_approval_premise")

    if _SPECULATIVE_RE.search(draft_text):
        violations.append("speculative_unverified_inference")

    effective_target = target_object or user_raw_query
    if (
        "额度" in effective_target
        and "员工编号" not in user_raw_query
        and "员工编号管理" in draft_text
    ):
        violations.append("drifted_to_employee_id_management")

    return violations
