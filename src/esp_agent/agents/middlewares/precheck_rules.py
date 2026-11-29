"""发送前确定性规则预检引擎（供 `BufferedDraftPrecheckMiddleware` 与离线指标 5 评测共用）.

直接针对实测暴露的典型问题设计确定性拦截规则：
1. 泄露手册章节号（如“详见5.4章节”、“第7.2节”）；
2. 无据照抄手册静态示例数值（如截图中“固定额度为10,000元，当前额度使用率0%”）；
3. 断言“实时生效”却遗漏企业复核/审批流生效前提；
4. 跨业务表面词跑偏（如问“临时额度”却输出“员工编号管理/下载员工编号模板”）。
"""

from __future__ import annotations

import re

_SECTION_LEAK_RE = re.compile(r"第?\s*\d+(?:\.\d+)+\s*(?:章节|节)")
_EXAMPLE_NUM_RE = re.compile(r"(?:固定额度为?\s*10[,，]?000\s*元|(?:当前)?额度使用率\s*0%)")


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

    if "实时生效" in draft_text and not any(kw in draft_text for kw in ("审批", "复核")):
        violations.append("unconditional_immediate_effect_without_approval_premise")

    # 典型跨业务防跑偏规则：目标对象是额度，草稿却引导维护员工编号模板
    effective_target = target_object or user_raw_query
    if (
        "额度" in effective_target
        and "员工编号" not in user_raw_query
        and "员工编号管理" in draft_text
    ):
        violations.append("drifted_to_employee_id_management")

    return violations
