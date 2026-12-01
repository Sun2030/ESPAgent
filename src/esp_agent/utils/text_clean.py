"""文本净化与幂等摘要工具.

修复旧版 `re.sub(r".*?", "", text)` 无法剥离 `<think>...</think>` 的缺陷，
并提供请求内容哈希摘要与手册章节号脱敏辅助函数。
"""

from __future__ import annotations

import hashlib
import json
import re

_THINK_TAG_RE = re.compile(r"<think>.*?</think>", flags=re.DOTALL | re.IGNORECASE)
_UNCLOSED_THINK_RE = re.compile(r"<think>.*$", flags=re.DOTALL | re.IGNORECASE)
# 一期方案约束：最终呈现给用户的答复正文中不展示手册章节号（覆盖单节“第4.5节”、并列“详见5.3及5.6章节”、括号“（5.6）”及“详见7.2”）
_MANUAL_SECTION_PAREN_RE = re.compile(
    r"[（(][^（）()\n]{0,24}?(?:(?:详见|参考|参阅)[^（）()\n]{0,16}?\d+(?:\.\d+)+|第?\s*\d+(?:\.\d+)+(?:\s*[及、和与]\s*\d+(?:\.\d+)+)*\s*(?:章节|节)|^\s*\d+(?:\.\d+)+\s*)[）)]"
)
_MANUAL_SECTION_PURE_PAREN_RE = re.compile(r"[（(]\s*\d+(?:\.\d+)+\s*[）)]")
_MANUAL_SECTION_SENTENCE_RE = re.compile(
    r"[，,；;。]?\s*(?:如需(?:详细|进一步)[^。；\n]{0,14}?[，,])?\s*(?:操作详情|具体流程|具体操作|具体)?\s*(?:请|建议|可)?(?:详见|参考|参阅)(?:知识库中?|《[^》]+》|用户手册|手册)?[^。；\n]{0,30}?\d+(?:\.\d+)+(?:\s*[及、和与]\s*\d+(?:\.\d+)+)*[^。；\n]{0,12}?(?:章节|节)?"
)
_MANUAL_SECTION_BARE_RE = re.compile(
    r"(?:《[^》]+》|知识库|用户手册|手册)?\s*第?\s*\d+(?:\.\d+)+(?:\s*[及、和与]\s*\d+(?:\.\d+)+)*\s*(?:章节|节)"
)
_SECTION_LEAK_DETECT_RE = re.compile(
    r"(?:第?\s*\d+(?:\.\d+)+(?:\s*[及、和与]\s*\d+(?:\.\d+)+)*\s*(?:章节|节)|(?:详见|参考|参阅)[^。；\n]{0,16}?\d+(?:\.\d+)+|[（(]\s*\d+(?:\.\d+)+\s*[）)])"
)


def has_manual_section_leak(text: str) -> bool:
    """检测文本中是否残留任何形式的手册章节号引用."""
    if not text:
        return False
    return bool(_SECTION_LEAK_DETECT_RE.search(text))


def strip_think_tags(text: str) -> str:
    """完整剥离模型输出中的 `<think>...</think>` 思考过程（含异常截断未闭合标签）."""
    if not text:
        return ""
    cleaned = _THINK_TAG_RE.sub("", text)
    cleaned = _UNCLOSED_THINK_RE.sub("", cleaned)
    return cleaned.strip()


def strip_manual_section_numbers(text: str) -> str:
    """剔除正文中外露的手册章节号提示（章节引用仅在后台 `t_agent_search.evidence_refs` 留痕）."""
    if not text:
        return ""
    cleaned = _MANUAL_SECTION_PURE_PAREN_RE.sub("", text)
    cleaned = _MANUAL_SECTION_PAREN_RE.sub("", cleaned)
    cleaned = _MANUAL_SECTION_SENTENCE_RE.sub("", cleaned)
    cleaned = _MANUAL_SECTION_BARE_RE.sub("", cleaned)
    cleaned = re.sub(r"[，,、]\s*([。；;！!？?])", r"\1", cleaned)
    return cleaned.strip()


def compute_request_hash(
    *,
    user_id: str,
    cornum: str,
    query: str,
    source: str,
    impression_id: int | None = None,
) -> str:
    """计算客户端请求的规范化 SHA-256 摘要，用于同号幂等复用与同号异文冲突拦截."""
    canonical = json.dumps(
        {
            "user_id": user_id.strip(),
            "cornum": cornum.strip(),
            "query": query.strip(),
            "source": source.strip(),
            "impression_id": impression_id,
        },
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()
