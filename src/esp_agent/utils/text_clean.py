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
# 一期方案约束：最终呈现给用户的答复正文中不展示手册章节号（如“详见5.4章节”、“第7.2节”）
_MANUAL_SECTION_RE = re.compile(
    r"[（(]?\s*(?:操作详情|具体流程|具体操作)?(?:请)?(?:详见|参考|参阅)?(?:《[^》]+》|知识库|用户手册|手册)?\s*第?\s*\d+(?:\.\d+)+\s*(?:章节|节)\s*[）)]?"
)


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
    return _MANUAL_SECTION_RE.sub("", text).strip()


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
