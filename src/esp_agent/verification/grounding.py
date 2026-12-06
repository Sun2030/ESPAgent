"""Bind assertions in the current draft to the current part's adopted source text."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

from esp_agent.domain.schemas import EvidenceRef, PartExtraction, PartRetrievalDecision
from esp_agent.rag.evidence_filter import covers_requested_action, mentions_target, requested_action

_CLAUSES = re.compile(r"[。；;！？\n]|[，,](?!\d{3}(?:\D|$))")
_LABEL = re.compile(r"^\s*(?:[•*-]|\d+[.、])?\s*(?:(?:适用前提|菜单入口|操作动作|生效条件)[：:])?")
_MARKUP = re.compile(r"[\s，,、·「」《》【】（）()\[\]*：:。；;]")
_EXCLUSIVE_CARD = re.compile(
    r"(?<!非)(?<!不是)(?<!不)"
    r"(?:仅限(?:于)?|只支持|仅支持|仅适用于?|只有)\s*(个人|单位|公司|企业)承债(?:商务)?卡?(?:片)?"
)
_SYNONYMS = (
    ("须待", "须经"),
    ("复核审批流", "复核流程"),
    ("若企业已", "若已"),
    ("目标账户", "账户"),
    ("筛选账户后", "筛选账户"),
    ("申请额度", "额度"),
    ("输入额度", "设置额度"),
    ("及有效期", "与有效期"),
    ("后提交", "提交"),
)


@dataclass(frozen=True)
class UnverifiedClaim:
    text: str
    part_seqs: tuple[int, ...]


def _normalize(text: str) -> str:
    text = _MARKUP.sub("", _LABEL.sub("", text)).removeprefix("请")
    for old, new in _SYNONYMS:
        text = text.replace(old, new)
    return text


def exclusive_card_scopes(text: str) -> set[str]:
    scopes = set()
    for match in _EXCLUSIVE_CARD.finditer(text):
        if re.match(r"\s*(?:[、/与及或和]|以及|或者)\s*(?:个人|单位|公司|企业)承债", text[match.end():]):
            continue
        scopes.add("个人" if match[1] == "个人" else "单位")
    return scopes


def _extractive(claim: str, evidence: EvidenceRef) -> bool:
    source = _normalize(evidence.snippet)
    if not exclusive_card_scopes(claim).issubset(exclusive_card_scopes(source)):
        return False
    for occurrence in re.finditer(re.escape(claim), source):
        preceding = source[: occurrence.start()]
        if not re.search(r"(?:不|未|非|不能|不得|禁止|无法|不应)$", preceding):
            return True
    if re.fullmatch(r"(?:仅限|仅支持|只支持)(?:个人|单位|公司|企业)承债(?:商务)?卡", claim):
        return bool(exclusive_card_scopes(claim))
    if claim.endswith("提交") and claim[:-2] in source and "提交" in source:
        return True
    return False


def relevant_parts(
    parts: Sequence[PartExtraction], text: str, active: tuple[int, ...]
) -> tuple[int, ...]:
    named = tuple(p.seq for p in parts if mentions_target(p, text))
    active_topics = {p.topic for p in parts if p.seq in active}
    candidates = named or tuple(p.seq for p in parts if p.topic in active_topics)
    if len(candidates) < 2:
        return candidates
    # Resolve repeated subjects by the result (price/materials/timing) before general steps.
    matching = [p for p in parts if p.seq in candidates and covers_requested_action(p, text)]
    specific = [
        p
        for p in matching
        if requested_action(p)
        in {"consult_fee_and_discount", "prepare_materials", "list_status", "effect_time"}
    ]
    return tuple(p.seq for p in specific or matching) or named or active


def unverified_claims(
    parts: Sequence[PartExtraction], decisions: Sequence[PartRetrievalDecision], draft: str
) -> list[UnverifiedClaim]:
    by_seq = {d.part_seq: d for d in decisions}
    active = tuple(p.seq for p in parts)
    result = []
    for text in _CLAUSES.split(draft):
        text = text.strip()
        claim = _normalize(text)
        if not claim:
            continue
        active = relevant_parts(parts, text, active)
        selected = [by_seq[seq] for seq in active if seq in by_seq]
        if any(
            d.missing_aspect_note and claim in _normalize(d.missing_aspect_note) for d in selected
        ):
            continue
        # Never borrow an identically worded number or rule from another question.
        if any(_extractive(claim, ev) for d in selected for ev in d.adopted_evidences):
            continue
        result.append(UnverifiedClaim(text, active))
    return result
