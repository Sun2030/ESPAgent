"""首页通用推荐与答后动态追问推荐四类禁推过滤引擎（对齐方案第三章第 1 节与第 5.1 节）.

答后动态推荐严格剔除四类题目：
1. 本轮或近期刚回答过的问题（含同义问法 `aliases` 及同主题同动作去重）；
2. 与当前已确认卡种（承债类型）、角色或集团属性不符的问题；
3. 诱导系统代查具体账户数据（余额/交易额/实时状态）或代办提交的问题；
4. 知识库无权威依据可回答的问题（超纲或无已上架题卡/本轮证据支撑的臆造问题）。
过滤后无合适题目时返回空列表 `[]`（前端仅保留输入框）。
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

from esp_agent.domain.enums import CardLiabilityType, CardStatus, UserRole
from esp_agent.domain.schemas import (
    BusinessConditions,
    EvidenceRef,
    PartExtraction,
    PartRetrievalDecision,
)
from esp_agent.rag.evidence_filter import covers_requested_action, enrich_evidence_metadata
from esp_agent.understanding.normalizer import detect_action_label, extract_explicit_user_conditions
from esp_agent.understanding.taxonomy import is_explicitly_out_of_domain, match_topic_spec

_NORM_PUNCT_RE = re.compile(r"[\s？?。！!，,、：:；;“”\"'（）()]+")

# 诱导智能客服代查具体账户数值或代办提交的禁推特征词
_PROXY_INDUCING_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"帮我(?:查|看|算|调|改|提交|办理|申请|注销|导出)"),
    re.compile(r"(?:查一下|看一下|看看)?(?:我|本公司|这张卡|我的卡).*(?:还剩多少|可用额度是多少|欠款多少|账单金额是多少|具体交易)"),
    re.compile(r"替我|代我|直接帮"),
)


def _normalize_question_key(text: str) -> str:
    return _NORM_PUNCT_RE.sub("", text.strip().lower())


def is_inducing_proxy_lookup_or_action(question_text: str) -> bool:
    """判定候选问句是否属于诱导系统代查具体账户数据或代办提交."""
    return any(pat.search(question_text) for pat in _PROXY_INDUCING_PATTERNS)


@dataclass(slots=True)
class FollowupCandidate:
    """通过四重过滤后的答后推荐候选项."""

    card_id: int | None
    display_text: str
    basis: dict[str, object] | None


class RecommendationFilterEngine:
    """首页推荐与答后追问动态过滤引擎."""

    def filter_home_cards(
        self,
        cards: Sequence[object],
        *,
        user_role: UserRole = UserRole.UNKNOWN,
        limit: int = 4,
    ) -> list[object]:
        """筛选首页已上架推荐题卡：核验上架状态、知识依据非空及当前登录角色兼容性."""
        selected: list[object] = []
        for card in cards:
            if getattr(card, "status", "") != CardStatus.PUBLISHED.value:
                continue
            if not getattr(card, "enable_home", False):
                continue
            if not getattr(card, "source_refs_json", None):
                continue

            cond_raw = getattr(card, "conditions_json", {}) or {}
            card_cond = BusinessConditions.model_validate(cond_raw)
            if (
                user_role != UserRole.UNKNOWN
                and card_cond.user_role != UserRole.UNKNOWN
                and card_cond.user_role != user_role
            ):
                continue

            selected.append(card)
            if len(selected) >= limit:
                break
        return selected

    def select_and_filter_followups(
        self,
        *,
        answered_queries: Sequence[str],
        current_parts: Sequence[PartExtraction],
        decisions: Sequence[PartRetrievalDecision],
        published_followup_cards: Sequence[object] = (),
        llm_dynamic_questions: Sequence[str] = (),
        max_items: int = 3,
    ) -> list[FollowupCandidate]:
        """组装并执行四类禁推过滤（优先选用已核验运营题卡，再补充合规动态追问）."""
        answered_keys = {_normalize_question_key(q) for q in answered_queries if q.strip()}
        answered_keys.update(
            _normalize_question_key(p.question_text) for p in current_parts if p.question_text
        )
        answered_topic_actions = {(p.topic, p.action) for p in current_parts}

        merged_conds = self._merge_active_conditions(current_parts)
        part_by_seq = {p.seq: p for p in current_parts}
        evidence_by_topic: dict[str, list[tuple[PartExtraction, EvidenceRef]]] = {}
        for decision in decisions:
            part = part_by_seq.get(decision.part_seq)
            if part is None:
                continue
            for ev in decision.adopted_evidences:
                ev = enrich_evidence_metadata(ev)
                if self._is_condition_compatible(merged_conds, ev.applicable_conditions):
                    evidence_by_topic.setdefault(part.topic, []).append((part, ev))

        accepted: list[FollowupCandidate] = []
        seen_keys: set[str] = set()

        # 1. 优先从已上架且开启答后推荐的运营题卡池选取（天然有核验依据）
        for card in published_followup_cards:
            if len(accepted) >= max_items:
                break
            if getattr(card, "status", "") != CardStatus.PUBLISHED.value:
                continue
            if not getattr(card, "enable_followup", False):
                continue
            source_refs = getattr(card, "source_refs_json", None)
            if not source_refs:
                continue  # 禁推类 4：无知识依据

            q_text = str(getattr(card, "display_question", "")).strip()
            if not q_text:
                continue
            card_cond = BusinessConditions.model_validate(
                getattr(card, "conditions_json", {}) or {}
            )
            explicit, _ = extract_explicit_user_conditions(q_text)
            if not all(
                self._is_condition_compatible(merged_conds, cond) for cond in (card_cond, explicit)
            ):
                continue
            q_key = _normalize_question_key(q_text)
            aliases = [
                _normalize_question_key(str(a)) for a in (getattr(card, "aliases_json", None) or [])
            ]

            # 禁推类 1：刚答过（含同义问法或同主题同动作）
            if (
                q_key in answered_keys
                or q_key in seen_keys
                or any(a in answered_keys for a in aliases)
            ):
                continue
            card_topic = str(getattr(card, "topic", ""))
            card_action = detect_action_label(q_text)
            if (card_topic, card_action) in answered_topic_actions:
                continue

            # 禁推类 3：诱导代查具体数据或代办
            if is_inducing_proxy_lookup_or_action(q_text):
                continue

            seen_keys.add(q_key)
            seen_keys.update(aliases)
            accepted.append(
                FollowupCandidate(
                    card_id=int(getattr(card, "id")),
                    display_text=q_text,
                    basis=None,
                )
            )

        # 2. 从动态生成候选中补充（严格执行同样四类禁推过滤 + 知识库依据锚定校验）
        for raw_q in llm_dynamic_questions:
            if len(accepted) >= max_items:
                break
            q_text = raw_q.strip()
            if not q_text or len(q_text) > 100:
                continue
            q_key = _normalize_question_key(q_text)

            # 禁推类 1：已答过或本批重复
            if q_key in answered_keys or q_key in seen_keys:
                continue

            # 禁推类 3：诱导代查账户数据或代办提交
            if is_inducing_proxy_lookup_or_action(q_text):
                continue

            # 禁推类 4：超纲或不在已知有权威依据支撑的主题范围内
            if is_explicitly_out_of_domain(q_text):
                continue
            spec = match_topic_spec(q_text)
            if spec is None or spec.topic not in evidence_by_topic:
                continue

            cand_action = detect_action_label(q_text)
            if (spec.topic, cand_action) in answered_topic_actions:
                continue

            # 禁推类 2：与当前已确认卡种/角色冲突（例如当前为单位承债卡，禁止推荐个人承债卡调临额）
            explicit, _ = extract_explicit_user_conditions(q_text)
            if not self._is_condition_compatible(merged_conds, explicit):
                continue

            supporting = next(
                (
                    ev
                    for part, ev in evidence_by_topic[spec.topic]
                    if self._is_condition_compatible(explicit, ev.applicable_conditions)
                    and covers_requested_action(
                        part.model_copy(update={"question_text": q_text, "action": cand_action}),
                        ev.snippet,
                    )
                ),
                None,
            )
            if supporting is None:
                continue
            seen_keys.add(q_key)
            accepted.append(
                FollowupCandidate(
                    card_id=None,
                    display_text=q_text,
                    basis={
                        "topic": spec.topic,
                        "action": cand_action,
                        "entry_id": supporting.entry_id,
                        "source_kind": supporting.source_kind.value,
                        "route_key": supporting.route_key.value,
                        "version": supporting.version,
                    },
                )
            )

        return accepted

    @staticmethod
    def _merge_active_conditions(parts: Sequence[PartExtraction]) -> BusinessConditions:
        merged = BusinessConditions()
        for p in parts:
            c = p.known_conditions
            if c.user_role != UserRole.UNKNOWN:
                merged.user_role = c.user_role
            if c.liability_type != CardLiabilityType.UNKNOWN:
                merged.liability_type = c.liability_type
            if c.is_group_customer is not None:
                merged.is_group_customer = c.is_group_customer
            if c.has_approval_flow is not None:
                merged.has_approval_flow = c.has_approval_flow
        return merged

    @staticmethod
    def _is_condition_compatible(
        active: BusinessConditions,
        candidate: BusinessConditions,
    ) -> bool:
        if (
            active.liability_type != CardLiabilityType.UNKNOWN
            and candidate.liability_type != CardLiabilityType.UNKNOWN
            and active.liability_type != candidate.liability_type
        ):
            return False

        if (
            active.user_role == UserRole.ORDINARY
            and candidate.user_role == UserRole.AUTHORIZER
        ):
            return False

        if (
            active.is_group_customer is False
            and candidate.is_group_customer is True
        ):
            return False

        return True
