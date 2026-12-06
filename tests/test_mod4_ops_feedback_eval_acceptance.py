"""模块四（推荐题池管控过滤、双层评价联动分诊、线上指标 6~8 及 历史问题的非计分回放）全量验收测试套件."""

from __future__ import annotations

import unittest
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from esp_agent.domain.enums import (
    CardLiabilityType,
    CardStatus,
    DispatchChannel,
    FailureRootCause,
    FeedbackScope,
    FeedbackValue,
    KnowledgeDomainRoute,
    KnowledgeSourceKind,
    TurnSource,
    UserRole,
)
from esp_agent.domain.exceptions import CardPublishGateError
from esp_agent.domain.schemas import (
    BusinessConditions,
    EvidenceRef,
    PartExtraction,
    PartRetrievalDecision,
)
from esp_agent.evaluation import (
    HISTORICAL_17_QUESTIONS,
    EvaluationRunner,
    IssueFeedbackVersionRecord,
    IssueWindowSample,
    OnlineTurnAuditSample,
    QualityMetricsCalculator,
)
from esp_agent.ops import (
    CardVerificationSpec,
    FeedbackReviewAggregator,
    FeedbackTriageService,
    RecommendationFilterEngine,
    TurnTrafficSample,
    validate_card_transition_and_gate,
)


@dataclass
class _FakeCard:
    id: int
    display_question: str
    topic: str
    aliases_json: list[str] = field(default_factory=list)
    conditions_json: dict[str, Any] = field(default_factory=dict)
    source_refs_json: list[dict[str, Any]] = field(
        default_factory=lambda: [{"entry_id": "ref_01"}]
    )
    enable_home: bool = True
    enable_followup: bool = True
    priority: int = 100
    status: str = CardStatus.PUBLISHED.value


class Module4OpsFeedbackEvalAcceptanceTest(unittest.IsolatedAsyncioTestCase):
    """覆盖运营流程、指标口径和历史问题清单契约。"""

    def test_ac1_card_publish_gate_and_lifecycle_transitions(self) -> None:
        """验收项 1：推荐题卡必须绑定知识依据且通过「标准问+同义问+易混问」三项核验才允许上架."""
        incomplete_ver = CardVerificationSpec(
            standard_question="如何调整临时额度？",
            standard_passed=True,
            synonym_question="怎么调高商务卡临额？",
            synonym_passed=True,
            confusable_question="如何调整员工的临时额度？",
            confusable_passed=False,  # 易混业务问法尚未通过
        )
        # 1) 候选直接跳已上架 -> 拦截
        with self.assertRaises(CardPublishGateError):
            validate_card_transition_and_gate(
                current_status=CardStatus.CANDIDATE,
                target_status=CardStatus.PUBLISHED,
                source_refs=[{"entry_id": "man_5_2"}],
                verification=incomplete_ver,
            )

        # 2) 待核实 -> 已上架，但易混问法未通过 -> 拦截
        with self.assertRaises(CardPublishGateError):
            validate_card_transition_and_gate(
                current_status=CardStatus.PENDING_VERIFY,
                target_status=CardStatus.PUBLISHED,
                source_refs=[{"entry_id": "man_5_2"}],
                verification=incomplete_ver,
            )

        # 3) 三问法全通过但缺少知识依据 source_refs -> 拦截
        complete_ver = incomplete_ver.model_copy(update={"confusable_passed": True})
        with self.assertRaises(CardPublishGateError):
            validate_card_transition_and_gate(
                current_status=CardStatus.PENDING_VERIFY,
                target_status=CardStatus.PUBLISHED,
                source_refs=[],
                verification=complete_ver,
            )

        # 4) 依据齐全 + 三问法全通过 -> 允许上架；线上异常随时可切 paused 并恢复 published
        validate_card_transition_and_gate(
            current_status=CardStatus.PENDING_VERIFY,
            target_status=CardStatus.PUBLISHED,
            source_refs=[{"entry_id": "man_5_2"}],
            verification=complete_ver,
        )
        validate_card_transition_and_gate(
            current_status=CardStatus.PUBLISHED,
            target_status=CardStatus.PAUSED,
            source_refs=[{"entry_id": "man_5_2"}],
            verification=complete_ver,
        )

    def test_ac2_followup_four_exclusion_rules_and_empty_fallback(self) -> None:
        """验收项 2：答后推荐严格剔除「刚答过/卡种角色不符/诱导代查数据/无知识依据」四类题目."""
        engine = RecommendationFilterEngine()

        # 当前上下文：用户刚问完「单位承债商务卡」能否调临额（已确认 corporate_liability + 普通用户）
        part = PartExtraction(
            seq=1,
            topic="temp_limit_adjust",
            intent_code="temp_limit_adjust:check_eligibility",
            question_text="企业服务平台是否支持单位承债卡片调整临时额度？",
            target_object="临时额度",
            action="check_eligibility",
            known_conditions=BusinessConditions(
                user_role=UserRole.ORDINARY,
                liability_type=CardLiabilityType.CORPORATE,
            ),
        )
        decision = PartRetrievalDecision(
            part_seq=1,
            channel=DispatchChannel.FAST_DIRECT_QA,
            direct_standard_answer="关于单位承债商务卡调整临时额度，详情见本测试条目。",
            adopted_evidences=[
                EvidenceRef(
                    source_kind=KnowledgeSourceKind.STANDARD_QA,
                    route_key=KnowledgeDomainRoute.PLATFORM_MANUAL,
                    entry_id="qa_corp_limit",
                    snippet="关于单位承债商务卡调整临时额度，详情见本测试条目。",
                )
            ],
        )

        cards = [
            # 禁推 1：同义问法刚答过
            _FakeCard(
                id=1,
                display_question="单位承债卡能不能调整临额？",
                topic="temp_limit_adjust",
                aliases_json=["企业服务平台是否支持单位承债卡片调整临时额度"],
            ),
            # 禁推 2a：与当前卡种不符（单位承债卡禁推个人承债卡调临额）
            _FakeCard(
                id=2,
                display_question="个人承债商务卡如何批量调整临时额度？",
                topic="temp_limit_adjust",
                conditions_json={"liability_type": "personal_liability"},
            ),
            # 禁推 2b：与当前普通用户角色冲突（仅限授权人操作）
            _FakeCard(
                id=3,
                display_question="如何更改账单接收人的邮箱？",
                topic="bill_email_update",
                conditions_json={"user_role": "authorizer"},
            ),
            # 禁推 4：无知识依据的脏题卡
            _FakeCard(
                id=4,
                display_question="如何修改用户密码？",
                topic="user_password_manage",
                source_refs_json=[],
            ),
            # 合规推荐题卡：角色通用且有权威依据
            _FakeCard(
                id=5,
                display_question="企业服务平台如何查询已出账单明细交易？",
                topic="bill_detail_query",
            ),
        ]
        llm_dynamic = [
            "帮我查一下这张卡还剩多少可用额度？",  # 禁推 3：诱导代查具体账户数据
            "帮我直接提交固定额度调整申请",  # 禁推 3：诱导代办提交
            "今天股票行情怎么样？",  # 禁推 4：超纲无依据
        ]

        selected = engine.select_and_filter_followups(
            answered_queries=[part.question_text],
            current_parts=[part],
            decisions=[decision],
            published_followup_cards=cards,
            llm_dynamic_questions=llm_dynamic,
        )
        self.assertEqual(len(selected), 1)
        self.assertEqual(selected[0].card_id, 5)
        self.assertEqual(selected[0].display_text, "企业服务平台如何查询已出账单明细交易？")

        # 若把唯一合规题卡也移除，过滤后返回空列表 []（仅保留输入框）
        empty_selected = engine.select_and_filter_followups(
            answered_queries=[part.question_text],
            current_parts=[part],
            decisions=[decision],
            published_followup_cards=cards[:4],
            llm_dynamic_questions=llm_dynamic,
        )
        self.assertEqual(empty_selected, [])

    def test_followup_card_uses_its_recorded_liability_scope(self) -> None:
        part = PartExtraction(
            seq=1,
            topic="card_query_and_status",
            intent_code="query",
            question_text="如何查单位承债卡的状态？",
            target_object="卡片",
            action="query",
            known_conditions=BusinessConditions(liability_type=CardLiabilityType.CORPORATE),
        )
        card = _FakeCard(id=7, display_question="如何批量调整临时额度？", topic="temp_limit_adjust")
        for scope, expected in [
            (CardLiabilityType.CORPORATE, [7]),
            (CardLiabilityType.PERSONAL, []),
        ]:
            with self.subTest(scope=scope):
                card.conditions_json = {"liability_type": scope.value}
                candidates = RecommendationFilterEngine().select_and_filter_followups(
                    current_parts=[part],
                    decisions=[],
                    answered_queries=[part.question_text],
                    published_followup_cards=[card],
                    llm_dynamic_questions=[],
                )
                self.assertEqual([candidate.card_id for candidate in candidates], expected)

    def test_dynamic_followup_follows_the_retrieved_card_scope_and_action(self) -> None:
        part = PartExtraction(
            seq=2,
            topic="temp_limit_adjust",
            intent_code="eligibility",
            question_text="单位承债卡支持调整临时额度吗？",
            target_object="临时额度",
            action="check_eligibility",
            known_conditions=BusinessConditions(liability_type=CardLiabilityType.CORPORATE),
        )
        for passage, eligible in [
            ("测试条款中单位承债卡可在调整页面点击批量调整临时额度。", True),
            ("测试条款中个人承债卡可在调整页面点击批量调整临时额度。", False),
            ("测试条款中单位承债卡不支持调整临时额度。", False),
        ]:
            with self.subTest(passage=passage):
                evidence = EvidenceRef(
                    source_kind=KnowledgeSourceKind.USER_MANUAL,
                    route_key=part.domain_route,
                    entry_id="test-scope",
                    version="v2",
                    snippet=passage,
                )
                decision = PartRetrievalDecision(
                    part_seq=part.seq,
                    channel=DispatchChannel.REGULAR_COMPOSE,
                    adopted_evidences=[evidence],
                )
                candidates = RecommendationFilterEngine().select_and_filter_followups(
                    current_parts=[part],
                    decisions=[decision],
                    answered_queries=[part.question_text],
                    llm_dynamic_questions=["如何批量调整临时额度？"],
                )
                self.assertEqual(len(candidates), int(eligible))
                if eligible:
                    self.assertEqual(candidates[0].basis["entry_id"], evidence.entry_id)

    def test_ac3_unresolved_feedback_triage_and_runtime_review_aggregation(self) -> None:
        """验收项 3：点【未解决】区分继续解答规则疑问 vs 转人工查个案；运行时分离统计热度与模块故障热点."""
        triage = FeedbackTriageService()
        guide = "请点击联系人工客服核实后台记录。"

        # (a) 已按流程操作仍异常（按钮置灰/一直没生效） -> 转人工查个案
        d_case = triage.triage(
            scope=FeedbackScope.ISSUE,
            feedback_value=FeedbackValue.UNRESOLVED,
            raw_comment="我已经按步骤操作提交了，为什么还是没生效而且调整按钮置灰？",
            reason_codes=[],
            cs_handoff_guide=guide,
        )
        self.assertEqual(d_case.next_action, "cs_handoff")
        self.assertEqual(d_case.cs_handoff_guide, guide)

        # (b) 补充新的规则分支疑问 -> 引导继续在线问答
        d_rule = triage.triage(
            scope=FeedbackScope.ISSUE,
            feedback_value=FeedbackValue.UNRESOLVED,
            raw_comment="那如果新增子公司后总数超过10家怎么计算费用？",
            reason_codes=[],
            cs_handoff_guide=guide,
        )
        self.assertEqual(d_rule.next_action, "continue_qa")
        self.assertEqual(
            d_rule.suggested_followup_query,
            "那如果新增子公司后总数超过10家怎么计算费用？",
        )

        # (c) 运行时动态聚合：分开统计主动输入与推荐点击热度，并按影响面排序故障热点
        agg = FeedbackReviewAggregator()
        summary = agg.aggregate(
            [
                TurnTrafficSample(
                    turn_id=1,
                    topic="temp_limit_adjust",
                    source=TurnSource.USER_INPUT,
                    root_cause=FailureRootCause.RETRIEVAL_SELECTION,
                    has_negative_feedback=True,
                ),
                TurnTrafficSample(
                    turn_id=2,
                    topic="temp_limit_adjust",
                    source=TurnSource.HOME_CARD,
                    root_cause=FailureRootCause.RETRIEVAL_SELECTION,
                ),
                TurnTrafficSample(
                    turn_id=3,
                    topic="card_query_and_status",
                    source=TurnSource.FOLLOWUP_CARD,
                    root_cause=FailureRootCause.GENERATION_VERIFICATION,
                ),
            ]
        )
        heat = summary["question_heat_by_source"]
        self.assertEqual(heat["user_active_input"]["temp_limit_adjust"], 1)  # type: ignore[index]
        self.assertEqual(heat["recommendation_card_click"]["temp_limit_adjust"], 1)  # type: ignore[index]
        self.assertEqual(heat["recommendation_card_click"]["card_query_and_status"], 1)  # type: ignore[index]
        top_hotspot = summary["top_impact_hotspots"][0]  # type: ignore[index]
        self.assertEqual(top_hotspot["topic"], "temp_limit_adjust")
        self.assertEqual(top_hotspot["failed_count"], 2)

    def test_ac4_online_metrics_6_7_8_statistical_rules(self) -> None:
        """验收项 4：核验指标 6/8 随机抽样隔离规则与指标 7 观察窗口截止时点改评追加口径."""
        m6_ratio, m8_dist, neg_ids = QualityMetricsCalculator.evaluate_m6_and_m8_online_sampling(
            [
                OnlineTurnAuditSample(turn_id=10, has_output=True, all_parts_qualified=True),
                OnlineTurnAuditSample(turn_id=11, has_output=True, all_parts_qualified=True),  # 合理澄清判合格
                OnlineTurnAuditSample(
                    turn_id=12,
                    has_output=False,
                    all_parts_qualified=False,  # 无输出判不合格，归入 SERVICE_ERROR
                ),
                OnlineTurnAuditSample(
                    turn_id=13,
                    has_output=True,
                    all_parts_qualified=True,
                    is_pending_policy=True,  # 口径待定单列，不计入随机分母
                ),
                OnlineTurnAuditSample(
                    turn_id=14,
                    has_output=True,
                    all_parts_qualified=False,
                    is_negative_feedback_targeted=True,  # 负反馈定向样本单列，不混入随机抽样
                    failure_root_cause=FailureRootCause.GENERATION_VERIFICATION,
                ),
            ]
        )
        self.assertEqual(m6_ratio.numerator, 2)
        self.assertEqual(m6_ratio.denominator, 3)
        self.assertEqual(neg_ids, [14])
        self.assertIn("口径待定单列样本数=1", m6_ratio.note or "")
        self.assertIn("负反馈定向单列样本数=1", m6_ratio.note or "")
        self.assertEqual(m8_dist.total_failed_turns, 1)
        self.assertEqual(
            m8_dist.breakdown[FailureRootCause.SERVICE_ERROR].numerator, 1
        )

        # 指标 7：事项 100 先评未解决(v1)后在窗口内改评已解决(v2)；事项 101 评未解决(v1)且窗口外改评不计；事项 102 未评记结果未知；事项 103 窗口未满不计
        cutoff = datetime(2026, 11, 30, 12, 0, 0)
        m7 = QualityMetricsCalculator.evaluate_m7_issue_resolution_window(
            issues=[
                IssueWindowSample(issue_id=100, window_matured=True),
                IssueWindowSample(issue_id=101, window_matured=True),
                IssueWindowSample(issue_id=102, window_matured=True),
                IssueWindowSample(issue_id=103, window_matured=False),
            ],
            feedback_events=[
                IssueFeedbackVersionRecord(
                    issue_id=100,
                    version_no=1,
                    feedback_value=FeedbackValue.UNRESOLVED,
                    created_at=datetime(2026, 11, 30, 10, 0, 0),
                ),
                IssueFeedbackVersionRecord(
                    issue_id=100,
                    version_no=2,
                    feedback_value=FeedbackValue.RESOLVED,
                    created_at=datetime(2026, 11, 30, 11, 0, 0),
                ),
                IssueFeedbackVersionRecord(
                    issue_id=101,
                    version_no=1,
                    feedback_value=FeedbackValue.UNRESOLVED,
                    created_at=datetime(2026, 11, 30, 10, 30, 0),
                ),
                IssueFeedbackVersionRecord(
                    issue_id=101,
                    version_no=2,
                    feedback_value=FeedbackValue.RESOLVED,
                    created_at=datetime(2026, 11, 30, 13, 0, 0),  # 晚于 cutoff_at，不纳入本窗口
                ),
            ],
            cutoff_at=cutoff,
        )
        self.assertEqual(m7.numerator, 1)
        self.assertEqual(m7.denominator, 2)
        self.assertEqual(m7.rate, 0.5)
        self.assertIn("已评价数 / 可评价总数 = 2 / 3", m7.note or "")
        self.assertIn("未评价(结果未知)=1", m7.note or "")

    async def test_historical_questions_are_not_scored(self) -> None:
        report = await EvaluationRunner().run_golden_17_suite()
        questions = report["questions"]
        self.assertEqual(len({q.case_id for q in HISTORICAL_17_QUESTIONS}), 17)
        self.assertEqual(len(questions), 17)
        self.assertTrue(all(set(item) == {"case_id", "question"} for item in questions))
        self.assertEqual(report["status"], "not_scored")
        self.assertEqual(report["scored_sample_count"], 0)
        self.assertEqual(report["metrics"], [])


if __name__ == "__main__":
    unittest.main()
