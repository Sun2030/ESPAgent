"""模块一（意图拆解、跨轮条件继承与克制澄清闭环）全量自动化验收测试套件."""

from __future__ import annotations

import unittest
from dataclasses import dataclass, field
from typing import Any

from esp_agent.domain.exceptions import OptimisticLockConflictError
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
from esp_agent.evaluation import (
    ExpectedPartGold,
    QualityMetricsCalculator,
    UnderstandingEvalSample,
)
from esp_agent.understanding import IssueContextManager, UnderstandingNormalizer


@dataclass
class _FakeIssueRecord:
    id: int
    session_id: int
    topic: str
    lifecycle: str = "active"
    context_json: dict[str, Any] = field(default_factory=dict)
    rev: int = 1


class _InMemoryIssueStore:
    """用于模块一验收的内存态咨询事项存储桩（完整模拟 TDSQL 乐观锁 `rev` 行为）."""

    def __init__(self, *, simulate_conflict_once: bool = False) -> None:
        self._next_id = 1000
        self.issues: list[_FakeIssueRecord] = []
        self._simulate_conflict_once = simulate_conflict_once

    async def list_recent_issues(self, *, session_pk: int, limit: int = 5) -> list[_FakeIssueRecord]:
        matched = [x for x in self.issues if x.session_id == session_pk]
        return list(reversed(matched))[:limit]

    async def create_issue(
        self,
        *,
        session_pk: int,
        topic: str,
        lifecycle: IssueLifecycle = IssueLifecycle.ACTIVE,
        confirmed_context: dict | None = None,
    ) -> _FakeIssueRecord:
        self._next_id += 1
        rec = _FakeIssueRecord(
            id=self._next_id,
            session_id=session_pk,
            topic=topic,
            lifecycle=lifecycle.value,
            context_json=confirmed_context or {},
            rev=1,
        )
        self.issues.append(rec)
        return rec

    async def update_issue_with_optimistic_lock(
        self,
        *,
        issue_id: int,
        expected_rev: int,
        lifecycle: IssueLifecycle,
        confirmed_context: dict,
        topic: str | None = None,
    ) -> int:
        target = next((x for x in self.issues if x.id == issue_id), None)
        if target is None:
            raise OptimisticLockConflictError("not found")

        if self._simulate_conflict_once:
            self._simulate_conflict_once = False
            target.rev += 1  # 模拟并发协程抢先推进了 rev

        if target.rev != expected_rev:
            raise OptimisticLockConflictError(f"conflict: {target.rev} != {expected_rev}")

        target.rev = expected_rev + 1
        target.lifecycle = lifecycle.value
        target.context_json = confirmed_context
        if topic:
            target.topic = topic
        # 更新活跃时间顺序：移至队尾代表最新更新
        self.issues.remove(target)
        self.issues.append(target)
        return target.rev


class Module1UnderstandingAcceptanceTest(unittest.IsolatedAsyncioTestCase):
    """对齐一期方案第三章第 2 节与第五章指标 1 的六项验收用例."""

    def setUp(self) -> None:
        self.normalizer = UnderstandingNormalizer()

    def test_ac1_anti_drift_on_employee_temp_limit(self) -> None:
        """验收项 1：验证“如何调整员工的临时额度？”绝不被“员工”表面词带偏（含模型误判纠偏）."""
        # 1) 规则拆题直接命中 temp_limit_adjust
        res = self.normalizer.decompose_by_rules(query="如何调整员工的临时额度？")
        self.assertEqual(len(res.parts), 1)
        self.assertEqual(res.parts[0].topic, "temp_limit_adjust")
        self.assertEqual(res.parts[0].target_object, "临时额度")
        self.assertIsNone(res.parts[0].rewrite_text)

        # 2) 模拟大模型被“员工”二字带偏返回 employee_id_manage，守卫必须强制纠偏回临时额度
        polluted_llm_output = UnderstandingResult(
            parts=[
                PartExtraction(
                    seq=1,
                    topic="employee_id_manage",
                    intent_code="employee_id_manage:update",
                    question_text="如何调整员工的临时额度？",
                    target_object="员工",
                    action="update",
                )
            ]
        )
        guarded = self.normalizer.normalize_and_guard(
            raw_result=polluted_llm_output,
            user_raw_query="如何调整员工的临时额度？",
        )
        self.assertEqual(guarded.parts[0].topic, "temp_limit_adjust")
        self.assertEqual(guarded.parts[0].target_object, "临时额度")
        self.assertNotIn("employee_id", guarded.parts[0].intent_code)

    async def test_ac2_multi_part_same_issue_dedup_and_cross_topic_split(self) -> None:
        """验收项 2：同轮多诉求拆解——同主题共享同一 Issue，跨主题新建独立 Issue，条件状语不误拆."""
        store = _InMemoryIssueStore()
        mgr = IssueContextManager(store)

        query = "数据服务怎么申请、要哪些材料、怎么收费？另外怎么更改账单接收人的邮箱？"
        res = self.normalizer.decompose_by_rules(query=query)
        self.assertEqual(len(res.parts), 4)
        self.assertEqual(
            [p.topic for p in res.parts],
            [
                "data_service_apply_and_fee",
                "data_service_apply_and_fee",
                "data_service_apply_and_fee",
                "bill_email_update",
            ],
        )

        pairs, issue_ids = await mgr.bind_parts_for_turn(
            session_pk=1,
            turn_id=501,
            parts=res.parts,
            recent_issues=[],
        )
        # 4 个子问题应当只生成 2 个咨询事项：前 3 个子问题共享同一事项 ID，第 4 个独立建项
        self.assertEqual(len(issue_ids), 2)
        self.assertEqual(pairs[0][1], pairs[1][1])
        self.assertEqual(pairs[1][1], pairs[2][1])
        self.assertNotEqual(pairs[0][1], pairs[3][1])

        # 验证“如果...，怎么...”条件状语绝不被误拆为两个子问题
        cond_res = self.normalizer.decompose_by_rules(
            query="如果企业配置了二级复核，怎么处理待办案件？"
        )
        self.assertEqual(len(cond_res.parts), 1)
        self.assertTrue(cond_res.parts[0].known_conditions.has_approval_flow)

    async def test_ac3_multi_turn_inheritance_switch_back_and_optimistic_lock_retry(self) -> None:
        """验收项 3：跨轮条件继承、A -> B -> A 跨话题回跳、条件纠正覆盖与乐观锁重试."""
        store = _InMemoryIssueStore(simulate_conflict_once=True)
        mgr = IssueContextManager(store)

        # Turn 1 (Issue A): 个人承债卡调临额
        u1 = self.normalizer.decompose_by_rules(query="个人承债商务卡怎么调整临时额度？")
        _, ids1 = await mgr.bind_parts_for_turn(
            session_pk=9, turn_id=101, parts=u1.parts, recent_issues=[]
        )
        issue_a_id = ids1[0]

        # Turn 2: 追问“那普通用户呢？” -> 继承 Issue A 的个人承债卡，并新增 ordinary 角色（触发一次乐观锁冲突自动重试成功）
        recent = await store.list_recent_issues(session_pk=9)
        u2 = self.normalizer.decompose_by_rules(query="那普通用户呢？", recent_issues=recent)
        self.assertEqual(u2.parts[0].target_issue_id, issue_a_id)
        self.assertIsNotNone(u2.parts[0].rewrite_text)
        self.assertIn("临时额度", u2.parts[0].rewrite_text or "")
        self.assertIn("普通用户", u2.parts[0].rewrite_text or "")

        await mgr.bind_parts_for_turn(
            session_pk=9, turn_id=102, parts=u2.parts, recent_issues=recent
        )
        snap_a = IssueContextSnapshot.model_validate(store.issues[-1].context_json)
        self.assertEqual(snap_a.conditions.liability_type, CardLiabilityType.PERSONAL)
        self.assertEqual(snap_a.conditions.user_role, UserRole.ORDINARY)
        self.assertEqual(snap_a.condition_sources["liability_type"], 101)
        self.assertEqual(snap_a.condition_sources["user_role"], 102)

        # Turn 3 (Issue B): 中途切题问数据服务收费
        recent = await store.list_recent_issues(session_pk=9)
        u3 = self.normalizer.decompose_by_rules(query="数据服务如何收费？", recent_issues=recent)
        _, ids3 = await mgr.bind_parts_for_turn(
            session_pk=9, turn_id=103, parts=u3.parts, recent_issues=recent
        )
        issue_b_id = ids3[0]
        self.assertNotEqual(issue_a_id, issue_b_id)

        # Turn 4: 再次回跳到调额话题并纠正条件“不对，我说的是单位承债卡调临额” -> 精准命中 Issue A 并覆盖承债类型
        recent = await store.list_recent_issues(session_pk=9)
        u4 = self.normalizer.decompose_by_rules(
            query="不对，不是个人承债，我说的是单位承债卡调整临时额度",
            recent_issues=recent,
        )
        self.assertEqual(u4.parts[0].transition_kind, ContextTransitionKind.CORRECT_CONDITION)
        self.assertEqual(u4.parts[0].target_issue_id, issue_a_id)

        await mgr.bind_parts_for_turn(
            session_pk=9, turn_id=104, parts=u4.parts, recent_issues=recent
        )
        updated_a = next(x for x in store.issues if x.id == issue_a_id)
        snap_a_v4 = IssueContextSnapshot.model_validate(updated_a.context_json)
        self.assertEqual(snap_a_v4.conditions.liability_type, CardLiabilityType.CORPORATE)
        self.assertEqual(snap_a_v4.condition_sources["liability_type"], 104)

    def test_ac4_anti_pollution_blocks_unconfirmed_llm_guesses(self) -> None:
        """验收项 4：事实防污染——模型自行猜测未在用户原问或历史已确认快照中出现的条件时被剥离."""
        hallucinated = UnderstandingResult(
            parts=[
                PartExtraction(
                    seq=1,
                    topic="temp_limit_adjust",
                    intent_code="temp_limit_adjust:adjust",
                    question_text="提交调额后多久生效？",
                    target_object="临时额度",
                    action="adjust",
                    known_conditions=BusinessConditions(
                        user_role=UserRole.AUTHORIZER,  # 用户从未明示自己是授权人
                        liability_type=CardLiabilityType.PERSONAL,  # 用户从未明示承债类型
                        has_approval_flow=False,  # 用户从未明示没配审批流
                    ),
                )
            ]
        )
        cleaned = self.normalizer.normalize_and_guard(
            raw_result=hallucinated,
            user_raw_query="提交调额后多久生效？",
            gateway_role=UserRole.UNKNOWN,
            recent_issues=[],
        )
        conds = cleaned.parts[0].known_conditions
        self.assertEqual(conds.user_role, UserRole.UNKNOWN)
        self.assertEqual(conds.liability_type, CardLiabilityType.UNKNOWN)
        self.assertIsNone(conds.has_approval_flow)

    async def test_ac5_restrained_clarification_and_uncertain_loop_breaker(self) -> None:
        """验收项 5：克制追问、多事项进度查询歧义反问、补充槽位消解与“不清楚”破环."""
        store = _InMemoryIssueStore()
        mgr = IssueContextManager(store)

        # 场景 A：单轮直接问“怎么查询申请进度？”（无多申请上下文冲突），克制追问不打断用户
        single_res = self.normalizer.decompose_by_rules(query="怎么查询申请进度？")
        self.assertFalse(single_res.parts[0].needs_clarification)

        # 场景 B：上文同时聊过办卡申请与临时额度调整两类申请，再笼统问“申请进度在哪看？” -> 触发澄清
        await store.create_issue(session_pk=7, topic="card_apply")
        await store.create_issue(session_pk=7, topic="temp_limit_adjust")
        recent = await store.list_recent_issues(session_pk=7)

        ambig_res = self.normalizer.decompose_by_rules(
            query="数据服务如何收费？另外申请进度在哪看？",
            recent_issues=recent,
        )
        self.assertEqual(len(ambig_res.parts), 2)
        # 子问题 1（数据服务收费）条件清晰，不被子问题 2 阻塞
        self.assertFalse(ambig_res.parts[0].needs_clarification)
        # 子问题 2（申请进度）触发克制澄清
        self.assertTrue(ambig_res.parts[1].needs_clarification)
        self.assertEqual(ambig_res.parts[1].clarification_slot, "application_type")

        await mgr.bind_parts_for_turn(
            session_pk=7, turn_id=201, parts=ambig_res.parts, recent_issues=recent
        )
        recent_after_clarify = await store.list_recent_issues(session_pk=7)
        self.assertEqual(
            recent_after_clarify[0].lifecycle, IssueLifecycle.AWAITING_CLARIFICATION.value
        )

        # 场景 C：用户回复“我不清楚是哪一种，你都说说” -> 识别 user_uncertain=True 并解除 awaiting_clarification
        uncertain_reply = self.normalizer.decompose_by_rules(
            query="我不清楚是哪一种，你都说说",
            recent_issues=recent_after_clarify,
        )
        self.assertTrue(uncertain_reply.parts[0].user_uncertain)
        self.assertFalse(uncertain_reply.parts[0].needs_clarification)

        await mgr.bind_parts_for_turn(
            session_pk=7,
            turn_id=202,
            parts=uncertain_reply.parts,
            recent_issues=recent_after_clarify,
        )
        refreshed = await store.list_recent_issues(session_pk=7)
        self.assertEqual(refreshed[0].lifecycle, IssueLifecycle.ACTIVE.value)

    def test_ac6_metric1_isolated_benchmark_suite(self) -> None:
        """验收项 6：运行离线指标 1（理解与澄清正确率）12 组实测代表样本基准评测."""
        benchmark = [
            UnderstandingEvalSample(
                sample_id="s01_concur",
                query="和concur系统对接的话选择什么类型的数据服务？",
                expected_parts=[
                    ExpectedPartGold(
                        topic="data_service_integration",
                        target_object="数据服务系统对接",
                        domain_route=KnowledgeDomainRoute.DATA_SERVICE,
                    )
                ],
            ),
            UnderstandingEvalSample(
                sample_id="s02_group_discount",
                query="世界500强集团数据服务是否有优惠？",
                expected_parts=[
                    ExpectedPartGold(
                        topic="data_service_apply_and_fee",
                        target_object="商务卡数据服务",
                        domain_route=KnowledgeDomainRoute.DATA_SERVICE,
                        expected_is_group=True,
                    )
                ],
            ),
            UnderstandingEvalSample(
                sample_id="s03_corp_liability_temp_limit",
                query="企业服务平台是否支持单位承债卡片调整临时额度？",
                expected_parts=[
                    ExpectedPartGold(
                        topic="temp_limit_adjust",
                        target_object="临时额度",
                        domain_route=KnowledgeDomainRoute.PLATFORM_MANUAL,
                        expected_liability_type=CardLiabilityType.CORPORATE,
                        needs_clarification=False,
                    )
                ],
            ),
            UnderstandingEvalSample(
                sample_id="s04_employee_temp_limit_trap",
                query="如何调整员工的临时额度？",
                expected_parts=[
                    ExpectedPartGold(
                        topic="temp_limit_adjust",
                        target_object="临时额度",
                        domain_route=KnowledgeDomainRoute.PLATFORM_MANUAL,
                        needs_clarification=False,
                    )
                ],
            ),
            UnderstandingEvalSample(
                sample_id="s05_batch_employee_id",
                query="如何批量维护员工编号？",
                expected_parts=[
                    ExpectedPartGold(
                        topic="employee_id_manage",
                        target_object="员工编号",
                        domain_route=KnowledgeDomainRoute.PLATFORM_MANUAL,
                    )
                ],
            ),
            UnderstandingEvalSample(
                sample_id="s06_points_expiring",
                query="公司快到期积分如何查询？",
                expected_parts=[
                    ExpectedPartGold(
                        topic="points_query",
                        target_object="公司积分",
                        domain_route=KnowledgeDomainRoute.PLATFORM_MANUAL,
                    )
                ],
            ),
            UnderstandingEvalSample(
                sample_id="s07_card_status",
                query="员工与卡片页面的卡片有哪些状态？",
                expected_parts=[
                    ExpectedPartGold(
                        topic="card_query_and_status",
                        target_object="员工与卡片信息",
                        domain_route=KnowledgeDomainRoute.PLATFORM_MANUAL,
                    )
                ],
            ),
            UnderstandingEvalSample(
                sample_id="s08_second_level_approval",
                query="如何设置二级复核流程？",
                expected_parts=[
                    ExpectedPartGold(
                        topic="approval_flow_config",
                        target_object="审批复核流程",
                        domain_route=KnowledgeDomainRoute.PLATFORM_MANUAL,
                    )
                ],
            ),
            UnderstandingEvalSample(
                sample_id="s09_cancel_card_review",
                query="为什么注销卡片经办处理后，还需要复核？",
                expected_parts=[
                    ExpectedPartGold(
                        topic="card_cancel",
                        target_object="商务卡注销",
                        domain_route=KnowledgeDomainRoute.PLATFORM_MANUAL,
                    )
                ],
            ),
            UnderstandingEvalSample(
                sample_id="s10_bill_email",
                query="授权人如何更改账单接收人的邮箱？",
                expected_parts=[
                    ExpectedPartGold(
                        topic="bill_email_update",
                        target_object="账单接收人邮箱",
                        domain_route=KnowledgeDomainRoute.PLATFORM_MANUAL,
                        expected_user_role=UserRole.AUTHORIZER,
                    )
                ],
            ),
            UnderstandingEvalSample(
                sample_id="s11_bill_details",
                query="如何查询已出账单明细交易？",
                expected_parts=[
                    ExpectedPartGold(
                        topic="bill_detail_query",
                        target_object="已出账单明细交易",
                        domain_route=KnowledgeDomainRoute.PLATFORM_MANUAL,
                    )
                ],
            ),
            UnderstandingEvalSample(
                sample_id="s12_out_of_domain",
                query="今天天气怎么样？",
                expected_parts=[
                    ExpectedPartGold(
                        topic="unsupported_out_of_domain",
                        target_object="今天天气怎么样",
                        domain_route=KnowledgeDomainRoute.UNSUPPORTED,
                        needs_clarification=False,
                    )
                ],
            ),
        ]

        pairs = [
            (sample, self.normalizer.decompose_by_rules(query=sample.query))
            for sample in benchmark
        ]
        ratio, failed = QualityMetricsCalculator.evaluate_m1_understanding(pairs)
        self.assertEqual(failed, [])
        self.assertEqual(ratio.numerator, 12)
        self.assertEqual(ratio.denominator, 12)
        self.assertEqual(ratio.rate, 1.0)


if __name__ == "__main__":
    unittest.main()
