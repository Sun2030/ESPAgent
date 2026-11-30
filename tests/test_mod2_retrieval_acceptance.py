"""模块二（双路检索选据过滤、结论冲突裁定与定向重检）全量自动化验收测试套件."""

from __future__ import annotations

import unittest

from esp_agent.domain.enums import (
    CardLiabilityType,
    DispatchChannel,
    EvidenceUsageRole,
    KnowledgeDomainRoute,
    KnowledgeSourceKind,
    SearchStatus,
    UserRole,
)
from esp_agent.domain.schemas import (
    BusinessConditions,
    EvidenceRef,
    PartExtraction,
    SingleTrackSearchResult,
)
from esp_agent.evaluation import (
    EvidenceRecallEvalSample,
    EvidenceSelectionEvalSample,
    QualityMetricsCalculator,
)
from esp_agent.rag import DualTrackRetriever, enrich_evidence_metadata


class _MockDualTrackBackend:
    """可编程双路检索桩，支持按查询词和知识源模拟首轮错召回、二次定向重检命中及单/双路接口异常."""

    def __init__(
        self,
        responses: dict[tuple[str, KnowledgeSourceKind], SingleTrackSearchResult],
    ) -> None:
        self._responses = responses
        self.call_history: list[tuple[str, KnowledgeSourceKind, KnowledgeDomainRoute]] = []

    async def search_single_track(
        self,
        *,
        query: str,
        source_kind: KnowledgeSourceKind,
        route_key: KnowledgeDomainRoute,
        top_k: int | None = None,
    ) -> SingleTrackSearchResult:
        del top_k
        self.call_history.append((query, source_kind, route_key))
        if (query, source_kind) in self._responses:
            return self._responses[(query, source_kind)]
        return SingleTrackSearchResult(
            source_kind=source_kind,
            route_key=route_key,
            status=SearchStatus.NO_HIT,
            query_used=query,
            candidates=[],
        )


class Module2RetrievalAcceptanceTest(unittest.IsolatedAsyncioTestCase):
    """对齐一期方案第三章第 3 节六大命中情形与第五章指标 2/3 的完整验收测试."""

    def test_ac1_fast_direct_qa_vs_condition_mismatch_guard(self) -> None:
        """验收项 1：标准问答完整覆盖且条件匹配走 FAST_DIRECT_QA；条件或动作不符时严禁盲目直出."""
        retriever = DualTrackRetriever(_MockDualTrackBackend({}))

        std_bill_email = enrich_evidence_metadata(
            EvidenceRef(
                source_kind=KnowledgeSourceKind.STANDARD_QA,
                route_key=KnowledgeDomainRoute.PLATFORM_MANUAL,
                entry_id="qa_bill_email_01",
                title="如何更改账单接收人的邮箱？",
                snippet="仅限授权人登录企业服务平台进入「个人中心」，点击编辑并通过手机号验证码核验后修改邮箱。",
                score=0.93,
            )
        )
        man_bill_email = enrich_evidence_metadata(
            EvidenceRef(
                source_kind=KnowledgeSourceKind.USER_MANUAL,
                route_key=KnowledgeDomainRoute.PLATFORM_MANUAL,
                entry_id="man_sec_8_2",
                title="8.2 个人中心",
                snippet="8.2 个人中心：授权人用户可点击账单接收人信息后的编辑按钮维护邮箱。",
                score=0.86,
            )
        )
        # 验证章节号被自动提取到 section_locator 留痕
        self.assertEqual(man_bill_email.section_locator, "8.2")
        self.assertEqual(std_bill_email.applicable_conditions.user_role, UserRole.AUTHORIZER)

        # (a) 授权人提问：完全匹配 -> 命中 FAST_DIRECT_QA 直出快通道，手册作为 SUPPLEMENTARY 留痕
        part_auth = PartExtraction(
            seq=1,
            topic="bill_email_update",
            intent_code="bill_email_update:update",
            question_text="如何更改账单接收人的邮箱？",
            target_object="账单接收人邮箱",
            action="update",
            known_conditions=BusinessConditions(user_role=UserRole.AUTHORIZER),
        )
        d_fast = retriever.adjudicate_dispatch(
            part=part_auth,
            std_result=SingleTrackSearchResult(
                source_kind=KnowledgeSourceKind.STANDARD_QA,
                route_key=KnowledgeDomainRoute.PLATFORM_MANUAL,
                status=SearchStatus.HIT,
                candidates=[std_bill_email],
            ),
            manual_result=SingleTrackSearchResult(
                source_kind=KnowledgeSourceKind.USER_MANUAL,
                route_key=KnowledgeDomainRoute.PLATFORM_MANUAL,
                status=SearchStatus.HIT,
                candidates=[man_bill_email],
            ),
        )
        self.assertEqual(d_fast.channel, DispatchChannel.FAST_DIRECT_QA)
        self.assertEqual(d_fast.strategy_id, "v1_fast_standard_qa")
        self.assertEqual(len(d_fast.supplementary_evidences), 1)
        self.assertEqual(
            d_fast.supplementary_evidences[0].usage_role, EvidenceUsageRole.SUPPLEMENTARY
        )

        # (b) 普通用户提问同一话题：标准问答为“仅限授权人”且未展开普通用户分支 -> 拦截快通道，转 REGULAR_COMPOSE 针对性说明限制
        part_ord = part_auth.model_copy(
            update={
                "question_text": "普通用户怎么改账单接收人邮箱？",
                "known_conditions": BusinessConditions(user_role=UserRole.ORDINARY),
            }
        )
        d_ord = retriever.adjudicate_dispatch(
            part=part_ord,
            std_result=SingleTrackSearchResult(
                source_kind=KnowledgeSourceKind.STANDARD_QA,
                route_key=KnowledgeDomainRoute.PLATFORM_MANUAL,
                status=SearchStatus.HIT,
                candidates=[std_bill_email],
            ),
            manual_result=SingleTrackSearchResult(
                source_kind=KnowledgeSourceKind.USER_MANUAL,
                route_key=KnowledgeDomainRoute.PLATFORM_MANUAL,
                status=SearchStatus.HIT,
                candidates=[man_bill_email],
            ),
        )
        self.assertEqual(d_ord.channel, DispatchChannel.REGULAR_COMPOSE)

    def test_ac2_wrong_business_distractor_and_status_confusion_filtering(self) -> None:
        """验收项 2：剔除“员工编号管理”异业务切片与“申请单审批中”混淆卡片状态切片."""
        retriever = DualTrackRetriever(_MockDualTrackBackend({}))

        # 案例 1：问临时额度，手册召回了 5.4 员工编号管理 + 5.2 调整临时额度
        wrong_emp_chunk = EvidenceRef(
            source_kind=KnowledgeSourceKind.USER_MANUAL,
            route_key=KnowledgeDomainRoute.PLATFORM_MANUAL,
            entry_id="man_5_4_emp_id",
            title="5.4 员工编号管理",
            snippet="进入员工编号管理模块，点击批量更新下载模板维护员工编号。",
            score=0.91,
        )
        right_limit_chunk = EvidenceRef(
            source_kind=KnowledgeSourceKind.USER_MANUAL,
            route_key=KnowledgeDomainRoute.PLATFORM_MANUAL,
            entry_id="man_5_2_temp_limit",
            title="5.2 调整临时额度",
            snippet="个人承债商务卡可在业务办理-调整临时额度页面筛选账户并点击调整按钮。",
            score=0.84,
        )
        part_limit = PartExtraction(
            seq=1,
            topic="temp_limit_adjust",
            intent_code="temp_limit_adjust:adjust",
            question_text="如何调整员工的临时额度？",
            target_object="临时额度",
            action="adjust",
        )
        d_limit = retriever.adjudicate_dispatch(
            part=part_limit,
            std_result=SingleTrackSearchResult(
                source_kind=KnowledgeSourceKind.STANDARD_QA,
                route_key=KnowledgeDomainRoute.PLATFORM_MANUAL,
                status=SearchStatus.NO_HIT,
            ),
            manual_result=SingleTrackSearchResult(
                source_kind=KnowledgeSourceKind.USER_MANUAL,
                route_key=KnowledgeDomainRoute.PLATFORM_MANUAL,
                status=SearchStatus.HIT,
                candidates=[wrong_emp_chunk, right_limit_chunk],
            ),
        )
        self.assertEqual(d_limit.channel, DispatchChannel.REGULAR_COMPOSE)
        self.assertEqual(d_limit.strategy_id, "v1_manual_only_compose")
        adopted_ids = [e.entry_id for e in d_limit.adopted_evidences]
        self.assertEqual(adopted_ids, ["man_5_2_temp_limit"])
        self.assertNotIn("man_5_4_emp_id", adopted_ids)

        # 案例 2：问“员工与卡片页面的卡片有哪些状态？”，剔除纯审批工单流转切片
        workflow_only_chunk = EvidenceRef(
            source_kind=KnowledgeSourceKind.USER_MANUAL,
            route_key=KnowledgeDomainRoute.PLATFORM_MANUAL,
            entry_id="man_workflow_status",
            title="案件提交提示",
            snippet="案件提交成功后进入审批流程，可在待办案件查看审批中状态。",
            score=0.88,
        )
        card_status_chunk = EvidenceRef(
            source_kind=KnowledgeSourceKind.USER_MANUAL,
            route_key=KnowledgeDomainRoute.PLATFORM_MANUAL,
            entry_id="man_4_4_card_status",
            title="4.4 员工与卡片查询",
            snippet="员工与卡片页面展示卡片状态：已注销卡片实时生效，管制状态下卡片无法被查询。",
            score=0.83,
        )
        part_status = PartExtraction(
            seq=1,
            topic="card_query_and_status",
            intent_code="card_query_and_status:query",
            question_text="员工与卡片页面的卡片有哪些状态？",
            target_object="员工与卡片信息",
            action="query",
        )
        d_status = retriever.adjudicate_dispatch(
            part=part_status,
            std_result=SingleTrackSearchResult(
                source_kind=KnowledgeSourceKind.STANDARD_QA,
                route_key=KnowledgeDomainRoute.PLATFORM_MANUAL,
                status=SearchStatus.NO_HIT,
            ),
            manual_result=SingleTrackSearchResult(
                source_kind=KnowledgeSourceKind.USER_MANUAL,
                route_key=KnowledgeDomainRoute.PLATFORM_MANUAL,
                status=SearchStatus.HIT,
                candidates=[workflow_only_chunk, card_status_chunk],
            ),
        )
        self.assertEqual([e.entry_id for e in d_status.adopted_evidences], ["man_4_4_card_status"])

    def test_ac3_conflict_std_wins_vs_condition_branching(self) -> None:
        """验收项 3：同一条件下结论冲突以标准问答为准并记入 conflict_evidences；角色/审批条件差异走分情况组合."""
        retriever = DualTrackRetriever(_MockDualTrackBackend({}))

        part = PartExtraction(
            seq=1,
            topic="temp_limit_adjust",
            intent_code="temp_limit_adjust:adjust",
            question_text="调整临时额度提交后什么时候生效？",
            target_object="临时额度",
            action="adjust",
        )
        # (a) 同条件直接矛盾：标准问答明确“若配置审批流需经复核后方可生效”，旧手册摘要片面写“确认提交后实时生效”（无审批前提）
        std_strict = EvidenceRef(
            source_kind=KnowledgeSourceKind.STANDARD_QA,
            route_key=KnowledgeDomainRoute.PLATFORM_MANUAL,
            entry_id="std_effect_rule",
            title="临时额度调整何时生效",
            snippet="临时额度调整若企业已配置审批流，需经复核后方可生效；未配置审批流时授权人提交生效。",
            score=0.80,  # 低于直出阈值以测试组合路径冲突处理
        )
        man_conflicting = EvidenceRef(
            source_kind=KnowledgeSourceKind.USER_MANUAL,
            route_key=KnowledgeDomainRoute.PLATFORM_MANUAL,
            entry_id="man_stale_immediate",
            title="5.2 单笔调整步骤片段",
            snippet="点击确定确认提交后实时生效，并发送短信通知员工。",
            score=0.82,
        )
        d_conflict = retriever.adjudicate_dispatch(
            part=part,
            std_result=SingleTrackSearchResult(
                source_kind=KnowledgeSourceKind.STANDARD_QA,
                route_key=KnowledgeDomainRoute.PLATFORM_MANUAL,
                status=SearchStatus.HIT,
                candidates=[std_strict],
            ),
            manual_result=SingleTrackSearchResult(
                source_kind=KnowledgeSourceKind.USER_MANUAL,
                route_key=KnowledgeDomainRoute.PLATFORM_MANUAL,
                status=SearchStatus.HIT,
                candidates=[man_conflicting],
            ),
        )
        self.assertEqual(d_conflict.strategy_id, "v1_dual_conflict_std_wins")
        self.assertEqual([e.entry_id for e in d_conflict.adopted_evidences], ["std_effect_rule"])
        self.assertEqual(
            [e.entry_id for e in d_conflict.conflict_evidences], ["man_stale_immediate"]
        )
        self.assertEqual(d_conflict.conflict_evidences[0].usage_role, EvidenceUsageRole.CONFLICT)

        # (b) 条件差异分支：一条针对授权人，一条针对普通用户发起 -> 均保留进入 v1_dual_branch_by_condition
        std_auth_branch = EvidenceRef(
            source_kind=KnowledgeSourceKind.STANDARD_QA,
            route_key=KnowledgeDomainRoute.PLATFORM_MANUAL,
            entry_id="std_auth_rule",
            title="授权人办理规则",
            snippet="仅限授权人直接生效（未启用复核时）。",
            score=0.82,
            applicable_conditions=BusinessConditions(user_role=UserRole.AUTHORIZER),
        )
        man_ord_branch = EvidenceRef(
            source_kind=KnowledgeSourceKind.USER_MANUAL,
            route_key=KnowledgeDomainRoute.PLATFORM_MANUAL,
            entry_id="man_ord_rule",
            title="普通用户经办规则",
            snippet="普通用户发起的业务需经下一级复核人员审批后生效。",
            score=0.81,
            applicable_conditions=BusinessConditions(user_role=UserRole.ORDINARY),
        )
        d_branch = retriever.adjudicate_dispatch(
            part=part,
            std_result=SingleTrackSearchResult(
                source_kind=KnowledgeSourceKind.STANDARD_QA,
                route_key=KnowledgeDomainRoute.PLATFORM_MANUAL,
                status=SearchStatus.HIT,
                candidates=[std_auth_branch],
            ),
            manual_result=SingleTrackSearchResult(
                source_kind=KnowledgeSourceKind.USER_MANUAL,
                route_key=KnowledgeDomainRoute.PLATFORM_MANUAL,
                status=SearchStatus.HIT,
                candidates=[man_ord_branch],
            ),
        )
        self.assertEqual(d_branch.strategy_id, "v1_dual_branch_by_condition")
        self.assertEqual(len(d_branch.adopted_evidences), 2)
        self.assertEqual(d_branch.conflict_evidences, [])

    async def test_ac4_targeted_re_search_round2_and_convergence(self) -> None:
        """验收项 4：首轮仅召回异业务干扰时自动构造 query_override 执行 round_no=2 定向重检并收敛."""
        initial_q = "如何调整员工的临时额度？"
        targeted_q = "商务卡企业服务平台 临时额度 调整操作步骤与审批生效条件"

        wrong_emp_chunk = EvidenceRef(
            source_kind=KnowledgeSourceKind.USER_MANUAL,
            route_key=KnowledgeDomainRoute.PLATFORM_MANUAL,
            entry_id="man_5_4_emp_id",
            title="5.4 员工编号管理",
            snippet="批量维护员工编号操作步骤。",
            score=0.89,
        )
        re_searched_limit_chunk = EvidenceRef(
            source_kind=KnowledgeSourceKind.USER_MANUAL,
            route_key=KnowledgeDomainRoute.PLATFORM_MANUAL,
            entry_id="man_5_2_temp_limit",
            title="5.2 调整临时额度",
            snippet="登录商务卡企业服务平台进入业务办理-调整临时额度页面操作。",
            score=0.90,
        )

        backend = _MockDualTrackBackend(
            {
                # Round 1: 原问仅在手册库误召回了“员工编号管理”
                (initial_q, KnowledgeSourceKind.USER_MANUAL): SingleTrackSearchResult(
                    source_kind=KnowledgeSourceKind.USER_MANUAL,
                    route_key=KnowledgeDomainRoute.PLATFORM_MANUAL,
                    status=SearchStatus.HIT,
                    query_used=initial_q,
                    candidates=[wrong_emp_chunk],
                ),
                # Round 2: 定向重写检索词命中真正的“调整临时额度”章节
                (targeted_q, KnowledgeSourceKind.USER_MANUAL): SingleTrackSearchResult(
                    source_kind=KnowledgeSourceKind.USER_MANUAL,
                    route_key=KnowledgeDomainRoute.PLATFORM_MANUAL,
                    status=SearchStatus.HIT,
                    query_used=targeted_q,
                    candidates=[re_searched_limit_chunk],
                ),
            }
        )
        retriever = DualTrackRetriever(backend, max_search_rounds=2)
        part = PartExtraction(
            seq=1,
            topic="temp_limit_adjust",
            intent_code="temp_limit_adjust:adjust",
            question_text=initial_q,
            target_object="临时额度",
            action="adjust",
        )

        exec_res = await retriever.retrieve_and_adjudicate(part)
        self.assertEqual(len(exec_res.rounds), 2)
        self.assertEqual(exec_res.rounds[0].round_no, 1)
        self.assertIsNone(exec_res.rounds[0].query_override)
        self.assertEqual(exec_res.rounds[1].round_no, 2)
        self.assertEqual(exec_res.rounds[1].query_override, targeted_q)
        self.assertEqual(exec_res.decision.channel, DispatchChannel.REGULAR_COMPOSE)
        self.assertEqual(
            [e.entry_id for e in exec_res.decision.adopted_evidences], ["man_5_2_temp_limit"]
        )

    def test_ac5_rag_error_strictly_separated_from_unsupported(self) -> None:
        """验收项 5：单路或双路检索接口故障严格记 ERROR 并走受控降级，严禁表述为“不支持该业务”."""
        retriever = DualTrackRetriever(_MockDualTrackBackend({}))
        part = PartExtraction(
            seq=1,
            topic="data_service_integration",
            intent_code="data_service_integration:integrate_system",
            question_text="和concur系统对接选择什么数据服务？",
            target_object="数据服务系统对接",
            action="integrate_system",
            domain_route=KnowledgeDomainRoute.DATA_SERVICE,
        )

        # 双路故障 -> FALLBACK_CHANNEL (v1_rag_degraded_handoff)，明确说明非不支持该业务
        d_both_err = retriever.adjudicate_dispatch(
            part=part,
            std_result=SingleTrackSearchResult(
                source_kind=KnowledgeSourceKind.STANDARD_QA,
                route_key=KnowledgeDomainRoute.DATA_SERVICE,
                status=SearchStatus.ERROR,
                error_code="RAG_TIMEOUT",
            ),
            manual_result=SingleTrackSearchResult(
                source_kind=KnowledgeSourceKind.USER_MANUAL,
                route_key=KnowledgeDomainRoute.DATA_SERVICE,
                status=SearchStatus.ERROR,
                error_code="RAG_TIMEOUT",
            ),
        )
        self.assertEqual(d_both_err.channel, DispatchChannel.FALLBACK_CHANNEL)
        self.assertEqual(d_both_err.strategy_id, "v1_rag_degraded_handoff")
        self.assertIn("非不支持该业务", d_both_err.missing_aspect_note or "")

        # 单路故障（标准问答库超时，但手册命中） -> 走受控组合生成并附单路异常说明
        man_concur = EvidenceRef(
            source_kind=KnowledgeSourceKind.USER_MANUAL,
            route_key=KnowledgeDomainRoute.DATA_SERVICE,
            entry_id="man_concur_vcf4",
            title="卡组织数据文件",
            snippet="与Concur对接使用卡组织数据文件（Visa VCF4 / 万事达 CDF3 / 运通 eGmis）。",
            score=0.91,
        )
        d_single_err = retriever.adjudicate_dispatch(
            part=part,
            std_result=SingleTrackSearchResult(
                source_kind=KnowledgeSourceKind.STANDARD_QA,
                route_key=KnowledgeDomainRoute.DATA_SERVICE,
                status=SearchStatus.ERROR,
                error_code="RAG_TIMEOUT",
            ),
            manual_result=SingleTrackSearchResult(
                source_kind=KnowledgeSourceKind.USER_MANUAL,
                route_key=KnowledgeDomainRoute.DATA_SERVICE,
                status=SearchStatus.HIT,
                candidates=[man_concur],
            ),
        )
        self.assertEqual(d_single_err.channel, DispatchChannel.REGULAR_COMPOSE)
        self.assertEqual(d_single_err.strategy_id, "v1_single_track_degraded_compose")
        self.assertIn("连接异常", d_single_err.missing_aspect_note or "")

    def test_ac6_metrics_2_and_3_isolated_evaluation(self) -> None:
        """验收项 6：离线单环节指标 2（必需证据召回齐备率）与指标 3（证据选用正确率）口径核验."""
        retriever = DualTrackRetriever(_MockDualTrackBackend({}))
        part_limit = PartExtraction(
            seq=1,
            topic="temp_limit_adjust",
            intent_code="temp_limit_adjust:adjust",
            question_text="如何调整员工的临时额度？",
            target_object="临时额度",
            action="adjust",
        )
        ev_right = EvidenceRef(
            source_kind=KnowledgeSourceKind.USER_MANUAL,
            route_key=KnowledgeDomainRoute.PLATFORM_MANUAL,
            entry_id="man_5_2",
            title="5.2 调整临时额度",
            snippet="进入业务办理-调整临时额度页面调整个人承债商务卡临额。",
            score=0.88,
        )
        ev_distractor = EvidenceRef(
            source_kind=KnowledgeSourceKind.USER_MANUAL,
            route_key=KnowledgeDomainRoute.PLATFORM_MANUAL,
            entry_id="man_5_4",
            title="5.4 员工编号管理",
            snippet="批量更新员工编号模板。",
            score=0.92,
        )
        std_res = SingleTrackSearchResult(
            source_kind=KnowledgeSourceKind.STANDARD_QA,
            route_key=KnowledgeDomainRoute.PLATFORM_MANUAL,
            status=SearchStatus.NO_HIT,
        )
        man_res = SingleTrackSearchResult(
            source_kind=KnowledgeSourceKind.USER_MANUAL,
            route_key=KnowledgeDomainRoute.PLATFORM_MANUAL,
            status=SearchStatus.HIT,
            candidates=[ev_distractor, ev_right],
        )

        # 指标 2：含 1 条库中确有依据且 Top-5 召回齐备样本 + 1 条库中无资料样本（不计入分母）
        m2_ratio, m2_failed = QualityMetricsCalculator.evaluate_m2_evidence_recall(
            [
                (
                    EvidenceRecallEvalSample(
                        sample_id="m2_s1",
                        part=part_limit,
                        kb_has_complete_evidence=True,
                        required_entry_ids={"man_5_2"},
                    ),
                    std_res,
                    man_res,
                ),
                (
                    EvidenceRecallEvalSample(
                        sample_id="m2_s2_gap",
                        part=part_limit,
                        kb_has_complete_evidence=False,
                        required_entry_ids=set(),
                    ),
                    std_res,
                     std_res,
                ),
            ]
        )
        self.assertEqual(m2_failed, [])
        self.assertEqual(m2_ratio.numerator, 1)
        self.assertEqual(m2_ratio.denominator, 1)
        self.assertEqual(m2_ratio.rate, 1.0)
        self.assertIn("不计入分母样本数=1", m2_ratio.note or "")

        # 指标 3：验证选齐 man_5_2 且排除错对象干扰 man_5_4
        decision = retriever.adjudicate_dispatch(
            part=part_limit,
            std_result=std_res,
            manual_result=man_res,
        )
        m3_ratio, m3_failed = QualityMetricsCalculator.evaluate_m3_evidence_selection(
            [
                (
                    EvidenceSelectionEvalSample(
                        sample_id="m3_s1",
                        part=part_limit,
                        required_adopted_ids={"man_5_2"},
                        forbidden_adopted_ids={"man_5_4"},
                        expected_channel=DispatchChannel.REGULAR_COMPOSE,
                    ),
                    decision,
                )
            ]
        )
        self.assertEqual(m3_failed, [])
        self.assertEqual(m3_ratio.numerator, 1)
        self.assertEqual(m3_ratio.denominator, 1)
        self.assertEqual(m3_ratio.rate, 1.0)


if __name__ == "__main__":
    unittest.main()
