"""模块三（服务端缓冲生成、分层校验与靶向修复闭环）全量自动化验收测试套件."""

from __future__ import annotations

import json
import unittest
from collections import deque

from esp_agent.domain.enums import (
    DispatchChannel,
    EvidenceUsageRole,
    KnowledgeDomainRoute,
    KnowledgeSourceKind,
    RepairAction,
    ReplyKind,
    SearchStatus,
)
from esp_agent.domain.schemas import (
    EvidenceRef,
    PartExtraction,
    PartRetrievalDecision,
    SingleTrackSearchResult,
    VerificationVerdict,
)
from esp_agent.evaluation import (
    FirstDraftEvalSample,
    QualityMetricsCalculator,
    VerifierContrastPairSample,
)
from esp_agent.rag.dual_retriever import (
    DualTrackRetriever,
    PartRetrievalExecution,
    SearchRoundRecord,
)
from esp_agent.verification import GenerationVerificationPipeline, LayeredRuleVerifier


class _ScriptedAgentPort:
    """模拟服务端缓冲流式生成与按需语义复核端口，记录每次调用上下文."""

    def __init__(
        self,
        draft_outputs: list[str],
        verifier_verdicts: list[VerificationVerdict] | None = None,
    ) -> None:
        self._drafts = deque(draft_outputs)
        self._verdicts = deque(verifier_verdicts or [])
        self.draft_payloads: list[dict] = []
        self.verifier_calls = 0

    async def stream_draft_to_buffer(
        self,
        *,
        user_raw_query: str,
        prompt_payload: str,
    ) -> tuple[str, list[str]]:
        del user_raw_query
        self.draft_payloads.append(json.loads(prompt_payload))
        text = self._drafts.popleft() if self._drafts else ""
        return text, []

    async def run_semantic_review(self, *, verify_payload: str) -> VerificationVerdict:
        payload = json.loads(verify_payload)
        self.verifier_calls += 1
        if self._verdicts:
            return self._verdicts.popleft()
        quote = next(
            (
                ev
                for d in payload["evidence_by_part"]
                for ev in d["adopted_evidences"]
                if ev["entry_id"] == "man_5_2"
            ),
            None,
        )
        support = [
            dict(part_seq=1, claim=c["claim"], entry_id=quote["entry_id"], quote=quote["snippet"])
            for c in payload["claims_to_verify"]
            if quote
        ]
        return VerificationVerdict(passed=True, action=RepairAction.PASS, claim_support=support)


class _SimpleRetrievalStub:
    def __init__(self, responses: dict[tuple[str, KnowledgeSourceKind], SingleTrackSearchResult]) -> None:
        self._responses = responses
        self.calls: list[str] = []

    async def search_single_track(
        self,
        *,
        query: str,
        source_kind: KnowledgeSourceKind,
        route_key: KnowledgeDomainRoute,
        top_k: int | None = None,
    ) -> SingleTrackSearchResult:
        del top_k
        self.calls.append(f"{source_kind.value}:{query}")
        return self._responses.get(
            (query, source_kind),
            SingleTrackSearchResult(
                source_kind=source_kind,
                route_key=route_key,
                status=SearchStatus.NO_HIT,
                query_used=query,
            ),
        )


class Module3GenerationVerificationAcceptanceTest(unittest.IsolatedAsyncioTestCase):
    """对齐一期方案第三章第 4 节与第五章指标 4/5 的六项核心验收用例."""

    def setUp(self) -> None:
        self.verifier = LayeredRuleVerifier()
        self.temp_limit_part = PartExtraction(
            seq=1,
            topic="temp_limit_adjust",
            intent_code="temp_limit_adjust:adjust",
            question_text="如何调整员工的临时额度？",
            target_object="临时额度",
            action="adjust",
        )
        self.temp_limit_evidence = EvidenceRef(
            source_kind=KnowledgeSourceKind.USER_MANUAL,
            route_key=KnowledgeDomainRoute.PLATFORM_MANUAL,
            entry_id="man_5_2",
            title="5.2 调整临时额度",
            section_locator="5.2",
            snippet=(
                "个人承债商务卡支持调整临时额度。登录平台进入「业务办理-调整临时额度」页面，"
                "筛选目标账户后点击「调整」，设置申请额度（最高20,000元）及有效期（默认30天）。"
                "若企业已配置复核审批流须经审批通过后生效，未配置审批流时授权人提交实时生效。"
            ),
            score=0.90,
            usage_role=EvidenceUsageRole.ADOPTED,
        )
        self.temp_limit_decision = PartRetrievalDecision(
            part_seq=1,
            channel=DispatchChannel.REGULAR_COMPOSE,
            strategy_id="v1_manual_only_compose",
            adopted_evidences=[self.temp_limit_evidence],
        )

    def test_ac1_deterministic_rules_catch_four_real_world_defects(self) -> None:
        """验收项 1：精准拦截截图审批前提后置/示例金额、卡片状态脑补/混淆、编造数字及多子问漏答."""
        # (a) 线上截图原样缺陷：步骤5断言“确认提交后实时生效”，隔了很远在文末注意事项才提审批流，且照抄10,000元/0%
        screenshot_draft = (
            "单笔调整流程：\n"
            "1. 登录平台展示员工账户记录；2. 通过姓名/员工编号筛选；3. 点击调整按钮；"
            "4. 设置临时额度（最高20,000元）及有效期（默认30天）；"
            "5. 确认提交后实时生效，并发送短信通知员工。\n"
            "批量调整流程：勾选多个账户前的复选框，点击批量调整统一设置后提交，系统弹出确认框需人工二次确认。\n"
            "注意事项：账户固定额度为10,000元，当前额度使用率0%；调整申请需经公司审批流程（如已配置）后生效。"
        )
        rep_a = self.verifier.verify_draft_deterministically(
            draft_text=screenshot_draft,
            user_raw_query="如何调整临时额度？",
            executable_parts=[self.temp_limit_part],
            decisions=[self.temp_limit_decision],
        )
        self.assertFalse(rep_a.passed)
        self.assertIn("detached_or_missing_approval_premise", rep_a.violations)
        self.assertIn("copied_static_manual_example_value", rep_a.violations)

        # (b) 实测问答第16题缺陷：卡片状态混入“审批中/处理中”并凭常规逻辑脑补“挂失/冻结”
        card_part = PartExtraction(
            seq=1,
            topic="card_query_and_status",
            intent_code="card_query_and_status:query",
            question_text="员工与卡片页面的卡片有哪些状态？",
            target_object="员工与卡片信息",
            action="query",
        )
        card_dec = PartRetrievalDecision(
            part_seq=1,
            channel=DispatchChannel.REGULAR_COMPOSE,
            adopted_evidences=[
                EvidenceRef(
                    source_kind=KnowledgeSourceKind.USER_MANUAL,
                    route_key=KnowledgeDomainRoute.PLATFORM_MANUAL,
                    entry_id="man_4_4",
                    snippet="员工与卡片页面包含已注销与管制状态。",
                )
            ],
        )
        bad_card_draft = (
            "卡片状态包括：1. 已注销；2. 管制状态；3. 审批中/处理中；"
            "4. 挂失/冻结（手册未直接提及，但根据商务卡常规管理逻辑可能存在）。"
        )
        rep_b = self.verifier.verify_draft_deterministically(
            draft_text=bad_card_draft,
            user_raw_query=card_part.question_text,
            executable_parts=[card_part],
            decisions=[card_dec],
        )
        self.assertFalse(rep_b.passed)
        self.assertIn("speculative_unverified_inference", rep_b.violations)
        self.assertIn("hallucinated_unmentioned_card_status:挂失", rep_b.violations)
        self.assertIn("confused_workflow_status_as_card_status:审批中", rep_b.violations)

        # (c) 无出处数字编造（证据仅支持20,000元与30天，草稿编造50,000元与60天）
        ungrounded_num_draft = (
            "登录平台进入业务办理-调整临时额度，最高可调至50,000元，有效期60天；"
            "若已配置复核审批流须经审批通过后生效，未配置审批流时授权人提交实时生效。"
        )
        rep_c = self.verifier.verify_draft_deterministically(
            draft_text=ungrounded_num_draft,
            user_raw_query="如何调整员工的临时额度？",
            executable_parts=[self.temp_limit_part],
            decisions=[self.temp_limit_decision],
        )
        self.assertFalse(rep_c.passed)
        self.assertTrue(any(v.startswith("ungrounded_numeric_claim:") for v in rep_c.violations))

        # (d) 多子问题漏答检查
        email_part = PartExtraction(
            seq=2,
            topic="bill_email_update",
            intent_code="bill_email_update:update",
            question_text="怎么更改账单接收人邮箱？",
            target_object="账单接收人邮箱",
            action="update",
        )
        rep_d = self.verifier.verify_draft_deterministically(
            draft_text="个人承债商务卡可在业务办理-调整临时额度页面调整临时额度。",
            user_raw_query="怎么调整临时额度？另外怎么更改账单接收人邮箱？",
            executable_parts=[self.temp_limit_part, email_part],
            decisions=[self.temp_limit_decision],
        )
        self.assertFalse(rep_d.passed)
        self.assertIn("incomplete_multi_part_coverage:账单接收人邮箱", rep_d.violations)

    async def test_ac2_on_demand_llm_review_gating_zero_overhead_on_clean_cases(self) -> None:
        """验收项 2：常规无冲突合格稿零二次模型调用放行；存在冲突或部分缺口时按需触发模型复核."""
        good_draft = (
            "1. 适用前提：个人承债商务卡支持调整临时额度。\n"
            "2. 菜单入口：进入「业务办理-调整临时额度」页面。\n"
            "3. 操作动作：筛选账户点击「调整」，输入额度（最高20,000元）与有效期（默认30天）后提交。\n"
            "4. 生效条件：若企业已配置复核审批流须经审批通过后生效；未配置审批流时授权人提交实时生效。"
        )
        port_clean = _ScriptedAgentPort([good_draft])
        pipeline_clean = GenerationVerificationPipeline(agent_port=port_clean)

        res_clean = await pipeline_clean.run_buffered_loop(
            user_raw_query="如何调整员工的临时额度？",
            executable_parts=[self.temp_limit_part],
            clarify_parts=[],
            decisions=[self.temp_limit_decision],
        )
        self.assertEqual(res_clean.reply_kind, ReplyKind.COMPOSED_ANSWER)
        self.assertEqual(res_clean.llm_verifier_calls, 0)  # 零二次模型开销！

        # 当存在部分证据缺口（missing_aspect_note 非空）时，按需触发 1 次二次模型复核
        gap_decision = self.temp_limit_decision.model_copy(
            update={"missing_aspect_note": "现有资料仅记载个人承债商务卡，未提及单位承债卡。"}
        )
        port_gap = _ScriptedAgentPort(
            [good_draft],
            verifier_verdicts=[VerificationVerdict(passed=True, action=RepairAction.PASS)],
        )
        pipeline_gap = GenerationVerificationPipeline(agent_port=port_gap)
        res_gap = await pipeline_gap.run_buffered_loop(
            user_raw_query="单位承债卡如何调整临时额度？",
            executable_parts=[self.temp_limit_part],
            clarify_parts=[],
            decisions=[gap_decision],
        )
        self.assertEqual(res_gap.llm_verifier_calls, 1)

    async def test_ac3_targeted_partial_rewrite_without_re_retrieval(self) -> None:
        """验收项 3：证据正确但遗漏审批前提时，走 PARTIAL_REWRITE 局部重写，不重跑检索."""
        bad_first = "进入业务办理-调整临时额度页面提交后实时生效。"
        repaired_second = (
            "个人承债商务卡可进入「业务办理-调整临时额度」页面提交申请；"
            "若企业已配置复核审批流须待审批通过后生效，未配置审批流时授权人提交实时生效。"
        )
        port = _ScriptedAgentPort([bad_first, repaired_second])
        pipeline = GenerationVerificationPipeline(agent_port=port, max_repair_rounds=2)

        res = await pipeline.run_buffered_loop(
            user_raw_query="如何调整员工的临时额度？",
            executable_parts=[self.temp_limit_part],
            clarify_parts=[],
            decisions=[self.temp_limit_decision],
        )
        self.assertEqual(res.reply_kind, ReplyKind.COMPOSED_ANSWER)
        self.assertEqual(res.attempts_used, 2)
        self.assertIn("previous_draft_for_partial_rewrite", port.draft_payloads[1])
        self.assertIn("局部重写生效条件", port.draft_payloads[1]["targeted_repair_instruction"])

    async def test_ac4_reselect_evidence_vs_targeted_re_search_repair_paths(self) -> None:
        """验收项 4：草稿对象跑偏时，候选池有备选资料走 RESELECT_EVIDENCE；缺资料走 TARGETED_RE_SEARCH."""
        drifted_draft = "登录系统进入「员工编号管理」模块，点击批量更新上传员工编号模板。"
        fixed_draft = (
            "进入「业务办理-调整临时额度」页面调整个人承债商务卡临额；"
            "若已配置复核审批流须待审批通过后生效，未配置审批流时授权人提交实时生效。"
        )

        # (a) 候选池已有备选合规调额证据 man_5_2（首轮假设仅选了另一条残缺证据 man_other） -> 走 RESELECT_EVIDENCE
        partial_ev = EvidenceRef(
            source_kind=KnowledgeSourceKind.USER_MANUAL,
            route_key=KnowledgeDomainRoute.PLATFORM_MANUAL,
            entry_id="man_other",
            title="通用批量说明",
            snippet="临时额度支持单笔与批量提交。",
            score=0.80,
        )
        init_dec = PartRetrievalDecision(
            part_seq=1,
            channel=DispatchChannel.REGULAR_COMPOSE,
            adopted_evidences=[partial_ev],
        )
        trace_with_backup = PartRetrievalExecution(
            decision=init_dec,
            rounds=[
                SearchRoundRecord(
                    round_no=1,
                    query_override=None,
                    std_result=SingleTrackSearchResult(
                        source_kind=KnowledgeSourceKind.STANDARD_QA,
                        route_key=KnowledgeDomainRoute.PLATFORM_MANUAL,
                        status=SearchStatus.NO_HIT,
                        query_used="如何调整员工的临时额度？",
                    ),
                    manual_result=SingleTrackSearchResult(
                        source_kind=KnowledgeSourceKind.USER_MANUAL,
                        route_key=KnowledgeDomainRoute.PLATFORM_MANUAL,
                        status=SearchStatus.HIT,
                        query_used="如何调整员工的临时额度？",
                        candidates=[partial_ev, self.temp_limit_evidence],
                    ),
                )
            ],
        )
        port_reselect = _ScriptedAgentPort([drifted_draft, fixed_draft])
        stub_rag = _SimpleRetrievalStub({})
        pipeline_reselect = GenerationVerificationPipeline(
            agent_port=port_reselect,
            retriever=DualTrackRetriever(stub_rag),
        )
        res_reselect = await pipeline_reselect.run_buffered_loop(
            user_raw_query="如何调整员工的临时额度？",
            executable_parts=[self.temp_limit_part],
            clarify_parts=[],
            decisions=[init_dec],
            exec_traces={1: trace_with_backup},
        )
        self.assertEqual(res_reselect.reply_kind, ReplyKind.COMPOSED_ANSWER)
        self.assertEqual(stub_rag.calls, [])  # 零远程重检！直接从本地候选池换入 man_5_2
        second_adopted_ids = [
            e["entry_id"]
            for e in port_reselect.draft_payloads[1]["retrieval_decisions"][0]["adopted_evidences"]
        ]
        self.assertIn("man_5_2", second_adopted_ids)

        # (b) 候选池无备选调额证据且尚余重检配额 -> 触发 TARGETED_RE_SEARCH 并回调记录 round_no=2
        targeted_q = "商务卡企业服务平台 临时额度 调整操作步骤与审批生效条件"
        stub_rag_2 = _SimpleRetrievalStub(
            {
                (targeted_q, KnowledgeSourceKind.USER_MANUAL): SingleTrackSearchResult(
                    source_kind=KnowledgeSourceKind.USER_MANUAL,
                    route_key=KnowledgeDomainRoute.PLATFORM_MANUAL,
                    status=SearchStatus.HIT,
                    query_used=targeted_q,
                    candidates=[self.temp_limit_evidence],
                )
            }
        )
        trace_no_backup = PartRetrievalExecution(
            decision=init_dec,
            rounds=[
                SearchRoundRecord(
                    round_no=1,
                    query_override=None,
                    std_result=SingleTrackSearchResult(
                        source_kind=KnowledgeSourceKind.STANDARD_QA,
                        route_key=KnowledgeDomainRoute.PLATFORM_MANUAL,
                        status=SearchStatus.NO_HIT,
                        query_used="如何调整员工的临时额度？",
                    ),
                    manual_result=SingleTrackSearchResult(
                        source_kind=KnowledgeSourceKind.USER_MANUAL,
                        route_key=KnowledgeDomainRoute.PLATFORM_MANUAL,
                        status=SearchStatus.HIT,
                        query_used="如何调整员工的临时额度？",
                        candidates=[partial_ev],
                    ),
                )
            ],
        )
        logged_extra_rounds: list[int] = []

        async def _record_extra(seq: int, _trace: PartRetrievalExecution, rnd_no: int) -> None:
            del _trace
            logged_extra_rounds.append(seq * 10 + rnd_no)

        port_research = _ScriptedAgentPort([drifted_draft, fixed_draft])
        pipeline_research = GenerationVerificationPipeline(
            agent_port=port_research,
            retriever=DualTrackRetriever(stub_rag_2),
        )
        res_research = await pipeline_research.run_buffered_loop(
            user_raw_query="如何调整员工的临时额度？",
            executable_parts=[self.temp_limit_part],
            clarify_parts=[],
            decisions=[init_dec],
            exec_traces={1: trace_no_backup},
            on_extra_search=_record_extra,
        )
        self.assertEqual(res_research.reply_kind, ReplyKind.COMPOSED_ANSWER)
        self.assertEqual(logged_extra_rounds, [12])  # part_seq=1, round_no=2 已触发落库回调

    async def test_ac5_repeated_error_converges_to_verified_limited_answer(self) -> None:
        """验收项 5：同类违规重复出现且无新证据时，立即停止重试并降级为已核实有限答复."""
        stubborn_bad = "提交临时额度调整后实时生效。"
        # 即使配置 max_repair_rounds=3，连续两次命中相同违规签名时在第 2 次即提前收敛降级
        port = _ScriptedAgentPort([stubborn_bad, stubborn_bad, stubborn_bad])
        pipeline = GenerationVerificationPipeline(
            agent_port=port,
            max_repair_rounds=3,
            cs_handoff_guide="如需进一步协助请联系人工客服。",
        )
        res = await pipeline.run_buffered_loop(
            user_raw_query="如何调整员工的临时额度？",
            executable_parts=[self.temp_limit_part],
            clarify_parts=[],
            decisions=[self.temp_limit_decision],
        )
        self.assertEqual(res.reply_kind, ReplyKind.LIMITED_ANSWER)
        self.assertEqual(len(port.draft_payloads), 2)  # 第 2 次发现同类错误重复立即收敛，不跑第 3/4 次
        self.assertIn("个人承债商务卡支持调整临时额度", res.final_answer)
        self.assertIn("联系人工客服", res.final_answer)

    async def test_ac6_metrics_4_and_5_isolated_evaluation(self) -> None:
        """验收项 6：验证指标 4（正确依据下首稿合格率）与指标 5（校验对照用例通过率）评测口径."""
        good_draft = (
            "个人承债商务卡可进入「业务办理-调整临时额度」筛选账户并点击「调整」（最高20,000元，默认30天）；"
            "若企业已配置复核审批流须经审批通过后生效，未配置审批流时授权人提交实时生效。"
        )
        bad_draft = "进入员工编号管理模块上传模板，确认提交后实时生效（详见第5.4节）。"

        # 指标 4：1 条合格组合首稿 + 1 条标准问答直出样本（不计入分母）
        s_compose = FirstDraftEvalSample(
            sample_id="m4_compose_01",
            user_raw_query="如何调整员工的临时额度？",
            parts=[self.temp_limit_part],
            decisions=[self.temp_limit_decision],
            is_direct_qa_sample=False,
            required_keypoints=["个人承债商务卡", "调整临时额度", "复核"],
            forbidden_claims=["员工编号管理", "10,000元"],
        )
        s_direct = s_compose.model_copy(
            update={"sample_id": "m4_direct_skip", "is_direct_qa_sample": True}
        )
        m4_ratio, m4_failed = QualityMetricsCalculator.evaluate_m4_first_draft_pass(
            [(s_compose, good_draft), (s_direct, good_draft)]
        )
        self.assertEqual(m4_failed, [])
        self.assertEqual(m4_ratio.numerator, 1)
        self.assertEqual(m4_ratio.denominator, 1)
        self.assertEqual(m4_ratio.rate, 1.0)
        self.assertIn("不计入分母样本数=1", m4_ratio.note or "")

        # 指标 5：好稿放行 + 错稿拦截对照测试
        pipeline = GenerationVerificationPipeline(agent_port=_ScriptedAgentPort([]))
        pair_sample = VerifierContrastPairSample(
            pair_id="m5_pair_temp_limit",
            user_raw_query="如何调整员工的临时额度？",
            parts=[self.temp_limit_part],
            decisions=[self.temp_limit_decision],
            good_draft=good_draft,
            bad_draft=bad_draft,
        )
        g_verdict, _ = await pipeline.verify_single_draft(
            draft_text=pair_sample.good_draft,
            user_raw_query=pair_sample.user_raw_query,
            executable_parts=pair_sample.parts,
            decisions=pair_sample.decisions,
        )
        b_verdict, _ = await pipeline.verify_single_draft(
            draft_text=pair_sample.bad_draft,
            user_raw_query=pair_sample.user_raw_query,
            executable_parts=pair_sample.parts,
            decisions=pair_sample.decisions,
        )
        diag = QualityMetricsCalculator.evaluate_m5_verifier_contrast(
            [(pair_sample, g_verdict, b_verdict)]
        )
        self.assertEqual(diag.ratio.numerator, 1)
        self.assertEqual(diag.ratio.denominator, 1)
        self.assertEqual(diag.ratio.rate, 1.0)
        self.assertEqual(diag.missed_bad_ids, [])
        self.assertEqual(diag.false_alarm_good_ids, [])


if __name__ == "__main__":
    unittest.main()
