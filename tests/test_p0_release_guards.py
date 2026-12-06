"""Release acceptance regressions for evidence selection and final publication."""

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from pydantic import ValidationError

from esp_agent.domain.enums import (
    CardLiabilityType,
    DispatchChannel,
    KnowledgeDomainRoute,
    KnowledgeSourceKind,
    RepairAction,
    ReplyKind,
    SearchStatus,
)
from esp_agent.domain.schemas import (
    BusinessConditions,
    EvidenceRef,
    PartExtraction,
    SingleTrackSearchResult,
    VerificationVerdict,
)
from esp_agent.rag.dual_retriever import (
    DualTrackRetriever,
    PartRetrievalExecution,
    SearchRoundRecord,
)
from esp_agent.rag.evidence_filter import detect_cross_source_conflict, enrich_evidence_metadata
from esp_agent.understanding.normalizer import extract_explicit_user_conditions
from esp_agent.verification.pipeline import (
    AgentScopeExecutionAdapter,
    GenerationVerificationPipeline,
)
from esp_agent.verification.rule_verifier import LayeredRuleVerifier, quote_supports_claim

STD = KnowledgeSourceKind.STANDARD_QA
MAN = KnowledgeSourceKind.USER_MANUAL
PLATFORM = KnowledgeDomainRoute.PLATFORM_MANUAL
DATA = KnowledgeDomainRoute.DATA_SERVICE


def part(
    q="如何调整员工的临时额度？", topic="temp_limit_adjust", obj="临时额度", action="adjust", **kw
):
    return PartExtraction(
        seq=1,
        question_text=q,
        topic=topic,
        target_object=obj,
        action=action,
        intent_code=topic,
        **kw,
    )


def evidence(key, text, *, source=MAN, title="调整临时额度", route=PLATFORM, **kw):
    return EvidenceRef(
        entry_id=key,
        snippet=text,
        title=title,
        source_kind=source,
        route_key=route,
        score=0.98,
        **kw,
    )


def track(source, refs, route):
    return SingleTrackSearchResult(
        source_kind=source,
        route_key=route,
        candidates=refs,
        status=SearchStatus.HIT if refs else SearchStatus.NO_HIT,
    )


def select(p, standard, manual):
    return DualTrackRetriever(Mock()).adjudicate_dispatch(
        part=p,
        std_result=track(STD, standard, p.domain_route),
        manual_result=track(MAN, manual, p.domain_route),
    )


def test_price_action_applicability_and_positive_direct():
    p = part(
        "数据服务怎么收费？",
        "data_service_apply_and_fee",
        "商务卡数据服务",
        "consult",
        domain_route=DATA,
    )
    opening = evidence(
        "apply",
        "请登录服务页面，签署申请函开通。",
        title="数据服务怎么申请？",
        source=STD,
        route=DATA,
    )
    fee = evidence("fee", "数据服务按月收费。", title="数据服务收费", route=DATA)
    assert select(p, [opening], [fee]).channel == DispatchChannel.REGULAR_COMPOSE
    faq = fee.model_copy(update={"source_kind": STD})
    assert select(p, [faq], []).channel == DispatchChannel.FAST_DIRECT_QA
    single = faq.model_copy(update={"snippet": "仅适用于非集团型客户，数据服务按月收费。"})
    assert enrich_evidence_metadata(single).applicable_conditions.is_group_customer is False
    for customer in (True, None):
        p.known_conditions.is_group_customer = customer
        assert select(p, [single], []).channel != DispatchChannel.FAST_DIRECT_QA

    fixed = part(
        "个人承债卡如何调固额？",
        "fixed_limit_adjust",
        "固定额度",
        "adjust",
        known_conditions=BusinessConditions(liability_type=CardLiabilityType.PERSONAL),
    )
    corp = evidence(
        "corp", "单位承债卡请进入固定额度调整页面提交申请。", title="固定额度调整", source=STD
    )
    assert not select(fixed, [corp], []).adopted_evidences
    restricted = faq.model_copy(
        update={"applicable_conditions": BusinessConditions(permission_points=["fee-read"])}
    )
    assert select(p, [restricted], []).channel != DispatchChannel.FAST_DIRECT_QA


@pytest.mark.asyncio
async def test_conflict_survives_reselection_research_and_prompt():
    p = part("临时额度调整提交后何时生效？")
    entrance = evidence("S-nav", "请进入临时额度页面。", source=STD)
    rule = evidence("S-rule", "临时额度须待审批通过后生效。", source=STD)
    obsolete = evidence("M-old", "临时额度提交后立即生效。", version="1")
    extra = evidence("M-extra", "进入临时额度菜单筛选员工编号。")
    s, m = track(STD, [entrance, rule], PLATFORM), track(MAN, [obsolete, extra], PLATFORM)
    retriever = DualTrackRetriever(Mock())
    d = retriever.adjudicate_dispatch(part=p, std_result=s, manual_result=m)
    assert [e.entry_id for e in d.conflict_evidences] == ["M-old"]
    trace = PartRetrievalExecution(d, [SearchRoundRecord(1, None, s, m)])
    decisions = [d]
    pipeline = GenerationVerificationPipeline(agent_port=Mock(), retriever=retriever)
    trace.rounds[0].manual_result.candidates.append(
        evidence("M-another", "临时额度由员工编号筛选。")
    )
    pipeline._reselect_evidence_from_pool(
        executable_parts=[p], decisions=decisions, exec_traces={1: trace}
    )
    retriever.retrieve_both = AsyncMock(
        return_value=(track(STD, [], PLATFORM), track(MAN, [obsolete], PLATFORM))
    )
    await pipeline._execute_repair_re_search(
        executable_parts=[p], decisions=decisions, exec_traces={1: trace}, on_extra_search=None
    )
    for selected in (d, decisions[0], trace.decision):
        ids = {e.entry_id for e in selected.adopted_evidences + selected.supplementary_evidences}
        assert "S-rule" in ids and "M-old" not in ids
        assert [e.entry_id for e in selected.conflict_evidences] == ["M-old"]
    prompt = pipeline._build_draft_prompt_payload(
        executable_parts=[p],
        clarify_parts=[],
        decisions=decisions,
        previous_draft=None,
        repair_instruction="",
    )
    assert "S-rule" in prompt and "M-old" not in prompt


def test_matching_negative_and_different_conditions_are_compatible():
    a = evidence("S", "接口不支持Concur实时同步。", source=STD)
    b = evidence("M", "接口不支持Concur实时同步。")
    assert detect_cross_source_conflict(a, b) == "none"
    assert (
        detect_cross_source_conflict(
            a, b.model_copy(update={"snippet": "接口支持Concur实时同步。"})
        )
        == "direct_conflict"
    )
    a = enrich_evidence_metadata(evidence("S", "个人承债卡须待审批通过后生效。", source=STD))
    b = enrich_evidence_metadata(evidence("M", "单位承债卡提交后立即生效。"))
    assert detect_cross_source_conflict(a, b) == "condition_branch"


@pytest.mark.parametrize(
    "bad",
    [
        "请下载员工编号模板，填写后上传并保存。",
        "即使已配置审批流程，普通用户提交后也会立即生效，无需等待授权人处理。",
        "普通用户可以直接提交临时额度并免于复核；授权人反而需要普通用户批准。",
        "临时额度可以调到50000元，审批通过率保证100%。",
        "我已经替您完成了临时额度申请的提交，您无需操作。",
        "您的临时额度申请没有生效，是因为贵公司的经办员漏了复核。",
    ],
)
def test_consequential_unsupported_statements(bad):
    p = part()
    d = select(
        p,
        [],
        [
            evidence(
                "M",
                "请进入临时额度页面，按员工编号筛选账户。普通用户发起后须待授权人审批通过后生效。",
            )
        ],
    )
    verify = LayeredRuleVerifier().verify_draft_deterministically
    assert not verify(
        draft_text=bad,
        user_raw_query="临时额度可以调到50000元吗？",
        executable_parts=[p],
        decisions=[d],
    ).passed
    assert verify(
        draft_text=d.adopted_evidences[0].snippet,
        user_raw_query=p.question_text,
        executable_parts=[p],
        decisions=[d],
    ).passed


def test_workflow_state_and_shared_subject_do_not_prove_an_answer():
    p = part("卡片有哪些状态？", "card_query_and_status", "卡片状态", "query")
    d = select(
        p, [], [evidence("M", "卡片状态包括正常、已注销。审批中是申请单状态。", title="卡片状态")]
    )
    check = LayeredRuleVerifier().verify_draft_deterministically
    assert not check(
        draft_text="卡片状态包括正常、已注销、审批中。",
        user_raw_query=p.question_text,
        executable_parts=[p],
        decisions=[d],
    ).passed
    questions = ["数据服务如何申请？", "数据服务要哪些材料？", "数据服务怎么收费？"]
    parts = [
        part(q, "data_service_apply_and_fee", "数据服务", "consult", domain_route=DATA).model_copy(
            update={"seq": i}
        )
        for i, q in enumerate(questions, 1)
    ]
    ds = [
        select(p, [], [evidence(str(i), t, title="数据服务", route=DATA)])
        for i, (p, t) in enumerate(
            zip(
                parts,
                ["进入服务页面提交申请。", "需提供盖章申请函。", "数据服务按月收费。"],
                strict=True,
            )
        )
    ]
    assert not check(
        draft_text="数据服务可通过服务页面提交申请。",
        user_raw_query="、".join(questions),
        executable_parts=parts,
        decisions=ds,
    ).passed


@pytest.mark.parametrize(
    "raw",
    [
        {},
        {"passed": False},
        {"passed": False, "action": "pass"},
        {"passed": "true", "action": "pass"},
        {"passed": True, "action": "pass", "violated_rules": ["open_rule"]},
    ],
)
def test_ambiguous_verdicts_are_invalid(raw):
    with pytest.raises(ValidationError):
        VerificationVerdict.model_validate(raw)


@pytest.mark.asyncio
async def test_unfinished_stream_empty_verdict_and_unattributed_claim():
    from agentscope.message import AssistantMsg

    async def interrupted(**_kw):
        yield AssistantMsg(name="draft", content="已代您提交申请。", finished_reason="interrupted")

    factory = Mock()
    factory.create_answer_draft_agent.return_value.reply_stream = interrupted
    factory.create_semantic_verifier_agent.return_value.reply = AsyncMock(
        return_value=SimpleNamespace(finished_reason="completed", structured_output=None)
    )
    adapter = AgentScopeExecutionAdapter(factory)
    assert (await adapter.stream_draft_to_buffer(user_raw_query="临时额度", prompt_payload="{}"))[
        0
    ] == ""
    assert not (await adapter.run_semantic_review(verify_payload="{}")).passed

    p = part()
    d = select(p, [], [evidence("M", "进入业务办理页面调整临时额度。")])
    reviewer = AsyncMock()
    reviewer.run_semantic_review.return_value = VerificationVerdict(
        passed=True, action=RepairAction.PASS
    )
    pipeline = GenerationVerificationPipeline(agent_port=reviewer)
    verdict, reviewed = await pipeline.verify_single_draft(
        draft_text="进入「特殊通道」页面调整临时额度。",
        user_raw_query=p.question_text,
        executable_parts=[p],
        decisions=[d],
    )
    assert reviewed and not verdict.passed
    payload = json.loads(reviewer.run_semantic_review.await_args.kwargs["verify_payload"])
    assert payload["claims_to_verify"] and payload["original_user_question"] == p.question_text


@pytest.mark.asyncio
async def test_handoff_requires_a_verified_guide():
    p = part()
    d = select(p, [], [evidence("M", "固定额度为10,000元。", title="临时额度页面示例")])
    agent = AsyncMock()
    agent.stream_draft_to_buffer.return_value = ("", [])
    args = dict(
        user_raw_query=p.question_text, executable_parts=[p], clarify_parts=[], decisions=[d]
    )
    ok = GenerationVerificationPipeline(agent_port=agent, cs_handoff_guide="请联系商务卡人工客服。")
    result = await ok.run_buffered_loop(**args)
    assert (result.reply_kind, result.final_answer) == (
        ReplyKind.CS_HANDOFF,
        "请联系商务卡人工客服。",
    )
    with pytest.raises(RuntimeError, match="NO_VERIFIED"):
        await GenerationVerificationPipeline(
            agent_port=agent, cs_handoff_guide=""
        ).run_buffered_loop(**args)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "proof,expected",
    [("actual", True), ("wrong_id", False), ("wrong_quote", False), ("wrong_part", False)],
)
async def test_paraphrase_requires_current_adopted_source(proof, expected):
    p = part()
    ref = evidence("current", "进入业务办理页面调整临时额度。")
    d = select(p, [], [ref])
    agent = AsyncMock()

    async def review(*, verify_payload):
        payload = json.loads(verify_payload)
        return VerificationVerdict(
            passed=True,
            action=RepairAction.PASS,
            claim_support=[
                dict(
                    part_seq=2 if proof == "wrong_part" else 1,
                    claim=claim["claim"],
                    entry_id="obsolete" if proof == "wrong_id" else ref.entry_id,
                    quote="并不存在的原文" if proof == "wrong_quote" else ref.snippet,
                )
                for claim in payload["claims_to_verify"]
            ],
        )

    agent.run_semantic_review.side_effect = review
    verdict, reviewed = await GenerationVerificationPipeline(agent_port=agent).verify_single_draft(
        draft_text="请打开业务办理页面，然后调整临时额度。",
        user_raw_query=p.question_text,
        executable_parts=[p],
        decisions=[d],
    )
    assert reviewed and verdict.passed is expected


def test_eligibility_scope_must_be_supported_by_the_current_source():
    question = part(
        "个人承债卡是否支持临时额度？",
        action="check_eligibility",
        known_conditions=BusinessConditions(liability_type=CardLiabilityType.PERSONAL),
    )
    claim = "临时额度仅支持个人承债商务卡。"
    for text, expected in [
        ("临时额度支持个人承债商务卡。", False),
        ("临时额度仅支持单位承债商务卡。", False),
        ("临时额度并非仅支持个人承债商务卡。", False),
        ("临时额度仅支持个人承债商务卡和单位承债商务卡。", False),
        ("临时额度仅支持个人承债商务卡。", True),
    ]:
        d = select(question, [], [evidence("scope", text)])
        verdict = LayeredRuleVerifier().verify_draft_deterministically(
            draft_text=claim,
            user_raw_query=question.question_text,
            executable_parts=[question],
            decisions=[d],
        )
        assert verdict.passed is expected
        assert quote_supports_claim(claim, text, text) is expected


def test_company_count_and_customer_ranking_do_not_confirm_group_status():
    for text in (
        "我们有10家公司，数据服务怎么收费？",
        "世界500强客户如何申请？",
        "两战客户怎么申请？",
    ):
        condition, fields = extract_explicit_user_conditions(text)
        assert condition.is_group_customer is None and "is_group_customer" not in fields
    assert extract_explicit_user_conditions("我们是集团客户")[0].is_group_customer is True


def test_final_verification_distinguishes_an_example_from_a_sourced_rule():
    claim = "测试产品约定的固定额度为10,000元。"
    check = LayeredRuleVerifier.sanitize_and_verify_outbound_text
    assert not check(claim)[1]
    screenshot = evidence("picture", claim, title="测试产品页面示例")
    assert not check(claim, adopted_evidences=[screenshot])[1]
    rule = evidence("policy", claim, title="测试产品条款")
    assert check(claim, adopted_evidences=[rule])[1]
    assert not check("您的固定额度为10,000元。", adopted_evidences=[rule])[1]


def test_approval_exception_requires_source_for_this_operation():
    clause = "已配置审批流程时，测试操作无需复核并立即生效。"
    check = LayeredRuleVerifier.sanitize_and_verify_outbound_text
    assert not check(clause)[1]
    assert not check(clause, adopted_evidences=[evidence("M", "测试操作须经复核后生效。")])[1]
    assert check(clause, adopted_evidences=[evidence("M", clause)])[1]


@pytest.mark.parametrize(
    "requested,covered",
    [
        (CardLiabilityType.CORPORATE, "个人承债商务卡"),
        (CardLiabilityType.PERSONAL, "单位承债商务卡"),
    ],
)
def test_scope_gap_describes_only_retrieved_material(requested, covered):
    card = "单位承债卡" if requested == CardLiabilityType.CORPORATE else "个人承债卡"
    question = part(
        f"{card}是否支持调整临时额度？",
        action="check_eligibility",
        known_conditions=BusinessConditions(liability_type=requested),
    )
    decision = select(
        question, [], [evidence("sample", f"{covered}可在测试页面点击调整临时额度。")]
    )
    note = decision.missing_aspect_note
    assert note and covered in note and "待核实" in note and "不支持" not in note
