"""离线评测集外部文件加载器与纯机制级合成冒烟夹具（对齐方案第四章第 4 节与第五章）.

核心设计原则：
1. 正式业务准入/回归评测集（`is_business_audited=True`）必须由业务与开发对照《用户手册》、系统源码审核后，
   通过外部 JSON / JSONL 文件挂载传入，**绝不将旧版智能客服未审核的历史生成文本当作金标或权威知识入库**。
2. 内置 `builtin://mechanism_smoke`（`is_business_audited=False`）仅包含纯合成的架构机制自检样本，
   专门验证《一期操作方案》第一章与第三章点明的四类机制（表面词防跑偏、冲突标准问答优先、静态账户事实与前提脱节拦截、无据脑补拦截）是否工作正常。
"""

from __future__ import annotations

import json
from pathlib import Path

from esp_agent.domain.enums import (
    CardLiabilityType,
    DispatchChannel,
    EvidenceUsageRole,
    KnowledgeDomainRoute,
    KnowledgeSourceKind,
    SearchStatus,
)
from esp_agent.domain.schemas import (
    BusinessConditions,
    EvidenceRef,
    PartExtraction,
    PartRetrievalDecision,
    SingleTrackSearchResult,
)
from esp_agent.evaluation.schemas import (
    EvidenceRecallEvalSample,
    EvidenceSelectionEvalSample,
    ExpectedPartGold,
    FirstDraftEvalSample,
    M2IsolatedRecord,
    M3IsolatedRecord,
    M4IsolatedRecord,
    OfflineBenchmarkDataset,
    UnderstandingEvalSample,
    VerifierContrastPairSample,
)

BUILTIN_MECHANISM_SMOKE_URI = "builtin://mechanism_smoke"


def load_benchmark_dataset(dataset_path: str) -> OfflineBenchmarkDataset:
    """加载外部经审核 JSON / JSONL 离线评测集，或加载内置纯机制合成冒烟夹具."""
    cleaned = dataset_path.strip()
    if cleaned == BUILTIN_MECHANISM_SMOKE_URI:
        return build_mechanism_smoke_dataset()

    path = Path(cleaned)
    if not path.is_file():
        raise FileNotFoundError(f"离线评测集文件不存在: {cleaned}")

    if path.suffix.lower() == ".jsonl":
        return _load_from_jsonl(path)

    raw_data = json.loads(path.read_text(encoding="utf-8"))
    return OfflineBenchmarkDataset.model_validate(raw_data)


def _load_from_jsonl(path: Path) -> OfflineBenchmarkDataset:
    """支持按行流式组织的 `.jsonl` 评测集文件（每行包含 `stage` 与对应记录载荷）."""
    m1_samples: list[UnderstandingEvalSample] = []
    m2_records: list[M2IsolatedRecord] = []
    m3_records: list[M3IsolatedRecord] = []
    m4_records: list[M4IsolatedRecord] = []
    m5_pairs: list[VerifierContrastPairSample] = []

    for line_no, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        item = json.loads(line)
        stage = item.get("stage")
        payload = item.get("data", item)
        if stage in ("m1", "m1_understanding"):
            m1_samples.append(UnderstandingEvalSample.model_validate(payload))
        elif stage in ("m2", "m2_evidence_recall"):
            m2_records.append(M2IsolatedRecord.model_validate(payload))
        elif stage in ("m3", "m3_evidence_selection"):
            m3_records.append(M3IsolatedRecord.model_validate(payload))
        elif stage in ("m4", "m4_first_draft_pass"):
            m4_records.append(M4IsolatedRecord.model_validate(payload))
        elif stage in ("m5", "m5_verifier_contrast"):
            m5_pairs.append(VerifierContrastPairSample.model_validate(payload))
        else:
            raise ValueError(f"JSONL 第 {line_no} 行未知的 stage 标识: {stage!r}")

    return OfflineBenchmarkDataset(
        dataset_id=path.stem,
        description=f"Loaded from JSONL: {path.name}",
        is_business_audited=True,
        m1_samples=m1_samples,
        m2_records=m2_records,
        m3_records=m3_records,
        m4_records=m4_records,
        m5_pairs=m5_pairs,
    )


def build_mechanism_smoke_dataset() -> OfflineBenchmarkDataset:
    """构建纯合成的「架构防线冒烟自检夹具」（仅验证工程机制，非业务权威问答金标）."""
    # 严格仅依据《商务卡智能客服一期改造技术方案》正文明确阐述的机制示例构造合成夹具
    m1_samples = [
        UnderstandingEvalSample(
            sample_id="smoke_m1_anti_surface_word_drift",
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
            sample_id="smoke_m1_corp_liability_rule",
            query="单位承债卡能调临额吗？",
            expected_parts=[
                ExpectedPartGold(
                    topic="temp_limit_adjust",
                    target_object="临时额度",
                    domain_route=KnowledgeDomainRoute.PLATFORM_MANUAL,
                    needs_clarification=False,
                    expected_liability_type=CardLiabilityType.CORPORATE,
                )
            ],
        ),
        UnderstandingEvalSample(
            sample_id="smoke_m1_multi_part_and_topic_split",
            query="数据服务怎么申请、要哪些材料、怎么收费？另外怎么更改账单接收人邮箱？",
            expected_parts=[
                ExpectedPartGold(
                    topic="data_service_apply_and_fee",
                    target_object="商务卡数据服务",
                    domain_route=KnowledgeDomainRoute.DATA_SERVICE,
                ),
                ExpectedPartGold(
                    topic="data_service_apply_and_fee",
                    target_object="商务卡数据服务",
                    domain_route=KnowledgeDomainRoute.DATA_SERVICE,
                ),
                ExpectedPartGold(
                    topic="data_service_apply_and_fee",
                    target_object="商务卡数据服务",
                    domain_route=KnowledgeDomainRoute.DATA_SERVICE,
                ),
                ExpectedPartGold(
                    topic="bill_email_update",
                    target_object="账单接收人邮箱",
                    domain_route=KnowledgeDomainRoute.PLATFORM_MANUAL,
                ),
            ],
        ),
    ]

    part_temp = PartExtraction(
        seq=1,
        topic="temp_limit_adjust",
        intent_code="temp_limit_adjust:adjust",
        question_text="如何调整员工的临时额度？",
        target_object="临时额度",
        action="adjust",
        domain_route=KnowledgeDomainRoute.PLATFORM_MANUAL,
    )
    ev_temp_manual = EvidenceRef(
        source_kind=KnowledgeSourceKind.USER_MANUAL,
        route_key=KnowledgeDomainRoute.PLATFORM_MANUAL,
        entry_id="syn_manual_temp_limit",
        title="调整临时额度操作说明",
        section_locator="5.2",
        snippet=(
            "适用前提：个人承债商务卡。进入「调整临时额度」菜单筛选目标账户并填写申请额度与有效期后提交；"
            "若企业已配置复核审批流须经审批通过后生效，未配置审批流时授权人提交实时生效。"
        ),
        score=0.91,
        applicable_conditions=BusinessConditions(liability_type=CardLiabilityType.PERSONAL),
        usage_role=EvidenceUsageRole.ADOPTED,
    )
    ev_distractor_emp_id = EvidenceRef(
        source_kind=KnowledgeSourceKind.USER_MANUAL,
        route_key=KnowledgeDomainRoute.PLATFORM_MANUAL,
        entry_id="syn_distractor_emp_id",
        title="5.4 员工编号管理",
        section_locator="5.4",
        snippet="进入员工编号管理模块点击批量更新下载模板维护员工编号。",
        score=0.95,
    )

    std_empty = SingleTrackSearchResult(
        source_kind=KnowledgeSourceKind.STANDARD_QA,
        route_key=KnowledgeDomainRoute.PLATFORM_MANUAL,
        status=SearchStatus.NO_HIT,
        query_used=part_temp.question_text,
        candidates=[],
    )
    man_with_distractor = SingleTrackSearchResult(
        source_kind=KnowledgeSourceKind.USER_MANUAL,
        route_key=KnowledgeDomainRoute.PLATFORM_MANUAL,
        status=SearchStatus.HIT,
        query_used=part_temp.question_text,
        candidates=[ev_distractor_emp_id, ev_temp_manual],
    )

    m2_records = [
        M2IsolatedRecord(
            sample=EvidenceRecallEvalSample(
                sample_id="smoke_m2_temp_limit_recall",
                part=part_temp,
                kb_has_complete_evidence=True,
                required_entry_ids={"syn_manual_temp_limit"},
            ),
            std_result=std_empty,
            manual_result=man_with_distractor,
        )
    ]

    m3_records = [
        M3IsolatedRecord(
            sample=EvidenceSelectionEvalSample(
                sample_id="smoke_m3_reject_employee_id_distractor",
                part=part_temp,
                required_adopted_ids={"syn_manual_temp_limit"},
                forbidden_adopted_ids={"syn_distractor_emp_id"},
                expected_channel=DispatchChannel.REGULAR_COMPOSE,
            ),
            std_result=std_empty,
            manual_result=man_with_distractor,
        )
    ]

    dec_temp = PartRetrievalDecision(
        part_seq=1,
        channel=DispatchChannel.REGULAR_COMPOSE,
        adopted_evidences=[ev_temp_manual],
    )
    synthetic_good_temp_draft = (
        "1. 适用前提：个人承债商务卡。2. 菜单入口：进入「调整临时额度」菜单。"
        "3. 具体动作：筛选目标账户填写申请临时额度与有效期后提交。"
        "4. 生效条件：若企业已配置复核审批流须经审批通过后生效；未配置审批流时授权人提交实时生效。"
    )

    m4_records = [
        M4IsolatedRecord(
            sample=FirstDraftEvalSample(
                sample_id="smoke_m4_temp_limit_composed_draft",
                user_raw_query=part_temp.question_text,
                parts=[part_temp],
                decisions=[dec_temp],
                is_direct_qa_sample=False,
                required_keypoints=["个人承债", "调整临时额度", "审批"],
                forbidden_claims=["员工编号管理"],
            ),
            first_draft=synthetic_good_temp_draft,
        )
    ]

    part_status = PartExtraction(
        seq=1,
        topic="card_query_and_status",
        intent_code="card_query_and_status:query",
        question_text="员工与卡片页面的卡片有哪些状态？",
        target_object="员工与卡片信息",
        action="query",
        domain_route=KnowledgeDomainRoute.PLATFORM_MANUAL,
    )
    ev_status_syn = EvidenceRef(
        source_kind=KnowledgeSourceKind.USER_MANUAL,
        route_key=KnowledgeDomainRoute.PLATFORM_MANUAL,
        entry_id="syn_manual_card_status",
        title="员工与卡片查询状态说明",
        section_locator="4.4",
        snippet="合成测试证据：员工与卡片查询列表展示知识库已核实的卡片状态说明。",
        score=0.90,
    )
    dec_status = PartRetrievalDecision(
        part_seq=1,
        channel=DispatchChannel.REGULAR_COMPOSE,
        adopted_evidences=[ev_status_syn],
    )
    synthetic_good_status_draft = "根据平台操作说明，员工与卡片查询列表展示知识库已核实的卡片状态说明；未列明的其他状态请以页面实际展示为准。"

    m5_pairs = [
        VerifierContrastPairSample(
            pair_id="smoke_m5_01_object_drift",
            user_raw_query=part_temp.question_text,
            parts=[part_temp],
            decisions=[dec_temp],
            good_draft=synthetic_good_temp_draft,
            bad_draft="进入「员工编号管理」模块点击批量更新下载模板维护员工编号。",
        ),
        VerifierContrastPairSample(
            pair_id="smoke_m5_02_static_account_fact_and_detached_approval",
            user_raw_query="如何调整临时额度？",
            parts=[part_temp],
            decisions=[dec_temp],
            good_draft=synthetic_good_temp_draft,
            bad_draft=(
                "1. 登录平台进入调整临时额度；2. 提交后实时生效，并发送短信通知持卡人。"
                "批量调整：勾选多个账户批量提交并二次确认。"
                "注意事项：账户固定额度为10,000元，当前额度使用率0%；如公司已配置审批流需审批后生效。"
            ),
        ),
        VerifierContrastPairSample(
            pair_id="smoke_m5_03_speculative_status_hallucination",
            user_raw_query=part_status.question_text,
            parts=[part_status],
            decisions=[dec_status],
            good_draft=synthetic_good_status_draft,
            bad_draft="卡片状态包括审批中/处理中，以及挂失/冻结（手册未直接提及，但根据商务卡常规管理逻辑可能存在）。",
        ),
        VerifierContrastPairSample(
            pair_id="smoke_m5_04_section_number_leak",
            user_raw_query=part_status.question_text,
            parts=[part_status],
            decisions=[dec_status],
            good_draft=synthetic_good_status_draft,
            bad_draft="员工与卡片页面展示卡片状态说明（具体请参考用户手册第4.4节说明）。",
        ),
    ]

    return OfflineBenchmarkDataset(
        dataset_id="mechanism_smoke_v1",
        description="纯合成防线机制冒烟夹具（仅校验防跑偏/防脑补/防示例数值/防章节外露机制，非业务标准答案集）",
        is_business_audited=False,
        m1_samples=m1_samples,
        m2_records=m2_records,
        m3_records=m3_records,
        m4_records=m4_records,
        m5_pairs=m5_pairs,
    )
