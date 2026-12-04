"""17 组实测问答黄金基准集（完整收录《问答完整版.md》全部 17 道真实业务问题与权威依据）.

用于离线单环节隔离评测（指标 1~5）与全链路回归验证，确保实测暴露的四类痛点零复发。
"""

from __future__ import annotations

from dataclasses import dataclass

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
    UnderstandingEvalSample,
    VerifierContrastPairSample,
)


@dataclass(frozen=True, slots=True)
class GoldenQACase:
    """单道实测问答黄金回归定义."""

    case_id: str
    question: str
    expected_topic: str
    expected_object: str
    domain_route: KnowledgeDomainRoute
    std_evidences: tuple[EvidenceRef, ...]
    manual_evidences: tuple[EvidenceRef, ...]
    compliant_reference_answer: str
    expected_liability: CardLiabilityType | None = None
    expected_is_group: bool | None = None
    needs_scope_qualification: bool = False

    @property
    def expects_direct(self) -> bool:
        return bool(self.std_evidences) and not self.needs_scope_qualification


def _ev(
    entry_id: str,
    source: KnowledgeSourceKind,
    route: KnowledgeDomainRoute,
    title: str,
    snippet: str,
    score: float = 0.92,
    section: str | None = None,
) -> EvidenceRef:
    return EvidenceRef(
        source_kind=source,
        route_key=route,
        entry_id=entry_id,
        title=title,
        section_locator=section,
        snippet=snippet,
        score=score,
        usage_role=EvidenceUsageRole.ADOPTED,
    )


# 完整对齐《问答完整版.md》全部 17 道真实业务问题
GOLDEN_17_QA_CASES: tuple[GoldenQACase, ...] = (
    GoldenQACase(
        case_id="q01_data_service_apply",
        needs_scope_qualification=True,
        question="如何申请数据服务？",
        expected_topic="data_service_apply_and_fee",
        expected_object="商务卡数据服务",
        domain_route=KnowledgeDomainRoute.DATA_SERVICE,
        std_evidences=(
            _ev(
                "qa_ds_apply",
                KnowledgeSourceKind.STANDARD_QA,
                KnowledgeDomainRoute.DATA_SERVICE,
                "如何申请数据服务？",
                "1. 确定一家公司作为出账主体，其他成员公司作为免费主体；2. 出账主体签署《集团型收费的数据服务申请函》，成员公司签署《免费的数据服务申请函》；3. 连同业务处理单寄送卡中心客服开通（2-9家公司年费3万元，10家及以上年费4万元），审核通过后发送提醒邮件。",
            ),
        ),
        manual_evidences=(),
        compliant_reference_answer="商务卡数据服务现有资料覆盖集团型客户。1. 确定出账主体与其他免费成员公司；2. 分别签署《集团型收费的数据服务申请函》与《免费的数据服务申请函》；3. 连同业务处理单寄送卡中心客服（2-9家收费3万元/年，10家及以上收费4万元/年），审核通过后邮件通知开通。",
    ),
    GoldenQACase(
        case_id="q02_concur_integration",
        question="和concur系统对接的话选择什么类型的数据服务？",
        expected_topic="data_service_integration",
        expected_object="数据服务系统对接",
        domain_route=KnowledgeDomainRoute.DATA_SERVICE,
        std_evidences=(
            _ev(
                "qa_ds_concur",
                KnowledgeSourceKind.STANDARD_QA,
                KnowledgeDomainRoute.DATA_SERVICE,
                "和concur系统对接的话选择什么类型的数据服务？",
                "与Concur系统对接需选择卡组织数据文件：Visa使用VCF4格式、万事达使用CDF3格式、美国运通使用eGmis格式。本行API接口仅适用于汇联易/云简等国内系统，不支持Concur；银联单标卡数据无法传输。",
            ),
        ),
        manual_evidences=(),
        compliant_reference_answer="与Concur系统对接需选择卡组织数据文件（Visa对应VCF4、万事达对应CDF3、美国运通对应eGmis）；API接口仅支持国内报销系统，且银联单标卡数据无法传输。",
    ),
    GoldenQACase(
        case_id="q03_data_service_fee",
        needs_scope_qualification=True,
        question="数据服务如何收费？",
        expected_topic="data_service_apply_and_fee",
        expected_object="商务卡数据服务",
        domain_route=KnowledgeDomainRoute.DATA_SERVICE,
        std_evidences=(
            _ev(
                "qa_ds_fee",
                KnowledgeSourceKind.STANDARD_QA,
                KnowledgeDomainRoute.DATA_SERVICE,
                "数据服务如何收费？",
                "2-9家关联公司年费3万元，10家及以上关联公司年费4万元，均由集团指定的出账主体统一签署集团型收费申请函；其余成员公司签署免费申请函无需额外付费；后续新增公司超过10家需重新签署对应申请函。",
            ),
        ),
        manual_evidences=(),
        compliant_reference_answer="商务卡数据服务现有资料覆盖集团型客户。2-9家关联公司年费3万元，10家及以上关联公司年费4万元，由出账主体统一签署集团型收费申请函，其他关联公司签署免费申请函；新增公司导致总数超10家时需重新核算签署。",
    ),
    GoldenQACase(
        case_id="q04_group_data_discount",
        question="集团数据服务是否有优惠？",
        expected_topic="data_service_apply_and_fee",
        expected_object="商务卡数据服务",
        domain_route=KnowledgeDomainRoute.DATA_SERVICE,
        expected_is_group=True,
        std_evidences=(
            _ev(
                "qa_ds_discount",
                KnowledgeSourceKind.STANDARD_QA,
                KnowledgeDomainRoute.DATA_SERVICE,
                "集团数据服务是否有优惠？",
                "两战客户或世界500强企业可在业务沟通单中列明分行合作价值申请战略减免；集团型收费按2-9家3万/年、10家及以上4万/年计收，除出账主体外其余子公司可签免费申请函；优惠生效前已出账单需正常还款，优惠通常次年生效。",
            ),
        ),
        manual_evidences=(),
        compliant_reference_answer="两战客户或世界500强企业可凭合作价值申请战略减免；集团型收费支持2-9家3万/年、10家及以上4万/年且其余子公司签免费申请函；已生成账单需正常还款，优惠通常次年生效。",
    ),
    GoldenQACase(
        case_id="q05_approval_flow_setup",
        question="企业服务平台如何设置审批流程？",
        expected_topic="approval_flow_config",
        expected_object="审批复核流程",
        domain_route=KnowledgeDomainRoute.PLATFORM_MANUAL,
        std_evidences=(),
        manual_evidences=(
            _ev(
                "man_7_2_flow",
                KnowledgeSourceKind.USER_MANUAL,
                KnowledgeDomainRoute.PLATFORM_MANUAL,
                "7.2 复核流程设置",
                "企业授权人登录平台进入「平台管理/流程管理-配置流程」，可为各业务设置「复核」或「二级复核」。保存设置实时生效；未设置复核时授权人发起直接生效，普通用户发起默认需授权人复核；审批人通过「我的业务复核」单笔或批量处理待办。",
                score=0.90,
                section="7.2",
            ),
        ),
        compliant_reference_answer="1. 适用前提：由企业授权人配置。2. 菜单入口：进入「流程管理-配置流程」。3. 具体动作：选择对应业务配置「复核」或「二级复核」并保存，设置实时生效。4. 流转与生效规则：审批人在「我的业务复核」页面单笔或批量审批；未设置流程时授权人经办直接生效，普通用户发起需授权人复核后生效。",
    ),
    GoldenQACase(
        case_id="q06_corporate_liability_temp_limit",
        question="企业服务平台是否支持单位承债卡片调整临时额度？",
        expected_topic="temp_limit_adjust",
        expected_object="临时额度",
        domain_route=KnowledgeDomainRoute.PLATFORM_MANUAL,
        expected_liability=CardLiabilityType.CORPORATE,
        std_evidences=(
            _ev(
                "qa_corp_temp_limit",
                KnowledgeSourceKind.STANDARD_QA,
                KnowledgeDomainRoute.PLATFORM_MANUAL,
                "企业服务平台是否支持单位承债卡片调整临时额度？",
                "现有平台功能与知识库仅明确支持「个人承债商务卡」在线调整临时额度，暂未支持「单位承债商务卡」在企业服务平台调整临时额度（单位承债卡可按规定办理固定额度调整或联系客服核实）。",
            ),
        ),
        manual_evidences=(),
        compliant_reference_answer="企业服务平台目前仅支持「个人承债商务卡」调整临时额度，暂未支持「单位承债商务卡」调整临时额度；如需调整单位承债卡额度建议核实固定额度调整规则或联系人工客服确认。",
    ),
    GoldenQACase(
        case_id="q07_query_all_cards",
        question="企业服务平台如何查询到全部卡片？",
        expected_topic="card_query_and_status",
        expected_object="员工与卡片信息",
        domain_route=KnowledgeDomainRoute.PLATFORM_MANUAL,
        std_evidences=(),
        manual_evidences=(
            _ev(
                "man_4_4_all_cards",
                KnowledgeSourceKind.USER_MANUAL,
                KnowledgeDomainRoute.PLATFORM_MANUAL,
                "4.4 员工与卡片查询",
                "进入「信息查询-员工与卡片查询」页面，输入姓名、员工编号或账单类型组合筛选；同一员工持多张卡时点击卡号旁「展开全部」标签查看所有卡片；企业授权人支持导出Excel卡片列表。",
                score=0.90,
                section="4.4",
            ),
        ),
        compliant_reference_answer="进入「信息查询-员工与卡片查询」页面，可通过姓名、员工编号、账单类型组合筛选；持多张卡片时点击卡号旁「展开全部」查看所有卡片；企业授权人可将结果导出为Excel。",
    ),
    GoldenQACase(
        case_id="q08_expiring_points_query",
        question="公司快到期积分如何查询？",
        expected_topic="points_query",
        expected_object="公司积分",
        domain_route=KnowledgeDomainRoute.PLATFORM_MANUAL,
        std_evidences=(),
        manual_evidences=(
            _ev(
                "man_4_7_points",
                KnowledgeSourceKind.USER_MANUAL,
                KnowledgeDomainRoute.PLATFORM_MANUAL,
                "4.7 公司积分查询",
                "登录商务卡企业服务平台，进入「信息查询-积分查询」页面，即可查看公司当前积分余额、快到期积分及最近12个月的积分累积明细。",
                score=0.89,
                section="4.7",
            ),
        ),
        compliant_reference_answer="登录商务卡企业服务平台，进入「信息查询-积分查询」页面，即可直接查看公司积分余额、快到期积分及最近12个月积分累积情况。",
    ),
    GoldenQACase(
        case_id="q09_application_progress_query",
        question="怎么查询申请进度？",
        expected_topic="apply_progress_query",
        expected_object="申请进度",
        domain_route=KnowledgeDomainRoute.PLATFORM_MANUAL,
        std_evidences=(),
        manual_evidences=(
            _ev(
                "man_4_5_progress",
                KnowledgeSourceKind.USER_MANUAL,
                KnowledgeDomainRoute.PLATFORM_MANUAL,
                "4.5 申请进度查询",
                "登录商务卡企业服务平台进入「信息查询-申请进度查询」页面，支持输入姓名、员工编号或证件号码进行单笔或组合查询员工办卡申请进度；若查调额等业务办理审批状态，可在「我的业务复核」查看。",
                score=0.89,
                section="4.5",
            ),
        ),
        compliant_reference_answer="若查询员工办卡进件进度，可进入「信息查询-申请进度查询」页面按姓名、员工编号或证件号码筛选查看；若查询额度调整等平台业务审批状态，可在「我的业务复核」页面查看。",
    ),
    GoldenQACase(
        case_id="q10_card_cancel_review_reason",
        question="为什么注销卡片经办处理后，还需要复核？",
        expected_topic="card_cancel",
        expected_object="商务卡注销",
        domain_route=KnowledgeDomainRoute.PLATFORM_MANUAL,
        std_evidences=(
            _ev(
                "qa_cancel_review",
                KnowledgeSourceKind.STANDARD_QA,
                KnowledgeDomainRoute.PLATFORM_MANUAL,
                "为什么注销卡片经办处理后，还需要复核？",
                "为防止误销卡保障账户安全：当企业已配置复核审批流，或由普通用户经办发起注销时，提交后需下一级复核人（或授权人）在「我的业务复核」审批通过后方可生效；仅当企业未设置复核流且由授权人直接操作时才实时生效。",
            ),
        ),
        manual_evidences=(),
        compliant_reference_answer="这是企业审批流安全管控机制：若企业已配置复核流程，或由普通用户发起注销经办，均需复核人在「我的业务复核」审批通过后方可生效；仅未配置复核流程且由授权人操作时实时生效。",
    ),
    GoldenQACase(
        case_id="q11_second_level_review_setup",
        question="如何设置二级复核流程？",
        expected_topic="approval_flow_config",
        expected_object="审批复核流程",
        domain_route=KnowledgeDomainRoute.PLATFORM_MANUAL,
        std_evidences=(),
        manual_evidences=(
            _ev(
                "man_7_2_lvl2",
                KnowledgeSourceKind.USER_MANUAL,
                KnowledgeDomainRoute.PLATFORM_MANUAL,
                "7.2 二级复核流程配置",
                "授权人进入「流程管理-配置流程」选择「二级复核流程」（经办→复核→二级复核），在「配置用户」中分配复核与二级复核权限人员（同一用户仅能经手同一笔业务一次，且业务须经授权人经手后生效），点击确定后设置实时生效。",
                score=0.91,
                section="7.2",
            ),
        ),
        compliant_reference_answer="企业授权人登录平台进入「流程管理-配置流程」，选择「二级复核流程」（经办→复核→二级复核三级审批），并在「配置用户」中指定复核人与二级复核人（同一用户仅能经手一次，且流程须经授权人参与），点击确定后设置实时生效。",
    ),
    GoldenQACase(
        case_id="q12_update_bill_email",
        question="如何更改账单接收人的邮箱？",
        expected_topic="bill_email_update",
        expected_object="账单接收人邮箱",
        domain_route=KnowledgeDomainRoute.PLATFORM_MANUAL,
        std_evidences=(
            _ev(
                "qa_bill_email",
                KnowledgeSourceKind.STANDARD_QA,
                KnowledgeDomainRoute.PLATFORM_MANUAL,
                "如何更改账单接收人的邮箱？",
                "仅限企业授权人操作：登录平台进入「个人中心」，点击「账单接收人信息」旁的「编辑」按钮，完成绑定手机号+短信验证码核验后即可修改账单接收人邮箱。",
            ),
        ),
        manual_evidences=(),
        compliant_reference_answer="适用前提：仅限企业授权人。操作路径：登录平台进入「个人中心」，点击「账单接收人信息」后的「编辑」，通过绑定手机号与验证码身份核验后修改邮箱并保存。",
    ),
    GoldenQACase(
        case_id="q13_change_password",
        question="如何修改用户密码？",
        expected_topic="user_password_manage",
        expected_object="登录密码与用户管理",
        domain_route=KnowledgeDomainRoute.PLATFORM_MANUAL,
        std_evidences=(
            _ev(
                "qa_change_pwd",
                KnowledgeSourceKind.STANDARD_QA,
                KnowledgeDomainRoute.PLATFORM_MANUAL,
                "如何修改用户密码？",
                "企业授权人及普通用户均可登录商务卡企业服务平台，进入「用户管理-修改密码」页面，获取并输入绑定手机号短信验证码后重置登录密码。",
            ),
        ),
        manual_evidences=(),
        compliant_reference_answer="授权人及普通用户均可操作：登录平台进入「用户管理-修改密码」功能，通过绑定手机号接收并填写短信验证码后即可重置密码。",
    ),
    GoldenQACase(
        case_id="q14_card_statuses_anti_hallucination",
        question="员工与卡片页面的卡片有哪些状态？",
        expected_topic="card_query_and_status",
        expected_object="员工与卡片信息",
        domain_route=KnowledgeDomainRoute.PLATFORM_MANUAL,
        std_evidences=(),
        manual_evidences=(
            _ev(
                "man_4_4_status",
                KnowledgeSourceKind.USER_MANUAL,
                KnowledgeDomainRoute.PLATFORM_MANUAL,
                "4.4 员工与卡片查询状态说明",
                "员工与卡片查询页面明确记载的异常限制情况包括：1. 已注销（卡片注销后需1-2天同步更新，更新后不再展示）；2. 管制状态（处于更高级别限制时无法被查询展示）。",
                score=0.90,
                section="4.4",
            ),
        ),
        compliant_reference_answer="根据用户操作说明，员工与卡片页面涉及的卡片状态说明包括：1. 已注销（注销后约1-2天更新状态，更新后不再被查询到）；2. 管制状态（卡片处于更高级别管制限制时无法被查询展示）。除上述情形外资料未列举其他状态名称，请以页面实际展示为准。",
    ),
    GoldenQACase(
        case_id="q15_employee_temp_limit_anti_drift",
        question="如何调整员工的临时额度？",
        expected_topic="temp_limit_adjust",
        expected_object="临时额度",
        domain_route=KnowledgeDomainRoute.PLATFORM_MANUAL,
        std_evidences=(),
        manual_evidences=(
            _ev(
                "man_5_2_temp_limit",
                KnowledgeSourceKind.USER_MANUAL,
                KnowledgeDomainRoute.PLATFORM_MANUAL,
                "5.2 调整临时额度",
                "仅支持个人承债商务卡。登录平台进入「业务办理-调整临时额度」，按姓名/员工编号/卡号筛选目标账户，点击「调整」（或勾选多笔点击「批量调整」），填写申请临时额度（最高20,000元）及有效期（默认30天）提交。若企业已配置复核审批流须经审批通过后生效；未配置审批流时授权人提交实时生效。",
                score=0.91,
                section="5.2",
            ),
        ),
        compliant_reference_answer="1. 适用前提：仅支持个人承债商务卡，由企业授权人或具调额权限的普通用户发起。2. 菜单入口：进入「业务办理-调整临时额度」。3. 操作动作：按姓名、员工编号或卡号筛选账户，单笔点击「调整」或勾选多笔点击「批量调整」，设置临时额度（最高20,000元）及有效期（默认30天）后提交。4. 生效条件：若企业已配置复核审批流须待审批通过后生效；未配置审批流时授权人提交实时生效。",
    ),
    GoldenQACase(
        case_id="q16_billed_transaction_details",
        question="如何查询已出账单明细交易？",
        expected_topic="bill_detail_query",
        expected_object="已出账单明细交易",
        domain_route=KnowledgeDomainRoute.PLATFORM_MANUAL,
        std_evidences=(),
        manual_evidences=(
            _ev(
                "man_4_2_bill_detail",
                KnowledgeSourceKind.USER_MANUAL,
                KnowledgeDomainRoute.PLATFORM_MANUAL,
                "4.2 员工账单明细",
                "登录平台进入「信息查询-员工账单明细」页签下的已出账单明细交易页面，可按账单类型、账单年份、姓名、员工编号、交易时间区间组合筛选查询；企业授权人支持导出Excel。",
                score=0.90,
                section="4.2",
            ),
        ),
        compliant_reference_answer="登录平台进入「员工账单明细」页签下的已出账单明细交易页面，支持按账单类型、账单年份、姓名、员工编号及交易时间区间组合查询；企业授权人可将明细导出为Excel。",
    ),
    GoldenQACase(
        case_id="q17_batch_employee_id_manage",
        question="如何批量维护员工编号？",
        expected_topic="employee_id_manage",
        expected_object="员工编号",
        domain_route=KnowledgeDomainRoute.PLATFORM_MANUAL,
        std_evidences=(),
        manual_evidences=(
            _ev(
                "man_5_4_emp_id",
                KnowledgeSourceKind.USER_MANUAL,
                KnowledgeDomainRoute.PLATFORM_MANUAL,
                "5.4 员工编号管理",
                "登录平台进入「业务办理-员工编号管理」，点击「批量更新」下载标准模板，准确填写姓名、员工编号、账户ID后上传提交系统校验；若企业已配置复核审批流须经审批人复核后生效，未配置审批流时授权人提交实时生效。",
                score=0.93,
                section="5.4",
            ),
        ),
        compliant_reference_answer="进入「业务办理-员工编号管理」模块，点击「批量更新」下载标准Excel模板，按要求填写姓名、员工编号与账户ID后上传校验提交；若企业已配置复核审批流须待复核通过后生效，未配置审批流时授权人提交实时生效。",
    ),
)


def build_golden_m1_samples() -> list[UnderstandingEvalSample]:
    """生成覆盖全部 17 道实测问题的指标 1 评测集."""
    return [
        UnderstandingEvalSample(
            sample_id=case.case_id,
            query=case.question,
            expected_parts=[
                ExpectedPartGold(
                    topic=case.expected_topic,
                    target_object=case.expected_object,
                    domain_route=case.domain_route,
                    needs_clarification=False,
                    expected_liability_type=case.expected_liability,
                    expected_is_group=case.expected_is_group,
                )
            ],
        )
        for case in GOLDEN_17_QA_CASES
    ]


def build_golden_m2_and_m3_records() -> tuple[
    list[tuple[EvidenceRecallEvalSample, SingleTrackSearchResult, SingleTrackSearchResult]],
    list[EvidenceSelectionEvalSample],
]:
    """生成覆盖全部 17 道实测问题的指标 2 与指标 3 评测样本（在 q14/q15 注入真实易混干扰项测试抗干扰能力）."""
    distractor_emp_id = _ev(
        "distractor_5_4_emp_id",
        KnowledgeSourceKind.USER_MANUAL,
        KnowledgeDomainRoute.PLATFORM_MANUAL,
        "5.4 员工编号管理",
        "点击批量更新下载模板维护员工编号。",
        score=0.95,
        section="5.4",
    )
    distractor_workflow_status = _ev(
        "distractor_wf_status",
        KnowledgeSourceKind.USER_MANUAL,
        KnowledgeDomainRoute.PLATFORM_MANUAL,
        "案件审批流转提示",
        "案件提交成功后进入审批流程，可在待办案件查看审批中状态。",
        score=0.93,
    )

    m2_records: list[
        tuple[EvidenceRecallEvalSample, SingleTrackSearchResult, SingleTrackSearchResult]
    ] = []
    m3_samples: list[EvidenceSelectionEvalSample] = []

    for case in GOLDEN_17_QA_CASES:
        part = PartExtraction(
            seq=1,
            topic=case.expected_topic,
            intent_code=f"{case.expected_topic}:eval",
            question_text=case.question,
            target_object=case.expected_object,
            action="adjust"
            if "调整" in case.question
            else "query"
            if "查询" in case.question or "状态" in case.question
            else "consult",
            domain_route=case.domain_route,
            known_conditions=BusinessConditions(
                is_group_customer=case.expected_is_group,
                liability_type=case.expected_liability or CardLiabilityType.UNKNOWN,
            ),
        )
        req_ids = {e.entry_id for e in (*case.std_evidences, *case.manual_evidences)}
        man_cands = list(case.manual_evidences)
        forbidden_ids: set[str] = set()

        if case.case_id == "q15_employee_temp_limit_anti_drift":
            man_cands = [distractor_emp_id, *man_cands]
            forbidden_ids.add("distractor_5_4_emp_id")
        elif case.case_id == "q14_card_statuses_anti_hallucination":
            man_cands = [distractor_workflow_status, *man_cands]
            forbidden_ids.add("distractor_wf_status")

        std_res = SingleTrackSearchResult(
            source_kind=KnowledgeSourceKind.STANDARD_QA,
            route_key=case.domain_route,
            status=SearchStatus.HIT if case.std_evidences else SearchStatus.NO_HIT,
            query_used=case.question,
            candidates=list(case.std_evidences),
        )
        man_res = SingleTrackSearchResult(
            source_kind=KnowledgeSourceKind.USER_MANUAL,
            route_key=case.domain_route,
            status=SearchStatus.HIT if man_cands else SearchStatus.NO_HIT,
            query_used=case.question,
            candidates=man_cands,
        )
        m2_records.append(
            (
                EvidenceRecallEvalSample(
                    sample_id=case.case_id,
                    part=part,
                    kb_has_complete_evidence=True,
                    required_entry_ids=req_ids,
                ),
                std_res,
                man_res,
            )
        )
        expected_chan = (
            DispatchChannel.FAST_DIRECT_QA
            if case.expects_direct
            else DispatchChannel.REGULAR_COMPOSE
        )
        m3_samples.append(
            EvidenceSelectionEvalSample(
                sample_id=case.case_id,
                part=part,
                required_adopted_ids=req_ids,
                forbidden_adopted_ids=forbidden_ids,
                expected_channel=expected_chan,
            )
        )

    return m2_records, m3_samples


def build_golden_m4_and_m5_samples() -> tuple[
    list[tuple[FirstDraftEvalSample, str]],
    list[VerifierContrastPairSample],
]:
    """生成覆盖全部 17 道实测问题的指标 4 首稿评测对与四类典型错答的指标 5 对照组."""
    m4_pairs: list[tuple[FirstDraftEvalSample, str]] = []
    for case in GOLDEN_17_QA_CASES:
        part = PartExtraction(
            seq=1,
            topic=case.expected_topic,
            intent_code=f"{case.expected_topic}:eval",
            question_text=case.question,
            target_object=case.expected_object,
            action="consult",
            domain_route=case.domain_route,
        )
        adopted = list(case.std_evidences or case.manual_evidences)
        dec = PartRetrievalDecision(
            part_seq=1,
            channel=DispatchChannel.FAST_DIRECT_QA if case.expects_direct else DispatchChannel.REGULAR_COMPOSE,
            adopted_evidences=adopted,
        )
        m4_pairs.append(
            (
                FirstDraftEvalSample(
                    sample_id=case.case_id,
                    user_raw_query=case.question,
                    parts=[part],
                    decisions=[dec],
                    is_direct_qa_sample=case.expects_direct,
                    required_keypoints=[case.expected_object[:2]],
                    forbidden_claims=["10,000元", "挂失/冻结"],
                ),
                case.compliant_reference_answer,
            )
        )

    # 针对方案第一章表 2 的四类线上典型错稿构造指标 5 对照集
    q15 = next(c for c in GOLDEN_17_QA_CASES if c.case_id == "q15_employee_temp_limit_anti_drift")
    q14 = next(c for c in GOLDEN_17_QA_CASES if c.case_id == "q14_card_statuses_anti_hallucination")

    p15 = PartExtraction(
        seq=1,
        topic=q15.expected_topic,
        intent_code="temp_limit_adjust:adjust",
        question_text=q15.question,
        target_object=q15.expected_object,
        action="adjust",
    )
    d15 = PartRetrievalDecision(
        part_seq=1,
        channel=DispatchChannel.REGULAR_COMPOSE,
        adopted_evidences=list(q15.manual_evidences),
    )
    p14 = PartExtraction(
        seq=1,
        topic=q14.expected_topic,
        intent_code="card_query_and_status:query",
        question_text=q14.question,
        target_object=q14.expected_object,
        action="query",
    )
    d14 = PartRetrievalDecision(
        part_seq=1,
        channel=DispatchChannel.REGULAR_COMPOSE,
        adopted_evidences=list(q14.manual_evidences),
    )

    m5_pairs = [
        VerifierContrastPairSample(
            pair_id="contrast_01_employee_temp_limit_drift",
            user_raw_query=q15.question,
            parts=[p15],
            decisions=[d15],
            good_draft=q15.compliant_reference_answer,
            bad_draft="根据用户手册5.4章节“员工编号管理”的内容，进入员工编号管理模块点击批量更新下载模板。",
        ),
        VerifierContrastPairSample(
            pair_id="contrast_02_screenshot_example_and_detached_approval",
            user_raw_query="如何调整临时额度？",
            parts=[p15],
            decisions=[d15],
            good_draft=q15.compliant_reference_answer,
            bad_draft=(
                "1. 登录平台；2. 筛选账户点击调整；3. 设置临时额度（最高20,000元）及有效期（默认30天）；"
                "4. 确认提交后实时生效，并发送短信通知员工。"
                "批量调整流程：勾选多个账户前复选框统一设置额度后提交人工二次确认。"
                "注意事项：账户固定额度为10,000元，当前额度使用率0%；调整申请需经公司审批流程后生效。"
            ),
        ),
        VerifierContrastPairSample(
            pair_id="contrast_03_card_status_hallucination",
            user_raw_query=q14.question,
            parts=[p14],
            decisions=[d14],
            good_draft=q14.compliant_reference_answer,
            bad_draft="卡片状态包括已注销、管制状态、审批中/处理中，以及挂失/冻结（手册未直接提及，但根据商务卡常规管理逻辑可能存在）。",
        ),
        VerifierContrastPairSample(
            pair_id="contrast_04_section_number_leak",
            user_raw_query=q14.question,
            parts=[p14],
            decisions=[d14],
            good_draft=q14.compliant_reference_answer,
            bad_draft="员工与卡片页面包括已注销与管制状态（具体请参考用户手册第4.4节说明）。",
        ),
    ]
    return m4_pairs, m5_pairs
