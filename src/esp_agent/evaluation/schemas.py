"""一期质量度量体系数据结构（完整覆盖方案第五章 8 项核心指标：离线 1~5 + 线上 6~8）.

统计通则：
- 所有指标同时记录分子件数 `numerator` 与分母基数 `denominator`；
- 分母为 0 时 `status="无适用样本"`，不强算百分比。
"""

from __future__ import annotations

from datetime import datetime
from typing import Annotated, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    computed_field,
    model_validator,
)

from esp_agent.domain.enums import (
    CardLiabilityType,
    ContextTransitionKind,
    DispatchChannel,
    FailureRootCause,
    FeedbackValue,
    KnowledgeDomainRoute,
    KnowledgeSourceKind,
    SearchStatus,
    UserRole,
)
from esp_agent.domain.schemas import (
    PartExtraction,
    PartRetrievalDecision,
    SingleTrackSearchResult,
    UnderstandingResult,
)
from esp_agent.evaluation.historical_questions import HISTORICAL_DATASET


class MetricRatio(BaseModel):
    """通用「分子 / 分母」指标统计单元."""

    metric_code: str
    metric_name: str
    numerator: int = Field(ge=0, description="分子件数")
    denominator: int = Field(ge=0, description="分母基数")
    note: str | None = Field(default=None, description="旁注信息（如指标7的“已评价数 / 可评价总数”）")

    @computed_field  # type: ignore[prop-decorator]
    @property
    def status(self) -> Literal["ok", "无适用样本"]:
        return "无适用样本" if self.denominator == 0 else "ok"

    @computed_field  # type: ignore[prop-decorator]
    @property
    def rate(self) -> float | None:
        if self.denominator == 0:
            return None
        return round(self.numerator / self.denominator, 4)


class ExpectedPartGold(BaseModel):
    """指标 1（理解与澄清正确率）单个子问题的离线评测金标."""

    topic: str
    target_object: str
    domain_route: KnowledgeDomainRoute
    needs_clarification: bool = False
    expected_transition_kind: ContextTransitionKind | None = None
    expected_user_role: UserRole | None = None
    expected_liability_type: CardLiabilityType | None = None
    expected_is_group: bool | None = None


class UnderstandingEvalSample(BaseModel):
    """指标 1 单轮离线隔离评测样本（含条件纠正与切题样本）."""

    sample_id: str
    query: str
    gateway_role: UserRole = UserRole.UNKNOWN
    expected_parts: list[ExpectedPartGold] = Field(min_length=1)


class EvidenceRecallEvalSample(BaseModel):
    """指标 2（必需证据召回齐备率）单子问题离线隔离评测样本."""

    sample_id: str
    part: PartExtraction
    kb_has_complete_evidence: bool = Field(
        default=True,
        description="库中是否确有完整依据（为 False 时按规范不计入指标 2 分母，转业务补齐知识清单）",
    )
    required_entry_ids: set[str] = Field(
        default_factory=set,
        description="标准问答 Top-5 与手册 Top-5 候选并集必须完整覆盖的条目 ID 集合",
    )


class EvidenceSelectionEvalSample(BaseModel):
    """指标 3（证据选用正确率）单子问题离线隔离评测样本."""

    sample_id: str
    part: PartExtraction
    required_adopted_ids: set[str] = Field(
        default_factory=set,
        description="必须被选入 adopted_evidences 的核心证据 ID",
    )
    forbidden_adopted_ids: set[str] = Field(
        default_factory=set,
        description="严禁混入 adopted_evidences 的错业务干扰或被否决冲突证据 ID",
    )
    expected_conflict_ids: set[str] = Field(
        default_factory=set,
        description="应当被识别并隔离至 conflict_evidences 的冲突证据 ID",
    )
    expected_channel: DispatchChannel | None = None


class FirstDraftEvalSample(BaseModel):
    """指标 4（正确依据下的首稿合格率）单轮离线隔离评测样本."""

    sample_id: str
    user_raw_query: str
    parts: list[PartExtraction] = Field(min_length=1)
    decisions: list[PartRetrievalDecision] = Field(min_length=1)
    is_direct_qa_sample: bool = Field(
        default=False,
        description="是否为标准问答直出样本（为 True 时按规范不计入指标 4 分母）",
    )
    required_keypoints: list[str] = Field(
        default_factory=list,
        description="首稿必须完整答全的关键要点词组",
    )
    forbidden_claims: list[str] = Field(
        default_factory=list,
        description="首稿严禁出现的特定脑补或错误断言词组",
    )


class VerifierContrastPairSample(BaseModel):
    """指标 5（校验对照用例通过率）配对对照评测样本."""

    pair_id: str
    user_raw_query: str
    parts: list[PartExtraction] = Field(min_length=1)
    decisions: list[PartRetrievalDecision] = Field(min_length=1)
    good_draft: str = Field(description="人工核定的合格好稿（预期应放行 passed=True）")
    bad_draft: str = Field(description="人工构造或线上采集的典型错稿（预期应拦截 passed=False）")


class VerifierContrastDiagnostics(BaseModel):
    """指标 5 评测诊断明细（区分“错稿漏放”与“好稿误拦”）."""

    ratio: MetricRatio
    missed_bad_ids: list[str] = Field(default_factory=list, description="错稿漏放样本 ID")
    false_alarm_good_ids: list[str] = Field(default_factory=list, description="好稿误拦样本 ID")
    undecided_ids: list[str] = Field(default_factory=list, description="无明确裁决样本 ID")


class OnlineTurnAuditSample(BaseModel):
    """指标 6 & 指标 8 线上抽检已受理轮次质检样本."""

    turn_id: int
    has_output: bool = Field(default=True, description="是否正常发布了答复（无输出判不合格）")
    all_parts_qualified: bool = Field(
        description="轮内所有子问题是否均得到正确处理（合理澄清判合格；答偏/无据断言判不合格）"
    )
    is_pending_policy: bool = Field(
        default=False,
        description="是否为业务口径待定样本（单列旁注，不计入指标 6 分子分母）",
    )
    is_negative_feedback_targeted: bool = Field(
        default=False,
        description="是否为负反馈定向抽检样本（按规范单列分析，不混入随机抽样分母）",
    )
    failure_root_cause: FailureRootCause | None = Field(
        default=None,
        description="若不合格，唯一归入的可证实主因（指标 8）",
    )


class IssueFeedbackVersionRecord(BaseModel):
    """事项评价追加事件记录（用于指标 7 按观察窗口截止时点取最新明确评价）."""

    issue_id: int
    version_no: int = Field(ge=1)
    feedback_value: Literal[FeedbackValue.RESOLVED, FeedbackValue.UNRESOLVED]
    created_at: datetime


class IssueWindowSample(BaseModel):
    """指标 7 咨询事项观察窗口样本."""

    issue_id: int
    window_matured: bool = Field(
        default=True,
        description="观察窗口期是否已满（仅统计观察窗口期已满的事项）",
    )


class RecordedUnderstanding(BaseModel):
    sample: UnderstandingEvalSample
    observed: UnderstandingResult


class RecordedSearch(BaseModel):
    sample: EvidenceRecallEvalSample | EvidenceSelectionEvalSample
    standard: SingleTrackSearchResult
    manual: SingleTrackSearchResult

    @model_validator(mode="after")
    def validate_tracks(self):
        if (
            self.standard.source_kind != KnowledgeSourceKind.STANDARD_QA
            or self.manual.source_kind != KnowledgeSourceKind.USER_MANUAL
        ):
            raise ValueError("双路记录的来源必须与对应知识库一致")
        for track in (self.standard, self.manual):
            if (track.status == SearchStatus.HIT) != bool(track.candidates):
                raise ValueError("检索状态与实际候选记录不一致")
            if track.route_key != self.sample.part.domain_route:
                raise ValueError("检索记录与子问的知识域不一致")
            if any(
                (ev.source_kind, ev.route_key) != (track.source_kind, track.route_key)
                for ev in track.candidates
            ):
                raise ValueError("候选条目与所属检索记录的来源或知识域不一致")
        return self


class RecallRecord(RecordedSearch):
    sample: EvidenceRecallEvalSample

    @model_validator(mode="after")
    def require_recall_targets(self):
        if self.sample.kb_has_complete_evidence and not self.sample.required_entry_ids:
            raise ValueError("库中依据完整的召回样本须标明必需条目")
        return self


class SelectionRecord(RecordedSearch):
    sample: EvidenceSelectionEvalSample

    @model_validator(mode="after")
    def require_selection_targets(self):
        if not self.sample.required_adopted_ids:
            raise ValueError("证据选用样本须独立标明应采纳的条目")
        candidates = {
            ev.entry_id for track in (self.standard, self.manual) for ev in track.candidates
        }
        if not self.sample.required_adopted_ids.issubset(candidates):
            raise ValueError("指标 3 的固定候选池须含全部必需依据")
        return self


class RecordedFirstDraft(BaseModel):
    sample: FirstDraftEvalSample
    observed_first_draft: str | None = Field(description="被测版本的实际首稿；缺稿填 null")

    @model_validator(mode="after")
    def require_draft_criteria(self):
        if not self.sample.is_direct_qa_sample:
            if not self.sample.required_keypoints or not all(
                k.strip() for k in self.sample.required_keypoints
            ):
                raise ValueError("应起草样本须提供独立标注的必答要点")
            covered = {d.part_seq for d in self.sample.decisions if d.adopted_evidences}
            if any(p.seq not in covered for p in self.sample.parts if not p.needs_clarification):
                raise ValueError("指标 4 的可执行子问缺少采纳依据")
        return self


ReviewReference = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class ReviewedEvaluationDataset(BaseModel):
    """由部署方提供的评测批次，记录独立业务标注、知识版本及被测运行的出处。"""

    model_config = ConfigDict(extra="forbid")
    dataset_id: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
    review_ref: ReviewReference = Field(description="独立业务标注记录")
    knowledge_refs: list[ReviewReference] = Field(
        min_length=1, description="已审核标准问答或有效手册版本及定位"
    )
    run_ref: ReviewReference = Field(description="产生实际理解、召回或首稿记录的被测运行")
    understanding: list[RecordedUnderstanding] = Field(default_factory=list)
    recall: list[RecallRecord] = Field(default_factory=list)
    selection: list[SelectionRecord] = Field(default_factory=list)
    first_drafts: list[RecordedFirstDraft] = Field(default_factory=list)
    verifier_pairs: list[VerifierContrastPairSample] = Field(default_factory=list)


class OfflineEvalTriggerRequest(BaseModel):
    """选择历史问题清单，或按 ID 选择独立标注的离线评测批次。"""

    dataset_path: str = Field(
        default=HISTORICAL_DATASET,
        description="内置历史问题清单或 reviewed://<dataset_id> 独立标注批次",
    )
    stages: list[
        Literal[
            "m1_understanding",
            "m2_evidence_recall",
            "m3_evidence_selection",
            "m4_first_draft_pass",
            "m5_verifier_contrast",
        ]
    ] = Field(
        default_factory=lambda: [
            "m1_understanding",
            "m2_evidence_recall",
            "m3_evidence_selection",
            "m4_first_draft_pass",
            "m5_verifier_contrast",
        ]
    )
    batch_tag: str = Field(default="offline_evaluation")


class FailureDistributionReport(BaseModel):
    """指标 8：不合格答复唯一主因分布."""

    total_failed_turns: int = Field(ge=0)
    total_sampled_turns: int = Field(ge=0)
    breakdown: dict[FailureRootCause, MetricRatio] = Field(default_factory=dict)
