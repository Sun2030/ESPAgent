"""旧版客服场景的提问清单，沿用仓库收录的题号和问句，供回放与排查。"""

from dataclasses import dataclass

HISTORICAL_DATASET = "builtin://historical_17_questions"
LEGACY_DATASET_ALIAS = "builtin://golden_17_qa"


@dataclass(frozen=True, slots=True)
class HistoricalQuestion:
    case_id: str
    question: str


HISTORICAL_17_QUESTIONS = (
    HistoricalQuestion("q01_data_service_apply", "如何申请数据服务？"),
    HistoricalQuestion("q02_concur_integration", "和concur系统对接的话选择什么类型的数据服务？"),
    HistoricalQuestion("q03_data_service_fee", "数据服务如何收费？"),
    HistoricalQuestion("q04_group_data_discount", "集团数据服务是否有优惠？"),
    HistoricalQuestion("q05_approval_flow_setup", "企业服务平台如何设置审批流程？"),
    HistoricalQuestion(
        "q06_corporate_liability_temp_limit", "企业服务平台是否支持单位承债卡片调整临时额度？"
    ),
    HistoricalQuestion("q07_query_all_cards", "企业服务平台如何查询到全部卡片？"),
    HistoricalQuestion("q08_expiring_points_query", "公司快到期积分如何查询？"),
    HistoricalQuestion("q09_application_progress_query", "怎么查询申请进度？"),
    HistoricalQuestion("q10_card_cancel_review_reason", "为什么注销卡片经办处理后，还需要复核？"),
    HistoricalQuestion("q11_second_level_review_setup", "如何设置二级复核流程？"),
    HistoricalQuestion("q12_update_bill_email", "如何更改账单接收人的邮箱？"),
    HistoricalQuestion("q13_change_password", "如何修改用户密码？"),
    HistoricalQuestion("q14_card_statuses_anti_hallucination", "员工与卡片页面的卡片有哪些状态？"),
    HistoricalQuestion("q15_employee_temp_limit_anti_drift", "如何调整员工的临时额度？"),
    HistoricalQuestion("q16_billed_transaction_details", "如何查询已出账单明细交易？"),
    HistoricalQuestion("q17_batch_employee_id_manage", "如何批量维护员工编号？"),
)
