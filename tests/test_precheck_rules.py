"""发送前确定性规则预检对照用例单元测试（对应方案指标 5 对照思想）."""

from __future__ import annotations

import unittest

from esp_agent.agents.middlewares.precheck_rules import evaluate_draft_rules


class PrecheckRulesTest(unittest.TestCase):
    """验证实测典型错稿能被确定性规则精准拦截，合格好稿顺利放行."""

    def test_catches_real_world_bad_drafts(self) -> None:
        # 案例 1：问“如何调整员工的临时额度？”却跑偏到员工编号管理并泄露章节号
        drifted_draft = (
            "根据新商务卡服务平台用户手册5.4章节“员工编号管理”的内容，"
            "登录系统后进入「员工编号管理」功能模块，点击「批量更新」下载模板。"
        )
        v1 = evaluate_draft_rules(
            drifted_draft,
            user_raw_query="如何调整员工的临时额度？",
            target_object="临时额度",
        )
        self.assertIn("drifted_to_employee_id_management", v1)
        self.assertIn("leaked_manual_section_number", v1)

        # 案例 2：截图中照抄静态示例数值“固定额度为10,000元，当前额度使用率0%”且无审批前提断言实时生效
        screenshot_bad_draft = (
            "设置临时额度及有效期，确认提交后实时生效。注意事项：账户固定额度为10,000元，当前额度使用率0%。"
        )
        v2 = evaluate_draft_rules(
            screenshot_bad_draft,
            user_raw_query="如何调整临时额度？",
            target_object="临时额度",
        )
        self.assertIn("copied_static_manual_example_value", v2)
        self.assertIn("unconditional_immediate_effect_without_approval_premise", v2)

        # 案例 3：泛化任意手册静态账户额度/使用率示例值（非仅限 10,000/0%）同样拦截
        arbitrary_static_draft = (
            "进入卡片查询页面即可查看，当前可用额度为5,000元，额度使用率为25%。"
        )
        v3 = evaluate_draft_rules(
            arbitrary_static_draft,
            user_raw_query="怎么查看卡片可用额度？",
            target_object="员工与卡片信息",
        )
        self.assertIn("copied_static_manual_example_value", v3)

    def test_passes_compliant_good_draft(self) -> None:
        good_draft = (
            "1. **适用前提**：仅支持个人承债商务卡；企业授权人或已分配临时额度调整权限的普通用户可发起。\n"
            "2. **菜单入口**：登录商务卡企业服务平台，进入「业务办理 - 调整临时额度」页面。\n"
            "3. **具体动作**：通过姓名、员工编号或卡号筛选目标持卡账户，点击「调整」输入申请额度与起止有效期后提交。\n"
            "4. **生效条件**：若企业已配置复核或二级复核审批流程，须待审批人复核通过后生效；若未配置审批流，授权人提交后实时生效。"
        )
        violations = evaluate_draft_rules(
            good_draft,
            user_raw_query="如何调整员工的临时额度？",
            target_object="临时额度",
        )
        self.assertEqual(violations, [])


if __name__ == "__main__":
    unittest.main()
