"""领域模型、TDSQL 配置强校验与文本净化工具单元测试."""

from __future__ import annotations

import unittest

from pydantic import SecretStr, ValidationError

from esp_agent.config import Settings
from esp_agent.domain.enums import FeedbackScope, FeedbackValue
from esp_agent.domain.schemas import FeedbackSubmitRequest
from esp_agent.utils import (
    SnowflakeGenerator,
    compute_request_hash,
    strip_manual_section_numbers,
    strip_think_tags,
)


class DomainAndUtilsTest(unittest.TestCase):
    """验证一期基础骨架的领域约束与旧版缺陷修复."""

    def test_tdsql_dsn_rejects_sqlite(self) -> None:
        """强制校验持久层严禁使用 SQLite 连接串."""
        with self.assertRaises(ValidationError):
            Settings(
                db_dsn=SecretStr("sqlite+aiosqlite:///./local.db"),
                llm_base_url="http://llm.internal/v1",
                llm_api_key=SecretStr("sk-test"),
                rag_host="http://kplus.internal",
                rag_open_id=SecretStr("oid"),
                rag_service_id="sid",
            )

    def test_tdsql_dsn_accepts_asyncmy(self) -> None:
        """合法的 TDSQL `mysql+asyncmy://` 连接串应通过校验."""
        cfg = Settings(
            db_dsn=SecretStr(
                "mysql+asyncmy://user:pwd@tdsql.internal:6666/esp_agent?charset=utf8mb4"
            ),
            llm_base_url="http://llm.internal/v1",
            llm_api_key=SecretStr("sk-test"),
            rag_host="http://kplus.internal",
            rag_open_id=SecretStr("oid"),
            rag_service_id="sid",
        )
        self.assertEqual(cfg.port, 8080)

    def test_strip_think_tags_and_manual_sections(self) -> None:
        """验证修复后的 `<think>` 清洗正则与手册章节号脱敏逻辑."""
        raw = "<think>\n先分析一下是不是员工编号管理...\n</think>请进入业务办理菜单调整临时额度（操作详情参考手册第5.2节）。"
        no_think = strip_think_tags(raw)
        self.assertNotIn("<think>", no_think)
        self.assertNotIn("员工编号管理", no_think)

        clean_user_text = strip_manual_section_numbers(no_think)
        self.assertNotIn("5.2节", clean_user_text)
        self.assertIn("调整临时额度", clean_user_text)

    def test_snowflake_uniqueness_and_monotonicity(self) -> None:
        """验证应用侧分配 BIGINT UNSIGNED 雪花主键单调递增且无重复."""
        gen = SnowflakeGenerator(datacenter_id=1, worker_id=2)
        ids = [gen.next_id() for _ in range(500)]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(ids, sorted(ids))
        self.assertTrue(all(i > 0 for i in ids))

    def test_request_hash_deterministic(self) -> None:
        """同参数幂等哈希相同，问题内容变化哈希必须不同."""
        h1 = compute_request_hash(
            user_id="u1",
            cornum="9999994363",
            query="如何调整员工的临时额度？",
            source="user_input",
        )
        h2 = compute_request_hash(
            user_id="u1",
            cornum="9999994363",
            query="  如何调整员工的临时额度？ ",
            source="user_input",
        )
        h3 = compute_request_hash(
            user_id="u1",
            cornum="9999994363",
            query="如何批量维护员工编号？",
            source="user_input",
        )
        self.assertEqual(h1, h2)
        self.assertNotEqual(h1, h3)

    def test_dual_layer_feedback_validation(self) -> None:
        """验证双层评价契约：轮次绑定 useful/useless，事项绑定 resolved/unresolved."""
        ok_turn = FeedbackSubmitRequest(
            user_id="u1",
            session_id="s1",
            scope=FeedbackScope.TURN,
            turn_id=1001,
            feedback_value=FeedbackValue.USEFUL,
            idempotency_key="idem-1",
        )
        self.assertEqual(ok_turn.turn_id, 1001)

        with self.assertRaises(ValidationError):
            FeedbackSubmitRequest(
                user_id="u1",
                session_id="s1",
                scope=FeedbackScope.TURN,
                turn_id=1001,
                feedback_value=FeedbackValue.RESOLVED,  # 错误：RESOLVED 仅能绑定 ISSUE
                idempotency_key="idem-2",
            )


if __name__ == "__main__":
    unittest.main()
