"""TDSQL SQLAlchemy 2.0 ORM 表模型定义（2 张存量复用表 + 7 张一期新增表）.

严格对齐 `sql/001_init_tdsql.sql` 与《商务卡智能客服一期改造技术方案》第四章。
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from sqlalchemy import Index, Integer, String, Text, UniqueConstraint
from sqlalchemy.dialects.mysql import BIGINT, DATETIME, JSON, TINYINT
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

UnsignedBigInt = BIGINT(unsigned=True)
UnsignedInt = Integer().with_variant(BIGINT(unsigned=True), "mysql")
DateTime6 = DATETIME(fsp=6)


class BaseORM(DeclarativeBase):
    """TDSQL ORM 声明式基类."""


# ==============================================================================
# 0. 存量复用表（`t_agent_session`、`t_agent_message`）
# ==============================================================================
class AgentSessionORM(BaseORM):
    """会话表（存量复用）."""

    __tablename__ = "t_agent_session"
    __table_args__ = (
        UniqueConstraint("session_key", name="uk_session_key"),
        Index("idx_user_cornum_updated", "user_id", "cornum", "updated_at"),
    )

    id: Mapped[int] = mapped_column(UnsignedBigInt, primary_key=True, autoincrement=False)
    session_key: Mapped[str] = mapped_column(String(64), nullable=False)
    user_id: Mapped[str] = mapped_column(String(64), nullable=False)
    cornum: Mapped[str] = mapped_column(String(64), nullable=False, default="")
    user_role: Mapped[str] = mapped_column(String(32), nullable=False, default="unknown")
    title: Mapped[str] = mapped_column(String(255), nullable=False, default="")
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="active")
    created_at: Mapped[datetime] = mapped_column(DateTime6, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime6, nullable=False)


class AgentMessageORM(BaseORM):
    """消息正文表（受理时写用户原问，校验发布时写助手正式答复）."""

    __tablename__ = "t_agent_message"
    __table_args__ = (Index("idx_session_created", "session_id", "created_at", "id"),)

    id: Mapped[int] = mapped_column(UnsignedBigInt, primary_key=True, autoincrement=False)
    session_id: Mapped[int] = mapped_column(UnsignedBigInt, nullable=False)
    role: Mapped[str] = mapped_column(String(32), nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime6, nullable=False)


# ==============================================================================
# 1. 新增核心对话与检索链路表（4 张）
# ==============================================================================
class AgentIssueORM(BaseORM):
    """咨询事项表 `t_agent_issue`."""

    __tablename__ = "t_agent_issue"
    __table_args__ = (Index("idx_session_updated", "session_id", "updated_at"),)

    id: Mapped[int] = mapped_column(UnsignedBigInt, primary_key=True, autoincrement=False)
    session_id: Mapped[int] = mapped_column(UnsignedBigInt, nullable=False)
    topic: Mapped[str] = mapped_column(String(128), nullable=False, default="")
    lifecycle: Mapped[str] = mapped_column(String(32), nullable=False, default="active")
    context_json: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    rev: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    created_at: Mapped[datetime] = mapped_column(DateTime6, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime6, nullable=False)


class AgentTurnORM(BaseORM):
    """逻辑交互轮次表 `t_agent_turn`."""

    __tablename__ = "t_agent_turn"
    __table_args__ = (
        UniqueConstraint("session_id", "client_request_id", name="uk_session_client_req"),
        UniqueConstraint("user_message_id", name="uk_user_message"),
        UniqueConstraint("reply_message_id", name="uk_reply_message"),
        Index("idx_created_state", "created_at", "state"),
    )

    id: Mapped[int] = mapped_column(UnsignedBigInt, primary_key=True, autoincrement=False)
    session_id: Mapped[int] = mapped_column(UnsignedBigInt, nullable=False)
    client_request_id: Mapped[str] = mapped_column(String(64), nullable=False)
    request_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    user_message_id: Mapped[int] = mapped_column(UnsignedBigInt, nullable=False)
    reply_message_id: Mapped[int | None] = mapped_column(UnsignedBigInt, nullable=True)
    source: Mapped[str] = mapped_column(String(32), nullable=False, default="user_input")
    parent_turn_id: Mapped[int | None] = mapped_column(UnsignedBigInt, nullable=True)
    impression_id: Mapped[int | None] = mapped_column(UnsignedBigInt, nullable=True)
    strategy_id: Mapped[str] = mapped_column(String(64), nullable=False, default="v1_default")
    state: Mapped[str] = mapped_column(String(32), nullable=False, default="accepted")
    reply_kind: Mapped[str | None] = mapped_column(String(32), nullable=True)
    worker_token: Mapped[str | None] = mapped_column(String(64), nullable=True)
    lease_until: Mapped[datetime | None] = mapped_column(DateTime6, nullable=True)
    error_code: Mapped[str | None] = mapped_column(String(64), nullable=True)
    published_at: Mapped[datetime | None] = mapped_column(DateTime6, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime6, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime6, nullable=False)


class AgentPartORM(BaseORM):
    """轮内子问题拆解表 `t_agent_part`."""

    __tablename__ = "t_agent_part"
    __table_args__ = (
        UniqueConstraint("turn_id", "seq", name="uk_turn_seq"),
        Index("idx_issue_turn", "issue_id", "turn_id"),
    )

    id: Mapped[int] = mapped_column(UnsignedBigInt, primary_key=True, autoincrement=False)
    session_id: Mapped[int] = mapped_column(UnsignedBigInt, nullable=False)
    turn_id: Mapped[int] = mapped_column(UnsignedBigInt, nullable=False)
    issue_id: Mapped[int] = mapped_column(UnsignedBigInt, nullable=False)
    seq: Mapped[int] = mapped_column(Integer, nullable=False)
    intent_code: Mapped[str] = mapped_column(String(64), nullable=False, default="")
    question_text: Mapped[str | None] = mapped_column(Text, nullable=True)
    rewrite_text: Mapped[str | None] = mapped_column(Text, nullable=True)
    conditions_json: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    result_code: Mapped[str] = mapped_column(String(32), nullable=False, default="pending")
    created_at: Mapped[datetime] = mapped_column(DateTime6, nullable=False)


class AgentSearchORM(BaseORM):
    """子问题单路检索记录表 `t_agent_search`."""

    __tablename__ = "t_agent_search"
    __table_args__ = (
        UniqueConstraint("part_id", "round_no", "source_kind", name="uk_part_round_source"),
    )

    id: Mapped[int] = mapped_column(UnsignedBigInt, primary_key=True, autoincrement=False)
    part_id: Mapped[int] = mapped_column(UnsignedBigInt, nullable=False)
    round_no: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    source_kind: Mapped[str] = mapped_column(String(32), nullable=False)
    route_key: Mapped[str] = mapped_column(String(64), nullable=False)
    status: Mapped[str] = mapped_column(String(32), nullable=False)
    error_code: Mapped[str | None] = mapped_column(String(64), nullable=True)
    query_override: Mapped[str | None] = mapped_column(Text, nullable=True)
    evidence_refs: Mapped[list[dict[str, Any]]] = mapped_column(JSON, nullable=False, default=list)
    created_at: Mapped[datetime] = mapped_column(DateTime6, nullable=False)


# ==============================================================================
# 2. 新增推荐运营与双层反馈表（3 张）
# ==============================================================================
class AgentCardORM(BaseORM):
    """运营推荐题卡表 `t_agent_card`."""

    __tablename__ = "t_agent_card"
    __table_args__ = (
        Index(
            "idx_status_surface_priority",
            "status",
            "enable_home",
            "enable_followup",
            "priority",
        ),
    )

    id: Mapped[int] = mapped_column(UnsignedBigInt, primary_key=True, autoincrement=False)
    display_question: Mapped[str] = mapped_column(String(255), nullable=False)
    topic: Mapped[str] = mapped_column(String(128), nullable=False)
    aliases_json: Mapped[list[str]] = mapped_column(JSON, nullable=False, default=list)
    conditions_json: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    source_refs_json: Mapped[list[dict[str, Any]]] = mapped_column(
        JSON, nullable=False, default=list
    )
    enable_home: Mapped[bool] = mapped_column(TINYINT(1), nullable=False, default=False)
    enable_followup: Mapped[bool] = mapped_column(TINYINT(1), nullable=False, default=True)
    priority: Mapped[int] = mapped_column(Integer, nullable=False, default=100)
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="candidate")
    rev: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    verification_json: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime6, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime6, nullable=False)


class AgentImpressionORM(BaseORM):
    """推荐项单次下发归因表 `t_agent_impression`."""

    __tablename__ = "t_agent_impression"
    __table_args__ = (
        UniqueConstraint("session_id", "request_token", "position_no", name="uk_session_req_pos"),
        Index("idx_turn_surface", "turn_id", "surface"),
    )

    id: Mapped[int] = mapped_column(UnsignedBigInt, primary_key=True, autoincrement=False)
    session_id: Mapped[int] = mapped_column(UnsignedBigInt, nullable=False)
    turn_id: Mapped[int | None] = mapped_column(UnsignedBigInt, nullable=True)
    surface: Mapped[str] = mapped_column(String(32), nullable=False)
    card_id: Mapped[int | None] = mapped_column(UnsignedBigInt, nullable=True)
    request_token: Mapped[str] = mapped_column(String(64), nullable=False)
    position_no: Mapped[int] = mapped_column(Integer, nullable=False)
    display_text: Mapped[str] = mapped_column(String(255), nullable=False)
    generation_basis_json: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    offered_at: Mapped[datetime] = mapped_column(DateTime6, nullable=False)


class AgentFeedbackORM(BaseORM):
    """双层评价追加事件表 `t_agent_feedback`."""

    __tablename__ = "t_agent_feedback"
    __table_args__ = (
        UniqueConstraint("session_id", "idempotency_key", name="uk_session_idempotency"),
        UniqueConstraint(
            "session_id",
            "scope",
            "target_id",
            "version_no",
            name="uk_session_scope_target_ver",
        ),
        Index("idx_created_scope_val", "created_at", "scope", "feedback_value"),
    )

    id: Mapped[int] = mapped_column(UnsignedBigInt, primary_key=True, autoincrement=False)
    session_id: Mapped[int] = mapped_column(UnsignedBigInt, nullable=False)
    scope: Mapped[str] = mapped_column(String(16), nullable=False)
    target_id: Mapped[int] = mapped_column(UnsignedBigInt, nullable=False)
    turn_id: Mapped[int | None] = mapped_column(UnsignedBigInt, nullable=True)
    issue_id: Mapped[int | None] = mapped_column(UnsignedBigInt, nullable=True)
    feedback_value: Mapped[str] = mapped_column(String(32), nullable=False)
    reason_codes: Mapped[list[str]] = mapped_column(JSON, nullable=False, default=list)
    raw_comment: Mapped[str | None] = mapped_column(Text, nullable=True)
    version_no: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    idempotency_key: Mapped[str] = mapped_column(String(64), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime6, nullable=False)
