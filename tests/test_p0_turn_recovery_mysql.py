"""Transactional acceptance tests. Set ESP_TEST_TDSQL_DSN to a dedicated MySQL-compatible test database."""

import asyncio
import os
from uuid import uuid4

import httpx
import pytest
from sqlalchemy import event, text

from esp_agent.agents.orchestrator import CustomerServiceOrchestrator
from esp_agent.config import Settings
from esp_agent.db.models import BaseORM
from esp_agent.domain.enums import KnowledgeSourceKind, SearchStatus
from esp_agent.domain.schemas import EvidenceRef, SingleTrackSearchResult
from esp_agent.main import create_esp_app
from esp_agent.rag.dual_retriever import DualTrackRetriever

pytestmark = pytest.mark.skipif(
    not os.getenv("ESP_TEST_TDSQL_DSN"), reason="requires isolated TDSQL test database"
)


class CountingKB:
    def __init__(self):
        self.calls = 0
        self.hits = True

    async def search_single_track(self, *, query, source_kind, route_key, top_k):
        self.calls += 1
        refs = []
        if self.hits and source_kind == KnowledgeSourceKind.STANDARD_QA:
            refs = [
                EvidenceRef(
                    entry_id="p0-limit",
                    version="3",
                    source_kind=source_kind,
                    route_key=route_key,
                    score=0.98,
                    title="如何调整员工的临时额度？",
                    snippet="进入业务办理页面，选择员工卡片调整临时额度。",
                )
            ]
        return SingleTrackSearchResult(
            source_kind=source_kind,
            route_key=route_key,
            query_used=query,
            status=SearchStatus.HIT if refs else SearchStatus.NO_HIT,
            candidates=refs,
        )


@pytest.fixture
async def service():
    settings = Settings(
        db_dsn=os.environ["ESP_TEST_TDSQL_DSN"],
        cs_handoff_guide="",
        app_env="test",
        llm_base_url="http://llm.test",
        llm_api_key="fixture",
        rag_host="http://rag.test",
        rag_open_id="fixture",
        rag_service_id="fixture",
    )
    app = create_esp_app(settings=settings)
    async with app.router.lifespan_context(app):
        c = app.state.container
        async with c.db.engine.begin() as conn:
            await conn.run_sync(BaseORM.metadata.create_all)
        kb = CountingKB()
        agent = CustomerServiceOrchestrator(
            settings=settings,
            agent_factory=None,
            dual_retriever=DualTrackRetriever(kb),
            turn_repo=c.turn_repo,
            issue_repo=c.issue_repo,
            trace_repo=c.trace_repo,
            ops_repo=c.ops_repo,
        )
        c.orchestrator = agent
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as api:
            req = dict(
                user_id="p0-test",
                session_id=uuid4().hex,
                client_request_id=uuid4().hex,
                query="如何调整员工的临时额度？",
            )
            yield api, req, c, kb


async def snapshot(c, req):
    async with c.db.session() as tx:
        return (
            (
                await tx.execute(
                    text("""
            SELECT t.id, t.state, t.worker_token, t.reply_message_id, t.reply_kind,
                (SELECT COUNT(*) FROM t_agent_message m WHERE m.session_id=t.session_id AND m.role='user') AS users,
                (SELECT COUNT(*) FROM t_agent_message m WHERE m.session_id=t.session_id AND m.role='assistant') AS assistants,
                (SELECT COUNT(*) FROM t_agent_issue i WHERE i.session_id=t.session_id) AS issues,
                (SELECT GROUP_CONCAT(CONCAT(p.id,'/',p.issue_id)) FROM t_agent_part p WHERE p.turn_id=t.id) AS binding,
                (SELECT COUNT(*) FROM t_agent_search r JOIN t_agent_part p ON p.id=r.part_id WHERE p.turn_id=t.id) AS searches,
                (SELECT GROUP_CONCAT(p.result_code) FROM t_agent_part p WHERE p.turn_id=t.id) AS results
            FROM t_agent_turn t WHERE t.client_request_id=:rid
        """),
                    {"rid": req["client_request_id"]},
                )
            )
            .mappings()
            .one()
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("legacy_status_only", [False, True])
async def test_retry_after_publication_rollback(service, legacy_status_only):
    api, req, c, kb = service

    def fail_publish(conn, cursor, statement, parameters, context, executemany):
        if (
            statement.lower().startswith("update t_agent_turn set")
            and "reply_message_id" in statement
        ):
            raise RuntimeError("injected failure after assistant insert")

    event.listen(c.db.engine.sync_engine, "before_cursor_execute", fail_publish)
    try:
        assert (await api.post("/agent/chat", json=req)).status_code == 500
    finally:
        event.remove(c.db.engine.sync_engine, "before_cursor_execute", fail_publish)
    failed = await snapshot(c, req)
    assert (failed["users"], failed["assistants"], failed["issues"], failed["searches"]) == (
        1,
        0,
        1,
        2,
    )
    assert failed["state"] == "failed" and kb.calls == 2
    if legacy_status_only:
        async with c.db.transaction() as tx:
            await tx.execute(
                text(
                    "UPDATE t_agent_part SET conditions_json=JSON_REMOVE(conditions_json, "
                    "'$.search_checkpoint','$.part_count','$.topic','$.domain_route') WHERE turn_id=:tid"
                ),
                {"tid": failed["id"]},
            )
            await tx.execute(
                text(
                    "UPDATE t_agent_search SET evidence_refs=JSON_ARRAY() WHERE part_id IN "
                    "(SELECT id FROM t_agent_part WHERE turn_id=:tid)"
                ),
                {"tid": failed["id"]},
            )
    ok = await api.post("/agent/chat", json=req)
    assert ok.status_code == 200, ok.text
    data = ok.json()
    published = await snapshot(c, req)
    assert published["binding"] == failed["binding"] and published["id"] == failed["id"]
    assert (published["users"], published["assistants"], published["issues"]) == (1, 1, 1)
    expected_searches = 4 if legacy_status_only else 2
    assert kb.calls == published["searches"] == expected_searches
    if legacy_status_only:
        async with c.db.session() as tx:
            rounds = (
                await tx.scalars(
                    text(
                        "SELECT round_no FROM t_agent_search r JOIN t_agent_part p "
                        "ON p.id=r.part_id WHERE p.turn_id=:tid ORDER BY round_no"
                    ),
                    {"tid": failed["id"]},
                )
            ).all()
            assert rounds == [1, 1, 2, 2]
    replay = (await api.post("/agent/chat", json=req)).json()
    assert (
        replay["replayed"]
        and replay["answer"] == data["answer"]
        and replay["recommendations"] == data["recommendations"]
    )
    assert (
        await api.post("/agent/chat", json={**req, "query": "如何申请新卡？"})
    ).status_code == 409
    assert await snapshot(c, req) == published and kb.calls == expected_searches


@pytest.mark.asyncio
@pytest.mark.parametrize("stage", ["before_binding", "after_binding"])
async def test_old_worker_cannot_write_after_takeover(service, monkeypatch, stage):
    api, req, c, _kb = service
    orchestrator = c.orchestrator
    owner, method = (
        (orchestrator, "_run_understanding")
        if stage == "before_binding"
        else (orchestrator._retriever, "retrieve_and_adjudicate")
    )
    entered, resume = asyncio.Event(), asyncio.Event()
    original = getattr(owner, method)

    async def hold_first(*args, **kwargs):
        result = await original(*args, **kwargs)
        if not entered.is_set():
            entered.set()
            await asyncio.wait_for(resume.wait(), 10)
        return result

    monkeypatch.setattr(owner, method, hold_first)
    old = asyncio.create_task(api.post("/agent/chat", json=req))
    try:
        await asyncio.wait_for(entered.wait(), 10)
        initial = await snapshot(c, req)
        async with c.db.transaction() as tx:
            await tx.execute(
                text(
                    "UPDATE t_agent_turn SET lease_until=DATE_SUB(UTC_TIMESTAMP(6),INTERVAL 5 SECOND) WHERE id=:tid"
                ),
                {"tid": initial["id"]},
            )
        assert (await api.post("/agent/chat", json=req)).status_code == 200
        published = await snapshot(c, req)
        assert published["worker_token"] != initial["worker_token"]
        if stage == "after_binding":
            assert published["binding"] == initial["binding"]
    finally:
        resume.set()
        response = await asyncio.wait_for(old, 10)
    assert response.status_code == 500
    assert await snapshot(c, req) == published
    assert (
        published["users"],
        published["assistants"],
        published["issues"],
        published["searches"],
        published["results"],
    ) == (1, 1, 1, 2, "direct_qa")


@pytest.mark.asyncio
async def test_empty_handoff_publishes_no_assistant_or_message_frame(service):
    api, req, c, kb = service
    kb.hits = False
    response = await api.post("/agent/chat/stream", json=req)
    assert "event: error" in response.text and "event: message" not in response.text
    failed = await snapshot(c, req)
    assert failed["state"] == "failed" and failed["assistants"] == 0
