"""历史问题与独立业务评测的输入契约。此处所有资料均为构造的测试夹具。"""

import json
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import pytest
from fastapi import FastAPI

from esp_agent.evaluation.api import router
from esp_agent.evaluation.historical_questions import HISTORICAL_DATASET, LEGACY_DATASET_ALIAS
from esp_agent.rag import DualTrackRetriever


def client(batch_file=None):
    app = FastAPI()
    app.include_router(router)
    if batch_file is not None:
        app.state.container = SimpleNamespace(
            settings=SimpleNamespace(reviewed_evaluation_file=batch_file),
            agent_factory=None,
            dual_retriever=DualTrackRetriever(Mock()),  # 只对文件内的候选重跑选据
        )
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test")


@pytest.fixture
def annotated_batch():
    query = "测试版数据服务如何计费？"
    part = dict(
        seq=1,
        topic="data_service_apply_and_fee",
        target_object="数据服务",
        action="consult_fee_and_discount",
        intent_code="fee",
        question_text=query,
        domain_route="data_service",
    )
    source = dict(
        entry_id="test-fee",
        version="test-v1",
        route_key="data_service",
        source_kind="standard_qa",
        title=query,
        snippet="测试版数据服务按月收费。",
        score=0.98,
    )
    tracks = dict(
        standard=dict(
            source_kind="standard_qa", route_key="data_service", status="hit", candidates=[source]
        ),
        manual=dict(source_kind="user_manual", route_key="data_service", status="no_hit"),
    )
    answer_input = dict(
        user_raw_query=query,
        parts=[part],
        decisions=[dict(part_seq=1, channel="regular_compose", adopted_evidences=[source])],
    )
    return dict(
        dataset_id="fixture",
        review_ref="test-review",
        knowledge_refs=["test-fee@test-v1"],
        run_ref="test-recording",
        understanding=[
            dict(
                sample=dict(
                    sample_id="u",
                    query=query,
                    expected_parts=[
                        dict(
                            topic=part["topic"],
                            target_object=part["target_object"],
                            domain_route="data_service",
                        )
                    ],
                ),
                observed=dict(parts=[part]),
            )
        ],
        recall=[
            dict(sample=dict(sample_id="r", part=part, required_entry_ids=["test-fee"]), **tracks)
        ],
        selection=[
            dict(sample=dict(sample_id="s", part=part, required_adopted_ids=["test-fee"]), **tracks)
        ],
        first_drafts=[
            dict(
                sample=dict(sample_id="d", required_keypoints=["按月收费"], **answer_input),
                observed_first_draft=source["snippet"],
            )
        ],
        verifier_pairs=[
            dict(
                pair_id="v",
                good_draft=source["snippet"],
                bad_draft="已代您提交申请。",
                **answer_input,
            )
        ],
    )


async def test_historical_default_and_legacy_paths_require_no_scoring_services():
    async with client() as http:
        for query in (
            {},
            {"dataset_path": HISTORICAL_DATASET},
            {"dataset_path": LEGACY_DATASET_ALIAS},
        ):
            response = await http.post("/evaluate/run", json=query)
            assert response.status_code == 200
            report = response.json()
            assert report["status"] == "not_scored"
            assert report["dataset_path"] == HISTORICAL_DATASET
            assert report["metrics"] == [] and report["scored_sample_count"] == 0
            assert len(report["questions"]) == 17
            assert all(set(q) == {"case_id", "question"} for q in report["questions"])


async def test_independent_evaluation_scores_observations(tmp_path, annotated_batch):
    batch_file = tmp_path / "reviewed.json"
    request = {"dataset_path": "reviewed://fixture"}
    batch_file.write_text(json.dumps(annotated_batch))
    async with client(batch_file) as http:
        response = await http.post("/evaluate/run", json=request)
        assert response.status_code == 200, response.text
        report = response.json()
        assert report["review_ref"] == annotated_batch["review_ref"]
        assert report["knowledge_refs"] == annotated_batch["knowledge_refs"]
        assert report["run_ref"] == annotated_batch["run_ref"]
        assert len(report["metrics"]) == 5
        assert all((m["numerator"], m["denominator"]) == (1, 1) for m in report["metrics"]), report

        # 实际理解、实际召回、实际首稿可与独立标注不符，选据和核稿使用自己的固定上游输入。
        annotated_batch["understanding"][0]["observed"]["parts"] = [
            dict(annotated_batch["understanding"][0]["observed"]["parts"][0], topic="wrong_topic")
        ]
        annotated_batch["recall"][0]["standard"] = dict(
            source_kind="standard_qa", route_key="data_service", status="no_hit", candidates=[]
        )
        for draft in ("测试版数据服务按次收费。", None):
            annotated_batch["first_drafts"][0]["observed_first_draft"] = draft
            batch_file.write_text(json.dumps(annotated_batch))
            result = (await http.post("/evaluate/run", json=request)).json()
            assert [m["numerator"] for m in result["metrics"]] == [0, 0, 1, 0, 1]
            assert result["diagnostics"]["m4_failed_ids"] == ["d"]


async def test_unavailable_or_unreviewed_data_cannot_return_a_score(tmp_path, annotated_batch):
    batch_file = tmp_path / "reviewed.json"
    async with client(batch_file) as http:

        async def trigger(path="reviewed://fixture"):
            return await http.post("/evaluate/run", json={"dataset_path": path})

        assert (await trigger(str(tmp_path))).status_code == 404
        assert (await trigger()).status_code == 503
        batch_file.write_text(json.dumps(annotated_batch))
        assert (await trigger("reviewed://unknown")).status_code == 404
        for field, invalid in [("review_ref", " "), ("knowledge_refs", []), ("run_ref", "")]:
            batch_file.write_text(json.dumps(dict(annotated_batch, **{field: invalid})))
            assert (await trigger()).status_code == 503
        annotated_batch["selection"][0]["standard"] = dict(
            annotated_batch["selection"][0]["standard"], route_key="platform_manual"
        )
        batch_file.write_text(json.dumps(annotated_batch))
        assert (await trigger()).status_code == 503


async def test_no_observed_samples_have_no_percentage(tmp_path):
    path = tmp_path / "empty.json"
    path.write_text(
        json.dumps(
            dict(
                dataset_id="empty",
                review_ref="test-review",
                knowledge_refs=["test-manual@v1"],
                run_ref="empty-run",
            )
        )
    )
    async with client(path) as http:
        report = (
            await http.post("/evaluate/run", json={"dataset_path": "reviewed://empty"})
        ).json()
    assert len(report["metrics"]) == 5
    assert all(m["denominator"] == 0 and m["rate"] is None for m in report["metrics"])
