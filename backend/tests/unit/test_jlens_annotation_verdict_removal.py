"""Debt B item 1 (2026-12-15): an imported judge verdict can be removed, in the UI and through MCP.

`DELETE /jlens/annotations/verdicts` removes one feature's verdict from a dataset version, or every verdict that
version attached on an SAE; the annotation and the feature's label stay (`labels_written: 0`). The MCP tool
`remove_jlens_annotation_verdicts` sends that route's query exactly once, on the deployed registry.

Controls (recorded in 0xcc/reviews/debt_fixes_B_2026-12-15.md): the route's `feature_index` filter removed -> the
one-feature case RED (it removes both); the tool's registration removed -> the deployed-registry and payload cases RED.
"""
from __future__ import annotations

import pytest

from tests.unit.test_jlens_annotation_import import MANIFEST, ROWS
from tests.unit.test_jlens_annotation_persistence import _world_054

#: Three annotations of the world: feature 1 under both lenses, feature 2 under the Jacobian lens.
TWO = ROWS + [dict(ROWS[0], lens_type="LOGIT_LENS", verdict="label_right"),
              dict(ROWS[0], feature_index=2, verdict="label_right")]


def _import(client, rows, version):
    response = client.post("/api/v1/jlens/annotations/import-labels",
                           json={"source": {"kind": "inline", "rows": rows},
                                 "manifest": dict(MANIFEST, dataset_version=version)})
    assert response.status_code == 200 and response.json()["attached"] == len(rows), response.text


def _verdicts(client):
    body = client.get("/api/v1/jlens/annotations", params={"sae_id": "sae_054"}).json()
    return sorted((r["feature_index"], r["lens_type"], v["dataset_version"])
                  for r in body["annotations"] for v in r["verdicts"])


@pytest.mark.asyncio
async def test_one_features_verdict_is_removed_and_nothing_else(async_session, tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from src.core.database import get_sync_db
    from src.main import app
    from src.models.feature import Feature

    await _world_054(async_session, tmp_path, monkeypatch)
    client = TestClient(app)
    _import(client, TWO, "v1")
    _import(client, ROWS, "v2")
    assert _verdicts(client) == [(1, "JACOBIAN_LENS", "v1"), (1, "JACOBIAN_LENS", "v2"), (1, "LOGIT_LENS", "v1"),
                                 (2, "JACOBIAN_LENS", "v1")]

    response = client.delete("/api/v1/jlens/annotations/verdicts", params={
        "sae_id": "sae_054", "dataset_version": "v1", "feature_index": 1, "surface": "decoder",
        "lens_type": "JACOBIAN_LENS"})
    assert response.status_code == 200, response.text
    assert response.json() == {"sae_id": "sae_054", "dataset_version": "v1", "feature_index": 1, "surface": "decoder",
                               "lens_type": "JACOBIAN_LENS", "removed": 1, "labels_written": 0}
    assert _verdicts(client) == [(1, "JACOBIAN_LENS", "v2"), (1, "LOGIT_LENS", "v1"), (2, "JACOBIAN_LENS", "v1")]
    with get_sync_db() as s:
        assert s.query(Feature).filter_by(id="feat_sae_054_1").one().name == "paris things"


@pytest.mark.asyncio
async def test_a_versions_verdicts_are_removed_together(async_session, tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from src.main import app

    await _world_054(async_session, tmp_path, monkeypatch)
    client = TestClient(app)
    _import(client, TWO, "v1")
    _import(client, ROWS, "v2")
    response = client.delete("/api/v1/jlens/annotations/verdicts", params={"sae_id": "sae_054",
                                                                          "dataset_version": "v1"})
    assert response.status_code == 200 and response.json()["removed"] == 3
    assert _verdicts(client) == [(1, "JACOBIAN_LENS", "v2")]
    again = client.delete("/api/v1/jlens/annotations/verdicts", params={"sae_id": "sae_054", "dataset_version": "v1"})
    assert again.status_code == 200 and again.json()["removed"] == 0
    # The annotations themselves stay.
    body = client.get("/api/v1/jlens/annotations", params={"sae_id": "sae_054"}).json()
    assert {r["lens_type"] for r in body["annotations"] if r["feature_index"] == 1} == {"JACOBIAN_LENS", "LOGIT_LENS"}


def test_the_tool_is_on_the_deployed_server(monkeypatch):
    from tests.support.live_registry import deployed_tools

    assert "remove_jlens_annotation_verdicts" in deployed_tools(monkeypatch)


def test_the_tool_sends_the_routes_query_once(monkeypatch):
    from tests.support import result_language_drive as drive

    answer = {"sae_id": "sae_054", "dataset_version": "v1", "feature_index": 1, "surface": "decoder",
              "lens_type": "JACOBIAN_LENS", "removed": 1, "labels_written": 0}
    with drive.routed(monkeypatch) as router:
        router.on("DELETE", r"/api/v1/jlens/annotations/verdicts$", status=200, body=answer)
        mcp = drive.build("read,jlens")
        result = drive.call(mcp, "remove_jlens_annotation_verdicts", {
            "sae_id": "sae_054", "dataset_version": "v1", "feature_index": 1, "surface": "decoder",
            "lens_type": "JACOBIAN_LENS"})
        whole = drive.call(mcp, "remove_jlens_annotation_verdicts", {"sae_id": "sae_054", "dataset_version": "v1"})
    assert not result.is_error and not whole.is_error, (result.content, whole.content)
    calls = router.calls("DELETE", r"/jlens/annotations/verdicts")
    assert len(calls) == 2
    assert dict(calls[0].url.params) == {"sae_id": "sae_054", "dataset_version": "v1", "feature_index": "1",
                                         "surface": "decoder", "lens_type": "JACOBIAN_LENS"}
    assert dict(calls[1].url.params) == {"sae_id": "sae_054", "dataset_version": "v1"}
