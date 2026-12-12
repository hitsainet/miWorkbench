"""051 FR-051.6 (2.1, 2.3): a publish records `publications.json` (outbox files, both digests, who), the route serves
it, and `list_jlens_publications` relays it.

Control M7 (0xcc/reviews/051_implementation_controls_2026-12-10.md): delete the `jlens_publications.record(...)` call
in the publish task → `test_a_publish_records_one_publication` red.
"""
from __future__ import annotations

import json

import pytest

from src.services import jlens_publications
from src.services.jlens_identity import file_digest
from tests.unit.test_jlens_acquire_worker import TestThePublishWorkerRuns


def test_a_publish_records_one_publication(tmp_path):
    harness = TestThePublishWorkerRuns()
    with harness._harness(tmp_path) as h:
        out = h.task.run(model_id="m_1", target_repo="you/lenses", published_by="agent:mcp")
        ref = h.service.find("org/model")
        records = jlens_publications.list_for(ref.directory)
        local = file_digest(ref.lens_path)
    assert len(records) == 1
    rec = records[0]
    assert rec["files"] == h.uploads["files"] == out["files"]
    assert (rec["repo"], rec["revision"], rec["path_in_repo"]) == ("you/lenses", "published-sha", "model/jlens/mistudio")
    assert rec["local_lens_sha256"] == out["local_lens_sha256"] == local
    assert rec["shipped_lens_sha256"] == out["shipped_lens_sha256"]
    # review 051-A (P4 survived): the shipped digest is the UPLOADED lens file's, not the local one's.
    lens_name = ref.lens_path.name
    assert rec["shipped_lens_sha256"] == h.uploads["digests"][lens_name]
    assert len(rec["shipped_lens_sha256"]) == 64
    assert rec["published_by"] == "agent:mcp"
    assert set(rec) == set(jlens_publications.RECORD_FIELDS)
    assert "tok" not in json.dumps(records)


def test_records_accumulate_and_latest_is_the_newest(tmp_path):
    outcome = {"repo": "r", "revision": "a", "path_in_repo": "p", "files": ["x"], "local_lens_sha256": "1" * 64,
               "shipped_lens_sha256": "2" * 64}
    jlens_publications.record(tmp_path, outcome, "operator")
    jlens_publications.record(tmp_path, {**outcome, "revision": "b"}, None)
    assert [r["revision"] for r in jlens_publications.list_for(tmp_path)] == ["a", "b"]
    assert jlens_publications.latest(tmp_path)["revision"] == "b"
    assert jlens_publications.latest(tmp_path / "missing") is None


@pytest.mark.asyncio
async def test_the_route_serves_the_records(tmp_path, monkeypatch):
    import types

    from src.api.v1.endpoints import jlens

    directory = tmp_path / "lens"
    directory.mkdir()
    jlens_publications.record(directory, {"repo": "r", "revision": "a", "path_in_repo": "p", "files": ["x"],
                                          "local_lens_sha256": "1" * 64, "shipped_lens_sha256": "2" * 64}, "operator")
    ref = types.SimpleNamespace(slug="lens", directory=directory)
    monkeypatch.setattr(jlens, "_service", lambda: types.SimpleNamespace(list_artifacts=lambda: [ref]))
    got = await jlens.publications("lens")
    assert [r.revision for r in got] == ["a"]
    with pytest.raises(jlens.HTTPException) as exc:
        await jlens.publications("other")
    assert exc.value.status_code == 404


def test_the_route_is_mounted():
    from src.main import app

    assert "get" in app.openapi()["paths"]["/api/v1/jlens/artifacts/{slug}/publications"]


def test_the_tool_is_in_the_live_registry_and_sends_one_request(monkeypatch):
    """The REAL build_server() exposes `list_jlens_publications`, and the tool sends ONE GET to the route."""
    import asyncio

    from mcp.server.mcpserver import MCPServer

    from src.mcp_server.config import MCPSettings
    from src.mcp_server.server import build_server
    from src.mcp_server.tools import jlens as jlens_tools
    from tests.support.mcp_drive import recorded_workbench

    monkeypatch.setenv("MISERVER_API_URL", "http://millm.test")
    built, _ = build_server(MCPSettings(tool_categories="jlens", allow_anonymous=True), stdio=True)
    assert "list_jlens_publications" in {t.name for t in asyncio.run(built.list_tools())}

    mcp = MCPServer("test")
    client, _backend = recorded_workbench()
    jlens_tools.register(mcp, client, MCPSettings(allow_anonymous=True))
    asyncio.run(mcp.call_tool("list_jlens_publications", {"slug": "lens-a"}))
    assert client.get.await_count == 1
    assert client.get.await_args.args[0] == "/jlens/artifacts/lens-a/publications"


# ── review 051-A (P2 survived): the route hands the caller to the task ──────────────────────────────────────────
from tests.unit.test_jlens_gate_routes import _lens, _model, registry  # noqa: E402,F401  (fixture re-used)


@pytest.mark.asyncio
@pytest.mark.parametrize("headers, actor", [({}, "operator"), ({"X-MiStudio-Agent": "mcp"}, "agent:mcp")])
async def test_the_publish_route_passes_who_asked_to_the_task(client, async_session, registry, headers, actor):
    """`published_by` is the route's `actor_of(request)`, sent once to the queued task (the record's source)."""
    from unittest.mock import MagicMock, patch

    from src.services.jlens_artifact_service import JLensArtifactService

    repo_id = f"org/pubby{actor.replace(':', '')}"
    _lens(registry, repo_id, "go")
    model_id = await _model(async_session, repo_id)
    queued = MagicMock(return_value=MagicMock(id="t1"))
    with patch("src.api.v1.endpoints.jlens.dispatch_gpu_task", queued), \
            patch.object(JLensArtifactService, "stored_report", lambda self, ref: {"passed": True}), \
            patch("src.workers.jlens_progress.open_row"):
        response = await client.post("/api/v1/jlens/publish", headers=headers, json={
            "model_id": model_id, "target_repo": "org/lens-out", "access_token": "hf_x"})
    assert response.status_code == 202, response.text
    assert queued.call_count == 1
    assert queued.call_args.kwargs["kwargs"]["published_by"] == actor


def test_the_shipped_digest_is_the_uploaded_files_not_the_local_one(tmp_path, monkeypatch):
    """review 051-A (P4 survived): in the harness the re-saved lens is byte-identical to the local one, so a record that
    named the LOCAL digest as `shipped_lens_sha256` passed. Here the re-save writes different bytes (an extra key the
    reader ignores), so the two digests differ and the shipped one must be the uploaded file's."""
    from src.services import jlens_acquire_service as svc

    real_save = svc.torch.save

    def save_differently(obj, path, *a, **kw):
        return real_save({**obj, "review_marker": 1} if isinstance(obj, dict) else obj, path, *a, **kw)

    monkeypatch.setattr(svc.torch, "save", save_differently)
    harness = TestThePublishWorkerRuns()
    with harness._harness(tmp_path) as h:
        h.task.run(model_id="m_1", target_repo="you/lenses", published_by="operator")
        ref = h.service.find("org/model")
        rec = jlens_publications.latest(ref.directory)
        local = file_digest(ref.lens_path)
    shipped = h.uploads["digests"][ref.lens_path.name]
    assert shipped != local
    assert (rec["local_lens_sha256"], rec["shipped_lens_sha256"]) == (local, shipped)
