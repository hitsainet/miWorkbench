"""Part C gap 5 (2026-12-13): compare two lenses' J matrices per layer (cosine, relative Frobenius, subspace overlap).

Wiring asserted against the LIVE registries: the MCP tools in the server, the routes in the app's OpenAPI, the Celery
task in the app's registry and routed to `processing`. The route is called as FastAPI calls it with `.delay` replaced
by a recorder (payload and count); the tool through the fake client (payload and count); the figures on real tensors.
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest
import torch

from tests.unit.test_jlens_mcp_gaps_readout_gate import REPO, _Db, two_lenses  # noqa: F401


def test_figures_on_real_tensors():
    from src.services.jlens_lens_compare import compare

    g = torch.Generator().manual_seed(0)
    m = torch.randn(32, 32, generator=g)
    other = torch.randn(32, 32, generator=g)
    out = compare({0: m, 1: m, 2: m}, {0: m.clone(), 1: other, 3: m}, top_k=4)
    rows = {r["layer"]: r for r in out["layers"]}
    assert sorted(rows) == [0, 1]
    assert out["only_in_a"] == [2] and out["only_in_b"] == [3]
    assert rows[0]["cosine"] == pytest.approx(1.0, abs=1e-5)
    assert rows[0]["relative_frobenius"] == pytest.approx(0.0, abs=1e-5)
    assert rows[0]["subspace_overlap"] == pytest.approx(1.0, abs=1e-3)
    assert abs(rows[1]["cosine"]) < 0.3 and rows[1]["relative_frobenius"] > 1.0
    assert rows[1]["subspace_overlap"] < 0.6
    # The recorded layer scale is applied: 2*m vs m is cosine 1, relative Frobenius 1.
    scaled = compare({0: m}, {0: m}, scales_a={0: 2.0}, top_k=4)["layers"][0]
    assert scaled["relative_frobenius"] == pytest.approx(1.0, abs=1e-4)


def test_tools_are_in_the_live_server(monkeypatch):
    from src.mcp_server.config import MCPSettings
    from src.mcp_server.server import build_server

    monkeypatch.setenv("MISERVER_API_URL", "http://millm.test")
    mcp, _client = build_server(MCPSettings(tool_categories="jlens", allow_anonymous=True), stdio=True)
    names = {t.name for t in asyncio.run(mcp.list_tools())}
    assert {"compare_jlens_lenses", "get_jlens_lens_comparison"} <= names


def test_routes_are_in_the_live_app():
    from src.main import app

    paths = app.openapi()["paths"]
    assert "post" in paths["/api/v1/jlens/lens-comparisons"]
    assert "get" in paths["/api/v1/jlens/lens-comparisons/{task_id}"]


def test_task_is_registered_and_runs_on_the_cpu_queue():
    from src.core.celery_app import celery_app

    name = "src.workers.jlens_lens_compare_tasks.compare_jlens_lenses"
    celery_app.loader.import_default_modules()
    celery_app.finalize(auto=True)
    assert name in celery_app.tasks
    assert celery_app.amqp.router.route({}, name)["queue"].name == "processing"


def test_route_queues_one_comparison_with_the_request(two_lenses, monkeypatch):  # noqa: F811
    from src.api.v1.endpoints import jlens as routes
    from src.workers import jlens_lens_compare_tasks, jlens_progress

    sent = []
    monkeypatch.setattr(jlens_lens_compare_tasks.compare_jlens_lenses, "delay",
                        lambda **kw: sent.append(kw) or SimpleNamespace(id="t-9"))
    monkeypatch.setattr(jlens_progress, "open_row", lambda *a, **k: None)
    db = _Db(SimpleNamespace(id="m_1", repo_id=REPO, name=REPO))
    a, b = "model", "model@neuronpedia"
    req = routes.LensComparisonRequest(model_id="m_1", lens_a=a, lens_b=b, top_k=8)
    out = asyncio.run(routes.compare_lenses(req, db))
    assert out.task_id == "t-9"
    assert sent == [{"model_id": "m_1", "repo_id": REPO, "lens_a": a, "lens_b": b,
                     "layers": None, "top_k": 8}]

    from fastapi import HTTPException
    with pytest.raises(HTTPException) as same:
        asyncio.run(routes.compare_lenses(routes.LensComparisonRequest(model_id="m_1", lens_a=a, lens_b=a), db))
    assert same.value.status_code == 400
    with pytest.raises(HTTPException) as missing:
        asyncio.run(routes.compare_lenses(
            routes.LensComparisonRequest(model_id="m_1", lens_a=a, lens_b="model@nothere"), db))
    assert missing.value.status_code == 404
    assert len(sent) == 1


def test_tools_send_the_request():
    from mcp.server.mcpserver import MCPServer

    from src.mcp_server.config import MCPSettings
    from src.mcp_server.tools import jlens as tools
    from tests.support.fake_clients import workbench_over

    class Rec:
        def __init__(self):
            self.calls = []

        async def post(self, path, json_body=None, **kw):
            self.calls.append(("post", path, json_body))
            return {"task_id": "t", "model_id": "m_1", "lens_a": "a", "lens_b": "b", "queue": "processing"}

        async def get(self, path, **kw):
            self.calls.append(("get", path, kw))
            return {"task_id": "t", "status": "PENDING", "stage": None, "progress_detail": None, "result": None,
                    "error": None}

    rec = Rec()
    mcp = MCPServer("t")
    tools.register(mcp, workbench_over(rec), MCPSettings(auth_token="x" * 32, _env_file=None))
    asyncio.run(mcp._tool_manager.call_tool("compare_jlens_lenses", {  # noqa: SLF001
        "model_id": "m_1", "lens_a": "a", "lens_b": "b", "layers": [3, 4], "top_k": 8}, context=None))
    asyncio.run(mcp._tool_manager.call_tool("get_jlens_lens_comparison", {"task_id": "t"}, context=None))  # noqa: SLF001
    assert rec.calls == [
        ("post", "/jlens/lens-comparisons", {"model_id": "m_1", "lens_a": "a", "lens_b": "b", "top_k": 8,
                                             "layers": [3, 4]}),
        ("get", "/jlens/lens-comparisons/t", {}),
    ]


def test_the_task_compares_the_two_lenses(monkeypatch):
    from src.api.v1.endpoints import jlens as routes
    from src.workers import jlens_lens_compare_tasks as mod
    from src.workers import jlens_progress

    m = torch.eye(8)
    from src.services.jlens_artifact_service import lens_key_for

    refs = {lens_key_for(REPO, "model"): SimpleNamespace(slug="s", lens_path="pa"),
            lens_key_for(REPO, "model@v"): SimpleNamespace(slug="s@v", lens_path="pb")}

    class Svc:
        def find(self, key):
            return refs.get(key)

        def _load_payload(self, ref):
            return {"0": m, "1": m * (2 if ref.slug == "s@v" else 1)}

        def layer_scales(self, ref):
            return {}

    monkeypatch.setattr(routes, "_service", lambda: Svc())
    monkeypatch.setattr("src.services.jlens_identity.file_digest", lambda p: f"sha-{p}")
    monkeypatch.setattr(jlens_progress, "update_row", lambda *a, **k: None)
    monkeypatch.setattr(jlens_progress, "write_unless_terminal", lambda *a, **k: None)
    monkeypatch.setattr("src.services.task_results.write", lambda *a, **k: None, raising=False)
    task = mod.compare_jlens_lenses
    monkeypatch.setattr(task, "update_state", lambda *a, **k: None)
    out = task.apply(kwargs=dict(model_id="m_1", repo_id=REPO, lens_a="model", lens_b="model@v", top_k=2)).get()
    assert out["lens_a"] == {"lens_id": "s", "lens_sha256": "sha-pa"}
    assert out["lens_b"]["lens_id"] == "s@v"
    rows = {r["layer"]: r for r in out["layers"]}
    assert rows[0]["relative_frobenius"] == pytest.approx(0.0)
    assert rows[1]["relative_frobenius"] == pytest.approx(0.5)


async def test_the_poll_answers_only_a_lens_comparison_task(async_session, tmp_path, monkeypatch):
    """Train 3 fix B (2026-12-13): `GET /jlens/lens-comparisons/{task_id}` answered ANY task's kept result (an
    acquisition's, a readout's) as a comparison. It now answers only a task whose `task_queue` row is a lens
    comparison; another kind's id, and an unknown id, are 404 even when a kept result exists for them."""
    from fastapi import HTTPException

    from src.api.v1.endpoints import jlens as routes
    from src.models.task_queue import TaskQueue
    from src.services import task_results
    from src.workers import jlens_progress

    monkeypatch.setattr(task_results, "results_dir", lambda: tmp_path)
    for task_id, kind in (("cmp-1", jlens_progress.LENS_COMPARISON), ("acq-1", "jlens_acquire")):
        async_session.add(TaskQueue(id=f"tq_{task_id}", task_id=task_id, task_type=kind, entity_id="m_1",
                                    entity_type="model", status="completed", progress=100.0, retry_count=0))
        assert task_results.write(task_id, {"kind_of": kind, "layers": []})
    await async_session.commit()
    assert task_results.write("orphan-1", {"kind_of": "none"})

    out = await routes.lens_comparison_result("cmp-1", async_session)
    assert (out.status, out.result) == ("SUCCESS", {"kind_of": jlens_progress.LENS_COMPARISON, "layers": []})
    for other in ("acq-1", "orphan-1"):
        with pytest.raises(HTTPException) as refused:
            await routes.lens_comparison_result(other, async_session)
        assert refused.value.status_code == 404, other
        assert "compare_jlens_lenses" in refused.value.detail
