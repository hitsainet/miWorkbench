"""056 task 5.2 (BR-132; FTID §3 control 7): every J-Lens WSP capability is reachable in the LIVE registries.

Each test reads the registry a caller reaches the capability through (the app's route table, the MCP server's
tools/list and a recorded call, the approval classes, Celery's task registry and router), and asserts the payload and
the call count where a call is made, so removing one registration line turns exactly that test red.

Also here: the GPU jobs run for real on the CPU with a stub residual capture (task 1.3, 2.2), and the `/wsp/score`
dispatch reaches the J-Lens scorer (task 2.3).
"""
from __future__ import annotations

import asyncio
import types
from pathlib import Path

import numpy as np
import pytest
import torch

ROUTES = {
    ("post", "/api/v1/jlens/artifacts/{slug}/wsp-bundles"),
    ("post", "/api/v1/jlens/wsp-bundles/{bundle_id}/heldout-capture"),
    ("get", "/api/v1/jlens/artifacts/{slug}/wsp-bundles"),
    ("post", "/api/v1/jlens/wsp-bundles/{bundle_id}/refit-baseline"),
}
TASKS = ("src.workers.jlens_wsp_tasks.build_jlens_wsp_bundle", "src.workers.jlens_wsp_tasks.capture_jlens_wsp_heldout")


def test_the_routes_are_mounted():
    from src.main import app

    paths = app.openapi()["paths"]
    for method, path in ROUTES:
        assert method in paths.get(path, {}), (method, path)


def test_the_approval_classes_are_registered_and_spent_by_the_routes():
    from src.api.v1.endpoints.mcp_approvals import APPROVABLE_TOOLS, REST_GATED_ACTIONS, Execution
    from src.main import app

    for action in ("build_jlens_wsp_bundle", "capture_jlens_wsp_heldout"):
        assert action in REST_GATED_ACTIONS
        assert APPROVABLE_TOOLS[action] == (Execution.CALLER, None)
    from src.core.approval_gate import iter_routes

    spent = {}
    for path, route in iter_routes(app):
        for dep in route.dependant.dependencies:
            if getattr(dep.call, "is_require_consumed_approval", False):
                spent.setdefault((path, tuple(sorted(route.methods or ()))), []).append(dep.call.approval_action)
    assert spent[("/api/v1/jlens/artifacts/{slug}/wsp-bundles", ("POST",))] == ["build_jlens_wsp_bundle"]
    assert spent[("/api/v1/jlens/wsp-bundles/{bundle_id}/heldout-capture", ("POST",))] == ["capture_jlens_wsp_heldout"]
    # The refit baseline is a fit: it spends the fit's approval class (operator 2026-12-20).
    assert spent[("/api/v1/jlens/wsp-bundles/{bundle_id}/refit-baseline", ("POST",))] == ["fit_jlens_artifact"]
    assert "fit_jlens_artifact" in REST_GATED_ACTIONS


def test_the_tasks_are_registered_and_routed_to_the_gpu_queue():
    from src.core.celery_app import celery_app
    from tests.support.celery_introspection import assert_autodiscovered

    for name in TASKS:
        assert name in celery_app.tasks
        assert celery_app.amqp.router.route({}, name)["queue"].name == "extraction"
    assert_autodiscovered("src.workers.jlens_wsp_tasks")


def test_the_tools_are_live_and_send_one_request_each():
    from mcp.server.mcpserver import MCPServer

    from src.mcp_server.config import MCPSettings
    from src.mcp_server.server import build_server
    from src.mcp_server.tools import jlens_wsp
    from tests.support.mcp_drive import recorded_workbench

    built, _ = build_server(MCPSettings(tool_categories="wsp", allow_anonymous=True), stdio=True)
    names = {t.name for t in asyncio.run(built.list_tools())}
    assert {"build_jlens_wsp_bundle", "capture_jlens_wsp_heldout", "list_jlens_wsp_bundles",
            "fit_jlens_wsp_baseline"} <= names
    mcp = MCPServer("test")
    client, _ = recorded_workbench()
    jlens_wsp.register(mcp, client, MCPSettings(allow_anonymous=True))
    asyncio.run(mcp.call_tool("build_jlens_wsp_bundle", {"slug": "org--m", "layers": [3, 2],
                                                         "watchlist_version_id": "jwv_1"}))
    assert client.post.await_count == 1
    assert client.post.await_args.args[0] == "/jlens/artifacts/org--m/wsp-bundles"
    assert client.post.await_args.kwargs["json_body"] == {"layers": [3, 2], "gpu": "auto",
                                                          "watchlist_version_id": "jwv_1"}
    asyncio.run(mcp.call_tool("capture_jlens_wsp_heldout", {"bundle_id": "wsb_0123456789ab"}))
    assert client.post.await_count == 2
    assert client.post.await_args.args[0] == "/jlens/wsp-bundles/wsb_0123456789ab/heldout-capture"
    assert client.post.await_args.kwargs["json_body"] == {"gpu": "auto"}
    asyncio.run(mcp.call_tool("fit_jlens_wsp_baseline", {"bundle_id": "wsb_0123456789ab", "n_prompts": 300}))
    assert client.post.await_count == 3
    assert client.post.await_args.args[0] == "/jlens/wsp-bundles/wsb_0123456789ab/refit-baseline"
    assert client.post.await_args.kwargs["json_body"] == {"n_prompts": 300, "corpus_offset": 0, "gpu": "auto"}
    asyncio.run(mcp.call_tool("build_jlens_wsp_bundle", {"slug": "org--m", "layers": [1], "watchlist_version_id": "v",
                                                         "calibration_source": {"kind": "inline", "rows": []}}))
    assert client.post.await_count == 4
    assert client.post.await_args.kwargs["json_body"]["calibration_source"] == {"kind": "inline", "rows": []}
    asyncio.run(mcp.call_tool("list_jlens_wsp_bundles", {"slug": "org--m"}))
    assert client.get.await_count == 1
    assert client.get.await_args.args[0] == "/jlens/artifacts/org--m/wsp-bundles"


def test_the_build_route_queues_one_task_with_its_payload(monkeypatch):
    from src.api.v1.endpoints import jlens, jlens_wsp

    ref = types.SimpleNamespace(slug="org--m")
    monkeypatch.setattr(jlens, "_ref_by_slug", lambda slug: ref)
    monkeypatch.setattr(jlens, "_service", lambda: types.SimpleNamespace(fitted_layers=lambda r: [1, 2, 3]))

    async def model_for_lens(db, r):
        return types.SimpleNamespace(id="m_1")

    monkeypatch.setattr(jlens, "_model_for_lens", model_for_lens)
    monkeypatch.setattr(jlens_wsp, "resolve_gpu_request", lambda *a, **k: "auto")
    rows = []
    monkeypatch.setattr("src.workers.jlens_progress.open_row", lambda *a, **k: rows.append((a, k)))
    added = []

    class Session:
        def add(self, row):
            row.id = "wsb_0123456789ab"
            added.append(row)

        def commit(self):
            pass

        def close(self):
            pass

    monkeypatch.setattr(jlens_wsp, "_session", Session)
    queued = []
    monkeypatch.setattr(jlens_wsp, "gpu_delay",
                        lambda t: (lambda **k: queued.append((t.name, k)) or types.SimpleNamespace(id="t9")))
    body = jlens_wsp.JlensWspBundleRequest(layers=[3, 2, 3])
    answer = asyncio.run(jlens_wsp.build_jlens_wsp_bundle("org--m", body, db=None))
    assert answer.status == "building" and answer.task_id == "t9" and answer.bundle_kind == "jlens_layers"
    assert queued == [("src.workers.jlens_wsp_tasks.build_jlens_wsp_bundle",
                       {"bundle_id": "wsb_0123456789ab", "layers": [2, 3], "gpu_request": "auto"})]
    assert added[0].lens_slug == "org--m" and added[0].probe_id is None and added[0].model_id == "m_1"
    assert len(rows) == 1 and rows[0][0][0] == "jlens_wsp_bundle"
    with pytest.raises(Exception) as refused:
        asyncio.run(jlens_wsp.build_jlens_wsp_bundle("org--m", jlens_wsp.JlensWspBundleRequest(layers=[7]), db=None))
    assert refused.value.detail["code"] == "lens_layers_not_fitted"


# ── the GPU jobs, run on the CPU with a stub capture ─────────────────────────────────────────────────────────────


D, V = 8, 16


class _Norm(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.linspace(0.5, 1.5, D))
        self.eps = 1e-6

    def forward(self, x):
        return x / torch.sqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


def _residuals():
    calls = []

    def residuals(prompt, layers):
        calls.append(list(layers))
        g = torch.Generator().manual_seed(len(prompt))
        n = 2 + len(prompt) % 3
        return {l: torch.randn(n, D, generator=g) for l in layers}

    residuals.final_norm_module = _Norm()
    residuals.calls = calls
    return residuals


@pytest.fixture
def lens_world(monkeypatch, tmp_path):
    from src.services import jlens_wsp_export as ex
    from src.workers import jlens_wsp_tasks as tasks

    g = torch.Generator().manual_seed(0)
    matrices = {l: (torch.eye(D) + 0.2 * torch.randn(D, D, generator=g)).float() for l in range(4)}
    unembedding = torch.randn(V, D, generator=g)

    def lens_source(loaded, slug, layers, module):
        gain, eps = ex.final_norm_as_rms(module, D)
        return ex.LensSource(slug=slug, lens_sha256="c" * 64, lens_recipe_sha256=None, matrices=matrices,
                             scales={}, unembedding=unembedding, final_norm=gain, eps=eps, model_name="tiny/m")

    monkeypatch.setattr(tasks, "lens_source", lens_source)
    monkeypatch.setattr(tasks, "bundle_dir", lambda bundle_id: tmp_path / bundle_id)
    monkeypatch.setattr(ex, "eval_prompts", lambda names: [f"{n}-{i}" * (1 + i % 2) for n in names for i in range(5)])
    loaded = types.SimpleNamespace(structure=types.SimpleNamespace(num_layers=4), unembedding=unembedding)
    bundle = types.SimpleNamespace(id="wsb_0123456789ab", lens_slug="org--m", bundle_kind="jlens_layers",
                                   watchlist_version_id=None, manifest=None, capture_seals=None, dir_path=None,
                                   status="building", error=None)
    db = types.SimpleNamespace(commit=lambda: None, rollback=lambda: None)
    task = types.SimpleNamespace(update_state=lambda **k: None)
    return types.SimpleNamespace(tasks=tasks, loaded=loaded, bundle=bundle, db=db, task=task, matrices=matrices)


def test_the_build_job_writes_a_ready_bundle_and_the_capture_seals_it(lens_world):
    w = lens_world
    residuals = _residuals()
    out = w.tasks.build_run(w.task, db=w.db, loaded=w.loaded, bundle=w.bundle, layers=[2, 1], residuals=residuals)
    assert out["status"] == "ready" and w.bundle.status == "ready" and out["layers"] == [1, 2]
    assert w.bundle.manifest["identity"]["layers"] == [1, 2]
    assert all(c == [1, 2, 3] for c in residuals.calls)          # bundled layers and the last layer, per prompt
    assert len(residuals.calls) == 4 * 5                         # every practice prompt, once
    cap = w.tasks.capture_heldout_run(w.task, db=w.db, loaded=w.loaded, bundle=w.bundle, residuals=_residuals())
    assert cap["sets"] == ["jlens-multihop", "jlens-multilingual", "jlens-poetry_heldout"]
    seal = w.bundle.capture_seals[w.tasks.HELDOUT_SEAL]
    assert seal["status"] == "ready" and set(seal["sets"]) == {"jlens-multihop", "jlens-multilingual",
                                                         "jlens-poetry_heldout"}
    from src.services.jlens_wsp_score import load_heldout

    data = load_heldout(w.bundle)
    assert data["jlens-multihop"]["residuals"].shape[1:] == (2, D)
    assert data["jlens-multihop"]["topk_ids"].shape[1] == V      # top-k capped at the vocabulary


def test_the_score_route_dispatches_the_jlens_kind(lens_world, monkeypatch):
    """`/wsp/score` with a J-Lens request reaches `jlens_wsp_score.score_request` (once, with that request), and a
    request without a stored refit is refused `baseline_not_available` (control 5's sibling: the refit is never
    silently dropped)."""
    w = lens_world
    w.tasks.build_run(w.task, db=w.db, loaded=w.loaded, bundle=w.bundle, layers=[1, 2], residuals=_residuals())
    w.tasks.capture_heldout_run(w.task, db=w.db, loaded=w.loaded, bundle=w.bundle, residuals=_residuals())
    from src.api.v1.endpoints import wsp
    from src.schemas.wsp_scoring import JlensScoreRequest
    from src.services import jlens_wsp_score, wsp_score

    seen = []
    monkeypatch.setattr(jlens_wsp_score, "score_request", lambda db, body, **k: seen.append(body) or {"ok": 1})
    monkeypatch.setattr(wsp_score, "score", lambda *a, **k: pytest.fail("the probe scorer got a J-Lens request"))

    class _DB:
        def close(self):
            pass

        def rollback(self):
            pass

    monkeypatch.setattr(wsp, "_session", _DB)
    body = JlensScoreRequest.model_validate(_request(w.bundle, labels=("parent", "baseline:refit",
                                                                      "baseline:logit_lens")))
    request = types.SimpleNamespace(client=None, headers={}, receive=_never)
    assert asyncio.run(wsp.score_heads(body, request)) == {"ok": 1}
    assert seen == [body]


async def _never():
    await asyncio.sleep(3600)


def _request(bundle, labels):
    heads = [{"label": l} for l in labels]
    if "candidate" not in labels:
        heads += [{"label": "candidate", "patch": {"manifest": {}, "edit_npz_b64": "AA=="}},
                  {"label": "control:0", "patch": {"manifest": {}, "edit_npz_b64": "AA=="}}]
    return {"kind": "miworkbench.jlens-wsp-score-request/v1", "bundle_kind": "jlens_layers", "bundle_id": bundle.id,
            "bundle_sha256": bundle.manifest["bundle_sha256"], "run_ref": {"miforge_run_id": "wspr_1"},
            "heldout_ref": bundle.manifest["heldout_ref"], "heads": heads}


def test_the_scorer_refuses_without_a_refit_and_scores_with_one(lens_world, monkeypatch):
    from safetensors.torch import save_file

    from src.schemas.wsp_scoring import JlensScoreRequest
    from src.services import jlens_wsp_score
    from src.services.wsp_score import ScoreRefused

    w = lens_world
    w.tasks.build_run(w.task, db=w.db, loaded=w.loaded, bundle=w.bundle, layers=[1, 2], residuals=_residuals())
    w.tasks.capture_heldout_run(w.task, db=w.db, loaded=w.loaded, bundle=w.bundle, residuals=_residuals())
    labels = ("parent", "baseline:refit", "baseline:logit_lens", "candidate", "control:0")
    request = _request(w.bundle, labels)
    request["heads"] = [{"label": "parent"}, {"label": "baseline:refit"}, {"label": "baseline:logit_lens"},
                        {"label": "candidate", "patch": None}, {"label": "control:0", "patch": None}]
    body = JlensScoreRequest.model_validate(request)
    added = []
    db = types.SimpleNamespace(
        query=lambda model: types.SimpleNamespace(filter=lambda *a: types.SimpleNamespace(first=lambda: w.bundle)),
        add=added.append, commit=lambda: None)
    with pytest.raises(ScoreRefused) as refused:
        jlens_wsp_score.score_request(db, body)
    assert refused.value.code == "baseline_not_available"
    refit = Path(w.bundle.dir_path) / jlens_wsp_score.REFIT_FILE
    refit.parent.mkdir(parents=True, exist_ok=True)
    save_file({f"lens_layer.{l}": w.matrices[l] for l in (1, 2)}, str(refit))
    with pytest.raises(ScoreRefused) as refused:            # a file nobody sealed is not the refit
        jlens_wsp_score.score_request(db, body)
    assert refused.value.code == "baseline_not_available"
    jlens_wsp_score.store_refit(w.bundle, {l: w.matrices[l] for l in (1, 2)}, prompts_seen=100, corpus_name="wiki")
    with pytest.raises(ScoreRefused) as refused:            # a candidate without a patch is refused, by its code
        jlens_wsp_score.score_request(db, body)
    assert refused.value.code == "head_tensors_required"

    import base64

    from tests.support.wsp_candidate import bundle_heads, sparse_patch

    w.bundle.bundle_sha256 = w.bundle.manifest["bundle_sha256"]
    base = bundle_heads(w.bundle)
    cand, cand_npz, _ = sparse_patch(w.bundle, base, entries=[0, 9], tensor="lens_layer.1")
    ctrl, ctrl_npz, _ = sparse_patch(w.bundle, base, entries=[3, 4], delta=-0.25, tensor="lens_layer.1")
    request["heads"][3]["patch"] = {"manifest": cand, "edit_npz_b64": base64.b64encode(cand_npz).decode()}
    request["heads"][4]["patch"] = {"manifest": ctrl, "edit_npz_b64": base64.b64encode(ctrl_npz).decode()}
    answer = jlens_wsp_score.score_request(db, JlensScoreRequest.model_validate(request))
    assert answer["layers"] == [1]                           # the candidate's edited layer only
    assert [s["name"] for s in answer["sets"]] == ["jlens-multihop", "jlens-multilingual", "jlens-poetry_heldout"]
    heads = answer["sets"][0]["heads"]
    assert set(heads) == set(labels)                         # every comparison is in the answer (FR-2)
    figures = {k: v["layers"][0]["diagnostics"]["kl_to_model_mean"] for k, v in heads.items()}
    assert figures["candidate"] != figures["parent"] and figures["baseline:refit"] == figures["parent"]
    assert len(heads["candidate"]["layers"][0]["rows"]["kl_to_model"]) == answer["sets"][0]["rows"]
    assert len(added) == 1 and added[0].status == "scored"   # one audit row, per call
