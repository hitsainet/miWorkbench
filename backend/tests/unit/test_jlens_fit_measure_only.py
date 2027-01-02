"""ENH-016 053 FR-1 / FR-2 (BR-109): measure-only fits, the measurement row of every fit, the two-place cost model,
and the list route and tool. Controls in 0xcc/reviews/053_implementation_controls_2026-12-12.md."""
from __future__ import annotations

import asyncio
import inspect
import time
import types

import pytest
import torch

from src.services import jlens_fit_measure
from src.services.jlens_artifact_service import JLensArtifactService
from src.services.jlens_validation import ValidationReport

REPO = "org/Tiny-LM"


def _run(tmp_path, monkeypatch, *, measure_only, record=None):
    from src.ml import jlens_fitter
    from src.workers import jlens_fit_tasks

    mats = {0: torch.eye(4), 1: torch.eye(4)}

    class FakeFitter:
        convergence_delta = 0.001
        stop_rule = "running_mean"

        def __init__(self, *a, **k):
            FakeFitter.kwargs = k

        def recipe(self, layers):
            return {"layers": list(layers), "max_seq_len": 128}

        def fit(self, prompts, layers=None, on_progress=None, **_kw):
            return types.SimpleNamespace(jacobians=mats, prompts_seen=100, converged=True, convergence_criterion="c",
                                         convergence_delta=0.001, size_bytes=lambda: 1, d_model=4, max_seq_len=128)

    rows = []
    monkeypatch.setattr(jlens_fitter, "JacobianFitter", FakeFitter)
    monkeypatch.setattr(jlens_fit_measure, "record_measurement",
                        record or (lambda **k: rows.append(k) or {"id": "r1", "kind": k["kind"]}))
    monkeypatch.setattr(type(jlens_fit_tasks.settings), "jlens_artifacts_dir", property(lambda self: tmp_path))
    for name in ("mark_running", "update_row"):
        monkeypatch.setattr(jlens_fit_tasks.jlens_progress, name, lambda *a, **k: True)
    monkeypatch.setattr(jlens_fit_tasks.jlens_progress, "cancel_checker", lambda *a, **k: (lambda: False))
    commits, staged = [], []
    monkeypatch.setattr(jlens_fit_tasks, "_validate_and_commit",
                        lambda **k: commits.append(k) or (True, None, ValidationReport([]), None))
    monkeypatch.setattr(jlens_fit_tasks, "_config_yaml", lambda *a, **k: "model: x\n")
    monkeypatch.setattr(JLensArtifactService, "write_staged",
                        lambda self, *a, **k: staged.append(a) or types.SimpleNamespace(slug="s", directory=tmp_path))
    task = types.SimpleNamespace(request=types.SimpleNamespace(id="t1"), update_state=lambda **k: None)
    loaded = types.SimpleNamespace(model=None, tokenizer=None, structure=None, d_model=4, n_vocab=50)
    out = jlens_fit_tasks._fit_and_publish(
        task, loaded=loaded, model_id="m_1", repo_id=REPO, prompts=["p"] * 100, layers=[0, 1], freeze_qk=False,
        corpus_name="wiki", semantic_probe=None, allow_coverage_loss=False, allow_quality_regression=False,
        freeze_norms=False, target_layer="penultimate", convergence_delta=None, identity=None,
        measure_only=measure_only, quoted={"plan_mode": "one_pass", "seconds": 60.0}, lens_id="jl_1",
        chunk_n_inputs=7)
    return out, rows, commits, staged, FakeFitter


def test_measure_only_publishes_nothing(tmp_path, monkeypatch):
    out, rows, commits, staged, _ = _run(tmp_path, monkeypatch, measure_only=True)
    assert (commits, staged) == ([], []), "a measure-only fit wrote or committed an artifact"
    assert out["measure_only"] is True and out["published"] is False and out["measurement"]["kind"] == "measure_only"
    assert list(tmp_path.iterdir()) == []
    assert len(rows) == 1 and rows[0]["kind"] == "measure_only"
    assert rows[0]["quoted"] == {"plan_mode": "one_pass", "seconds": 60.0} and rows[0]["lens_id"] == "jl_1"


def test_every_fit_writes_a_measurement_row(tmp_path, monkeypatch):
    out, rows, commits, staged, fitter = _run(tmp_path, monkeypatch, measure_only=False)
    assert len(commits) == 1 and len(staged) == 1
    assert len(rows) == 1 and rows[0]["kind"] == "fit"
    assert rows[0]["recipe"]["chunk_n_inputs"] == 7
    assert fitter.kwargs["chunk_n_inputs"] == 7, "the chunk pin did not reach the fitter"


def test_a_lost_measurement_fails_a_measure_only_fit_but_not_a_real_one(tmp_path, monkeypatch):
    def broken(**k):
        raise RuntimeError("db down")

    with pytest.raises(RuntimeError):
        _run(tmp_path, monkeypatch, measure_only=True, record=broken)
    out, _rows, commits, _staged, _ = _run(tmp_path / "b", monkeypatch, measure_only=False, record=broken)
    assert len(commits) == 1 and out["published"] is True


def test_measure_only_uses_the_fit_approval():
    """measure_only is a field of the ONE fit route, which is gated by `fit_jlens_artifact`'s consumed approval (the
    route's decorator, read by AST), and there is no second route that could start a fit without it."""
    import ast

    from src.api.v1.endpoints import jlens

    tree = ast.parse(inspect.getsource(jlens))
    fit = next(n for n in tree.body if isinstance(n, ast.AsyncFunctionDef) and n.name == "fit")
    decorator = ast.unparse(fit.decorator_list[0])
    assert "'/fit'" in decorator and 'require_consumed_approval(\'fit_jlens_artifact\')' in decorator
    assert "measure_only" in jlens.FitRequest.model_fields
    with pytest.raises(ValueError):
        jlens.FitRequest(model_id="m", prompts=["p"] * 100, measure_only=True, part_label="g0")


def test_peak_meter_samples_host_rss_and_times_the_block():
    meter = jlens_fit_measure.PeakMeter(None, sample_seconds=0.01)
    with meter:
        blob = bytearray(32 * 1024 * 1024)
        time.sleep(0.05)
    assert meter.measured.seconds_total >= 0.05
    assert meter.measured.host_peak_rss_bytes and meter.measured.host_peak_rss_bytes > 32 * 1024 * 1024
    assert meter.measured.card_peak_allocated_bytes is None, "a CPU run has no card peak"
    del blob


def test_card_term_excludes_host_accumulators():
    from src.services.jlens_watchlist import (_ACCUMULATOR_COPIES_PER_LAYER, OperationClass, estimate_cost,
                                              host_baseline_bytes)

    shape = dict(d_model=4096, n_positions=128, n_prompts=100, weights_bytes=16 * 1024 ** 3, n_vocab=128256,
                 layers_to_target=31, intermediate=14336, heads=32)
    est = estimate_cost(OperationClass.ARTIFACT_CONSTRUCTION, n_layers=31, **shape)
    assert est.host_peak_bytes == _ACCUMULATOR_COPIES_PER_LAYER * 4096 * 4096 * 4 * 31 + host_baseline_bytes()
    assert est.card_peak_bytes + est.host_peak_bytes == est.order_of_magnitude_peak_bytes
    assert est.card_peak_bytes < est.order_of_magnitude_peak_bytes - est.host_peak_bytes + 1


def test_host_term_scales_with_layer_count():
    from src.services.jlens_watchlist import OperationClass, estimate_cost, host_baseline_bytes

    base = host_baseline_bytes()  # 053 2.6: the worker's measured baseline, the same at any layer count
    shape = dict(d_model=1024, n_positions=128, n_prompts=10, weights_bytes=1)
    one = estimate_cost(OperationClass.ARTIFACT_CONSTRUCTION, n_layers=1, **shape)
    ten = estimate_cost(OperationClass.ARTIFACT_CONSTRUCTION, n_layers=10, **shape)
    assert ten.host_peak_bytes - base == 10 * (one.host_peak_bytes - base)


# ── the list route and tool ────────────────────────────────────────────────────────────────────────────────────


def test_the_route_is_mounted():
    from src.main import app

    assert "get" in app.openapi()["paths"]["/api/v1/jlens/fit-measurements"]


def test_the_tool_is_live_and_sends_one_request():
    from mcp.server.mcpserver import MCPServer

    from src.mcp_server.config import MCPSettings
    from src.mcp_server.server import build_server
    from src.mcp_server.tools import jlens as jlens_tools
    from tests.support.mcp_drive import recorded_workbench

    built, _ = build_server(MCPSettings(tool_categories="jlens", allow_anonymous=True), stdio=True)
    assert "list_jlens_fit_measurements" in {t.name for t in asyncio.run(built.list_tools())}
    mcp = MCPServer("test")
    client, _ = recorded_workbench()
    jlens_tools.register(mcp, client, MCPSettings(allow_anonymous=True))
    asyncio.run(mcp.call_tool("list_jlens_fit_measurements", {"model_id": "m_1", "kind": "measure_only"}))
    assert client.get.await_count == 1
    assert client.get.await_args.args[0] == "/jlens/fit-measurements"
    assert client.get.await_args.kwargs == {"model_id": "m_1", "kind": "measure_only", "limit": 50}
    asyncio.run(mcp.call_tool("fit_jlens_artifact", {"model_id": "m_1", "prompts": ["p"] * 100,
                                                     "measure_only": True, "chunk_n_inputs": 31}))
    body = client.post.await_args.kwargs["json_body"]
    assert (body["measure_only"], body["chunk_n_inputs"]) == (True, 31)
    asyncio.run(mcp.call_tool("jlens_cost_estimate", {"operation": "artifact_construction", "d_model": 8,
                                                      "n_layers": 4, "model_id": "m_1", "layers": [0, 1]}))
    sent = client.get.await_args.kwargs
    assert (sent["model_id"], sent["layers"], sent["max_seq_len"]) == ("m_1", [0, 1], 128)


def test_the_route_reads_rows_newest_first(monkeypatch):
    from src.api.v1.endpoints import jlens

    seen = {}

    def fake_list(session, **k):
        seen.update(k)
        return [{"id": "r1", "kind": "fit", "task_id": "t", "model_id": "m_1", "repo_id": REPO, "lens_id": None,
                 "layers": [0], "layers_to_target": 1, "d_model": 4, "n_prompts": 3, "max_seq_len": 128,
                 "recipe": {}, "seconds_total": 3.0, "seconds_per_prompt": 1.0, "created_at": None}]

    monkeypatch.setattr(jlens_fit_measure, "list_measurements", fake_list)

    class _Ctx:
        def __enter__(self):
            return object()

        def __exit__(self, *a):
            return False

    monkeypatch.setattr("src.core.database.get_sync_db", lambda: _Ctx())
    answer = asyncio.run(jlens.list_fit_measurements(model_id="m_1", kind=None, limit=5))
    assert [m.id for m in answer.measurements] == ["r1"] and seen == {"model_id": "m_1", "kind": None, "limit": 5}
