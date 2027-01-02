"""056 task 2.2 (FTDD §4; operator decisions 2026-12-20): the refit baseline, watchlist scoring and the watchlist
thresholds in miForge's units.

* The refit baseline is 053's fit task with the bundle directory as its output target, started by
  `POST /jlens/wsp-bundles/{id}/refit-baseline` under the fit's own approval (`fit_jlens_artifact`); it is never
  staged, published or kept as a part, and the scorer reads it only through its seal.
* A `jlens_watchlist` bundle is scored by `/wsp/score` (parent, candidate, controls, `baseline:threshold_recut`,
  `baseline:diff_of_means`), with labels and row scores on its calibration set.
* The bundle's `watchlist_thresholds` are re-cut at export in miForge's units (a token's largest `d . h` over the
  bundled layers) on the version's calibration rows.

Controls: 0xcc/reviews/056_implementation_controls_2026-12-20.md (rows B1-B8).
"""
from __future__ import annotations

import ast
import asyncio
import base64
import inspect
import types

import numpy as np
import pytest
import torch

from tests.unit.test_jlens_wsp_reachability import D, _residuals, lens_world  # noqa: F401 - the fixture

# ── the refit route ──────────────────────────────────────────────────────────────────────────────────────────────


def _route_world(monkeypatch, kind="jlens_layers"):
    from src.api.v1.endpoints import jlens_wsp

    bundle = types.SimpleNamespace(id="wsb_0123456789ab", lens_slug="org--m", model_id="m_1", bundle_kind=kind,
                                   status="ready", manifest={"identity": {"layers": [1, 2]}})

    class Session:
        def query(self, model):
            return types.SimpleNamespace(filter=lambda *a: types.SimpleNamespace(first=lambda: bundle))

        def close(self):
            pass

    monkeypatch.setattr(jlens_wsp, "_session", Session)
    monkeypatch.setattr(jlens_wsp, "resolve_gpu_request", lambda *a, **k: "auto")
    monkeypatch.setattr(jlens_wsp, "_lens_prompt_count", lambda slug: 400)
    rows, queued = [], []
    monkeypatch.setattr("src.workers.jlens_progress.open_row", lambda *a, **k: rows.append((a, k)))
    monkeypatch.setattr(jlens_wsp, "gpu_delay",
                        lambda t: (lambda **k: queued.append((t.name, k)) or types.SimpleNamespace(id="t7")))
    return jlens_wsp, rows, queued


def test_the_refit_route_queues_one_fit_into_the_bundle(monkeypatch):
    jlens_wsp, rows, queued = _route_world(monkeypatch)
    answer = asyncio.run(jlens_wsp.fit_jlens_wsp_baseline("wsb_0123456789ab", None))
    assert answer.status == "fitting" and answer.task_id == "t7" and answer.n_prompts == 400
    assert len(queued) == 1
    name, kwargs = queued[0]
    assert name == "src.workers.jlens_fit_tasks.fit_jlens_artifact"
    assert kwargs["wsp_baseline_bundle_id"] == "wsb_0123456789ab"          # the output target is the bundle
    assert kwargs["layers"] == [1, 2] and kwargs["model_id"] == "m_1" and kwargs["prompts"] == []
    assert kwargs["corpus_source"]["n_prompts"] == 400                       # the lens's own corpus budget
    assert not {"part_label", "variant", "measure_only"} & set(kwargs)      # never a part, a slot or a measurement
    assert len(rows) == 1 and rows[0][0][0] == "jlens_wsp_refit"


def test_a_watchlist_bundle_has_no_refit(monkeypatch):
    jlens_wsp, _rows, queued = _route_world(monkeypatch, kind="jlens_watchlist")
    with pytest.raises(Exception) as refused:
        asyncio.run(jlens_wsp.fit_jlens_wsp_baseline("wsb_0123456789ab", None))
    assert refused.value.detail["code"] == "bundle_kind_unsupported" and queued == []


# ── the fit task's bundle target ─────────────────────────────────────────────────────────────────────────────────


def test_the_fit_task_forwards_the_bundle_target():
    """`fit_jlens_artifact` hands `wsp_baseline_bundle_id` to `_fit_and_publish` (read by AST: the Celery task's
    decorators need a database to run whole)."""
    from src.workers import jlens_fit_tasks

    tree = ast.parse(inspect.getsource(jlens_fit_tasks.fit_jlens_artifact.run))
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, "id", None) == "_fit_and_publish"]
    assert len(calls) == 1
    kw = {k.arg: ast.unparse(k.value) for k in calls[0].keywords}
    assert kw.get("wsp_baseline_bundle_id") == "wsp_baseline_bundle_id"


def test_the_fit_writes_the_refit_into_the_bundle_and_publishes_nothing(tmp_path, monkeypatch):
    from src.ml import jlens_fitter
    from src.services import jlens_fit_measure, jlens_wsp_score
    from src.services.jlens_artifact_service import JLensArtifactService
    from src.workers import jlens_fit_tasks

    mats = {1: torch.eye(4) * 2, 2: torch.eye(4) * 3}

    class FakeFitter:
        convergence_delta, stop_rule = 0.001, "running_mean"

        def __init__(self, *a, **k):
            pass

        def recipe(self, layers):
            return {"layers": list(layers)}

        def fit(self, prompts, layers=None, **_kw):
            FakeFitter.layers = layers
            return types.SimpleNamespace(jacobians=mats, prompts_seen=120, converged=True, convergence_criterion="c",
                                         convergence_delta=0.001, size_bytes=lambda: 1)

    monkeypatch.setattr(jlens_fitter, "JacobianFitter", FakeFitter)
    monkeypatch.setattr(jlens_fit_measure, "record_measurement", lambda **k: {"id": "r1", "kind": k["kind"]})
    monkeypatch.setattr(type(jlens_fit_tasks.settings), "jlens_artifacts_dir", property(lambda self: tmp_path / "a"))
    for name in ("mark_running", "update_row", "finish_row"):
        monkeypatch.setattr(jlens_fit_tasks.jlens_progress, name, lambda *a, **k: True)
    monkeypatch.setattr(jlens_fit_tasks.jlens_progress, "cancel_checker", lambda *a, **k: (lambda: False))
    staged = []
    monkeypatch.setattr(JLensArtifactService, "write_staged", lambda self, *a, **k: staged.append(a))
    monkeypatch.setattr(jlens_fit_tasks, "_validate_and_commit", lambda **k: staged.append(k))
    bundle = types.SimpleNamespace(id="wsb_0123456789ab", dir_path=str(tmp_path / "b"), capture_seals=None,
                                   manifest={"identity": {"layers": [1, 2]}})
    written = []
    monkeypatch.setattr(jlens_wsp_score, "write_refit",
                        lambda bid, jac, **k: written.append(bid) or jlens_wsp_score.store_refit(bundle, jac, **k))
    task = types.SimpleNamespace(request=types.SimpleNamespace(id="t1"), update_state=lambda **k: None)
    out = jlens_fit_tasks._fit_and_publish(
        task, loaded=types.SimpleNamespace(model=None, tokenizer=None, structure=None), model_id="m_1",
        repo_id="org/m", prompts=["p"] * 120, layers=[1, 2], freeze_qk=False, corpus_name="wiki", semantic_probe=None,
        allow_coverage_loss=False, allow_quality_regression=False, freeze_norms=False, target_layer="final",
        convergence_delta=None, identity=None, wsp_baseline_bundle_id="wsb_0123456789ab")
    assert written == ["wsb_0123456789ab"] and staged == []                 # the bundle, never staging or publish
    assert out["published"] is False and out["refit"]["status"] == "ready" and out["layers"] == [1, 2]
    assert not (tmp_path / "a").exists()                                    # nothing in the lens registry
    seal = bundle.capture_seals[jlens_wsp_score.REFIT_SEAL]
    assert seal["layers"] == [1, 2] and seal["prompts_seen"] == 120
    from safetensors.torch import load_file

    stored = load_file(str(tmp_path / "b" / jlens_wsp_score.REFIT_FILE))
    assert set(stored) == {"lens_layer.1", "lens_layer.2"} and torch.equal(stored["lens_layer.2"], mats[2])


def test_a_refit_that_is_not_the_sealed_one_is_refused(tmp_path):
    from src.services import jlens_wsp_score
    from src.services.wsp_score import ScoreRefused

    bundle = types.SimpleNamespace(dir_path=str(tmp_path), capture_seals=None, manifest={"identity": {"layers": [1]}})
    with pytest.raises(ScoreRefused) as refused:
        jlens_wsp_score.read_refit(bundle)
    assert refused.value.code == "baseline_not_available"
    jlens_wsp_score.store_refit(bundle, {1: torch.eye(3)}, prompts_seen=100, corpus_name="wiki")
    assert jlens_wsp_score.read_refit(bundle)
    path = tmp_path / jlens_wsp_score.REFIT_FILE
    from safetensors.torch import save_file

    save_file({"lens_layer.1": torch.eye(3) * 5}, str(path))
    with pytest.raises(ScoreRefused) as refused:
        jlens_wsp_score.read_refit(bundle)
    assert refused.value.code == "capture_changed"


# ── watchlist bundles: thresholds in miForge's units, and scoring ────────────────────────────────────────────────


def _calibration_rows(n=24):
    return [{"row_id": f"r{i}", "text": f"calibration text {i}" + "x" * (i % 5),
             "split_role": "threshold_fit" if i < 16 else "held_out", "label": 1 if i % 4 == 0 else 0,
             "concept": ("x" if i % 8 == 0 else "yz") if i % 4 == 0 else None} for i in range(n)]


@pytest.fixture
def watch_world(lens_world, monkeypatch):
    from src.services import jlens_wsp_export as ex
    from src.services.jlens_readout_service import JacobianTransport

    w = lens_world
    transport = JacobianTransport(w.matrices, scales={})

    def watchlist_source(db, version_id, loaded, layers, slug):
        dirs = ex.watchlist_directions(w.loaded.unembedding.to(torch.float32), [[3], [5, 6]], layers, transport)
        return ex.WatchlistSource(version_id=version_id, concepts=["x", "yz"], directions=dirs,
                                  thresholds=[7.5, 9.25])

    monkeypatch.setattr(w.tasks, "watchlist_source", watchlist_source)
    monkeypatch.setattr(w.tasks, "calibration_targets", lambda db, vid, concepts: ("jwc_1", [0.125, 0.25]))
    w.bundle.bundle_kind, w.bundle.watchlist_version_id = "jlens_watchlist", "jwv_1"
    return w


def test_watchlist_thresholds_are_recut_at_export(watch_world):
    """The bundled thresholds are the version's operating point in miForge's units: `calibrate` on the calibration
    rows' threshold_fit negatives, scored by miForge's formula on the residuals the build captured. Removing the
    conversion (bundling the version's own thresholds) turns this red."""
    from safetensors.torch import load_file

    from src.services import jlens_wsp_export as ex
    from src.services.probe_monitor_trainer import calibrate

    w = watch_world
    rows = _calibration_rows()
    w.tasks.build_run(w.task, db=w.db, loaded=w.loaded, bundle=w.bundle, layers=[1, 2], residuals=_residuals(),
                      calibration_rows=rows)
    from pathlib import Path

    heads = load_file(str(Path(w.bundle.dir_path) / ex.HEADS_FILE))
    stored = heads["watchlist_thresholds"].tolist()
    # Recomputed from scratch: the same stub residuals, miForge's formula by hand, the same calibrate rule.
    capture = ex.capture_practice(_residuals(), [r["text"] for r in rows], [1, 2], 3, "v", with_final=False)
    dirs = heads["watchlist_directions"].to(torch.float64).numpy()
    for c, target in enumerate([0.125, 0.25]):
        neg = []
        for r, row in enumerate(rows):
            if row["split_role"] == "threshold_fit" and row["label"] == 0:
                lo, hi = capture.offsets[r], capture.offsets[r + 1]
                h = capture.activations[lo:hi].astype(np.float64)
                neg.append(max(max(float(dirs[c, l] @ h[t, l]) for l in range(2)) for t in range(hi - lo)))
        want = calibrate(neg, target_fpr=target, source="threshold_fit").threshold
        assert stored[c] == pytest.approx(want, rel=1e-6), c
    assert stored != pytest.approx([7.5, 9.25])                             # not the version's own units
    manifest = w.bundle.manifest
    assert "[7.5, 9.25]" in manifest["function"]["description"]            # the version's thresholds are named
    cal = [s for s in manifest["heldout_ref"]["sets"] if s["name"] == ex.CALIBRATION_SET]
    assert cal and cal[0]["role"] == "calibration" and cal[0]["rows"] == len(rows)
    assert w.bundle.capture_seals[ex.WATCHLIST_CALIBRATION_SEAL]["targets"] == [0.125, 0.25]
    with pytest.raises(ex.ExportRefused) as refused:
        w.tasks.build_run(w.task, db=w.db, loaded=w.loaded, bundle=w.bundle, layers=[1, 2], residuals=_residuals())
    assert refused.value.code == "watchlist_calibration_rows_required"


def _wl_request(bundle, heads):
    return {"kind": "miworkbench.jlens-wsp-score-request/v1", "bundle_kind": "jlens_watchlist",
            "bundle_id": bundle.id, "bundle_sha256": bundle.manifest["bundle_sha256"],
            "run_ref": {"miforge_run_id": "wspr_1"}, "heldout_ref": bundle.manifest["heldout_ref"], "heads": heads}


def test_a_watchlist_bundle_is_scored(watch_world):
    from src.schemas.wsp_scoring import JlensScoreRequest
    from src.services import jlens_wsp_score
    from tests.support.wsp_candidate import bundle_heads, sparse_patch

    w = watch_world
    rows = _calibration_rows()
    w.tasks.build_run(w.task, db=w.db, loaded=w.loaded, bundle=w.bundle, layers=[1, 2], residuals=_residuals(),
                      calibration_rows=rows)
    w.tasks.capture_heldout_run(w.task, db=w.db, loaded=w.loaded, bundle=w.bundle, residuals=_residuals())
    base = bundle_heads(w.bundle)
    cand, cand_npz, _ = sparse_patch(w.bundle, base, entries=[0], tensor="watchlist_thresholds")
    ctrl, ctrl_npz, _ = sparse_patch(w.bundle, base, entries=[1], delta=-0.25, tensor="watchlist_thresholds")
    heads = [{"label": "parent"}, {"label": "baseline:threshold_recut"}, {"label": "baseline:diff_of_means"},
             {"label": "candidate", "patch": {"manifest": cand, "edit_npz_b64": base64.b64encode(cand_npz).decode()}},
             {"label": "control:0", "patch": {"manifest": ctrl, "edit_npz_b64": base64.b64encode(ctrl_npz).decode()}}]
    added = []
    db = types.SimpleNamespace(
        query=lambda model: types.SimpleNamespace(filter=lambda *a: types.SimpleNamespace(first=lambda: w.bundle)),
        add=added.append, commit=lambda: None)
    answer = jlens_wsp_score.score_request(db, JlensScoreRequest.model_validate(_wl_request(w.bundle, heads)))
    assert answer["bundle_kind"] == "jlens_watchlist" and answer["layers"] == []
    by_name = {s["name"]: s for s in answer["sets"]}
    assert set(by_name) == {"jlens-multihop", "jlens-multilingual", "jlens-poetry_heldout", "jlens-calibration"}
    labels = [r["label"] for r in rows]
    for label in ("parent", "candidate", "control:0", "baseline:threshold_recut", "baseline:diff_of_means"):
        figures = by_name["jlens-calibration"]["heads"][label]["watchlist"]
        assert figures["labels"] == labels and len(figures["scores"]) == len(rows)
        assert by_name["jlens-multihop"]["heads"][label]["watchlist"]["scores"] is None   # unlabelled
    parent = by_name["jlens-calibration"]["heads"]["parent"]["watchlist"]["thresholds"]
    assert parent == pytest.approx(base["watchlist_thresholds"].values64().tolist())
    candidate = by_name["jlens-calibration"]["heads"]["candidate"]["watchlist"]["thresholds"]
    assert candidate[0] == pytest.approx(parent[0] + 0.25, rel=1e-5) and candidate[1] == pytest.approx(parent[1])
    assert len(added) == 1 and added[0].status == "scored"


def test_a_watchlist_head_may_not_edit_another_tensor(watch_world):
    from src.schemas.wsp_scoring import JlensScoreRequest
    from src.services import jlens_wsp_score
    from src.services.wsp_score import ScoreRefused
    from tests.support.wsp_candidate import bundle_heads, sparse_patch

    w = watch_world
    w.tasks.build_run(w.task, db=w.db, loaded=w.loaded, bundle=w.bundle, layers=[1, 2], residuals=_residuals(),
                      calibration_rows=_calibration_rows())
    w.tasks.capture_heldout_run(w.task, db=w.db, loaded=w.loaded, bundle=w.bundle, residuals=_residuals())
    base = bundle_heads(w.bundle)
    bad, bad_npz, _ = sparse_patch(w.bundle, base, entries=[0], tensor="lens_layer.1")
    heads = [{"label": "parent"},
             {"label": "candidate", "patch": {"manifest": bad, "edit_npz_b64": base64.b64encode(bad_npz).decode()}}]
    db = types.SimpleNamespace(
        query=lambda model: types.SimpleNamespace(filter=lambda *a: types.SimpleNamespace(first=lambda: w.bundle)),
        add=lambda r: None, commit=lambda: None)
    with pytest.raises(ScoreRefused) as refused:
        jlens_wsp_score.score_request(db, JlensScoreRequest.model_validate(_wl_request(w.bundle, heads)))
    assert refused.value.code == "candidate_outside_patch_limits"
