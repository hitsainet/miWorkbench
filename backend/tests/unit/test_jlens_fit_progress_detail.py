"""A running J-Lens fit's convergence is readable from its task record (2026-12-15).

The fit published prompts seen, the stop rule's value and its threshold only in its Celery meta, so get_task_status /
GET /task-queue/{id} answered a percentage and list_active_jobs read `progress_detail: null`. Pinned here:
  * the projection maths (`services/fit_convergence.py`);
  * the worker writes `progress_detail` to the row on each prompt AND puts the same dict in its Celery meta;
  * the row's column round-trips through GET /task-queue/{id} (what get_task_status answers);
  * list_active_jobs reads the Celery state's detail, falling back to the row's;
  * the answer contract declares the field (the MCP answer's typed schema).

NEGATIVE CONTROLS (run 2026-12-15, recorded in the commit/report): drop `progress_detail=detail` from the worker's
update_row call; drop `"progress_detail": detail` from its beat meta; drop the row field in `_serialize_task`; drop the
`**({"progress_detail": ...})` pass-through in `jlens_progress.update_row`; drop the row fallback in
`attach_live_progress`. Each turned a test here red.
"""
from __future__ import annotations

import asyncio
import json
import math
import uuid
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.support.wsp_world import sync_db  # noqa: F401 (fixture)

C = 0.4  # delta = C / n, so with a 0.002 threshold the projection is n* = 200
THRESHOLD = 0.002


# ── the projection maths ──────────────────────────────────────────────────────────────────────────────────────────


def test_c_is_the_least_squares_fit_of_delta_equals_c_over_n():
    from src.services.fit_convergence import fit_c

    points = [(n, C / n) for n in (100, 120, 150)]
    assert math.isclose(fit_c(points), C, rel_tol=1e-12)
    assert math.isclose(fit_c([(160, 0.0025)]), 0.0025 * 160)  # one point: c = delta * n
    assert fit_c([]) is None and fit_c([(100, 0.0), (120, None)]) is None


def test_the_projection_is_c_over_the_threshold_and_null_before_100_prompts():
    from src.services.fit_convergence import project_converged_at

    points = [(n, C / n) for n in (100, 110, 120)]
    assert project_converged_at(120, THRESHOLD, points) == 200
    assert project_converged_at(99, THRESHOLD, [(99, C / 99)]) is None
    assert project_converged_at(120, None, points) is None
    assert project_converged_at(120, 0.0, points) is None
    assert project_converged_at(120, THRESHOLD, []) is None


def test_the_tracker_reports_every_field_and_the_ratio():
    from src.services.fit_convergence import FIELDS, ConvergenceTracker

    tracker = ConvergenceTracker(convergence_delta=THRESHOLD, stop_rule="window_mean", stop_window=10,
                                 total_prompts=500)
    detail = None
    for n in (100, 125, 160):
        detail = tracker.detail(SimpleNamespace(prompts_seen=n, last_delta=C / n, converged=False,
                                                split_half_delta=0.03, prompts_skipped=2))
    assert set(detail) == set(FIELDS)
    assert detail["prompts_seen"] == 160 and detail["total_prompts"] == 500
    assert math.isclose(detail["delta_ratio"], (C / 160) / THRESHOLD)
    assert detail["projected_converged_at_prompt"] == 200
    assert (detail["stop_rule"], detail["stop_window"], detail["prompts_skipped"]) == ("window_mean", 10, 2)


# ── the worker writes it to the row and to its Celery meta ────────────────────────────────────────────────────────


@pytest.fixture(autouse=True)
def _fit_reads_a_fixed_identity(monkeypatch):
    """Mock rows have no files: the identity is the fixture's (as in test_jlens_fitter.py)."""
    from tests.support.jlens_gate_fixtures import hub_identity

    monkeypatch.setattr("src.services.jlens_identity.current_identity", lambda record: hub_identity())


def _run_fit(tmp_path, seen=(100, 120, 150)):
    from contextlib import contextmanager
    from unittest.mock import MagicMock, patch

    import torch

    import src.workers.jlens_fit_tasks as task_mod
    from src.workers import jlens_progress

    metas, rows = [], []

    class _Result:
        jacobians = {i: torch.eye(8, dtype=torch.float16) for i in (0, 1)}
        scales = {0: 1.0, 1: 1.0}
        prompts_seen = seen[-1]
        converged = False
        mean_seq_len = 10.0
        degenerate_layers: list = []
        position_spread_mean = 0.0
        position_spread_max = 0.0
        convergence_delta = THRESHOLD
        convergence_criterion = "running_mean_relative_change"
        stop_rule = "window_mean"
        stop_window = 10
        final_running_mean_change = C / seen[-1]
        split_half_delta = 0.05
        prompts_skipped = 0
        skip_first_positions = 16
        max_seq_len = 128
        state = None
        d_model = 8
        n_layers = 2

        @staticmethod
        def size_bytes():
            return 8 * 8 * 2 * 2

    class _Fitter:
        convergence_delta = THRESHOLD
        stop_rule = "window_mean"
        stop_window = 10

        def __init__(self, *_a, **_kw):
            pass

        def fit(self, _prompts, layers=None, on_progress=None, **_kw):
            for n in seen:
                on_progress(SimpleNamespace(prompts_seen=n, last_delta=C / n, converged=False,
                                            split_half_delta=0.04, run_prompts=n, prompts_skipped=1))
            return _Result()

    loaded = MagicMock()
    loaded.d_model, loaded.n_vocab, loaded.n_layers = 8, 64, 4
    loaded.name = "org/model"
    db = MagicMock()
    db.query.return_value.filter.return_value.first.return_value = MagicMock(repo_id="org/model")

    @contextmanager
    def fake_db():
        yield db

    def capture(*_a, **kw):
        if kw.get("meta"):
            metas.append(kw["meta"])

    def row_write(task_id, *a, **kw):
        rows.append(kw)
        return True

    with patch("src.ml.jlens_fitter.JacobianFitter", _Fitter), patch("src.core.database.get_sync_db", fake_db), \
            patch("src.services.jlens_model_registry.load_for_readout", return_value=loaded), \
            patch("torch.cuda.is_available", lambda: False), \
            patch.object(type(task_mod.settings), "jlens_artifacts_dir", property(lambda _s: tmp_path / "a")), \
            patch.object(task_mod.fit_jlens_artifact, "update_state", capture), \
            patch.object(jlens_progress, "update_row", row_write):
        task_mod.fit_jlens_artifact.run(model_id="m_1", prompts=["a"] * 500, convergence_delta=THRESHOLD)
    return metas, rows


def test_the_fit_writes_progress_detail_to_its_row_with_the_right_figures(tmp_path):
    _metas, rows = _run_fit(tmp_path)
    written = [r["progress_detail"] for r in rows if r.get("progress_detail") is not None]
    assert len(written) == 3, f"one row write per prompt, each carrying the reading: {rows}"
    last = written[-1]
    assert last["prompts_seen"] == 150 and last["total_prompts"] == 500
    assert math.isclose(last["last_delta"], C / 150) and last["convergence_delta"] == THRESHOLD
    assert math.isclose(last["delta_ratio"], (C / 150) / THRESHOLD)
    assert (last["stop_rule"], last["stop_window"], last["converged"]) == ("window_mean", 10, False)
    assert last["split_half_delta"] == 0.04 and last["prompts_skipped"] == 1
    assert last["projected_converged_at_prompt"] == 200
    assert written[0]["projected_converged_at_prompt"] == 200  # at 100 prompts: estimable from one point


def test_the_same_detail_travels_in_the_celery_meta(tmp_path):
    metas, rows = _run_fit(tmp_path)
    fitting = [m for m in metas if m.get("stage") == "fitting" and "progress_detail" in m]
    assert len(fitting) == 3, f"the Celery meta carries no progress_detail: {metas}"
    row_details = [r["progress_detail"] for r in rows if r.get("progress_detail") is not None]
    assert [m["progress_detail"] for m in fitting] == row_details


# ── the row round-trips through the record get_task_status answers ───────────────────────────────────────────────


@pytest.mark.asyncio
async def test_the_row_detail_is_in_the_task_record(client, sync_db):  # noqa: F811
    from src.models.task_queue import TaskQueue
    from src.services.fit_convergence import ConvergenceTracker
    from src.workers import jlens_progress

    task_id = f"fit-{uuid.uuid4().hex}"
    row_id = f"tq_{uuid.uuid4().hex[:12]}"
    sync_db.add(TaskQueue(id=row_id, task_id=task_id, task_type="jlens_fit", entity_id="m_1",
                          entity_type="model", status="queued", progress=0.0))
    sync_db.commit()
    try:
        detail = ConvergenceTracker(convergence_delta=THRESHOLD, stop_rule="window_mean", stop_window=10,
                                    total_prompts=500).detail(
            SimpleNamespace(prompts_seen=120, last_delta=C / 120, converged=False))
        assert jlens_progress.update_row(task_id, status="running", progress=24.0, progress_detail=detail,
                                         db=sync_db)
        r = await client.get(f"/api/v1/task-queue/{row_id}")
        assert r.status_code == 200, r.text
        got = r.json()["data"]["progress_detail"]
        assert got["prompts_seen"] == 120 and got["projected_converged_at_prompt"] == 200
        assert math.isclose(got["delta_ratio"], (C / 120) / THRESHOLD)
    finally:
        sync_db.query(TaskQueue).filter(TaskQueue.id == row_id).delete()
        sync_db.commit()


# ── list_active_jobs ──────────────────────────────────────────────────────────────────────────────────────────────


def test_live_progress_detail_reads_the_fits_celery_meta(monkeypatch):
    import celery.result

    from src.services import active_jobs

    detail = {"prompts_seen": 120, "projected_converged_at_prompt": 200}

    class _Result:
        def __init__(self, *_a, **_k):
            self.info = {"stage": "fitting", "prompts_seen": 120, "progress_detail": detail}

    monkeypatch.setattr(celery.result, "AsyncResult", _Result)
    assert active_jobs.live_progress_detail("t1") == detail


def test_a_running_fit_shows_the_live_detail_else_the_rows(monkeypatch):
    from src.services import active_jobs

    live = {"t_live": {"prompts_seen": 130}, "t_row": None}
    monkeypatch.setattr(active_jobs, "live_progress_detail", lambda task_id: live[task_id])
    jobs = [
        {"kind": "task_queue", "status": "running", "task_id": "t_live", "progress_detail": {"prompts_seen": 1}},
        {"kind": "task_queue", "status": "running", "task_id": "t_row", "progress_detail": {"prompts_seen": 120}},
    ]
    asyncio.run(active_jobs.attach_live_progress(jobs))
    assert jobs[0]["progress_detail"] == {"prompts_seen": 130}
    assert jobs[1]["progress_detail"] == {"prompts_seen": 120}, "the row's reading was dropped"


# ── the MCP answer's typed schema ─────────────────────────────────────────────────────────────────────────────────


def test_the_answer_contract_types_the_fit_detail():
    root = Path(__file__).resolve().parents[3]
    contract = json.loads((root / "docs/schemas/miworkbench-answers-v1.json").read_text())
    assert contract["responses"]["GET /api/v1/task-queue/{task_queue_id}"]["200"] == {
        "$ref": "#/$defs/TaskQueueResponse"}
    field = json.dumps(contract["$defs"]["TaskQueueData"]["properties"]["progress_detail"])
    assert "FitProgressDetail" in field, field
    props = contract["$defs"]["FitProgressDetail"]["properties"]
    assert {"projected_converged_at_prompt", "delta_ratio", "last_delta", "convergence_delta"} <= set(props)
