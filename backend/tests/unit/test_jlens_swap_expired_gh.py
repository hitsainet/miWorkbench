"""G-H/G-L (2026-12-21): swap-demo runs from before the run row kept figures (2026-12-19) read PENDING for ever,
because Celery answers PENDING for a task whose result expired. A forgotten dispatch now settles from evidence:

* the task's own kept result (`task_results`), when it holds every figure -> SUCCESS, kept on the run;
* its task-queue row: completed -> RESULT_EXPIRED (terminal, no figures), failed -> FAILURE, cancelled -> REVOKED;
* no row, and the run older than the backend's expiry -> RESULT_EXPIRED; otherwise still PENDING.

No figure is ever invented: RESULT_EXPIRED carries none.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from src.services import jlens_swap_demo as sd
from src.services import task_results

FIGURES = {"intervened_top1": {"rate": 0.5}, "control_top1": {"rate": 0.0}, "baseline_top1": {"rate": 0.0},
           "separated_from_control": True, "separation_attainable": True, "n_trials": 8,
           "excess_top1_over_control": 0.5}
OLD = datetime.now(timezone.utc) - timedelta(days=3)
NEW = datetime.now(timezone.utc) - timedelta(minutes=5)


@pytest.fixture
def forgotten(monkeypatch):
    """Celery has forgotten every task; nothing is kept on disk or in rows unless a test says so."""
    kept: list = []
    state = SimpleNamespace(own=None, row=None, kept=kept)
    monkeypatch.setattr(sd, "result_of", lambda task_id: {"state": "PENDING"})
    monkeypatch.setattr(task_results, "read", lambda task_id, root=None: state.own)
    monkeypatch.setattr(sd, "_row_status", lambda task_id: state.row)
    monkeypatch.setattr(sd, "persist_dispatch_result", lambda run, task, res: kept.append((run, task, res)) or True)
    return state


def test_a_finished_task_whose_figures_are_gone_is_expired_not_pending(forgotten):
    forgotten.row = "completed"
    answer = sd.dispatch_result("jsr_1", {"task_id": "t1"}, NEW)
    assert answer["state"] == "RESULT_EXPIRED"
    assert answer["figures_kept"] is False and answer["next"] == "run_jlens_swap_demo"
    assert "Run the demo again" in answer["message"] or "run_jlens_swap_demo" in answer["message"]
    assert not set(sd.FIGURE_KEYS) & set(answer)  # no figure is invented
    assert forgotten.kept == []


@pytest.mark.parametrize("row, state", [("failed", "FAILURE"), ("cancelled", "REVOKED")])
def test_a_failed_or_cancelled_task_says_so(forgotten, row, state):
    forgotten.row = row
    assert sd.dispatch_result("jsr_1", {"task_id": "t1"}, OLD)["state"] == state


def test_no_row_and_an_old_run_is_expired(forgotten):
    assert sd.dispatch_result("jsr_1", {"task_id": "t1"}, OLD)["state"] == "RESULT_EXPIRED"


@pytest.mark.parametrize("row", [None, "queued", "running"])
def test_a_recent_or_waiting_task_stays_pending(forgotten, row):
    forgotten.row = row
    when = NEW if row is None else OLD
    assert sd.dispatch_result("jsr_1", {"task_id": "t1"}, when) == {"state": "PENDING"}


def test_the_tasks_own_kept_result_recovers_the_real_figures_and_keeps_them(forgotten):
    forgotten.own = dict(FIGURES, layers=[3])
    forgotten.row = "completed"
    answer = sd.dispatch_result("jsr_1", {"task_id": "t1"}, OLD)
    assert answer == {"state": "SUCCESS", **FIGURES}
    assert forgotten.kept == [("jsr_1", "t1", answer)]


def test_a_compacted_kept_result_is_not_taken_as_figures(forgotten):
    # `task_results.compact` keeps top-level scalars only: every figure key may be present, the rates as None.
    forgotten.own = {**dict.fromkeys(sd.FIGURE_KEYS), "n_trials": 8, "omitted": True,
                     "omitted_keys": ["intervened_top1"]}
    forgotten.row = "completed"
    assert sd.dispatch_result("jsr_1", {"task_id": "t1"}, OLD)["state"] == "RESULT_EXPIRED"


def test_kept_figures_on_the_run_win(forgotten):
    kept = {"state": "SUCCESS", **FIGURES}
    forgotten.row = "completed"
    assert sd.dispatch_result("jsr_1", {"task_id": "t1", "result": kept}, OLD) is kept


def test_the_list_answer_passes_the_runs_age(forgotten):
    """Wiring: `_demo_answer` (GET /jlens/swap-demos, list_jlens_swap_demos, the card) hands the run's created_at to
    the settlement; without it a pre-persistence run with no task row would read PENDING for ever."""
    from src.api.v1.endpoints.jlens_records import _demo_answer

    demo = SimpleNamespace(id="jsd_1", name="n", model_id="m", lens_slug="l", lens_sha256="a" * 64,
                           pair_source={"kind": "inline", "rows": []}, layers=None, bases=["unembedding"],
                           positions="all", alpha=1.0, control_seed=0, created_at=None)
    run = SimpleNamespace(id="jsr_1", lens_slug="l", lens_sha256="a" * 64, method={}, gate=None, created_at=OLD,
                          dispatches=[{"task_id": "t1", "group": "g"}])
    [answered] = _demo_answer(demo, [run])["runs"]
    assert answered["dispatches"][0]["result"]["state"] == "RESULT_EXPIRED"


def test_the_tool_and_the_contract_name_the_state():
    """The LIVE tool's description (the registry, not the source) and the answer model both name the state."""
    import asyncio

    from src.schemas.jlens_answers import JLensSwapDemoAnswer
    from tests.support import result_language_drive as drive

    assert "RESULT_EXPIRED" in JLensSwapDemoAnswer.model_fields["runs"].description
    mcp = drive.build("read,jlens")
    [tool] = [t for t in asyncio.run(mcp.list_tools()) if t.name == "list_jlens_swap_demos"]
    assert "RESULT_EXPIRED" in (tool.description or "") and "run_jlens_swap_demo" in tool.description
