"""cancel_jlens_task must stop a pass@k run and a replication run (defect 2026-12-12).

Both tasks ran a loop over sets and items with NO cooperative cancel check. The worker is `--pool=solo`, so a revoke
is inert (see test_jlens_cancel.py): the row read `cancelled` while the run held the GPU to the end and blocked the
operator's readouts. And the task's last write, `update_row(status="completed")`, is a terminal -> terminal move the
shared guard allows on purpose (for the janitors), so a run finishing after the cancel wrote `completed` over it.

The fix: a per-item check that raises `OperatorCancelled`, threaded through `measure_set` (the one loop both runs
share), and `finish_row` / `fail_row` that never rewrite a terminal row.
"""

from __future__ import annotations

import ast
import inspect
import textwrap
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from src.core.cancellation import OperatorCancelled
from src.services import jlens_eval_sets
from src.services import jlens_pass_at_k as pk
from src.workers import jlens_progress
from src.workers import jlens_replication_tasks as W
from tests.support.jlens_gate_fixtures import make_artifact
from tests.unit.test_jlens_gate_record import _model, registry  # noqa: F401 (fixture)
from tests.unit.test_jlens_replication_runs import COMMIT, MULTIHOP, POETRY, _items, _jlens, _loaded, _sets


class _Checker:
    """Cancels once `after` items have been allowed through; records every call."""

    def __init__(self, task_id, after):
        self.task_id, self.after, self.calls = task_id, after, []

    def raise_if_cancelled(self, detail=""):
        self.calls.append(detail)
        if len(self.calls) > self.after:
            raise OperatorCancelled("jlens_task", self.task_id, "cancelled", detail)


def _install(monkeypatch, after):
    made = []

    def factory(task_id):
        made.append(_Checker(task_id, after))
        return made[-1]

    monkeypatch.setattr(jlens_progress, "cancel_checker", factory)
    monkeypatch.setattr(jlens_progress, "update_row", lambda *a, **k: None)
    return made


def _count_forward_passes(monkeypatch):
    from src.services.jlens_readout_service import ReadoutService

    calls = []
    real = ReadoutService.token_ranks

    def counted(self, *a, **k):
        calls.append(1)
        return real(self, *a, **k)

    monkeypatch.setattr(ReadoutService, "token_ranks", counted)
    return calls


def test_a_pass_at_k_run_stops_at_the_next_item_and_writes_no_report(registry, monkeypatch):
    from src.api.v1.endpoints import jlens as endpoint
    from src.services.jlens_identity import file_digest

    ref = make_artifact(registry, "org/tiny")
    monkeypatch.setattr(endpoint, "_jacobian_transport", lambda loaded, slug, use: _jlens())
    monkeypatch.setattr(jlens_eval_sets, "load_items", lambda name: {"multihop": MULTIHOP, "poetry": POETRY}[name])
    made = _install(monkeypatch, after=1)
    passes = _count_forward_passes(monkeypatch)
    task = SimpleNamespace(request=SimpleNamespace(id="t-pk"), update_state=MagicMock())

    with pytest.raises(OperatorCancelled):
        W.pass_at_k_run(task, loaded=_loaded(), slug=ref.slug, sets=["multihop", "poetry"], gpu=None)

    assert [c.task_id for c in made] == ["t-pk"], "the check must poll THIS task's row, once built"
    assert len(made[0].calls) == 2 and len(passes) == 1, "stopped before the second item's forward pass"
    assert "set poetry at item 1" in made[0].calls[-1], made[0].calls  # multihop's one item ran; poetry's did not
    assert pk.load_report(ref.directory, lens_sha256=file_digest(ref.lens_path)) is None


def test_a_cancel_is_never_recorded_as_a_failed_pass_at_k_set(monkeypatch):
    """`evaluate` records a failing set and goes on; a cancel must pass that `except Exception` and stop the run."""
    monkeypatch.setattr(pk, "measure", lambda *a, cancel_check=None, **k: cancel_check("x"))

    def stop(detail):
        raise OperatorCancelled("jlens_task", "t", "cancelled", detail)

    with pytest.raises(OperatorCancelled):
        pk.evaluate(object(), [], [0], sets=["multihop", "poetry"], cancel_check=stop)


def test_a_replication_run_stops_at_the_next_item(registry, monkeypatch):
    from src.api.v1.endpoints import jlens as endpoint

    ref = make_artifact(registry, "org/tiny")
    monkeypatch.setattr(endpoint, "_jacobian_transport", lambda loaded, slug, use: _jlens())
    monkeypatch.setattr(W, "load_set_items", _items(False))
    made = _install(monkeypatch, after=1)
    passes = _count_forward_passes(monkeypatch)
    task = SimpleNamespace(request=SimpleNamespace(id="task-r1"), update_state=MagicMock())

    with pytest.raises(OperatorCancelled):
        W.replicate(task, loaded=_loaded(), slug=ref.slug, sets=_sets(), reference_commit=COMMIT, k_max=4)

    assert [c.task_id for c in made] == ["task-r1"]
    assert len(made[0].calls) == 2 and len(passes) == 1, "stopped before the second item's forward pass"
    # The partial report it still writes never calls an unfinished set `measured` (053 review).
    from src.services import jlens_replication as rep

    stored = rep.list_reports(ref.directory)
    assert len(stored) == 1
    statuses = {s["name"]: (s["status"], s["reason"]) for s in stored[0]["sets"]}
    assert statuses["multihop"] == ("measured", None), statuses  # its one item ran before the cancel
    assert statuses["poetry"][0] == "failed" and "stopped" in statuses["poetry"][1], statuses


def test_an_uncancelled_run_polls_before_every_item(registry, monkeypatch):
    from src.api.v1.endpoints import jlens as endpoint

    ref = make_artifact(registry, "org/tiny")
    monkeypatch.setattr(endpoint, "_jacobian_transport", lambda loaded, slug, use: _jlens())
    monkeypatch.setattr(W, "load_set_items", _items(False))
    made = _install(monkeypatch, after=10**6)
    task = SimpleNamespace(request=SimpleNamespace(id="task-r1"), update_state=MagicMock())
    result = W.replicate(task, loaded=_loaded(), slug=ref.slug, sets=_sets(), reference_commit=COMMIT, k_max=4)
    assert result["report_id"] and all(s["status"] != "failed" for s in result["sets"])
    assert len(made[0].calls) == len(MULTIHOP) + len(POETRY)


# ── the last write never rewrites a terminal row ─────────────────────────────────────────────────────────────────


class _Row:
    def __init__(self, status):
        self.status, self.progress, self.error_message = status, 3.0, None
        self.started_at = self.completed_at = None


def _db_with(row):
    db = MagicMock()
    chain = db.query.return_value.filter.return_value.populate_existing.return_value
    chain.first.return_value = row
    chain.with_for_update.return_value.first.return_value = row
    ctx = MagicMock()
    ctx.__enter__.return_value = db
    ctx.__exit__.return_value = False
    return ctx


@pytest.mark.parametrize("terminal", ["cancelled", "failed", "completed"])
@pytest.mark.parametrize("write", ["finish", "fail"])
def test_the_tasks_own_terminal_write_never_rewrites_a_terminal_row(terminal, write):
    row = _Row(terminal)
    with patch("src.core.database.get_sync_db", return_value=_db_with(row)):
        if write == "finish":
            assert jlens_progress.finish_row("t1") is False
        else:
            jlens_progress.fail_row("t1", RuntimeError("late crash"))
    assert row.status == terminal and row.progress == 3.0 and row.error_message is None


def test_a_live_row_is_finished():
    row = _Row("running")
    with patch("src.core.database.get_sync_db", return_value=_db_with(row)):
        assert jlens_progress.finish_row("t1") is True
    assert row.status == "completed" and row.progress == 100.0


@pytest.mark.parametrize("task", [W.run_pass_at_k_task, W.run_replication_task])
def test_both_tasks_finish_through_the_guarded_write(task):
    """WIRING: the task body's completion goes through `finish_row`, once, and never a bare update_row."""
    fn = inspect.unwrap(task.run if hasattr(task, "run") else task)
    tree = ast.parse(textwrap.dedent(inspect.getsource(fn)))
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)]
    finishes = [c for c in calls if c.func.attr == "finish_row"]
    assert len(finishes) == 1 and ast.unparse(finishes[0].args[0]) == "self.request.id"
    assert not [c for c in calls if c.func.attr == "update_row"
                and any(k.arg == "status" and ast.unparse(k.value) == "'completed'" for k in c.keywords)]


@pytest.mark.parametrize("write", ["finish", "fail"])
def test_a_cancel_between_the_check_and_the_write_is_never_overwritten(write):
    """053 review: the check and the write share ONE locked session. Before, the check released its FOR UPDATE lock and
    the write opened a second session; a cancel landing in between was overwritten (terminal -> terminal is allowed).
    Modelled here as two sessions: the first sees `running`, any later one sees the operator's `cancelled`."""
    seen_live, after_cancel = _Row("running"), _Row("cancelled")
    sessions = [_db_with(seen_live), _db_with(after_cancel)]
    opened = []

    def factory():
        opened.append(1)
        return sessions[min(len(opened) - 1, 1)]

    with patch("src.core.database.get_sync_db", side_effect=factory):
        if write == "finish":
            jlens_progress.finish_row("t1")
        else:
            jlens_progress.fail_row("t1", RuntimeError("late crash"))
    assert after_cancel.status == "cancelled" and after_cancel.error_message is None
    assert len(opened) == 1, "the guarded write must not open a second session"
    # The write landed on the row read under the lock, inside that same transaction.
    assert seen_live.status == ("completed" if write == "finish" else "failed")
    sessions[0].__enter__.return_value.query.return_value.filter.return_value.populate_existing.return_value \
        .with_for_update.assert_called()


@pytest.mark.parametrize("module, finishes", [("src.workers.jlens_fit_tasks", 5),  # 056: + the refit baseline
                                              ("src.workers.jlens_consumer_check_tasks", 2)])
def test_every_jlens_completion_goes_through_the_guarded_write(module, finishes):
    """053 review: the fit (incl. measure-only) and consumer-check tasks wrote `completed` with a bare update_row, so a
    cancel landing after the fitter's last poll was overwritten (terminal -> terminal is allowed). Each completion is
    `finish_row(self.request.id)`, counted, and no bare `update_row(status="completed")` remains in the module."""
    import importlib

    tree = ast.parse(inspect.getsource(importlib.import_module(module)))
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)]
    done = [c for c in calls if c.func.attr == "finish_row"]
    assert len(done) == finishes and all(ast.unparse(c.args[0]) == "self.request.id" for c in done)
    assert not [c for c in calls if c.func.attr == "update_row"
                and any(k.arg == "status" and ast.unparse(k.value) == "'completed'" for k in c.keywords)]
