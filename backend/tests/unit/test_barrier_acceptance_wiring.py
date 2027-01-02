"""070 FR-070.8 wiring (FTASKS 9.4, 9.5, 9.6; FTID §7 item 11): every registration read from the LIVE object.

* the task is in the live Celery app's registry under its name, routed to the queue `run_probe_monitor` takes, with
  its `@gpu_job` spec (`barrier_acceptance`, `can_split=True`, D37), cooperative cancel and the terminal-row guard;
* the cancel scope is registered and something polls it (the service's per-batch and per-row checks);
* the POST route spends `start_barrier_acceptance` (the live route's dependency) and that action is in
  `REST_GATED_ACTIONS`; the route dispatches ONCE with its payload (`test_barrier_acceptance_routes.py`);
* the stuck-row reaper fails an acceptance silent past the window and leaves a fresh one.
"""
from __future__ import annotations

import fnmatch
from datetime import timedelta
from types import SimpleNamespace

NAME = "src.workers.barrier_acceptance_tasks.run_barrier_acceptance"


def test_task_registered_in_live_celery_app():
    from src.core.celery_app import celery_app
    from src.workers import barrier_acceptance_tasks as W

    celery_app.loader.import_default_modules()
    assert NAME in celery_app.tasks and celery_app.tasks[NAME].name == W.run_barrier_acceptance.name
    queues = [config.get("queue") for pattern, config in (celery_app.conf.task_routes or {}).items()
              if fnmatch.fnmatch(NAME, pattern)]
    run_queue = celery_app.conf.task_routes["src.workers.probe_monitor_tasks.run_probe_monitor"]["queue"]
    assert queues == [run_queue]


def test_task_is_autodiscovered():
    """A fresh process that imports only the Celery app, as a worker does, finds the task: the module is in
    `autodiscover_tasks`, not registered by a test's own import."""
    import subprocess
    import sys

    code = ("from src.core.celery_app import celery_app\n"
            "celery_app.loader.import_default_modules()\n"
            f"print({NAME!r} in celery_app.tasks)\n")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=240)
    assert out.stdout.strip().splitlines()[-1:] == ["True"], out.stderr[-2000:]


def test_task_can_split():
    from src.core.celery_app import celery_app
    from src.services.gpu_dispatch import gpu_job_spec

    spec = gpu_job_spec(celery_app.tasks[NAME])
    assert spec is not None and spec.kind == "barrier_acceptance" and spec.can_split is True


def test_task_cancels_cooperatively_and_refuses_terminal_rows():
    from src.core.celery_app import celery_app

    run = celery_app.tasks[NAME].run
    chain, seen = run, {}
    while chain is not None:
        for attr in ("__refuses_terminal_row__", "__cooperative_cancel_scope__"):
            if hasattr(chain, attr):
                seen[attr] = getattr(chain, attr)
        chain = getattr(chain, "__wrapped__", None)
    assert seen == {"__refuses_terminal_row__": ("barrier_acceptance", "acceptance_id"),
                    "__cooperative_cancel_scope__": "barrier_acceptance"}


def test_cancel_scope_registered():
    from src.core.cancellation import get_scope
    from src.models.probe_barrier_acceptance import ProbeBarrierAcceptance

    scope = get_scope("barrier_acceptance")
    assert scope.model() is ProbeBarrierAcceptance and "cancelled" in scope.terminal_values


def test_route_requires_consumed_approval():
    from src.core.approval_gate import _flat_dependencies, iter_routes
    from src.main import app

    path = "/api/v1/probe-monitors/probes/{probe_id}/barrier-acceptances"
    deps = [dep.call for p, route in iter_routes(app) if p == path and "POST" in route.methods
            for dep in _flat_dependencies(route.dependant)]
    assert [d.approval_action for d in deps if getattr(d, "is_require_consumed_approval", False)] == [
        "start_barrier_acceptance"]


def test_rest_gated_action_listed():
    from src.api.v1.endpoints.mcp_approvals import APPROVABLE_TOOLS, REST_GATED_ACTIONS, Execution

    assert "start_barrier_acceptance" in REST_GATED_ACTIONS
    assert APPROVABLE_TOOLS["start_barrier_acceptance"] == (Execution.CALLER, None)


def test_the_four_routes_are_live():
    from src.core.approval_gate import iter_routes
    from src.main import app

    live = {(m, p) for p, route in iter_routes(app) for m in route.methods}
    base = "/api/v1/probe-monitors"
    assert {("POST", f"{base}/probes/{{probe_id}}/barrier-acceptances"),
            ("GET", f"{base}/probes/{{probe_id}}/barrier-acceptances"),
            ("GET", f"{base}/barrier-acceptances/{{acceptance_id}}"),
            ("POST", f"{base}/barrier-acceptances/{{acceptance_id}}/cancel")} <= live


# ── the reaper (9.6) ──────────────────────────────────────────────────────────────────────────────────────────────


class _Query:
    def __init__(self, rows):
        self.rows = rows

    def filter(self, *_a):
        return self

    def all(self):
        return list(self.rows)


class _DB:
    def __init__(self, by_model):
        self.by_model = by_model
        self.commits = 0

    def query(self, model):
        return _Query(self.by_model.get(model.__name__, []))

    def commit(self):
        self.commits += 1


def test_reaper_fails_a_silent_acceptance(monkeypatch):
    from contextlib import contextmanager

    from src.core.clock import utc_now
    from src.workers import cleanup_stuck_probe_monitor_runs as reaper

    old = utc_now() - timedelta(minutes=reaper.STUCK_THRESHOLD_MINUTES + 5)
    silent = SimpleNamespace(id="pba_1", status="running", stage="generating_unsafe", updated_at=old,
                             celery_task_id=None, progress=12.0, recommended_alpha=0.5, alpha_range=[0.1, 0.5],
                             completed_at=None, error_message=None)
    alive = SimpleNamespace(id="pba_2", status="running", stage="judging", updated_at=old, celery_task_id="t",
                            progress=40.0, recommended_alpha=None, alpha_range=None, completed_at=None,
                            error_message=None)
    db = _DB({"ProbeBarrierAcceptance": [silent, alive]})
    monkeypatch.setattr(reaper, "_looks_alive", lambda row, kind, minutes: row is alive and kind == "barrier_acceptance")

    @contextmanager
    def get_db(_self=None):
        yield db

    monkeypatch.setattr(reaper.cleanup_stuck_probe_monitor_runs_task, "get_db", get_db, raising=False)
    out = reaper.cleanup_stuck_probe_monitor_runs_task.run()
    assert out["barrier_acceptances"] == 1
    assert silent.status == "failed" and silent.recommended_alpha is None and silent.alpha_range is None
    assert "stopped reporting" in silent.error_message and silent.completed_at is not None
    assert alive.status == "running"


class _EvaluatingQuery:
    """A query that APPLIES the filters the reaper builds (debt A8): each is `column < value` or `column IN (...)`,
    evaluated on the rows' attributes. Anything else raises, so a filter this fake cannot read fails the test rather
    than passing every row through."""

    def __init__(self, rows):
        self.rows = list(rows)

    def filter(self, *exprs):
        import operator

        from sqlalchemy.sql import operators as sql_ops

        for expr in exprs:
            column, op, bound = expr.left.key, expr.operator, expr.right.value
            if op is sql_ops.in_op:
                self.rows = [r for r in self.rows if getattr(r, column) in bound]
            elif op is operator.lt:
                self.rows = [r for r in self.rows if getattr(r, column) < bound]
            else:
                raise AssertionError(f"the fake cannot evaluate {op} on {column}")
        return self

    def all(self):
        return list(self.rows)


def test_the_reaper_window_is_the_runs_90_minutes_on_updated_at(monkeypatch):
    """The acceptance filter really applies: of two silent rows (no live task, progress stalled), the one last
    updated 100 minutes ago is reaped and the one updated 75 minutes ago is left — though it was CREATED 200 minutes
    ago and is past the judges' 60-minute window. A finished row older than both is never touched."""
    from contextlib import contextmanager

    from src.core.clock import utc_now
    from src.workers import cleanup_stuck_probe_monitor_runs as reaper

    assert reaper.STUCK_THRESHOLD_MINUTES == 90 and reaper.JUDGE_STUCK_THRESHOLD_MINUTES == 60
    now = utc_now()

    def row(id_, status, updated, created):
        return SimpleNamespace(id=id_, status=status, stage="judging", updated_at=now - timedelta(minutes=updated),
                               created_at=now - timedelta(minutes=created), celery_task_id=None, progress=10.0,
                               recommended_alpha=None, alpha_range=None, completed_at=None, error_message=None)

    stale = row("pba_old", "running", 100, 100)
    recent = row("pba_recent", "running", 75, 200)
    done = row("pba_done", "succeeded", 300, 300)
    asked = []
    monkeypatch.setattr(reaper, "_looks_alive", lambda r, kind, minutes: asked.append(r.id) or False)

    class DB(_DB):
        def query(self, model):
            return _EvaluatingQuery(self.by_model.get(model.__name__, []))

    db = DB({"ProbeBarrierAcceptance": [stale, recent, done]})

    @contextmanager
    def get_db(_self=None):
        yield db

    monkeypatch.setattr(reaper.cleanup_stuck_probe_monitor_runs_task, "get_db", get_db, raising=False)
    out = reaper.cleanup_stuck_probe_monitor_runs_task.run()
    assert out["barrier_acceptances"] == 1 and asked == ["pba_old"]
    assert stale.status == "failed" and recent.status == "running" and done.status == "succeeded"


# ── the worker's card release and its scrubbed failure (review items 10, 13) ────────────────────────────────────


def _innermost(task):
    fn = task.run
    while getattr(fn, "__wrapped__", None) is not None:
        fn = fn.__wrapped__
    return fn


def _worker_world(monkeypatch, run_acceptance):
    from contextlib import contextmanager

    import src.services.jlens_model_registry as registry
    import src.services.steering_core as core
    import src.workers.jlens_progress as progress
    from src.core import cancellation
    from src.services import barrier_acceptance as service
    from src.workers import barrier_acceptance_tasks as W

    row = SimpleNamespace(id="pba_1", status="running", gpu_uuid=None, gpu_uuids=None, environment=None,
                          error_message=None, recommended_alpha=0.5, alpha_range=[0.1, 0.5], completed_at=None)
    record = SimpleNamespace(id="m_1", revision="r")

    class Q:
        def __init__(self, model):
            self.model = model

        def filter(self, *_a):
            return self

        def update(self, *_a, **_k):
            return 1

        def first(self):
            return record if self.model.__name__ == "Model" else row

    class DB:
        def query(self, model):
            return Q(model)

        def commit(self):
            pass

    @contextmanager
    def get_db():
        yield DB()

    placement = SimpleNamespace(device="cpu", uuids=["GPU-x"])
    released = []
    monkeypatch.setattr(progress, "place_on_card", lambda *a, **k: placement)
    monkeypatch.setattr(progress, "release_card", lambda p: released.append(p))
    monkeypatch.setattr(registry, "estimate_weights_mb", lambda r: 1)
    monkeypatch.setattr(core, "load_model_and_structure", lambda *a, **k: (object(), object(), None, None, "cpu"))
    monkeypatch.setattr(cancellation, "cancel_checker", lambda *a, **k: None)
    monkeypatch.setattr(cancellation, "record_progress", lambda *a, **k: None)
    monkeypatch.setattr(service, "run_acceptance", run_acceptance)
    task = SimpleNamespace(get_db=get_db, request=SimpleNamespace(id="t-1"))
    return W, task, row, placement, released


def test_worker_releases_the_card_once(monkeypatch):
    """Item 10: the card placed for the model is released once, on success and on failure."""
    def ok(db, acceptance_id, model_loader=None, **_k):
        model_loader("m_1")
        return {"status": "completed"}

    W, task, _row, placement, released = _worker_world(monkeypatch, ok)
    assert _innermost(W.run_barrier_acceptance)(task, "pba_1") == {"status": "completed"}
    assert released == [placement]

    def boom(db, acceptance_id, model_loader=None, **_k):
        model_loader("m_1")
        raise RuntimeError("zq-SENTINEL-9911-qz in a prompt")

    W, task, row, placement, released = _worker_world(monkeypatch, boom)
    import pytest

    with pytest.raises(RuntimeError):
        _innermost(W.run_barrier_acceptance)(task, "pba_1")
    assert released == [placement]
    # Item 13: the stored message is the type and a fixed sentence, never the exception's text.
    assert row.status == "failed" and row.error_message.startswith("RuntimeError ")
    assert "SENTINEL" not in row.error_message and row.recommended_alpha is None


def test_worker_records_the_revision_of_the_weights_on_disk(monkeypatch):
    """Live 2026-12-30 (`pba_871d5e3608fc`): `getattr(record, "revision", None)` recorded null for every run, because
    the Model row has no revision column. The commit comes from `model_revision`, which reads the weights on disk."""
    import src.services.jlens_identity as identity
    from src.models.model import Model

    assert not hasattr(Model, "revision")

    def ok(db, acceptance_id, model_loader=None, **_k):
        model_loader("m_1")
        return {"status": "completed"}

    seen = []
    for answer in (("c" * 40, None), (None, "ambiguous_snapshots")):
        W, task, row, _placement, _released = _worker_world(monkeypatch, ok)
        monkeypatch.setattr(identity, "model_revision", lambda r, a=answer: seen.append(r) or a)
        _innermost(W.run_barrier_acceptance)(task, "pba_1")
        assert (row.environment["model_revision"], row.environment["model_revision_unrecorded"]) == answer
    assert len(seen) == 2 and all(r is not None for r in seen)
