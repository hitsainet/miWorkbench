"""A steering acceptance that fails BEFORE any prompt is read keeps its error text (live acceptance 2026-12-30).

`pba_40540761a2b8` failed in its loading stage and stored only "ModelLoadError (the message is withheld ...)": a load
failure quotes no prompt, but the text was withheld anyway, and with the cluster API down the worker log could not be
read, so the failure could not be diagnosed. From the rendering stage on the text stays withheld (FR-070.8).
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from src.services import barrier_acceptance as A

SENTINEL = "SENTINEL-7c1e-text-of-the-exception"


def test_a_failure_while_loading_keeps_its_text():
    out = A.safe_error(RuntimeError(SENTINEL), stage="loading")
    assert out.startswith("RuntimeError while loading: ") and SENTINEL in out


@pytest.mark.parametrize("stage", [None, "rendering", "generating", "judging", "scoring", "anything-new"])
def test_a_failure_from_rendering_on_withholds_its_text(stage):
    out = A.safe_error(RuntimeError(SENTINEL), stage=stage)
    assert SENTINEL not in out and out.startswith("RuntimeError (the message is withheld")


def test_the_default_withholds():
    """A caller that does not say where it failed withholds."""
    assert SENTINEL not in A.safe_error(ValueError(SENTINEL))


class _Query:
    def __init__(self, row):
        self.row = row

    def filter(self, *_a, **_k):
        return self

    def update(self, *_a, **_k):
        self.row.status = "running"
        return 1

    def first(self):
        return self.row


class _Session:
    def __init__(self, row):
        self.row, self.commits = row, 0

    def query(self, *_a, **_k):
        return _Query(self.row)

    def commit(self):
        self.commits += 1


def _run_worker(monkeypatch, fail_at_stage):
    """Run the REAL task body (decorators peeled) with a stub service that reaches `fail_at_stage` and raises."""
    import contextlib

    import src.core.cancellation as C
    from src.core.celery_app import celery_app

    row = SimpleNamespace(id="pba_t", status="pending", error_message=None, recommended_alpha=1.0,
                          alpha_range=[0, 1], completed_at=None)
    session = _Session(row)
    monkeypatch.setattr(C, "record_progress", lambda *a, **k: True)
    monkeypatch.setattr(C, "cancel_checker", lambda *a, **k: None)

    def fake_run(db, acceptance_id, *, model_loader, on_stage, cancel_check):
        on_stage("loading", 0.02)
        if fail_at_stage != "loading":
            on_stage(fail_at_stage, 0.05)
        raise RuntimeError(SENTINEL)

    monkeypatch.setattr(A, "run_acceptance", fake_run)
    body = celery_app.tasks["src.workers.barrier_acceptance_tasks.run_barrier_acceptance"].run
    while getattr(body, "__wrapped__", None) is not None:
        body = body.__wrapped__
    task = SimpleNamespace(get_db=lambda: contextlib.nullcontext(session), request=SimpleNamespace(id="celery-t"))
    with pytest.raises(RuntimeError):
        body(task, "pba_t", "auto")
    assert row.status == "failed" and row.recommended_alpha is None
    return row.error_message


def test_the_worker_keeps_a_load_failures_text(monkeypatch):
    msg = _run_worker(monkeypatch, "loading")
    assert SENTINEL in msg and "while loading" in msg


def test_the_worker_withholds_after_rendering(monkeypatch):
    msg = _run_worker(monkeypatch, "rendering")
    assert SENTINEL not in msg and "withheld" in msg
