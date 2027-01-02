"""Every worker module that registers a Celery task is in the worker's autodiscover list (ENH-016 055 review).

A Celery worker learns a task only from the modules `celery_app.autodiscover_tasks([...])` names. A module left out
still imports fine in every test (each test imports it to call its task), so the suite stays green while the deployed
worker answers "unregistered task" and the job never runs: a silent failure. The 055 controls found exactly that
survivor: removing `src.workers.jlens_comparison_tasks` from the list turned nothing red.

The list is read from the live call: `autodiscover_tasks` is intercepted while `src.core.celery_app` is re-executed
in a fresh module object, so the guard reads what the worker would receive, not a regex over the source. The task
modules are derived from the live registry after importing every `src.workers` module.
"""
from __future__ import annotations

import importlib
import importlib.util
import pkgutil

from celery import Celery


def _autodiscover_list(monkeypatch) -> list[str]:
    seen: list[list[str]] = []
    monkeypatch.setattr(Celery, "autodiscover_tasks",
                        lambda self, packages=None, *a, **k: seen.append(list(packages or [])))
    spec = importlib.util.find_spec("src.core.celery_app")
    module = importlib.util.module_from_spec(spec)
    from src.core.celery_app import celery_app as live

    try:
        spec.loader.exec_module(module)  # a fresh copy; the imported app is untouched
    finally:
        live.set_current()  # the copy's Celery() made itself current; the live app is current again
        live.set_default()
    assert len(seen) == 1, f"expected one autodiscover_tasks call, saw {len(seen)}"
    assert len(seen[0]) > 30, "the autodiscover list read as nearly empty: the guard would check nothing"
    return seen[0]


def _task_modules() -> set[str]:
    import src.workers as workers
    from src.core.celery_app import celery_app

    names = {f"src.workers.{m.name}" for m in pkgutil.iter_modules(workers.__path__)}
    for name in names:
        importlib.import_module(name)
    found = set()
    for task in celery_app.tasks.values():
        module = getattr(getattr(task, "run", None), "__module__", None) or getattr(task, "__module__", None)
        if module in names:
            found.add(module)
    assert "src.workers.jlens_comparison_tasks" in found, "the task scan found no 055 task: the guard is vacuous"
    return found


def test_every_task_module_is_autodiscovered(monkeypatch):
    listed = set(_autodiscover_list(monkeypatch))
    missing = sorted(_task_modules() - listed)
    assert not missing, f"task modules the worker never loads: {missing}; add each to autodiscover_tasks"
