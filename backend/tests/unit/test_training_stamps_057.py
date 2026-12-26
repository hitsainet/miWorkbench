"""A training the 057 trainer completes is stamped ``057.l1_default`` and ``057.topk_loss`` (feature 057, FTASKS 4.5;
FTDD section 3), in the transaction that marks it complete, so the re-run list leaves it out.

Controls: drop the ``stamp_sync`` line from ``complete_training_row`` (``test_completing_a_row_stamps_it`` red); remove
the worker's call to ``complete_training_row`` (``test_the_worker_completes_through_the_stamping_helper`` red).
"""
from __future__ import annotations

import ast
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.services import math_fix_stamps as svc
from src.workers.training_tasks import complete_training_row

WORKER = Path(__file__).resolve().parents[2] / "src" / "workers" / "training_tasks.py"


@pytest.mark.asyncio
async def test_completing_a_row_stamps_it(async_session):
    row = SimpleNamespace(id="train_stamp057", status="running", progress=50.0, completed_at=None,
                          finalized_from_step=3)
    now = datetime.now(timezone.utc)
    await async_session.run_sync(lambda s: complete_training_row(s, row, now))
    assert (row.status, row.progress, row.completed_at, row.finalized_from_step) == ("completed", 100.0, now, None)
    assert await svc.stamps_for(async_session, "training", "train_stamp057") == ["057.l1_default", "057.topk_loss"]


@pytest.mark.asyncio
async def test_the_sync_stamp_merges_like_the_async_one(async_session):
    await svc.stamp(async_session, "training", "train_merge057", ["057.topk_loss"])
    await async_session.run_sync(lambda s: svc.stamp_sync(s, "training", "train_merge057", svc.TRAINING_FIXES))
    assert await svc.stamps_for(async_session, "training", "train_merge057") == ["057.topk_loss", "057.l1_default"]
    with pytest.raises(svc.UnknownFixError):
        await async_session.run_sync(lambda s: svc.stamp_sync(s, "training", "x", ["057.nope"]))


def test_the_worker_completes_through_the_stamping_helper():
    """The run's completion (the branch that sets ``finalized_from_step = None`` after the full-length export) goes
    through ``complete_training_row`` exactly once, and nothing else in the worker writes COMPLETED with a stamp-less
    ``finalized_from_step = None``."""
    tree = ast.parse(WORKER.read_text())
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
             and isinstance(n.func, ast.Name) and n.func.id == "complete_training_row"]
    assert len(calls) == 1
    args = [a.id if isinstance(a, ast.Name) else None for a in calls[0].args]
    assert args == ["db", "training", "completed_at"]
    resets = [n for n in ast.walk(tree) if isinstance(n, ast.Assign)
              and any(isinstance(t, ast.Attribute) and t.attr == "finalized_from_step" for t in n.targets)
              and isinstance(n.value, ast.Constant) and n.value.value is None]
    helper = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "complete_training_row")
    assert all(helper.lineno <= r.lineno <= helper.end_lineno for r in resets), "a completion bypasses the stamp"
