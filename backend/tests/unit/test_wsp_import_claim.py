# ruff: noqa: F811 - pytest fixtures imported from the W-2 test files are redefined as arguments
"""Two experiment-import POSTs close together queue one import (train W-5, debt 5, D1).

Review W-2's guard (`experiment_import_in_progress`) read the earlier import's task row, which is recorded only after
miForge's documents are fetched and the task queued: two POSTs inside that window both passed it and both queued (two
derived probes). Now the route takes the experiment row `FOR UPDATE`, checks the task row and a live claim, and writes
its claim in the same transaction; the claim is replaced by the task id, or given back when the request ends without
one; a claim older than `IMPORT_CLAIM_TTL_S` is a dead request's and does not block.

Through the LIVE app on the test database, the fake miForge of `test_wsp_experiment_routes.py`. Controls (record
`0xcc/reviews/train_w5_2026-11-29.md`): the claim not written → the concurrent test red; `with_for_update` removed from
the check → the lock test red; the release removed → the failed-fetch test red.
"""
from __future__ import annotations

import asyncio
import time
from datetime import timedelta

import pytest

from tests.support.wsp_world import sync_db  # noqa: F401 (fixture)
from tests.unit.test_wsp_experiment_routes import ACK, _call, forge, verdicted  # noqa: F401 (fixtures)

pytestmark = pytest.mark.asyncio


def _slow_fetch(forge, seconds: float) -> None:
    """miForge's verdict snapshot answers after `seconds`: the window between the check and the recorded task id."""
    original = forge.handler

    def slow(request):
        if request.url.path.endswith("/run-document"):
            time.sleep(seconds)
        return original(request)

    forge.handler = slow


def _ack(sync_db, experiment_id):
    from src.models.wsp import WspExperiment

    sync_db.expire_all()
    return sync_db.query(WspExperiment).filter(WspExperiment.id == experiment_id).one().import_acknowledgement or {}


async def test_two_posts_inside_the_fetch_window_queue_one_import(sync_db, forge, verdicted, monkeypatch):
    _slow_fetch(forge, 0.6)
    path = f"/api/v1/wsp/experiments/{verdicted.row.id}/import"
    first, second = await asyncio.gather(_call("POST", path, {"acknowledgement": ACK}),
                                         _call("POST", path, {"acknowledgement": ACK}))
    codes = sorted([first.status_code, second.status_code])
    assert codes == [202, 409], (first.text, second.text)
    refused = first if first.status_code == 409 else second
    assert refused.json()["detail"]["code"] == "experiment_import_in_progress"
    assert refused.json()["detail"]["task_id"] is None
    assert len(verdicted.queued) == 1
    ack = _ack(sync_db, verdicted.row.id)
    assert ack.get("task_id") == "celery-1" and "claim" not in ack, ack


async def test_the_check_waits_for_the_rows_lock(sync_db, forge, verdicted):
    """Another transaction holds the row (as a concurrent POST's check does): this POST waits for it, then reads what
    that transaction wrote (its claim) and refuses. Without the lock it read the row before the claim and queued."""
    from sqlalchemy.orm import sessionmaker

    from src.core.clock import utc_now
    from src.models.wsp import WspExperiment

    holder = sessionmaker(bind=sync_db.get_bind())()
    try:
        row = holder.query(WspExperiment).filter(WspExperiment.id == verdicted.row.id).with_for_update().one()
        post = asyncio.create_task(_call("POST", f"/api/v1/wsp/experiments/{verdicted.row.id}/import",
                                         {"acknowledgement": ACK}))
        await asyncio.sleep(0.8)
        assert not post.done(), post.result().text if post.done() else ""
        assert forge.calls("GET", r"/run-document$") == []
        row.import_acknowledgement = {"claim": {"token": "other", "at": utc_now().isoformat()}}
        holder.commit()
        answer = await asyncio.wait_for(post, timeout=30)
    finally:
        holder.rollback()
        holder.close()
    assert answer.status_code == 409, answer.text
    assert answer.json()["detail"]["code"] == "experiment_import_in_progress"
    assert verdicted.queued == []


async def test_a_post_that_fails_gives_its_claim_back(sync_db, forge, verdicted):
    path = f"/api/v1/wsp/experiments/{verdicted.row.id}/import"
    stored = dict(forge.snapshots)
    forge.snapshots.clear()   # miForge has no snapshot for the verdict: refused, nothing queued
    failed = await _call("POST", path, {"acknowledgement": ACK})
    assert failed.status_code >= 400 and verdicted.queued == [], failed.text
    assert "claim" not in _ack(sync_db, verdicted.row.id)
    forge.snapshots.update(stored)
    again = await _call("POST", path, {"acknowledgement": ACK})
    assert again.status_code == 202 and len(verdicted.queued) == 1, again.text


async def test_a_dead_requests_claim_does_not_block(sync_db, forge, verdicted):
    from src.api.v1.endpoints import wsp_experiments as route
    from src.core.clock import utc_now
    from src.models.wsp import WspExperiment

    stale = (utc_now() - timedelta(seconds=route.IMPORT_CLAIM_TTL_S + 60)).isoformat()
    sync_db.query(WspExperiment).filter(WspExperiment.id == verdicted.row.id).update(
        {"import_acknowledgement": {"claim": {"token": "dead", "at": stale}}})
    sync_db.commit()
    answer = await _call("POST", f"/api/v1/wsp/experiments/{verdicted.row.id}/import", {"acknowledgement": ACK})
    assert answer.status_code == 202 and len(verdicted.queued) == 1, answer.text
    live = utc_now().isoformat()
    sync_db.query(WspExperiment).filter(WspExperiment.id == verdicted.row.id).update(
        {"import_acknowledgement": {"claim": {"token": "live", "at": live}}})
    sync_db.commit()
    blocked = await _call("POST", f"/api/v1/wsp/experiments/{verdicted.row.id}/import", {"acknowledgement": ACK})
    assert blocked.status_code == 409 and len(verdicted.queued) == 1, blocked.text
