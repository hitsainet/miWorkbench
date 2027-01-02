"""Stranded task-queue rows and the GPU hand-off loop (2026-12-13).

What the operator saw: a J-Lens readout row (`tq_2d91b78335b9`) sat `queued` for 3+ hours after its MCP caller's
own wait gave up; it was then cancelled and its row deleted (204), and after a rollout the worker ran the message
again. The same afternoon a band report pinned to the 3090 handed itself back to its own card's queue every 30 s
while the card showed 24,370 of 24,576 MB free.

MUTATION CONTROLS (each was run and went red; see the branch's commit message):
  * task_queue.delete_task: drop the `status in ("queued", "running")` 409       -> TestDelete live-row tests fail
  * task_queue.delete_task: drop the cancelled+PENDING 409                       -> test_cancelled_pending fails
  * cleanup_task_queue: back to `status == "completed"`                          -> test_cleanup_deletes_old_cancelled fails
  * ClaimContext.precheck: back to `gpu_leases.live_leases(db)`                  -> TestDeadLease.test_runs fails
  * refuses_terminal_row: drop the row_seen branch                               -> TestDeletedRow.test_refused fails
  * requeue: drop the ROW_SEEN_HEADER stamp                                      -> test_requeue_stamps fails
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from src.services import gpu_job_claim as gjc
from src.services.gpu_job_claim import ClaimContext, JobHandoff
from src.services.gpu_placement import GpuCard

UUID = "GPU-247aa582-0d1b-e161-8156-983ed1fefc57"


# ── DELETE /task-queue/{id} ─────────────────────────────────────────────────────────────────────────────
class TestDelete:
    @pytest.fixture
    def route(self, monkeypatch):
        from src.api.v1.endpoints import task_queue as tq

        state = {"row": None, "pending": False, "deleted": []}

        async def get_task_by_id(db, task_queue_id):
            return state["row"]

        async def delete_task(db, task_queue_id):
            state["deleted"].append(task_queue_id)
            return True

        async def still_queued(task_id):
            return state["pending"]

        monkeypatch.setattr(tq.TaskQueueService, "get_task_by_id", get_task_by_id)
        monkeypatch.setattr(tq.TaskQueueService, "delete_task", delete_task)
        monkeypatch.setattr(tq, "_message_still_queued", still_queued)
        return tq, state

    @pytest.mark.asyncio
    @pytest.mark.parametrize("status", ["queued", "running"])
    async def test_a_live_row_is_refused_and_kept(self, route, status):
        tq, state = route
        state["row"] = SimpleNamespace(status=status, task_id="9b6fb60b")
        with pytest.raises(HTTPException) as refused:
            await tq.delete_task("tq_2d91b78335b9", db=None)
        assert refused.value.status_code == 409
        assert "cancel it first" in refused.value.detail
        assert state["deleted"] == []

    @pytest.mark.asyncio
    async def test_cancelled_pending_is_refused(self, route):
        tq, state = route
        state["row"] = SimpleNamespace(status="cancelled", task_id="9b6fb60b")
        state["pending"] = True
        with pytest.raises(HTTPException) as refused:
            await tq.delete_task("tq_x", db=None)
        assert refused.value.status_code == 409
        assert state["deleted"] == []

    @pytest.mark.asyncio
    @pytest.mark.parametrize("status", ["failed", "completed", "cancelled"])
    async def test_an_ended_row_is_deleted(self, route, status):
        tq, state = route
        state["row"] = SimpleNamespace(status=status, task_id="t")
        await tq.delete_task("tq_x", db=None)
        assert state["deleted"] == ["tq_x"]

    @pytest.mark.asyncio
    async def test_missing_is_404(self, route):
        tq, _ = route
        with pytest.raises(HTTPException) as missing:
            await tq.delete_task("tq_x", db=None)
        assert missing.value.status_code == 404


# ── hourly retention ────────────────────────────────────────────────────────────────────────────────────
def test_cleanup_deletes_old_cancelled_rows(monkeypatch):
    """The retention query is compiled and its WHERE read: cancelled rows are in the 7-day sweep."""
    from src.workers import cleanup_task_queue as ctq

    filters = []

    class Query:
        def filter(self, *clauses):
            filters.append(" ".join(str(c.compile(compile_kwargs={"literal_binds": True})) for c in clauses))
            return self

        def delete(self, synchronize_session=False):
            return 0

    class Db:
        def query(self, model):
            return Query()

        def commit(self):
            pass

    class Ctx:
        def __enter__(self):
            return Db()

        def __exit__(self, *a):
            return False

    monkeypatch.setattr(ctq.cleanup_task_queue_task, "get_db", lambda: Ctx(), raising=False)
    ctq.cleanup_task_queue_task.run()
    assert any("'cancelled'" in f and "'completed'" in f for f in filters), filters


# ── a dead lease must not block a pinned job ────────────────────────────────────────────────────────────
class TestDeadLease:
    def _ctx(self, monkeypatch, *, stale: bool, free_mb: int):
        released = []
        lease = {UUID: "jlens_band_report:old-task:dead0001"}
        monkeypatch.setattr(gjc.gpu_leases, "live_leases", lambda db: dict(lease))
        monkeypatch.setattr(gjc.gpu_leases, "stale_leases",
                            lambda db, stale_after_s: dict(lease) if stale else {})
        monkeypatch.setattr(gjc.gpu_leases, "release", lambda db, who, uuids=None: released.append((who, uuids)))

        class Session:
            def __enter__(self):
                return object()

            def __exit__(self, *a):
                return False

        card = GpuCard(index=0, uuid=UUID, name="RTX 3090", total_mb=24_576, free_mb=free_mb)
        ctx = ClaimContext(holder="jlens_band_report:b07a893d:new00001", task_id="b07a893d", worker_uuid=UUID,
                           session=lambda: Session(), inventory=lambda: [card], available_mb=lambda: 1e9)
        return ctx, released

    def test_runs_on_a_second_receipt_when_the_holder_is_dead(self, monkeypatch):
        # First receipt: the lease is still fresh, so the job is handed back to wait.
        ctx, _ = self._ctx(monkeypatch, stale=False, free_mb=24_370)
        with pytest.raises(JobHandoff):
            ctx.precheck(UUID)
        # Second receipt: the holder stopped renewing and the card is empty -> it runs, nothing re-published.
        ctx, released = self._ctx(monkeypatch, stale=True, free_mb=24_370)
        ctx.precheck(UUID)  # no JobHandoff
        assert released == [("jlens_band_report:old-task:dead0001", [UUID])]

    def test_a_stale_lease_on_a_card_in_use_still_waits(self, monkeypatch):
        ctx, released = self._ctx(monkeypatch, stale=True, free_mb=4_000)
        with pytest.raises(JobHandoff):
            ctx.precheck(UUID)
        assert released == []


# ── a deleted row's message is dropped, not run ─────────────────────────────────────────────────────────
class TestDeletedRow:
    def _wrapped(self, monkeypatch, *, exists: bool):
        from src.core import cancellation as c

        monkeypatch.setattr(c, "terminal_status_of", lambda kind, tid: None)
        monkeypatch.setattr(c, "row_exists", lambda kind, tid: exists)
        ran = []

        @c.refuses_terminal_row("jlens_task", None)
        def body(self_):
            ran.append(1)
            return "ran"

        return body, ran

    def test_refused_when_a_handoff_saw_the_row(self, monkeypatch):
        body, ran = self._wrapped(monkeypatch, exists=False)
        task = SimpleNamespace(request=SimpleNamespace(id="9b6fb60b", row_seen=True))
        assert body(task)["reason"] == "row_deleted"
        assert ran == []

    def test_a_first_delivery_with_no_row_yet_runs(self, monkeypatch):
        body, ran = self._wrapped(monkeypatch, exists=False)
        task = SimpleNamespace(request=SimpleNamespace(id="9b6fb60b", headers={}))
        assert body(task) == "ran"

    def test_requeue_stamps_row_seen_when_the_row_exists(self, monkeypatch):
        from src.workers import gpu_job

        monkeypatch.setattr(gpu_job, "_task_queue_row_exists", lambda tid: True)
        monkeypatch.setattr(gpu_job, "mark_waiting", lambda tid, **k: None)
        sent = []
        task = SimpleNamespace(name="t", apply_async=lambda **kw: sent.append(kw))
        request = SimpleNamespace(id="9b6fb60b", args=(), kwargs={}, headers={})
        gpu_job.requeue(task, request, JobHandoff("gpu.auto", "x"))
        assert len(sent) == 1 and sent[0]["headers"]["row_seen"] is True


def test_the_pinned_wait_names_the_lease_holder():
    from src.services.gpu_claim import WaitForCard, decide_claim

    card = GpuCard(index=0, uuid=UUID, name="RTX 3090", total_mb=24_576, free_mb=24_370)
    decision = decide_claim(worker_uuid=UUID, requested=UUID, required_mb=None, allow_shard=False, cards=[card],
                            leases={UUID: "jlens_band_report:a1add2b7:b1472ff4"}, holder="me")
    assert isinstance(decision, WaitForCard)
    assert decision.reason.startswith("waiting for GPU 0")
    assert "leased by jlens_band_report:a1add2b7:b1472ff4" in decision.reason


def test_a_delayed_handoff_logs_a_wait_not_a_placement(monkeypatch, caplog):
    import logging

    from src.workers import gpu_job

    monkeypatch.setattr(gpu_job, "_task_queue_row_exists", lambda tid: False)
    monkeypatch.setattr(gpu_job, "mark_waiting", lambda tid, **k: None)
    task = SimpleNamespace(name="t", apply_async=lambda **kw: None)
    request = SimpleNamespace(id="b07a893d", args=(), kwargs={}, headers={})
    with caplog.at_level(logging.INFO, logger=gpu_job.logger.name):
        gpu_job.requeue(task, request, JobHandoff("gpu.x", "waiting for GPU 0", delay_s=30.0),
                        park=lambda *a, **k: None)
    assert "NOT STARTED" in caplog.text and "handed to" not in caplog.text


# ── the wait reason reaches the queued row ───────────────────────────────────────────────────────────────
def test_a_waitforcard_requeue_writes_the_reason_once_and_the_listing_shows_it(monkeypatch):
    """MUTATION CONTROLS: `mark_waiting(request.id)` without detail in requeue -> the payload assert fails;
    `_celery_view` without the queued branch -> the listing assert fails."""
    from datetime import datetime, timezone

    from src.api.v1.endpoints import task_queue as tq
    from src.services import gpu_worker_queues as gwq
    from src.workers import gpu_job

    until = datetime(2026, 12, 13, 18, 20, 12, tzinfo=timezone.utc)
    lease = {UUID: "jlens_band_report:a1add2b7:b1472ff4"}
    monkeypatch.setattr(gjc.gpu_leases, "live_leases", lambda db: dict(lease))
    monkeypatch.setattr(gjc.gpu_leases, "stale_leases", lambda db, stale_after_s: {})
    monkeypatch.setattr(gjc.gpu_leases, "earliest_expiry_excluding", lambda db, holder: until)

    class Session:
        def __enter__(self):
            return object()

        def __exit__(self, *a):
            return False

    card = GpuCard(index=0, uuid=UUID, name="RTX 3090", total_mb=24_576, free_mb=24_370)
    ctx = ClaimContext(holder="jlens_band_report:b07a893d:n1", task_id="b07a893d", worker_uuid=UUID,
                       session=lambda: Session(), inventory=lambda: [card], available_mb=lambda: 1e9)
    with pytest.raises(JobHandoff) as handed:
        ctx.precheck(UUID)

    store = {}
    marks = []

    class Redis:
        def set(self, key, value, ex=None):
            marks.append(value)
            store[key] = value

        def get(self, key):
            return store.get(key)

    redis = Redis()
    monkeypatch.setattr(gwq, "redis_client", lambda: redis)
    monkeypatch.setattr(gpu_job, "mark_waiting", gwq.mark_waiting)
    monkeypatch.setattr(gpu_job, "_task_queue_row_exists", lambda tid: True)
    task = SimpleNamespace(name="t", apply_async=lambda **kw: None)
    request = SimpleNamespace(id="b07a893d", args=(), kwargs={}, headers={})
    gpu_job.requeue(task, request, handed.value, park=lambda *a, **k: None)

    assert len(marks) == 1  # once per re-offer
    detail = gwq.waiting_detail("b07a893d")
    assert detail == {"stage": "waiting_for_gpu",
                      "reason": "waiting for GPU 0 (RTX 3090, 24,370 of 24,576 MB free): it is leased by "
                                "jlens_band_report:a1add2b7:b1472ff4",
                      "until": "2026-12-13T18:20:12+00:00"}
    orphaned, live = tq._celery_view(SimpleNamespace(status="queued", task_id="b07a893d"))
    assert (orphaned, live) == (False, {"waiting_for_gpu": detail})
