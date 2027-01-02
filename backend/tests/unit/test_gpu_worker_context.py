"""Part C gap 2 (2026-12-13): `gpu_preflight` answered `busy` for miWorkbench's OWN idle GPU worker (one process,
~398 MiB, no job, no lease). The worker now records the cards it holds a CUDA context on after each task
(`gpu_worker_context`, wired from `core.celery_app`), the gpu-status route reads the record into `assemble`, and the
preflight lists that process under `informational_reasons` instead of `busy_reasons`.

Controls (each turns this file red): drop `_connect_gpu_worker_context()` from celery_app; pass no contexts from the
gpu-status route; drop `not holding` from `assemble`'s attribution condition.
"""
from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import pytest

from tests.unit.test_mcp_gpu_ops import CARD, Recorder, _call, _tools

WORKER_PID = 4242


class FakeRedis:
    def __init__(self):
        self.h: dict[str, dict[str, str]] = {}
        self.writes = 0

    def hset(self, key, mapping):
        self.writes += 1
        self.h.setdefault(key, {}).update(mapping)

    def hgetall(self, key):
        return dict(self.h.get(key, {}))

    def hdel(self, key, *fields):
        for f in fields:
            self.h.get(key, {}).pop(f, None)


def _raw_card(pids):
    return {"uuid": CARD, "index": 0, "name": "NVIDIA GeForce RTX 3090",
            "memory": {"total_mib": 24576.0, "used_mib": 589.0, "free_mib": 23987.0},
            "utilization": {"gpu_percent": 0, "memory_percent": 0},
            "processes": [{"pid": p, "used_mib": 398.0} for p in pids]}


def _contexts():
    from src.services.gpu_placement import normalise_uuid

    return {normalise_uuid(CARD): {"hostname": "celery-gpu-0", "recorded_at": 1.0}}


def test_the_record_is_wired_in_the_live_signal_registry():
    from celery.signals import task_postrun, worker_shutdown

    import src.core.celery_app  # noqa: F401 - importing it is what connects the signals
    from src.workers import gpu_worker_context as ctx

    assert [k for k, _ in task_postrun.receivers if k[0] == ctx.DISPATCH_POSTRUN]
    assert [k for k, _ in worker_shutdown.receivers if k[0] == ctx.DISPATCH_SHUTDOWN]


def test_postrun_publishes_the_held_cards_and_shutdown_forgets_them(monkeypatch):
    from celery.signals import task_postrun, worker_shutdown

    import src.core.celery_app  # noqa: F401
    from src.workers import gpu_worker_context as ctx

    fake = FakeRedis()
    monkeypatch.setattr(ctx, "_redis", lambda: fake)
    monkeypatch.setattr(ctx, "held_context_uuids", lambda: [CARD.lower()])
    monkeypatch.setattr(ctx.socket, "gethostname", lambda: "celery-gpu-0")
    receiver = next(r for k, r in task_postrun.receivers if k[0] == ctx.DISPATCH_POSTRUN)
    receiver = receiver() if callable(receiver) and not hasattr(receiver, "__code__") else receiver
    receiver(sender=SimpleNamespace(request=SimpleNamespace(hostname="gpu@celery-gpu-0")))
    assert fake.writes == 1
    assert json.loads(fake.h[ctx.HASH_KEY][CARD.lower()])["hostname"] == "celery-gpu-0"
    # Review 2026-12-13: only a record whose node answers a ping is read (a stale one is never attributed).
    assert set(ctx.read_contexts(fake, ping=lambda names: set(names))) == {CARD.lower()}
    down = next(r for k, r in worker_shutdown.receivers if k[0] == ctx.DISPATCH_SHUTDOWN)
    down = down() if callable(down) and not hasattr(down, "__code__") else down
    down(sender=None)
    assert ctx.read_contexts(fake, ping=lambda names: set(names)) == {}


def test_a_worker_that_never_touched_cuda_records_nothing(monkeypatch):
    from src.workers import gpu_worker_context as ctx

    fake = FakeRedis()
    assert ctx.publish_contexts(fake, uuids=[]) == 0 and fake.writes == 0


def test_assemble_attributes_one_idle_context_and_keeps_the_card_free():
    from src.services.gpu_status import assemble

    (card,) = assemble([_raw_card([WORKER_PID])], {}, [], _contexts())
    assert card["in_use"] is False and card["in_use_by"] == []
    assert card["processes"][0]["owner"]["kind"] == "gpu_worker_context"
    assert len(card["informational"]) == 1 and str(WORKER_PID) in card["informational"][0]


def test_a_second_unknown_process_is_still_busy():
    from src.services.gpu_status import assemble

    (card,) = assemble([_raw_card([WORKER_PID, 9999])], {}, [], _contexts())
    assert card["in_use"] is True


@pytest.mark.parametrize("lease, jobs", [
    ({"holder": "jlens_readout:t1"}, []),
    (None, [{"kind": "jlens_readout", "id": "t1", "status": "running", "gpu_uuids": [CARD]}]),
], ids=["lease", "running-job"])
def test_with_a_lease_or_a_running_job_nothing_is_attributed(lease, jobs):
    from src.services.gpu_placement import normalise_uuid
    from src.services.gpu_status import assemble

    leases = {normalise_uuid(CARD): lease} if lease else {}
    (card,) = assemble([_raw_card([WORKER_PID])], leases, jobs, _contexts())
    assert card["in_use"] is True and card["informational"] == []
    assert card["processes"][0]["owner"] is None


def test_the_gpu_status_route_reads_the_record(monkeypatch):
    from src.api.v1.endpoints import operations
    from src.services import gpu_queue_state, gpu_status
    from src.services import active_jobs
    from src.workers import gpu_worker_context as ctx

    reads = []
    monkeypatch.setattr(gpu_status, "read_cards", lambda: ([_raw_card([WORKER_PID])], None))

    async def no_leases(db):
        return {}

    async def no_jobs(db):
        return {"jobs": [], "errors": [], "read_at": "now"}

    monkeypatch.setattr(gpu_status, "live_leases", no_leases)
    monkeypatch.setattr(active_jobs, "list_active_jobs", no_jobs)
    monkeypatch.setattr(gpu_queue_state, "assess", lambda: {"state": "ok"})
    monkeypatch.setattr(ctx, "read_contexts", lambda: reads.append(1) or _contexts())
    body = asyncio.run(operations.get_gpu_status(gpu=None, db=None))
    assert reads == [1]
    assert body["cards"][0]["in_use"] is False and body["cards"][0]["informational"]


def test_preflight_is_clear_and_lists_the_context(monkeypatch):
    from src.services.gpu_status import assemble

    for var in ("MISERVER_API_URL", "MIFORGE_API_URL"):
        monkeypatch.delenv(var, raising=False)
    (card,) = assemble([_raw_card([WORKER_PID])], {}, [], _contexts())
    studio = {"/operations/gpu-status": {"cards": [card], "reason": None, "worker_watch": {"state": "ok"}},
              "/operations/active-jobs": {"jobs": [], "errors": [], "read_at": "now"}}
    out = _call(_tools(Recorder(studio)), "gpu_preflight", gpu=CARD)
    assert out["verdict"] == "clear", out
    assert out["busy_reasons"] == []
    assert len(out["informational_reasons"]) == 1 and "idle GPU worker" in out["informational_reasons"][0]
