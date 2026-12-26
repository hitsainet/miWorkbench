"""Foreign memory on a shared card (2026-12-17, live): `get_gpu_status` attributed miServer's served 20.9 GB model (a
process in miServer's pod) to miWorkbench's idle GPU worker and read the card as not busy. Every pod sees every card
(`NVIDIA_VISIBLE_DEVICES=all`), so processes of other apps are on miWorkbench's list.

Now a process is read as the idle worker's context only when it is small enough to be one (the worker's recorded
reservation plus `CONTEXT_SHARE_OF_CARD` of the card), every other unattributed process is listed in `other_processes`
as not miWorkbench's, its memory is `foreign_memory_mib`, and `occupied_by_others` says when that is a significant share
of the card. The NVML reading is stubbed, with a foreign process on it.
"""
from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

from tests.unit.test_gpu_worker_context import FakeRedis
from tests.unit.test_mcp_gpu_ops import CARD, Recorder, _call, _tools

MIB = 1024 * 1024
TOTAL_MIB = 24576.0
WORKER_PID, SERVED_PID = 4242, 3369363
SERVED_MIB, CONTEXT_MIB = 21402.0, 398.0


class FakeNVML:
    """Just enough of pynvml for `gpu_status.read_cards`: one card, the given (pid, MiB) compute processes."""

    def __init__(self, procs):
        self.procs = procs

    def nvmlInit(self):
        pass

    def nvmlShutdown(self):
        pass

    def nvmlDeviceGetCount(self):
        return 1

    def nvmlDeviceGetHandleByIndex(self, index):
        return index

    def nvmlDeviceGetMemoryInfo(self, handle):
        used = sum(m for _, m in self.procs) * MIB
        return SimpleNamespace(total=TOTAL_MIB * MIB, used=used, free=TOTAL_MIB * MIB - used)

    def nvmlDeviceGetUtilizationRates(self, handle):
        return SimpleNamespace(gpu=0, memory=0)

    def nvmlDeviceGetComputeRunningProcesses(self, handle):
        return [SimpleNamespace(pid=p, usedGpuMemory=m * MIB) for p, m in self.procs]

    def nvmlDeviceGetUUID(self, handle):
        return CARD

    def nvmlDeviceGetName(self, handle):
        return "a card"


def _cards(procs):
    from src.services.gpu_status import read_cards

    cards, reason = read_cards(FakeNVML(procs))
    assert reason is None
    return cards


def _contexts(reserved=None):
    from src.services.gpu_placement import normalise_uuid

    return {normalise_uuid(CARD): {"hostname": "celery-gpu-0", "recorded_at": 1.0, "reserved_mib": reserved}}


def test_a_served_model_is_never_read_as_the_idle_worker():
    from src.services.gpu_status import NOT_THIS_APP, assemble

    (card,) = assemble(_cards([(SERVED_PID, SERVED_MIB)]), {}, [], _contexts())
    assert card["processes"][0]["owner"] is None
    assert card["in_use"] is True
    assert card["occupied_by_others"] is True
    assert card["foreign_memory_mib"] == SERVED_MIB and card["foreign_memory_reason"] is None
    assert card["other_processes"] == [{"pid": SERVED_PID, "used_mib": SERVED_MIB, "owner": NOT_THIS_APP}]
    assert f"{SERVED_MIB} MiB" in card["in_use_by"][-1] and "OCCUPIED" in card["in_use_by"][-1]
    assert "nothing was attributed" in card["informational"][0]


def test_the_idle_context_is_the_small_process_and_the_model_stays_foreign():
    from src.services.gpu_status import assemble

    # The served model listed FIRST: the old code took unattributed[0].
    (card,) = assemble(_cards([(SERVED_PID, SERVED_MIB), (WORKER_PID, CONTEXT_MIB)]), {}, [], _contexts())
    owners = {p["pid"]: p["owner"] for p in card["processes"]}
    assert owners[WORKER_PID]["kind"] == "gpu_worker_context" and owners[SERVED_PID] is None
    assert [p["pid"] for p in card["other_processes"]] == [SERVED_PID]
    assert card["foreign_memory_mib"] == SERVED_MIB and card["occupied_by_others"] is True


def test_an_idle_context_alone_is_free_and_a_small_foreign_context_is_not_occupied():
    from src.services.gpu_status import assemble

    (alone,) = assemble(_cards([(WORKER_PID, CONTEXT_MIB)]), {}, [], _contexts())
    assert alone["in_use"] is False and alone["other_processes"] == [] and alone["foreign_memory_mib"] == 0
    (two,) = assemble(_cards([(WORKER_PID, CONTEXT_MIB), (9, CONTEXT_MIB)]), {}, [], _contexts())
    assert two["in_use"] is True and two["occupied_by_others"] is False and two["foreign_memory_mib"] == CONTEXT_MIB


def test_the_recorded_reservation_raises_the_ceiling():
    from src.services.gpu_status import CONTEXT_SHARE_OF_CARD, assemble, context_ceiling_mib

    big_idle = TOTAL_MIB * CONTEXT_SHARE_OF_CARD + 1000.0
    (without,) = assemble(_cards([(WORKER_PID, big_idle)]), {}, [], _contexts())
    assert without["processes"][0]["owner"] is None
    (with_reserve,) = assemble(_cards([(WORKER_PID, big_idle)]), {}, [], _contexts(reserved=1500.0))
    assert with_reserve["processes"][0]["owner"]["kind"] == "gpu_worker_context"
    assert context_ceiling_mib(TOTAL_MIB, 1500.0) == round(1500.0 + TOTAL_MIB * CONTEXT_SHARE_OF_CARD, 1)


def test_with_own_work_on_the_card_foreign_memory_is_not_claimed():
    from src.services.gpu_placement import normalise_uuid
    from src.services.gpu_status import assemble

    leases = {normalise_uuid(CARD): {"holder": "jlens_fit:t1"}}
    (card,) = assemble(_cards([(SERVED_PID, SERVED_MIB)]), leases, [], _contexts())
    assert card["foreign_memory_mib"] is None and "lease or job" in card["foreign_memory_reason"]
    assert card["unattributed_memory_mib"] == SERVED_MIB and card["occupied_by_others"] is None
    assert card["in_use"] is True


def test_the_worker_records_its_reservation(monkeypatch):
    from src.workers import gpu_worker_context as ctx

    fake = FakeRedis()
    monkeypatch.setattr(ctx, "reserved_mib_by_uuid", lambda: {CARD.lower(): 12.0})
    assert ctx.publish_contexts(fake, uuids=[CARD.lower()], hostname="h", nodename="gpu@h") == 1
    assert json.loads(fake.h[ctx.HASH_KEY][CARD.lower()])["reserved_mib"] == 12.0


def test_the_route_answers_the_foreign_memory(monkeypatch):
    from src.api.v1.endpoints import operations
    from src.services import active_jobs, gpu_queue_state, gpu_status
    from src.workers import gpu_worker_context as ctx

    real = gpu_status.read_cards
    monkeypatch.setattr(gpu_status, "read_cards", lambda: real(FakeNVML([(SERVED_PID, SERVED_MIB)])))

    async def no_leases(db):
        return {}

    async def no_jobs(db):
        return {"jobs": [], "errors": [], "read_at": "now"}

    monkeypatch.setattr(gpu_status, "live_leases", no_leases)
    monkeypatch.setattr(active_jobs, "list_active_jobs", no_jobs)
    monkeypatch.setattr(gpu_queue_state, "assess", lambda: {"state": "ok"})
    monkeypatch.setattr(ctx, "read_contexts", lambda: _contexts())
    body = asyncio.run(operations.get_gpu_status(gpu=None, db=None))
    (card,) = body["cards"]
    assert card["in_use"] is True and card["occupied_by_others"] is True
    assert card["foreign_memory_mib"] == SERVED_MIB and card["other_processes"][0]["pid"] == SERVED_PID
    assert "other_processes" in body["attribution"]


def test_preflight_is_busy_and_names_the_foreign_memory(monkeypatch):
    from src.services.gpu_status import assemble

    for var in ("MISERVER_API_URL", "MIFORGE_API_URL"):
        monkeypatch.delenv(var, raising=False)
    (card,) = assemble(_cards([(SERVED_PID, SERVED_MIB)]), {}, [], _contexts())
    studio = {"/operations/gpu-status": {"cards": [card], "reason": None, "worker_watch": {"state": "ok"}},
              "/operations/active-jobs": {"jobs": [], "errors": [], "read_at": "now"}}
    out = _call(_tools(Recorder(studio)), "gpu_preflight", gpu=CARD)
    assert out["verdict"] == "busy", out
    assert f"{SERVED_MIB} MiB on the card not miWorkbench's" in out["busy_reasons"][0]


# ── review round 2026-12-18 ─────────────────────────────────────────────────────────────────────────────────────────


def test_the_worker_publishes_mib_not_bytes(monkeypatch):
    import torch

    from src.workers import gpu_worker_context as ctx

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda i: SimpleNamespace(uuid=CARD))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda i: 512 * MIB)
    assert ctx.reserved_mib_by_uuid() == {CARD.lower(): 512.0}


def test_a_reservation_larger_than_the_card_is_ignored_and_the_ceiling_is_capped():
    from src.services.gpu_status import CONTEXT_SHARE_OF_CARD, assemble, context_ceiling_mib

    share = round(TOTAL_MIB * CONTEXT_SHARE_OF_CARD, 1)
    assert context_ceiling_mib(TOTAL_MIB, 512 * MIB) == share  # bytes by mistake: rejected
    assert context_ceiling_mib(TOTAL_MIB, TOTAL_MIB) == TOTAL_MIB  # capped at the card
    assert context_ceiling_mib(TOTAL_MIB, True) == share  # a boolean is not a figure
    (card,) = assemble(_cards([(SERVED_PID, SERVED_MIB)]), {}, [], _contexts(reserved=512 * MIB))
    assert card["processes"][0]["owner"] is None and card["occupied_by_others"] is True


def test_with_no_card_total_nothing_is_attributed():
    from src.services.gpu_status import assemble

    raw = _cards([(WORKER_PID, CONTEXT_MIB)])
    raw[0]["memory"]["total_mib"] = None
    (card,) = assemble(raw, {}, [], _contexts())
    assert card["processes"][0]["owner"] is None and card["in_use"] is True


def test_the_smallest_fitting_process_is_the_context():
    from src.services.gpu_status import assemble

    (card,) = assemble(_cards([(9, 900.0), (WORKER_PID, CONTEXT_MIB)]), {}, [], _contexts())
    owners = {p["pid"]: p["owner"] for p in card["processes"]}
    assert owners[WORKER_PID] is not None and owners[9] is None


def test_the_occupied_boundary_is_the_share_of_the_card():
    from src.services.gpu_status import FOREIGN_SHARE_OF_CARD, assemble

    edge = TOTAL_MIB * FOREIGN_SHARE_OF_CARD
    (below,) = assemble(_cards([(9, edge - 1.0)]), {}, [], None)
    (above,) = assemble(_cards([(9, edge + 1.0)]), {}, [], None)
    assert below["occupied_by_others"] is False
    assert above["occupied_by_others"] is True


def test_an_unsized_process_falls_back_to_the_used_memory():
    from src.services.gpu_status import assemble

    raw = _cards([(SERVED_PID, SERVED_MIB)])
    raw[0]["processes"][0]["used_mib"] = None
    (card,) = assemble(raw, {}, [], None)
    assert card["foreign_memory_mib"] == SERVED_MIB and "estimated" in card["foreign_memory_reason"]
    assert card["occupied_by_others"] is True and card["in_use"] is True


def test_unlisted_processes_are_never_free(monkeypatch):
    from src.mcp_server.tools import gpu_ops
    from src.services import gpu_status
    from src.services.gpu_status import PROCESSES_UNKNOWN, assemble

    assert gpu_ops.PROCESSES_UNKNOWN == gpu_status.PROCESSES_UNKNOWN
    raw = _cards([(SERVED_PID, SERVED_MIB)])
    raw[0]["processes"] = None
    (card,) = assemble(raw, {}, [], None)
    assert card["in_use"] is True and card["in_use_by"] == [PROCESSES_UNKNOWN]
    assert card["foreign_memory_mib"] == SERVED_MIB and card["occupied_by_others"] is True
    raw[0]["memory"]["used_mib"] = None
    (unknown,) = assemble(raw, {}, [], None)
    assert unknown["foreign_memory_mib"] is None and unknown["occupied_by_others"] is None
    for var in ("MISERVER_API_URL", "MIFORGE_API_URL"):
        monkeypatch.delenv(var, raising=False)
    studio = {"/operations/gpu-status": {"cards": [unknown], "reason": None, "worker_watch": {"state": "ok"}},
              "/operations/active-jobs": {"jobs": [], "errors": [], "read_at": "now"}}
    out = _call(_tools(Recorder(studio)), "gpu_preflight", gpu=CARD)
    assert out["verdict"] == "uncertain" and any("could not list" in r for r in out["uncertain_reasons"]), out
