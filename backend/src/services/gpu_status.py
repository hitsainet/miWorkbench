"""Live per-card GPU state, keyed by UUID, with who holds each card (MCP gap G9).

`/system/gpu-list` answers "which cards exist" (static facts). Before a GPU run an agent needs
"which cards are in use, how much, and by what" — which took `ssh` + `nvidia-smi` on the node.
This reads the same NVML the backend already uses, for EVERY card it can see (one or many; the
count is whatever NVML reports, never assumed), and joins three ownership facts:

* the card's miWorkbench GPU LEASE (`gpu_leases`) — the job that holds it, taken the moment a job's
  card is chosen, so it names the owner even before the job has allocated anything;
* the miWorkbench jobs that RECORDED this card (`active_jobs`);
* a compute process whose PID is a live miWorkbench steering worker's.

⚠ A PROCESS IS NOT A JOB. NVML reports PIDs in the host's (or the pod's) PID namespace; miWorkbench's
Celery worker, miServer and miForge run in OTHER pods, so their PIDs mean nothing here and are
reported unattributed — `owner: null`, never a guess. Memory on a card with no lease and no job
belongs to something outside miWorkbench (miServer's resident model, miForge, another process).
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any, Optional

logger = logging.getLogger(__name__)

MIB = 1024 * 1024

#: Job statuses that have not started work on a card yet.
WAITING_STATUSES = frozenset({"queued", "pending"})

#: A message on a GPU queue whose own row is gone or has ended (ENH-006 G41, `active_jobs.gpu_queue_jobs`). The worker
#: will refuse it, so it is neither work waiting for a card nor work holding one.
ORPHANED_STATUS = "orphaned"

#: Statuses of a job that recorded a card WITHOUT holding it: waiting work, and orphaned work the worker will refuse.
#: Everything else that recorded the card — including an IDLE steering worker, which keeps its model in VRAM — is using
#: it. An orphan on a card queue (`gpu.<uuid>`) keeps its `gpu_uuids`, and before this set it read the card as busy.
NOT_HOLDING_STATUSES = WAITING_STATUSES | {ORPHANED_STATUS}

#: An idle worker context is the allocator's reservation plus the CUDA context itself (a few hundred MiB). The process
#: attributed to it may use at most its recorded `reserved_mib` plus this share of the card's total (2026-12-17: a
#: served 20.9 GB model in miServer's pod was attributed to the idle worker, and the card read "not busy"). A share of
#: the card, not a card or model figure, so it scales with whatever card NVML reports.
CONTEXT_SHARE_OF_CARD = 0.05

#: Memory held by processes that are not this app's reads the card as OCCUPIED (`occupied_by_others`) at this share of
#: the card's total or more. Below it (another app's idle CUDA context) the card is still `in_use`, not occupied.
FOREIGN_SHARE_OF_CARD = 0.05

#: The busy line of a card whose processes NVML could not list: unknown is not free (`gpu_preflight` reads it as
#: uncertain).
PROCESSES_UNKNOWN = "NVML could not list this card's compute processes, so what holds it is unknown"

#: How a process this app cannot name is labelled: the honest answer, not a guess at the owner.
NOT_THIS_APP = ("not miWorkbench: another pod or app (miServer, miForge or anything else on the card); "
                "its owner cannot be named from here")


def _text(value: Any) -> str:
    return value.decode() if isinstance(value, bytes) else str(value)


def read_cards(nvml: Any = None) -> tuple[list[dict[str, Any]], Optional[str]]:
    """`(cards, reason)` — every card NVML sees, with memory, utilisation and processes.

    `reason` is set (and `cards` empty) when NVML cannot be read: a CPU-only host is a normal
    state, reported in words rather than as an error. `nvml` is injectable for tests.
    """
    if nvml is None:
        try:
            import pynvml as nvml  # type: ignore[no-redef]
        except ImportError:
            return [], "NVML (pynvml) is not installed in this process, so no GPU can be read"
    try:
        nvml.nvmlInit()
    except Exception as exc:  # noqa: BLE001 - no driver is a normal state
        return [], f"NVML could not start ({exc}); no GPU is visible to miWorkbench"
    try:
        cards = []
        for index in range(nvml.nvmlDeviceGetCount()):
            handle = nvml.nvmlDeviceGetHandleByIndex(index)
            memory = nvml.nvmlDeviceGetMemoryInfo(handle)
            try:
                util = nvml.nvmlDeviceGetUtilizationRates(handle)
                utilization = {"gpu_percent": int(util.gpu), "memory_percent": int(util.memory)}
            except Exception:  # noqa: BLE001 - some cards do not report it
                utilization = {"gpu_percent": None, "memory_percent": None}
            processes = []
            try:
                for proc in nvml.nvmlDeviceGetComputeRunningProcesses(handle):
                    used = getattr(proc, "usedGpuMemory", None)
                    processes.append({
                        "pid": int(proc.pid),
                        "used_mib": None if used is None else round(used / MIB, 1),
                    })
                processes_reason = None
            except Exception as exc:  # noqa: BLE001
                processes, processes_reason = None, f"NVML could not list processes: {exc}"
            card = {
                "uuid": _text(nvml.nvmlDeviceGetUUID(handle)),
                "index": index,
                "name": _text(nvml.nvmlDeviceGetName(handle)),
                "memory": {
                    "total_mib": round(memory.total / MIB, 1),
                    "used_mib": round(memory.used / MIB, 1),
                    "free_mib": round(memory.free / MIB, 1),
                },
                "utilization": utilization,
                "processes": processes,
            }
            if processes_reason:
                card["processes_reason"] = processes_reason
            cards.append(card)
        return cards, None
    finally:
        try:
            nvml.nvmlShutdown()
        except Exception:  # noqa: BLE001 - best effort
            pass


async def live_leases(db: Any) -> dict[str, dict[str, Any]]:
    """`{normalised uuid: lease}` for every unexpired miWorkbench GPU lease."""
    from sqlalchemy import select

    from ..models.gpu_lease import GpuLease
    from .gpu_placement import normalise_uuid

    now = datetime.now(timezone.utc)
    rows = (await db.execute(select(GpuLease).where(GpuLease.expires_at > now))).scalars().all()
    out = {}
    for row in rows:
        holder = row.holder or ""
        out[normalise_uuid(row.gpu_uuid)] = {
            "holder": holder,
            "kind": holder.split(":", 1)[0] if ":" in holder else None,
            "task_id": row.task_id,
            "acquired_at": row.acquired_at.isoformat() if row.acquired_at else None,
            "heartbeat_at": row.heartbeat_at.isoformat() if row.heartbeat_at else None,
            "expires_at": row.expires_at.isoformat() if row.expires_at else None,
        }
    return out


def assemble(
    cards: list[dict[str, Any]],
    leases: dict[str, dict[str, Any]],
    jobs: list[dict[str, Any]],
    worker_contexts: Optional[dict[str, dict[str, Any]]] = None,
) -> list[dict[str, Any]]:
    """Join leases, jobs and steering-worker PIDs onto each card, and say whether it is in use.

    `worker_contexts` (`gpu_worker_context.read_contexts`): cards on which miWorkbench's own GPU worker recorded an idle
    CUDA context. On such a card with NO lease and NO job holding it, exactly one unattributed process is attributed to
    that context (`owner.kind == "gpu_worker_context"`) and reported under `informational`, not `in_use_by`: an idle
    worker's context is not a job (Part C gap 2). With a lease or a holding job nothing is attributed this way."""
    from ..workers.gpu_worker_context import OWNER_KIND
    from .active_jobs import STEERING_WORKER_KIND, jobs_on_card
    from .gpu_placement import normalise_uuid

    worker_pids = {
        job["pid"]: job for job in jobs if job.get("kind") == STEERING_WORKER_KIND and job.get("pid")
    }
    out = []
    for card in cards:
        key = normalise_uuid(card["uuid"])
        on_card = jobs_on_card(jobs, card["uuid"])
        processes = card.get("processes")
        if processes is not None:
            processes = [
                {**proc, "owner": (
                    {"kind": STEERING_WORKER_KIND, "id": worker_pids[proc["pid"]]["id"]}
                    if proc["pid"] in worker_pids else None
                )}
                for proc in processes
            ]
        lease = leases.get(key)
        holding = [job for job in on_card if job["status"] not in NOT_HOLDING_STATUSES]
        informational = []
        context = (worker_contexts or {}).get(key)
        total_mib = (card.get("memory") or {}).get("total_mib")
        if processes and context and not lease and not holding:
            ceiling = context_ceiling_mib(total_mib, context.get("reserved_mib"))
            fits = [p for p in processes if p.get("owner") is None and p.get("used_mib") is not None
                    and ceiling is not None and p["used_mib"] <= ceiling]
            if fits:
                own = min(fits, key=lambda p: p["used_mib"])
                own["owner"] = {"kind": OWNER_KIND, "id": context.get("hostname"), "informational": True}
                informational.append(
                    f"miWorkbench's own idle GPU worker ({context.get('hostname')}) holds a CUDA context here "
                    f"(pid {own.get('pid')}, {own.get('used_mib')} MiB); no job and no lease, "
                    "so it does not make the card busy")
            else:
                informational.append(
                    f"miWorkbench's idle GPU worker ({context.get('hostname')}) recorded a CUDA context here, but no "
                    f"process on the card is small enough to be an idle context (at most {ceiling} MiB); nothing "
                    "was attributed to it")
        unattributed = [p for p in processes or [] if p.get("owner") is None]
        attributed_mib = sum(p.get("used_mib") or 0.0 for p in processes or [] if p.get("owner") is not None)
        foreign = foreign_memory(processes, unattributed, bool(lease or holding),
                                 used_mib=(card.get("memory") or {}).get("used_mib"), attributed_mib=attributed_mib)
        occupied = (None if foreign["foreign_memory_mib"] is None or not total_mib
                    else foreign["foreign_memory_mib"] >= total_mib * FOREIGN_SHARE_OF_CARD)
        in_use_by = []
        if processes is None:
            # Unknown is not free: nobody can say what holds the card.
            in_use_by.append(PROCESSES_UNKNOWN)
        if lease:
            in_use_by.append(f"miWorkbench lease held by {lease['holder']}")
        in_use_by += [f"miWorkbench {job['kind']} {job['id']} ({job['status']})" for job in holding]
        if unattributed:
            mib = foreign["unattributed_memory_mib"]
            in_use_by.append(
                f"{len(unattributed)} compute process(es) not attributable to a miWorkbench "
                f"job, using {mib if mib is not None else 'an unreadable amount of'} MiB"
                f"{' (the card is OCCUPIED by another app)' if occupied else ''} "
                "(another pod or app — see miServer / miForge in gpu_preflight)"
            )
        out.append({
            **card,
            "processes": processes,
            "lease": lease,
            "jobs": on_card,
            "in_use": bool(in_use_by),
            "in_use_by": in_use_by,
            "informational": informational,
            "other_processes": [{"pid": p.get("pid"), "used_mib": p.get("used_mib"), "owner": NOT_THIS_APP}
                                for p in unattributed] if processes is not None else None,
            **foreign,
            "occupied_by_others": occupied,
        })
    return out


def context_ceiling_mib(total_mib: Optional[float], reserved_mib: Any) -> Optional[float]:
    """The most memory a process may use and still be read as an IDLE worker context: what the worker recorded torch
    still reserves (0 when it recorded none) plus `CONTEXT_SHARE_OF_CARD` of the card. None when the card's total is
    unknown, and then nothing is attributed."""
    if not total_mib:
        return None
    reserved = reserved_mib if isinstance(reserved_mib, (int, float)) and not isinstance(reserved_mib, bool) else 0.0
    if not 0.0 <= float(reserved) <= total_mib:  # a figure larger than the card is not a reservation (units, junk)
        reserved = 0.0
    return round(min(float(reserved) + total_mib * CONTEXT_SHARE_OF_CARD, total_mib), 1)


def foreign_memory(processes: Optional[list[dict[str, Any]]], unattributed: list[dict[str, Any]],
                   own_work_on_card: bool, used_mib: Optional[float] = None,
                   attributed_mib: float = 0.0) -> dict[str, Any]:
    """Memory on the card used by processes this app did not attribute.

    `unattributed_memory_mib` is their sum. `foreign_memory_mib` is the same sum read as NOT this app's, which holds
    only when no miWorkbench lease or job is on the card (with one, an unattributed process may be that job's worker
    in its own pod); otherwise it is null and `foreign_memory_reason` says why. Null too when NVML could not list
    the processes or size one of them.

    When processes cannot be listed or sized, and no miWorkbench work is on the card, the figure falls back to the
    card's used memory minus what was attributed to miWorkbench (`foreign_memory_reason` says it is an estimate: it
    includes the driver's own share). With no used figure either it stays null."""
    sizes = [p.get("used_mib") for p in unattributed] if processes is not None else None
    if sizes is None or any(size is None for size in sizes):
        why = ("NVML could not list this card's processes" if processes is None
               else "NVML did not size every process on this card")
        if own_work_on_card or used_mib is None:
            return {"unattributed_memory_mib": None, "foreign_memory_mib": None,
                    "foreign_memory_reason": why + ("; a miWorkbench lease or job holds it" if own_work_on_card else "")}
        estimate = round(max(float(used_mib) - attributed_mib, 0.0), 1)
        return {"unattributed_memory_mib": None, "foreign_memory_mib": estimate,
                "foreign_memory_reason": why + "; estimated as the card's used memory minus miWorkbench's"}
    total = round(sum(sizes), 1)
    if own_work_on_card and unattributed:
        return {"unattributed_memory_mib": total, "foreign_memory_mib": None,
                "foreign_memory_reason": "a miWorkbench lease or job holds this card, so an unattributed process "
                                         "may be its worker in another pod"}
    return {"unattributed_memory_mib": total, "foreign_memory_mib": total, "foreign_memory_reason": None}


PID_NOTE = (
    "Ownership comes from miWorkbench's GPU lease on the card and from the jobs that recorded it. "
    "A compute process is attributed only when its PID is a miWorkbench steering worker's; miWorkbench's "
    "Celery worker, miServer and miForge run in other pods, so their PIDs are reported with "
    "owner null rather than guessed; each such process is listed in `other_processes` as not miWorkbench's, and "
    "its memory is `foreign_memory_mib`. A process is read as miWorkbench's idle worker context only when it is "
    "small enough to be one (its recorded reservation plus a share of the card), never a served model."
)
