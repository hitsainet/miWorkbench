"""miWorkbench's own GPU worker says which cards it holds an idle CUDA context on (Part C gap 2, 2026-12-13).

A GPU worker that has run a CUDA job keeps the card's primary context for the rest of its life (about 400 MiB on the
3090: the context, cuBLAS workspaces, the allocator's own pool after `empty_cache`). NVML lists that process with no
job and no lease, and miWorkbench's API cannot name its pid (the worker runs in another pod, so the pid is in another
PID namespace). `gpu_preflight` therefore read miWorkbench's OWN idle worker as an unattributed process and answered
`busy`.

After every task a worker that has initialised CUDA records, per card, that it holds a context there
(`publish_contexts`). The record lives in one Redis hash (`HASH_KEY`), field = card UUID, value = the worker's hostname
and the time; a worker shutting down removes its own fields. `gpu_status.assemble` reads it (`read_contexts`) and, by
elimination as the preflight already does for miServer, attributes ONE unattributed process on such a card to the
worker, but only when the card has no miWorkbench lease and no job holding it: then the process is reported as
`owner: {"kind": "gpu_worker_context"}` and listed under `informational`, not under `in_use_by`. With a lease or a job on
the card, nothing is attributed this way: the process may be that job's.

A worker killed without shutting down (OOM, node loss) leaves its fields behind (review 2026-12-13). Each record
names the worker's Celery node (`nodename`), and `read_contexts` keeps only records whose node answers a Celery
`ping` now (`live_nodes`); a record from a node that does not answer is not attributed, and is removed from the hash.
A record with no node name (written before this check) is never attributed. A busy solo worker may not answer; its
record is then dropped and re-written after its task, and while it is busy its job holds the card anyway.
"""

from __future__ import annotations

import json
import logging
import socket
import time
from typing import Any, Optional

logger = logging.getLogger(__name__)

#: The Redis hash: field = normalised card UUID (`gpu-…`), value = JSON {hostname, recorded_at}.
HASH_KEY = "miworkbench:gpu_worker_context"
DISPATCH_POSTRUN = "miworkbench-gpu-worker-context"
DISPATCH_SHUTDOWN = "miworkbench-gpu-worker-context-shutdown"
#: The owner kind a process is given when it is attributed to a worker's idle context.
OWNER_KIND = "gpu_worker_context"


def _redis():
    import redis

    from ..core.config import settings

    return redis.Redis.from_url(str(settings.celery_broker_url), socket_connect_timeout=1.0, socket_timeout=2.0)


def held_context_uuids() -> list[str]:
    """Normalised UUIDs of the cards this process holds a CUDA primary context on. Empty when CUDA was never
    initialised here (a worker that only ran CPU tasks holds no context, and importing torch creates none)."""
    try:
        import torch
    except Exception:  # noqa: BLE001 - a worker without torch holds no context
        return []
    if not torch.cuda.is_available() or not torch.cuda.is_initialized():
        return []
    from ..services.gpu_placement import normalise_uuid

    out = []
    for index in range(torch.cuda.device_count()):
        try:
            if not torch._C._cuda_hasPrimaryContext(index):
                continue
            uuid = str(torch.cuda.get_device_properties(index).uuid)
        except Exception:  # noqa: BLE001 - one unreadable card does not hide the others
            continue
        out.append(normalise_uuid(uuid if uuid.lower().startswith("gpu-") else f"GPU-{uuid}"))
    return out


def reserved_mib_by_uuid() -> dict[str, float]:
    """`{normalised uuid: MiB}` torch's allocator still reserves on each card in this process (2026-12-17). The reader
    uses it to size the process it may attribute to this context: an idle context is the reservation plus the CUDA
    context itself, never a whole served model. Empty when it cannot be read."""
    try:
        import torch

        from ..services.gpu_placement import normalise_uuid

        if not torch.cuda.is_available() or not torch.cuda.is_initialized():
            return {}
        out = {}
        for index in range(torch.cuda.device_count()):
            try:
                uuid = str(torch.cuda.get_device_properties(index).uuid)
                out[normalise_uuid(uuid if uuid.lower().startswith("gpu-") else f"GPU-{uuid}")] = round(
                    torch.cuda.memory_reserved(index) / (1024 * 1024), 1)
            except Exception:  # noqa: BLE001 - one unreadable card does not hide the others
                continue
        return out
    except Exception:  # noqa: BLE001
        return {}


def publish_contexts(client: Any = None, uuids: Optional[list[str]] = None, hostname: Optional[str] = None,
                     nodename: Optional[str] = None, reserved: Optional[dict[str, float]] = None) -> int:
    """Record this worker's contexts; returns how many were written. `nodename` is the Celery node (`celery@host`)
    a reader pings to prove the worker is still alive; `reserved_mib` (per card) is what torch still reserves there."""
    uuids = held_context_uuids() if uuids is None else uuids
    if not uuids:
        return 0
    reserved = reserved_mib_by_uuid() if reserved is None else reserved
    client = client or _redis()
    base = {"hostname": hostname or socket.gethostname(), "nodename": nodename, "recorded_at": time.time()}
    client.hset(HASH_KEY, mapping={u: json.dumps({**base, "reserved_mib": reserved.get(u)}) for u in uuids})
    return len(uuids)


def forget_own(client: Any = None, hostname: Optional[str] = None) -> int:
    """Remove the fields this worker wrote (on shutdown)."""
    client = client or _redis()
    me = hostname or socket.gethostname()
    mine = []
    for field, raw in (client.hgetall(HASH_KEY) or {}).items():
        try:
            if json.loads(raw).get("hostname") == me:
                mine.append(field)
        except (ValueError, AttributeError):
            continue
    if mine:
        client.hdel(HASH_KEY, *mine)
    return len(mine)


PING_TIMEOUT = 1.0


def live_nodes(nodenames: list[str]) -> set[str]:
    """The Celery nodes among `nodenames` that answer a ping now. Empty when the broker cannot be asked."""
    if not nodenames:
        return set()
    try:
        from ..core.celery_app import celery_app

        replies = celery_app.control.ping(destination=list(nodenames), timeout=PING_TIMEOUT,
                                          limit=len(nodenames)) or []
    except Exception as exc:  # noqa: BLE001 - nobody proven alive attributes nothing
        logger.info("Could not ping GPU workers: %s", exc)
        return set()
    return {name for reply in replies if isinstance(reply, dict) for name in reply}


def read_contexts(client: Any = None, ping: Any = None) -> dict[str, dict[str, Any]]:
    """`{normalised uuid: {hostname, nodename, recorded_at}}` for records whose worker answers a ping now; empty when
    Redis cannot be read (the card then reads as before). A record whose node does not answer is removed."""
    from ..services.gpu_placement import normalise_uuid

    try:
        client = client or _redis()
        raw = client.hgetall(HASH_KEY) or {}
    except Exception as exc:  # noqa: BLE001 - an unreadable record attributes nothing
        logger.info("Could not read GPU worker contexts: %s", exc)
        return {}
    records = {}
    for field, value in raw.items():
        key = field.decode() if isinstance(field, bytes) else str(field)
        try:
            record = json.loads(value)
        except (ValueError, TypeError):
            continue
        if isinstance(record, dict):
            records[key] = record
    named = sorted({r["nodename"] for r in records.values() if isinstance(r.get("nodename"), str) and r["nodename"]})
    alive = (ping or live_nodes)(named) if named else set()
    out, dead = {}, []
    for key, record in records.items():
        if record.get("nodename") in alive:
            out[normalise_uuid(key)] = record
        elif record.get("nodename"):
            dead.append(key)
    if dead:
        try:
            client.hdel(HASH_KEY, *dead)
        except Exception:  # noqa: BLE001 - an undeleted stale record is still not attributed
            pass
    return out


def _postrun_receiver(sender: Any = None, **_: Any) -> None:
    try:
        request = getattr(sender, "request", None)
        publish_contexts(nodename=getattr(request, "hostname", None))
    except Exception:  # noqa: BLE001 - never fail a task over this record
        logger.exception("Could not record this worker's GPU contexts")


def _shutdown_receiver(sender: Any = None, **_: Any) -> None:
    try:
        forget_own()
    except Exception:  # noqa: BLE001
        logger.exception("Could not remove this worker's GPU context records")


def connect_signals() -> None:
    """Wire the record to every task this process runs. Called from `core.celery_app`."""
    from celery.signals import task_postrun, worker_shutdown

    task_postrun.connect(_postrun_receiver, weak=False, dispatch_uid=DISPATCH_POSTRUN)
    worker_shutdown.connect(_shutdown_receiver, weak=False, dispatch_uid=DISPATCH_SHUTDOWN)
