"""Backend restart 2026-12-25: the in-process system monitor (1) POSTed every metric to the API's OWN
`/api/internal/ws/emit` through the Service (12,774 requests in 45 min) and (2) collected metrics with blocking calls
(`psutil.cpu_percent(interval=0.1)`, NVML) on the API's event loop.

Pinned: one tick emits each channel once through `ws_manager.emit_event` with the collected payload, sends no HTTP,
and runs both collectors in a worker thread.
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest


def _on_loop() -> bool:
    try:
        asyncio.get_running_loop()
        return True
    except RuntimeError:
        return False


class _Gpu:
    def __init__(self, seen):
        self.seen = seen

    def is_available(self):
        return True

    def get_device_count(self):
        return 1

    def get_gpu_metrics(self, gpu_id):
        self.seen.append(("gpu", _on_loop()))
        return SimpleNamespace(to_dict=lambda: {"gpu_id": gpu_id, "util": 7})


class _Sys:
    def __init__(self, seen):
        self.seen = seen

    def get_system_metrics(self):
        self.seen.append(("system", _on_loop()))
        d = {"cpu": {"percent": 1}, "ram": {"used": 2}, "swap": {"used": 3}, "disk_io": {"r": 4}, "network_io": {"s": 5}}
        return SimpleNamespace(to_dict=lambda: d)


def test_a_tick_emits_in_process_and_collects_off_the_loop(monkeypatch):
    import httpx

    from src.core import websocket
    from src.services.background_monitor import BackgroundMonitor

    emitted, seen = [], []

    async def emit_event(channel, event, data):
        emitted.append((channel, event, data))

    monkeypatch.setattr(websocket.ws_manager, "emit_event", emit_event)

    def no_http(*a, **k):
        raise AssertionError("the monitor sent HTTP to its own process")

    monkeypatch.setattr(httpx.AsyncClient, "post", no_http)
    monkeypatch.setattr(httpx.AsyncClient, "send", no_http)

    asyncio.run(BackgroundMonitor(interval_seconds=1)._collect_and_emit_metrics(_Sys(seen), _Gpu(seen)))

    assert [c for c, _, _ in emitted] == ["system/gpu/0", "system/cpu", "system/memory", "system/disk", "system/network"]
    assert {e for _, e, _ in emitted} == {"system:metrics"}
    assert emitted[0][2]["util"] == 7 and emitted[1][2]["percent"] == 1 and emitted[2][2]["ram"] == {"used": 2}
    assert sorted(seen) == [("gpu", False), ("system", False)], seen
