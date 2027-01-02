"""`release_analysis_gpu` (POST /analysis/cleanup) frees the idle model caches the API process holds.

2026-12-26: the tool reported "freed 0.0" while the API process held 6.3 GB on the card. The
endpoint emptied the allocator cache around models still referenced by the J-lens readout cache
and the logit-lens cache, whose releasers only job placement ever ran, and it measured
`memory_allocated`, which leaves the allocator's cache out of the count.

Both halves are pinned against the live registry and the real endpoint: removing the
`release_idle_gpu_memory()` call, or measuring allocated instead of reserved, turns this red.
"""

import asyncio

import torch

from src.api.v1.endpoints import features
from src.services import gpu_placement


class _FakeCard:
    """One card whose reserved memory drops when the cached model is released."""

    def __init__(self):
        self.reserved = 6 * 1024**3
        self.allocated = 0  # the allocated figure never moves: it was the wrong one to read

    def release(self):
        self.reserved = 512 * 1024**2


def test_cleanup_runs_every_registered_idle_release_and_counts_reserved(monkeypatch):
    card = _FakeCard()
    calls = []

    def releaser():
        calls.append("released")
        card.release()

    monkeypatch.setattr(gpu_placement, "_IDLE_RELEASERS", [releaser])
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda index=None: card.reserved)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda index=None: card.allocated)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda index=None: None)

    class _NoDevice:
        def __init__(self, index):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    monkeypatch.setattr(torch.cuda, "device", _NoDevice)

    result = asyncio.run(features.cleanup_analysis_gpu())

    assert calls == ["released"], "the endpoint must run the registered idle-cache releasers exactly once"
    assert result["cleaned"] is True
    assert result["vram_before_gb"] == 6.0
    assert result["vram_after_gb"] == 0.5
    assert result["vram_freed_gb"] == 5.5


def test_the_api_process_caches_are_registered():
    """The two caches that hold models in the API process register with the live registry."""
    from src.services import jlens_model_registry, logit_lens_service

    assert jlens_model_registry.release_idle_gpu_copy in gpu_placement._IDLE_RELEASERS
    assert logit_lens_service._release_idle_logit_lens_models in gpu_placement._IDLE_RELEASERS
