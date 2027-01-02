"""Measuring a J-lens fit: wall time, card peak and host peak (ENH-016 053, FR-1, FR-2; BR-109; I53-D1, I53-D2).

The cost model must be checked against the fitter that actually runs (B4's: skip 16 and the last position, 128 tokens,
running-mean stop), so the measurement wraps `JacobianFitter.fit` itself, in the fit task, for EVERY fit; a
`measure_only` fit is the same fit with nothing written afterwards.

* CARD PEAK (I53-D1): `torch.cuda.reset_peak_memory_stats(device)` before the first prompt, then
  `max_memory_allocated` and `max_memory_reserved` after the last. Reserved is what a second job on the card collides
  with; allocated is what the fit itself touched. None on a CPU device.
* HOST PEAK (I53-D2): a sampling thread reads this process's RSS every 0.5 s while the fit runs and keeps the maximum.
  `ru_maxrss` is the process lifetime's, so a worker that ran an earlier job would report that job's peak.
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)

#: Seconds between host RSS samples (I53-D2).
HOST_SAMPLE_SECONDS = 0.5


@dataclass
class Measured:
    seconds_total: float = 0.0
    card_peak_allocated_bytes: Optional[int] = None
    card_peak_reserved_bytes: Optional[int] = None
    host_peak_rss_bytes: Optional[int] = None
    gpu_uuid: Optional[str] = None
    gpu_name: Optional[str] = None


def _rss() -> Optional[int]:
    try:
        import psutil

        return int(psutil.Process().memory_info().rss)
    except Exception:  # noqa: BLE001 - a missing reading is None, never a guess
        return None


class PeakMeter:
    """`with PeakMeter(device) as meter: fitter.fit(...)`; then `meter.measured`."""

    def __init__(self, device: Any = None, *, sample_seconds: float = HOST_SAMPLE_SECONDS) -> None:
        self.device = device
        self.sample_seconds = sample_seconds
        self.measured = Measured()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._start = 0.0

    def _cuda(self):
        try:
            import torch

            if self.device is not None and torch.device(self.device).type == "cuda" and torch.cuda.is_available():
                return torch, torch.device(self.device)
        except Exception:  # noqa: BLE001
            pass
        return None, None

    def _sample(self) -> None:
        while not self._stop.is_set():
            value = _rss()
            if value is not None:
                self.measured.host_peak_rss_bytes = max(self.measured.host_peak_rss_bytes or 0, value)
            self._stop.wait(self.sample_seconds)

    def __enter__(self) -> "PeakMeter":
        torch, device = self._cuda()
        if torch is not None:
            torch.cuda.reset_peak_memory_stats(device)
            props = torch.cuda.get_device_properties(device)
            self.measured.gpu_name = str(props.name)
            self.measured.gpu_uuid = str(getattr(props, "uuid", "") or "") or None
        self._start = time.monotonic()
        self._thread = threading.Thread(target=self._sample, name="jlens-fit-host-peak", daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self.measured.seconds_total = time.monotonic() - self._start
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)
        last = _rss()
        if last is not None:
            self.measured.host_peak_rss_bytes = max(self.measured.host_peak_rss_bytes or 0, last)
        torch, device = self._cuda()
        if torch is not None:
            self.measured.card_peak_allocated_bytes = int(torch.cuda.max_memory_allocated(device))
            self.measured.card_peak_reserved_bytes = int(torch.cuda.max_memory_reserved(device))


def record_measurement(*, kind: str, task_id: Optional[str], model_id: str, repo_id: str, result: Any,
                       measured: Measured, recipe: Dict[str, Any], quoted: Optional[Dict[str, Any]],
                       lens_id: Optional[str] = None) -> Dict[str, Any]:
    """Write one `jlens_fit_measurements` row and return it as a dict. Raises on a database failure: a measure-only
    fit whose measurement was lost has produced nothing."""
    from ..core.database import get_sync_db
    from ..models.jlens_fit_measurement import JLensFitMeasurement

    layers = sorted(int(layer) for layer in result.jacobians)
    n_prompts = int(result.prompts_seen)
    row = JLensFitMeasurement(
        kind=kind, task_id=task_id, model_id=model_id, repo_id=repo_id, lens_id=lens_id, layers=layers,
        layers_to_target=(max(layers) + 1) if layers else 0, d_model=int(result.d_model), n_prompts=n_prompts,
        max_seq_len=int(getattr(result, "max_seq_len", 0) or 0), recipe=recipe,
        seconds_total=float(measured.seconds_total),
        seconds_per_prompt=float(measured.seconds_total) / max(n_prompts, 1),
        card_peak_allocated_bytes=measured.card_peak_allocated_bytes,
        card_peak_reserved_bytes=measured.card_peak_reserved_bytes,
        host_peak_rss_bytes=measured.host_peak_rss_bytes, gpu_uuid=measured.gpu_uuid, gpu_name=measured.gpu_name,
        quoted=quoted,
    )
    with get_sync_db() as db:
        db.add(row)
        db.commit()
        db.refresh(row)
        return row.to_dict()


def list_measurements(db, *, model_id: Optional[str] = None, kind: Optional[str] = None, limit: int = 50):
    """Newest first (sync session)."""
    from ..models.jlens_fit_measurement import JLensFitMeasurement

    query = db.query(JLensFitMeasurement)
    if model_id:
        query = query.filter(JLensFitMeasurement.model_id == model_id)
    if kind:
        query = query.filter(JLensFitMeasurement.kind == kind)
    return [row.to_dict() for row in query.order_by(JLensFitMeasurement.created_at.desc()).limit(limit).all()]
