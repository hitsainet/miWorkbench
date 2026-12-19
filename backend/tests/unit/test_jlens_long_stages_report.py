"""Part C gap 7 (2026-12-13): long CPU phases reported nothing. An acquisition sat at 65 % for 9 minutes (semantic
readout + validation suite) and a band report at 98.3 % for about an hour (the per-layer derivation after the last
prompt). Both now publish their stage (`progress_detail`: stage, elapsed_s, done of total) while they run.

The band path runs the REAL `compute_band_report` (on the `_Svc` stand-in of test_jlens_band_service) through the REAL
`_profile_and_save`; only the artifact service, the readout-service constructor and the save are replaced.
Controls: drop `on_layer=on_layer` from the band task's call -> red; drop the `on_layer(...)` call in the service ->
red; move `service.validate` out of its StageTicker -> red.
"""
from __future__ import annotations

import ast
import inspect
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.unit.test_jlens_band_service import _Svc


class _Task:
    def __init__(self):
        self.request = SimpleNamespace(id="band-1")
        self.states: list[dict] = []

    def update_state(self, task_id=None, state=None, meta=None):
        self.states.append({"task_id": task_id or self.request.id, "state": state, "meta": meta})


@pytest.fixture
def rows(monkeypatch):
    from src.workers import jlens_progress

    written: list[tuple] = []
    monkeypatch.setattr(jlens_progress, "write_unless_terminal",
                        lambda task_id, **kw: written.append((task_id, kw)) or True)
    monkeypatch.setattr(jlens_progress, "update_row", lambda task_id, **kw: written.append((task_id, kw)) or True)
    return written


def test_the_band_derivation_reports_each_layer(monkeypatch, rows, tmp_path):
    from src.api.v1.endpoints import jlens as routes
    from src.services import jlens_band_service, jlens_readout_service
    from src.workers import jlens_band_tasks

    svc = _Svc(n_layers=3)
    monkeypatch.setattr(jlens_readout_service, "ReadoutService", lambda **kw: svc)
    ref = SimpleNamespace(slug="m", directory=tmp_path)
    monkeypatch.setattr(routes, "_service", lambda: SimpleNamespace(find=lambda key: ref))
    monkeypatch.setattr(jlens_band_service, "save_band_report", lambda *a, **k: tmp_path / "band-report.json")
    loaded = SimpleNamespace(name="org/m", structure=SimpleNamespace(num_layers=3), model=None, tokenizer=None,
                             unembedding=None)
    task = _Task()
    out = jlens_band_tasks._profile_and_save(task, loaded, ["abcd", "efgh"], 5, [0, 1, 2], use_artifact=False)
    assert out["layers"] == [0, 1, 2]
    derived = [s["meta"]["progress_detail"] for s in task.states
               if (s["meta"] or {}).get("stage") == "deriving_layer_profiles"]
    assert [d["done"] for d in derived if "done" in d][:4] == [0, 0, 1, 2]  # enter, then each layer
    assert all(d["total"] == 3 for d in derived)
    progress = [kw["progress"] for _, kw in rows if kw.get("progress") is not None]
    assert max(progress) <= 99.0 and any(90.0 <= p < 99.0 for p in progress)
    assert all(s["task_id"] == "band-1" for s in task.states)
    # 2026-12-13: the cross-layer CKA after the last layer is its own stage, counting the 3 pairs of 3 layers.
    compared = [s["meta"]["progress_detail"] for s in task.states
                if (s["meta"] or {}).get("stage") == "comparing_layers"]
    assert compared and all(d["total"] == 3 for d in compared if "total" in d)
    assert [d["done"] for d in compared if "done" in d][-1] == 3


def test_the_ticker_reports_from_its_thread_with_the_captured_id(rows):
    import time

    from src.workers.jlens_progress import StageTicker

    task = _Task()
    with StageTicker(task, "validation_suite", start=75.0, interval_s=0.05):
        task.request = SimpleNamespace(id=None)  # Celery's request is thread-local: the ticker must not read it
        time.sleep(0.2)
    beats = [s for s in task.states if s["meta"]["stage"] == "validation_suite"]
    assert len(beats) >= 3 and all(s["task_id"] == "band-1" for s in beats)
    assert all("elapsed_s" in s["meta"]["progress_detail"] for s in beats)
    assert all(kw["progress"] == 75.0 for _, kw in rows)


def _with_items(fn) -> list[tuple[str, set[str]]]:
    """(ticker stage, names of the calls inside that `with`) for every StageTicker block in fn."""
    tree = ast.parse(inspect.getsource(fn).lstrip())
    out = []
    for node in ast.walk(tree):
        if isinstance(node, ast.With):
            for item in node.items:
                call = item.context_expr
                if isinstance(call, ast.Call) and getattr(call.func, "attr", None) == "StageTicker":
                    stage = call.args[1].value
                    names = {getattr(c.func, "attr", getattr(c.func, "id", None))
                             for c in ast.walk(node) if isinstance(c, ast.Call)}
                    out.append((stage, names))
    return out


def test_the_acquisitions_cpu_stages_run_inside_tickers():
    from src.workers import jlens_acquire_tasks

    blocks = dict(_with_items(jlens_acquire_tasks.acquire_jlens_artifact.run.__wrapped__))
    assert "_run_semantic_check" in blocks["semantic_check"]
    assert "validate" in blocks["validation_suite"]
