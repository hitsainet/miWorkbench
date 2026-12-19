"""054 FR-2 (BR-117): the swap demonstration — both directions, every run with its control, the gate, the minimum."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from src.services.jlens_row_sources import SourceRefused
from src.services.jlens_swap_demo import plan_demo_run


def pairs(n: int, a="Paris", b="Rome"):
    rows = []
    for i in range(n):
        rows.append({"pair_id": f"{a}{i}", "pair_role": "a", "concept": "capital", "answer": f" {a}",
                     "prompt": f"France's capital #{i} is"})
        rows.append({"pair_id": f"{a}{i}", "pair_role": "b", "concept": "capital", "answer": f" {b}",
                     "prompt": f"Italy's capital #{i} is"})
    return rows


def test_too_few_trials_refused():
    with pytest.raises(SourceRefused) as caught:
        plan_demo_run(pairs(3), ["jacobian_pullback"])
    assert caught.value.code == "jlens_swap_too_few_trials"
    assert caught.value.facts["count"] == 3 and caught.value.facts["minimum"] == 4


def test_missing_columns_refused():
    rows = pairs(4)
    del rows[0]["answer"]
    with pytest.raises(SourceRefused) as caught:
        plan_demo_run(rows, ["unembedding"])
    assert caught.value.code == "jlens_pair_columns_missing" and caught.value.facts["missing"] == ["answer"]


class _Task:
    def __init__(self, n):
        self.id = f"task-{n}"


@pytest.fixture
def dispatched(monkeypatch):
    calls = []

    def fake_gpu_delay(task):
        def delay(**kwargs):
            calls.append(kwargs)
            return _Task(len(calls))
        return delay

    monkeypatch.setattr("src.services.gpu_dispatch.gpu_delay", fake_gpu_delay)
    monkeypatch.setattr("src.workers.jlens_progress.open_row", lambda *a, **k: None)
    return calls


async def _saved_demo(rows, bases=("jacobian_pullback", "unembedding")):
    from src.core.database import get_sync_db
    from src.models.jlens_records import JLensSwapDemo

    with get_sync_db() as s:
        demo = JLensSwapDemo(name="paris-rome", model_id="m1", lens_slug="org--tiny", lens_sha256="a" * 64,
                             pair_source={"kind": "inline", "rows": rows}, layers=None, bases=list(bases),
                             positions="all", alpha=1.0, control_seed=7)
        s.add(demo)
        s.commit()
        return demo.id


def _request(block):
    return SimpleNamespace(state=SimpleNamespace(jlens_gate=block), url=SimpleNamespace(path="/x"))


@pytest.mark.asyncio
async def test_both_directions_run(async_session, dispatched):
    from src.api.v1.endpoints.jlens_records import SwapDemoRunRequest, run_swap_demo
    from src.services.jlens_gate import NO_LENS

    demo_id = await _saved_demo(pairs(4) + pairs(5, "Berlin", "Madrid"))
    answer = await run_swap_demo(demo_id, SwapDemoRunRequest(), _request(NO_LENS))
    # 2 groups x 2 bases x 2 directions
    assert answer["interventions"] == 8 and len(dispatched) == 8
    paris = [c for c in dispatched if c["direction_basis"] == "jacobian_pullback" and c["direction_token"] == " Paris"]
    assert len(paris) == 1 and paris[0]["direction_token"] == " Paris" and paris[0]["target_token"] == " Rome"
    rome = [c for c in dispatched if c["direction_basis"] == "jacobian_pullback" and c["direction_token"] == " Rome"]
    assert len(rome) == 1 and rome[0]["direction_token"] == " Rome" and rome[0]["target_token"] == " Paris"
    assert all(c["primitive"] == "coordinate_swap" and c["artifact_id"] == "org--tiny" for c in dispatched)
    assert len(paris[0]["prompts"]) == 4
    assert answer["method"]["swap_formula"] == "pseudoinverse"
    assert answer["method"]["layers_source"] == "workspace_band" and answer["method"]["alpha"] == 1.0


@pytest.mark.asyncio
async def test_every_run_carries_its_control(async_session, dispatched):
    from src.api.v1.endpoints.jlens_records import SwapDemoRunRequest, run_swap_demo
    from src.services.jlens_gate import NO_LENS

    demo_id = await _saved_demo(pairs(4))
    answer = await run_swap_demo(demo_id, SwapDemoRunRequest(), _request(NO_LENS))
    assert dispatched and all(c["control_seed"] == 7 and c["k"] == 1 for c in dispatched)
    assert all(c["gate_ticket"] == {"applies": False} for c in dispatched)
    assert answer["method"]["control"]["seed"] == 7
    assert answer["method"]["control"]["construction"] == "qr_gaussian/1_unit_direction_displacement_matched"


@pytest.mark.asyncio
async def test_run_without_gate_state_is_refused(async_session, dispatched):
    """The live route carries 050's gate first; a handler reached without its block refuses before dispatching."""
    from src.api.v1.endpoints.jlens_records import SwapDemoRunRequest, run_swap_demo
    from src.core.approval_gate import iter_routes
    from src.main import app

    [route] = [r for p, r in iter_routes(app) if p == "/api/v1/jlens/swap-demos/{demo_id}/runs"]
    calls = [d.call for d in route.dependant.dependencies]
    gate_index = next(i for i, c in enumerate(calls) if getattr(c, "is_require_jlens_gate", False))
    approval_index = next(i for i, c in enumerate(calls) if getattr(c, "is_require_consumed_approval", False))
    assert gate_index < approval_index
    demo_id = await _saved_demo(pairs(4))
    with pytest.raises(RuntimeError):
        await run_swap_demo(demo_id, SwapDemoRunRequest(), _request(None))
    assert dispatched == []
