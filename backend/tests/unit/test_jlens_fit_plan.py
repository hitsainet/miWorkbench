"""ENH-016 053 FR-3 / FR-7: the capacity plan for a J-lens fit, and the route's refusal before dispatch.

The plan is PURE (`plan_fit`), so every test hands it a capacity; no figure here is a real card's. Controls in
0xcc/reviews/053_implementation_controls_2026-12-12.md.
"""
from __future__ import annotations

import asyncio
import types

import pytest

from src.services import jlens_fit_plan as fp

GIB = 1024 ** 3


def _cap(*free_gib, host_gib=64.0):
    return fp.Capacity(
        cards=tuple(fp.CardFree(index=i, uuid=f"GPU-{i}", name=f"card{i}", free_bytes=int(g * GIB),
                                total_bytes=int(g * GIB)) for i, g in enumerate(free_gib)),
        host_available_bytes=None if host_gib is None else int(host_gib * GIB),
    )


#: A model whose card peak is 10 GiB of weights + 0.5 GiB per captured layer, host 0.4 GiB per layer.
def card(n):
    return int((10 + 0.5 * n) * GIB)


def host(n):
    return int(0.4 * n * GIB)


LAYERS = list(range(30))


def test_one_pass_when_it_fits():
    plan = fp.plan_fit(LAYERS, card_peak=card, host_peak=host, capacity=_cap(40.0))
    assert plan.mode == "one_pass" and plan.groups == [LAYERS] and plan.group_layers == 30
    assert plan.card_peak_bytes == card(30) and plan.host_peak_bytes == host(30)
    assert plan.recommended_card == "GPU-0" and not plan.refuses


def test_low_host_memory_alone_forces_groups():
    """The card holds the one pass; the host does not hold its accumulators: groups, sized by the HOST."""
    plan = fp.plan_fit(LAYERS, card_peak=card, host_peak=host, capacity=_cap(40.0, host_gib=4.0))
    assert plan.mode == "groups"
    assert host(plan.group_layers) <= 4 * GIB < host(plan.group_layers + 1)
    assert [l for g in plan.groups for l in g] == LAYERS


def test_two_cards_plan_names_the_card_that_fits():
    """1+n: the first card is too small, the second holds it; the plan names the second, not index 0."""
    plan = fp.plan_fit(LAYERS, card_peak=card, host_peak=host, capacity=_cap(12.0, 30.0))
    assert plan.mode == "one_pass"
    assert plan.recommended_card == "GPU-1" and plan.cards_that_fit == ["GPU-1"]


def test_groups_run_side_by_side_on_every_card_that_fits():
    plan = fp.plan_fit(LAYERS, card_peak=card, host_peak=host, capacity=_cap(16.0, 16.0, 16.0))
    assert plan.mode == "groups" and card(plan.group_layers) <= 16 * GIB
    assert plan.parallel_groups == min(3, len(plan.groups))


def test_nothing_fits_is_refused_with_figures():
    plan = fp.plan_fit(LAYERS, card_peak=card, host_peak=host, capacity=_cap(8.0))
    assert plan.mode == "does_not_fit" and plan.refuses and plan.groups == []
    assert plan.one_pass_card_peak_bytes == card(30)
    assert "8.00 GiB" in plan.reason


def test_no_card_is_unknown_not_refused():
    plan = fp.plan_fit(LAYERS, card_peak=lambda n: pytest.fail("no card: the peak is not computed"),
                       host_peak=host, capacity=_cap())
    assert plan.mode == "unknown" and not plan.refuses


def test_all_resolves_through_the_target():
    assert fp.resolve_all_layers(32) == list(range(32))  # default `final` (operator 2026-12-13)
    assert fp.resolve_all_layers(32, "penultimate") == list(range(31))
    assert fp.resolve_all_layers(26, "penultimate") == list(range(25))


# ── the route refuses before dispatch ──────────────────────────────────────────────────────────────────────────


class _DB:
    def __init__(self, row):
        self.row = row

    async def execute(self, *a, **k):
        return types.SimpleNamespace(scalar_one_or_none=lambda: self.row)


ROW = types.SimpleNamespace(id="m_1", repo_id="org/M", architecture_config={
    "hidden_size": 64, "num_hidden_layers": 6, "vocab_size": 100, "num_attention_heads": 4})


def _route(monkeypatch, capacity, weights_mb):
    from src.api.v1.endpoints import jlens

    queued = []
    monkeypatch.setattr(jlens, "gpu_delay", lambda task: (lambda **k: queued.append(k) or types.SimpleNamespace(id="t")))
    monkeypatch.setattr(jlens, "resolve_gpu_request", lambda *a, **k: "auto")
    monkeypatch.setattr(fp, "capacity_now", lambda gpu_request=None: capacity)
    monkeypatch.setattr("src.services.jlens_model_registry.estimate_weights_mb", lambda record: weights_mb)
    monkeypatch.setattr("src.workers.jlens_progress.open_row", lambda *a, **k: None)
    return jlens, queued


def test_the_route_refuses_does_not_fit_and_dispatches_nothing(monkeypatch):
    jlens, queued = _route(monkeypatch, _cap(1.0), weights_mb=4096.0)
    with pytest.raises(jlens.HTTPException) as exc:
        asyncio.run(jlens.fit(jlens.FitRequest(model_id="m_1", prompts=["p"] * 100), db=_DB(ROW)))
    assert exc.value.status_code == 409 and exc.value.detail["code"] == "jlens_fit_does_not_fit"
    assert exc.value.detail["plan"]["mode"] == "does_not_fit"
    assert queued == []


def test_the_route_refuses_with_the_group_plan_when_groups_fit_and_the_caller_fits_in_steps(monkeypatch):
    """A part fit (the manual path, D-053-A keeps it) on a grouped plan is refused with the group plan; a plain fit
    dispatches the groups itself (`test_jlens_fit_groups.py::test_the_route_dispatches_every_group_with_the_pin`)."""
    monkeypatch.setattr("src.services.jlens_watchlist.host_baseline_bytes", lambda points=None: 0)  # host by layers only
    jlens, queued = _route(monkeypatch, _cap(64.0, host_gib=0.00015), weights_mb=1.0)
    monkeypatch.setattr("src.services.jlens_merge.refuse_existing_part", lambda *a, **k: None)
    monkeypatch.setattr(jlens, "_service", lambda: None)
    with pytest.raises(jlens.HTTPException) as exc:
        asyncio.run(jlens.fit(jlens.FitRequest(model_id="m_1", prompts=["p"] * 100, part_label="g0"), db=_DB(ROW)))
    detail = exc.value.detail
    assert detail["code"] == "jlens_fit_does_not_fit" and detail["plan"]["mode"] == "groups"
    tools = [n["tool"] for n in detail["next"]]
    assert tools[-1] == "merge_jlens_parts" and tools.count("fit_jlens_artifact") == len(detail["plan"]["groups"])
    assert queued == []


def test_the_route_dispatches_once_with_the_quote_when_it_fits(monkeypatch):
    jlens, queued = _route(monkeypatch, _cap(64.0), weights_mb=1.0)
    asyncio.run(jlens.fit(jlens.FitRequest(model_id="m_1", prompts=["p"] * 100, measure_only=True), db=_DB(ROW)))
    assert len(queued) == 1
    sent = queued[0]
    assert sent["measure_only"] is True and sent["quoted"]["plan_mode"] == "one_pass"
    assert sent["quoted"]["card_peak_bytes"] > 0 and sent["quoted"]["seconds"] > 0


def test_the_cost_estimate_returns_the_plan_and_both_peaks(monkeypatch):
    from src.api.v1.endpoints import jlens

    monkeypatch.setattr(fp, "capacity_now", lambda gpu_request=None: _cap(64.0))
    monkeypatch.setattr("src.services.jlens_model_registry.estimate_weights_mb", lambda record: 1.0)

    async def row(db, model_id):
        return ROW

    monkeypatch.setattr(jlens, "_model_row", row)
    answer = asyncio.run(jlens.cost_estimate(
        operation="artifact_construction", d_model=64, n_layers=5, model_id="m_1", layers=None,
        target_layer="penultimate", max_seq_len=128, gpu="auto", db=None))
    assert answer.plan["mode"] == "one_pass" and answer.plan["layers"] == list(range(5))
    assert answer.card_peak_bytes is not None and answer.host_peak_bytes is not None
    assert answer.order_of_magnitude_peak_bytes == answer.card_peak_bytes + answer.host_peak_bytes
