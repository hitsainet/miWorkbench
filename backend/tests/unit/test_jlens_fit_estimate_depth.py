"""050 FR-050.30 / 053 FTASKS 2.6: the fit estimate's depth term and its fitter-shaped backward workspace.

The depth term follows the blocks the backward traverses (first fitted layer to the target), with one coefficient
derived from the measured fits in `FIT_MEASUREMENTS` (053 11.1). NC: drop the depth term from `_fit_estimate` and
`test_estimate_within_factor_two_of_measured_points` goes red on the shallow points.
"""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from src.main import app
from src.ml.jlens_fitter import MAX_BACKWARD_BYTES, fit_working_bytes
from src.services import jlens_watchlist as W
from src.services.jlens_watchlist import (
    FIT_MEASUREMENTS,
    FIT_REFERENCE,
    FIT_TOLERANCE_FACTOR,
    OperationClass,
    depth_factor,
    estimate_cost,
    host_baseline_bytes,
    seconds_per_block,
)

REF = FIT_REFERENCE
# gemma-4-12b-it's shape (the reference model), at the fitter's default ~128-token prompts.
GEMMA = dict(intermediate=15360, n_vocab=262144, heads=16)


def _fit(**kw):
    args = dict(d_model=REF["d_model"], n_layers=REF["n_layers"], n_positions=128, n_prompts=REF["n_prompts"],
                weights_bytes=REF["measured_weights_bytes"])
    args.update(kw)
    return estimate_cost(OperationClass.ARTIFACT_CONSTRUCTION, **args)


def _within(measured: float, quoted: float) -> bool:
    return measured / FIT_TOLERANCE_FACTOR <= quoted <= measured * FIT_TOLERANCE_FACTOR


class TestTheMeasuredPoints:
    """053 11.1: every recorded measure_only fit (Llama-3.1-8B layers 2-5 and 26-29, 2026-12-20; Gemma-2-2B layers
    2-5 and 20-23, 2026-12-15) is quoted within the stated factor, time and host peak."""

    def test_the_table_holds_the_recorded_measurements(self):
        assert {p.measurement_id for p in FIT_MEASUREMENTS} == {
            "793dd818-a0f9-478b-ba42-9984e2677b30", "070b4afb-295b-49e2-9b6d-371f4c6d51f9",
            "b3a8bbf1-df32-443d-8946-bbe1898bb226", "710155e9-3922-4f08-a9bd-e6c093fe3484"}

    @pytest.mark.parametrize("point", FIT_MEASUREMENTS, ids=lambda p: f"{p.model}:{p.layers[0]}")
    def test_estimate_within_factor_two_of_measured_points(self, point):
        est = estimate_cost(OperationClass.ARTIFACT_CONSTRUCTION, d_model=point.d_model, n_layers=len(point.layers),
                            n_positions=point.n_positions, n_prompts=point.n_prompts,
                            layers_to_target=point.layers_to_target, blocks_to_target=point.blocks_to_target)
        spp = est.order_of_magnitude_seconds / point.n_prompts
        assert _within(point.seconds_per_prompt, spp), (point.model, point.layers, spp, point.seconds_per_prompt)
        assert _within(point.host_peak_bytes, est.host_peak_bytes), (point.model, est.host_peak_bytes)

    def test_shallow_is_slower_than_deep(self):
        assert depth_factor(30) > depth_factor(6) > 0


class TestTheFactor:

    def test_one_with_no_points_or_unknown_blocks(self):
        assert depth_factor(30, points=()) == 1.0
        assert depth_factor(0) == 1.0
        assert seconds_per_block(()) is None and host_baseline_bytes(()) == 0

    def test_linear_in_blocks(self):
        assert depth_factor(30) == pytest.approx(5 * depth_factor(6))


class TestTheDepthIsWired:

    def test_equal_estimates_with_no_blocks(self):
        assert _fit(layers_to_target=10).order_of_magnitude_seconds == _fit(
            layers_to_target=40).order_of_magnitude_seconds

    def test_different_estimates_with_blocks(self):
        base = _fit().order_of_magnitude_seconds
        assert _fit(blocks_to_target=30).order_of_magnitude_seconds == pytest.approx(base * depth_factor(30))
        assert "depth factor" in _fit(blocks_to_target=30).basis

    def test_through_the_live_route(self):
        client = TestClient(app)

        def seconds(blocks: int) -> float:
            resp = client.get("/api/v1/jlens/cost-estimate", params={
                "operation": "artifact_construction", "d_model": 3840, "n_layers": 4, "n_positions": 128,
                "n_prompts": 600, "blocks_to_target": blocks})
            assert resp.status_code == 200, resp.text
            return resp.json()["order_of_magnitude_seconds"]

        assert seconds(30) == pytest.approx(5 * seconds(6))

    def test_groups_price_each_group_at_its_own_depth(self):
        whole = _fit(n_layers=8, blocks_to_target=8, group_layers=4).order_of_magnitude_seconds
        one = _fit(n_layers=4, blocks_to_target=8).order_of_magnitude_seconds
        two = _fit(n_layers=4, blocks_to_target=4).order_of_magnitude_seconds
        assert whole == pytest.approx(one + two)


class TestTheWorkspaceIsTheFitters:

    def test_shaped_peak_uses_fit_working_bytes(self):
        est = _fit(layers_to_target=30, weights_bytes=0, **GEMMA)
        acc = W._ACCUMULATOR_COPIES_PER_LAYER * 3840 * 3840 * 4 * 4 + host_baseline_bytes()
        work = fit_working_bytes(d_model=3840, intermediate=15360, layers_to_target=30, n_captured=4,
                                 max_seq_len=128, vocab=262144, heads=16)
        assert est.order_of_magnitude_peak_bytes == work + acc
        assert "fit_working_bytes" in est.basis

    def test_through_the_live_route(self):
        resp = TestClient(app).get("/api/v1/jlens/cost-estimate", params={
            "operation": "artifact_construction", "d_model": 3840, "n_layers": 4, "n_positions": 128,
            "n_prompts": 600, "layers_to_target": 30, "intermediate": 15360, "n_vocab": 262144, "heads": 16})
        assert resp.status_code == 200, resp.text
        acc = W._ACCUMULATOR_COPIES_PER_LAYER * 3840 * 3840 * 4 * 4 + host_baseline_bytes()
        work = fit_working_bytes(d_model=3840, intermediate=15360, layers_to_target=30, n_captured=4,
                                 max_seq_len=128, vocab=262144, heads=16)
        assert resp.json()["order_of_magnitude_peak_bytes"] == work + acc

    def test_unshaped_keeps_the_flat_cap_and_says_so(self):
        est = _fit(weights_bytes=0)
        acc = W._ACCUMULATOR_COPIES_PER_LAYER * 3840 * 3840 * 4 * 4 + host_baseline_bytes()
        assert est.order_of_magnitude_peak_bytes == MAX_BACKWARD_BYTES + acc
        assert "no shape given" in est.basis


class TestTheQuoteDerivesTheBlocks:
    """The fit route's quote (stored beside every measurement) derives blocks_to_target from the model's own layer count
    and the fitted layers: a shallow range is quoted slower than a deep one."""

    def test_quoted_seconds_follow_the_first_layer(self):
        from types import SimpleNamespace

        from src.api.v1.endpoints import jlens

        record = SimpleNamespace(architecture_config={"hidden_size": 4096, "num_hidden_layers": 32})
        assert jlens._blocks_to_target(record, [2, 3, 4, 5], "final") == 30
        assert jlens._blocks_to_target(record, [26, 27, 28, 29], "penultimate") == 5

        def quoted(layers):
            plan = SimpleNamespace(mode="one_pass", card_peak_bytes=1, host_peak_bytes=1, layers=layers)
            request = jlens.FitRequest(model_id="m_1", prompts=["p"] * 20, target_layer="final")
            return jlens._quoted_figures(plan, request, record)["seconds"]

        assert quoted([2, 3, 4, 5]) == pytest.approx(5 * quoted([26, 27, 28, 29]))
