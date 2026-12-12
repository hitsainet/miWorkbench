"""050 FR-050.30 (FTASKS 6.1, 6.2): the fit estimate's depth term and its fitter-shaped backward workspace.

The table of measured fits is EMPTY until 053 records its points, so the factor is 1.0 today; these tests put synthetic
points in to prove the term is wired end to end (service, route), not merely declared. NC M19: drop
`layers_to_target` from `estimate_cost`'s call to `_fit_estimate` and `TestTheDepthIsWired` goes red.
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
    FitPoint,
    OperationClass,
    depth_factor,
    estimate_cost,
)

REF = FIT_REFERENCE
# gemma-4-12b-it's shape (the reference model), at the fitter's default ~128-token prompts.
GEMMA = dict(intermediate=15360, n_vocab=262144, heads=16)


def _point(depth: int, spp: float, d_model: int = 3840) -> FitPoint:
    return FitPoint(model="synthetic", d_model=d_model, layers=(depth - 4, depth - 3, depth - 2, depth - 1),
                    layers_to_target=depth, n_prompts=100, seconds_per_prompt=spp, peak_bytes=1,
                    measured_on="2026-12-10", gpu_name="synthetic")


TWO = (_point(10, 20.5), _point(40, 82.0))


def _fit(**kw):
    args = dict(d_model=REF["d_model"], n_layers=REF["n_layers"], n_positions=128, n_prompts=REF["n_prompts"],
                weights_bytes=REF["measured_weights_bytes"])
    args.update(kw)
    return estimate_cost(OperationClass.ARTIFACT_CONSTRUCTION, **args)


class TestTheReferencePoint:

    def test_the_table_is_empty_until_053(self):
        assert FIT_MEASUREMENTS == ()

    def test_time_and_peak_within_the_stated_factor(self):
        est = _fit(layers_to_target=30, **GEMMA)
        spp = est.order_of_magnitude_seconds / REF["n_prompts"]
        assert REF["measured_seconds_per_prompt"] / FIT_TOLERANCE_FACTOR <= spp <= (
            REF["measured_seconds_per_prompt"] * FIT_TOLERANCE_FACTOR), spp
        peak = est.order_of_magnitude_peak_bytes
        assert REF["measured_peak_bytes"] / FIT_TOLERANCE_FACTOR <= peak <= (
            REF["measured_peak_bytes"] * FIT_TOLERANCE_FACTOR), peak
        assert "within a factor of 2" in est.basis


class TestTheFactor:

    def test_one_with_no_points_or_one_point_or_unknown_depth(self):
        assert depth_factor(30, d_model=3840, points=()) == 1.0
        assert depth_factor(30, d_model=3840, points=(_point(10, 20.5),)) == 1.0
        assert depth_factor(0, d_model=3840, points=TWO) == 1.0

    def test_points_of_another_width_do_not_count(self):
        assert depth_factor(25, d_model=4096, points=TWO) == 1.0

    def test_linear_between_points_and_clamped_outside(self):
        assert depth_factor(10, d_model=3840, points=TWO) == pytest.approx(0.5)
        assert depth_factor(25, d_model=3840, points=TWO) == pytest.approx(1.25)
        assert depth_factor(40, d_model=3840, points=TWO) == pytest.approx(2.0)
        assert depth_factor(2, d_model=3840, points=TWO) == pytest.approx(0.5)
        assert depth_factor(90, d_model=3840, points=TWO) == pytest.approx(2.0)


class TestTheDepthIsWired:
    """Two ranges of four layers each, shallow and deep: equal with no points, different with two (FR-050.30 AC)."""

    def test_equal_estimates_with_no_points(self):
        assert _fit(layers_to_target=10).order_of_magnitude_seconds == _fit(
            layers_to_target=40).order_of_magnitude_seconds

    def test_different_estimates_with_two_points(self, monkeypatch):
        monkeypatch.setattr(W, "FIT_MEASUREMENTS", TWO)
        shallow = _fit(layers_to_target=10).order_of_magnitude_seconds
        deep = _fit(layers_to_target=40).order_of_magnitude_seconds
        base = _fit().order_of_magnitude_seconds  # no depth given: factor 1.0
        assert shallow == pytest.approx(base * 0.5)
        assert deep == pytest.approx(base * 2.0)
        assert "depth factor 2.000 at 40 layers" in _fit(layers_to_target=40).basis

    def test_through_the_live_route(self, monkeypatch):
        monkeypatch.setattr(W, "FIT_MEASUREMENTS", TWO)
        client = TestClient(app)

        def seconds(depth: int) -> float:
            resp = client.get("/api/v1/jlens/cost-estimate", params={
                "operation": "artifact_construction", "d_model": 3840, "n_layers": 4, "n_positions": 128,
                "n_prompts": 600, "layers_to_target": depth})
            assert resp.status_code == 200, resp.text
            return resp.json()["order_of_magnitude_seconds"]

        assert seconds(40) == pytest.approx(4 * seconds(10))


class TestTheWorkspaceIsTheFitters:

    def test_shaped_peak_uses_fit_working_bytes(self):
        est = _fit(layers_to_target=30, weights_bytes=0, **GEMMA)
        acc = W._ACCUMULATOR_COPIES_PER_LAYER * 3840 * 3840 * 4 * 4
        work = fit_working_bytes(d_model=3840, intermediate=15360, layers_to_target=30, n_captured=4,
                                 max_seq_len=128, vocab=262144, heads=16)
        assert est.order_of_magnitude_peak_bytes == work + acc
        assert "fit_working_bytes" in est.basis

    def test_through_the_live_route(self):
        resp = TestClient(app).get("/api/v1/jlens/cost-estimate", params={
            "operation": "artifact_construction", "d_model": 3840, "n_layers": 4, "n_positions": 128,
            "n_prompts": 600, "layers_to_target": 30, "intermediate": 15360, "n_vocab": 262144, "heads": 16})
        assert resp.status_code == 200, resp.text
        acc = W._ACCUMULATOR_COPIES_PER_LAYER * 3840 * 3840 * 4 * 4
        work = fit_working_bytes(d_model=3840, intermediate=15360, layers_to_target=30, n_captured=4,
                                 max_seq_len=128, vocab=262144, heads=16)
        assert resp.json()["order_of_magnitude_peak_bytes"] == work + acc

    def test_unshaped_keeps_the_flat_cap_and_says_so(self):
        est = _fit(weights_bytes=0)
        acc = W._ACCUMULATOR_COPIES_PER_LAYER * 3840 * 3840 * 4 * 4
        assert est.order_of_magnitude_peak_bytes == MAX_BACKWARD_BYTES + acc
        assert "no shape given" in est.basis
