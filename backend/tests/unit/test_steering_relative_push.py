"""057 FR-057.20 (M5b) and FR-057.21 (M5c): the relative push, and non-unit decoder columns.

relative_push = |sum c_i d_i| / h_norm_mean, per feature |c_i| |d_i| / h_norm_mean, h measured on the UNSTEERED
arm over the scoped positions (FTDD 4.5). A column with | |d| - 1 | > 0.1 is flagged `nonunit_decoder` and its
true norm is used. Negative control (FR-057.20 NC): report |s|/|h| without |d|; the non-unit case fails.
"""
import asyncio

import pytest
import torch

from src.services import steering_scope
from src.services.steering_service import FeatureSteeringConfig
from tests.support import steering_tiny as T


def _unit(d=16, i=0):
    v = torch.zeros(d)
    v[i] = 1.0
    return v


@pytest.mark.parametrize("h, expected", [(20.0, 0.5), (100.0, 0.1), (400.0, 0.025)])
def test_strength_10_unit_column(h, expected):
    r = steering_scope.relative_push([(5, 10.0, _unit())], h, layer=3, scope="all", n_positions=7)
    assert r["relative_push"] == pytest.approx(expected)
    assert r["features"][0]["relative_push"] == pytest.approx(expected)
    assert r["flags"] == [] and r["features"][0]["nonunit_decoder"] is False
    assert (r["layer"], r["scope"], r["n_positions"], r["h_norm_mean"]) == (3, "all", 7, h)


def test_norm_3_column_reports_delta_30_and_the_flag():
    r = steering_scope.relative_push([(5, 10.0, 3.0 * _unit())], 100.0, layer=0, scope="all", n_positions=1)
    assert r["delta_norm"] == pytest.approx(30.0)
    assert r["features"][0]["delta_norm"] == pytest.approx(30.0)
    assert r["features"][0]["decoder_norm"] == pytest.approx(3.0)
    assert r["relative_push"] == pytest.approx(0.3)
    assert r["flags"] == ["nonunit_decoder"] and r["features"][0]["nonunit_decoder"] is True


@pytest.mark.parametrize("norm, flagged", [(1.1, False), (0.9, False), (1.11, True), (0.89, True)])
def test_flag_tolerance_is_point_one(norm, flagged):
    r = steering_scope.relative_push([(0, 1.0, norm * _unit())], 10.0, layer=0, scope="all", n_positions=1)
    assert r["features"][0]["nonunit_decoder"] is flagged


def test_two_features_push_is_the_norm_of_the_sum():
    r = steering_scope.relative_push([(0, 3.0, _unit(i=0)), (1, 4.0, _unit(i=1))], 10.0, layer=0, scope="all",
                                     n_positions=1)
    assert r["relative_push"] == pytest.approx(0.5)  # |(3, 4)| = 5


def test_no_unsteered_arm_says_not_measured():
    r = steering_scope.relative_push([(0, 3.0, _unit())], None, layer=0, scope="all", n_positions=0)
    assert r["relative_push"] is None and r["source"] == "not_measured"


def test_meter_counts_each_position_once_over_the_scope():
    m = steering_scope.HNormMeter("generated", 0)
    m.begin(4)
    full = torch.arange(1, 7, dtype=torch.float32).view(1, 6, 1).expand(1, 6, 4).clone()  # |h_p| = 2p
    for a, b in [(0, 4), (0, 5), (0, 6)]:             # an uncached generation recomputes earlier positions
        m(None, None, (full[:, a:b, :],))
    assert m.count == 2 and m.mean == pytest.approx((10 + 12) / 2)
    m_all = steering_scope.HNormMeter("all", 0)
    m_all.begin(4)
    for a, b in [(0, 4), (4, 5), (5, 6)]:             # cached: prefill then decode steps
        m_all(None, None, (full[:, a:b, :],))
    assert m_all.count == 6 and m_all.mean == pytest.approx(7.0)


def test_service_reports_use_the_hooks_coefficient_and_true_norm(monkeypatch):
    """Trap T7: the service hook's coefficient is `multiplier - 1`; the report uses that, and the column's true norm
    (a norm-3 column, strength 10, on the tiny model)."""
    sae = T.loaded_sae(column_norms=[3.0] + [1.0] * (T.N_SAE - 1))
    svc, model, tok, _ = T.tiny_service(monkeypatch, sae=sae)
    cfg = [FeatureSteeringConfig(feature_idx=0, layer=1, strength=10.0)]
    reports, flags = svc._relative_push_reports(cfg, lambda _c: sae, {1: (20.0, 5)}, "all")
    assert flags == ["nonunit_decoder"]
    f = reports[0]["features"][0]
    assert f["coefficient"] == pytest.approx(cfg[0].multiplier - 1.0) == pytest.approx(10.0)
    assert f["delta_norm"] == pytest.approx(30.0, rel=1e-5)
    assert reports[0]["relative_push"] == pytest.approx(1.5, rel=1e-5)


def test_measured_generation_records_h_on_the_unsteered_arm(monkeypatch):
    from src.schemas.steering import GenerationParams

    svc, model, tok, _ = T.tiny_service(monkeypatch)
    text, n, ms, h = asyncio.run(svc._generate_measured(model, tok, "hello", GenerationParams(**T.GREEDY), None,
                                                        [1], "all"))
    mean, count = h[1]
    assert count >= len("hello") and mean > 0
    assert not any(model.model.layers[1]._forward_hooks), "the meter is removed after the generation"
