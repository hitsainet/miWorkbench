"""057 FR-057.22 (M5d): control arms. Q12: on by default for compare and combined, opt-in for a sweep.

The arms' vectors have norm |v| within 1e-5; the reversed arm equals -v; the random arm is seeded (seeds 0 and 1)
and differs per seed and layer. NC: build the random arm at unit norm; the norm test fails.
"""
import pytest
import torch

from src.schemas.steering import CombinedSteeringRequest, SteeringComparisonRequest, SteeringStrengthSweepRequest
from src.services import steering_scope


def _v():
    return torch.randn(32, generator=torch.Generator().manual_seed(7)) * 4.2


def test_reversed_arm_is_minus_v():
    v = _v()
    assert torch.equal(steering_scope.control_arm_vector("reversed_direction", None, v, 3), -v)


@pytest.mark.parametrize("seed", [0, 1])
@pytest.mark.parametrize("layer", [0, 5])
def test_random_arm_has_the_norm_of_v(seed, layer):
    v = _v()
    w = steering_scope.control_arm_vector("random_direction_same_norm", seed, v, layer)
    assert abs(float(w.norm()) - float(v.norm())) <= 1e-5 * float(v.norm())
    assert w.dtype == v.dtype and w.shape == v.shape


def test_random_arm_is_seeded_and_differs_by_seed_and_layer():
    v = _v()
    a = steering_scope.random_direction_same_norm(v, 0, 2)
    assert torch.equal(a, steering_scope.random_direction_same_norm(v, 0, 2))
    assert not torch.allclose(a, steering_scope.random_direction_same_norm(v, 1, 2))
    assert not torch.allclose(a, steering_scope.random_direction_same_norm(v, 0, 3))


def test_default_arms_and_seeds():
    assert steering_scope.arms_for(True) == [("reversed_direction", None), ("random_direction_same_norm", 0),
                                             ("random_direction_same_norm", 1)]
    assert steering_scope.arms_for(False) == []


def test_request_defaults_follow_q12():
    feat = [{"feature_idx": 0, "layer": 0, "strength": 1.0}]
    assert SteeringComparisonRequest(sae_id="s", prompt="p", selected_features=feat).controls is True
    assert CombinedSteeringRequest(sae_id="s", prompt="p", selected_features=feat).controls is True
    assert SteeringStrengthSweepRequest(sae_id="s", prompt="p", feature_idx=0, layer=0,
                                        strength_values=[1, 2]).controls is False


def test_compare_returns_three_arms_by_default_and_sweep_none(monkeypatch):
    """On the tiny model: steer_compare's result carries three extra arms; a sweep carries none unless asked."""
    import asyncio

    from src.schemas.steering import GenerationParams
    from tests.support import steering_tiny as T

    svc, *_ = T.tiny_service(monkeypatch)
    feat = [{"feature_idx": 2, "layer": 1, "strength": 4.0}]
    req = SteeringComparisonRequest(sae_id="s", prompt="hello", selected_features=feat,
                                    generation_params=GenerationParams(**T.GREEDY))
    out = asyncio.run(svc.generate_comparison(req, sae_path=None, model_id="m"))
    arms = out.steered[0].arms
    assert [(a.arm, a.seed) for a in arms] == steering_scope.arms_for(True)
    v = 4.0 * float(T.loaded_sae().model.decoder.weight[:, 2].norm())
    assert all(abs(a.vector_norm - v) <= 1e-4 * v for a in arms)
    assert out.controls == ["random_direction_same_norm", "reversed_direction"] and out.controls_off is False

    sweep = SteeringStrengthSweepRequest(sae_id="s", prompt="hello", feature_idx=2, layer=1, strength_values=[5, 10],
                                         generation_params=GenerationParams(**T.GREEDY))
    res = asyncio.run(svc.generate_strength_sweep(sweep, sae_path=None, model_id="m"))
    assert all(r.arms == [] for r in res.results) and res.controls == [] and res.controls_off is True


def test_core_generator_runs_the_arm_vector():
    """The shared core (feature, cluster and circuit recording, calibration) applies each arm's vector."""
    from tests.unit.test_steering_scope import FEATURE, STRENGTH, _core_hook, _weight

    w = _weight()
    v = 2.0 * STRENGTH * w[:, FEATURE]
    h = torch.zeros(1, 3, w.shape[0])
    _core_hook("all", w, dial=2.0, arm="reversed_direction")(None, None, (h,))
    assert torch.allclose(h[0, 1], -v, atol=1e-6)
    h = torch.zeros(1, 3, w.shape[0])
    _core_hook("all", w, dial=2.0, arm="random_direction_same_norm", seed=1)(None, None, (h,))
    assert torch.allclose(h[0, 2], steering_scope.random_direction_same_norm(v, 1, 0), atol=1e-6)
    assert abs(float(h[0, 0].norm()) - float(v.norm())) <= 1e-5 * float(v.norm())
