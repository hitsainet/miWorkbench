"""057 FR-057.16 (M5a): steering scope in both hooks.

A six-token input whose first four tokens are the prompt: `all` changes six positions and `generated` changes two,
in the shared core's hook (`steering_core.build_steer_generator`) and the service hook
(`SteeringService._create_steering_hook`). Under `all` the steered hidden state is byte-equal to today's expression
(IC-4). Trap T5: two prompts in a row through the same hooks each restart their positions.

Negative control (FR NC): ignore `scope` in either hook and the `generated` cases fail (controls in the 057 phase C
controls record).
"""
from __future__ import annotations

import pytest
import torch
from torch import nn

from src.services import steering_scope
from src.services.steering_service import FeatureSteeringConfig, LoadedSAE, SteeringService

D = 16
N_SAE = 8
FEATURE = 3
STRENGTH = 5.0


class _Decoder(nn.Module):
    def __init__(self, weight: torch.Tensor):
        super().__init__()
        self.decoder = nn.Linear(N_SAE, D, bias=False)
        with torch.no_grad():
            self.decoder.weight.copy_(weight)


def _weight(seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.randn(D, N_SAE, generator=g)


class _Layer(nn.Module):
    """A layer whose output is its input: what a hook adds is exactly the change."""

    def forward(self, x):
        return (x,)


def _service_hook(scope: str, weight: torch.Tensor):
    sae = LoadedSAE(model=_Decoder(weight), config=None, layer=0, d_in=D, d_sae=N_SAE, device="cpu")
    cfg = [FeatureSteeringConfig(feature_idx=FEATURE, layer=0, strength=STRENGTH)]
    return SteeringService.__new__(SteeringService)._create_steering_hook(sae, cfg, scope=scope)


class _Structure:
    def __init__(self, layer):
        self.layers_module = [layer]


def _core_hook(scope: str, weight: torch.Tensor, dial: float = 1.0, arm=None, seed=None):
    """The hook `build_steer_generator` registers, captured from a fake model's `generate`."""
    from src.services import steering_core

    layer = _Layer()
    captured = {}

    class _Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.layer = layer
            self.p = nn.Parameter(torch.zeros(1))   # a device for the inputs

        def generate(self, **kw):
            hook = next(iter(layer._forward_hooks.values()))
            captured["hook"] = hook
            return torch.zeros(1, 4, dtype=torch.long)

    class _Tok:
        def __call__(self, prompt, return_tensors=None):
            class _B(dict):
                def to(self, _d):
                    return self
            return _B(input_ids=torch.zeros(1, 4, dtype=torch.long))

        def decode(self, ids, skip_special_tokens=True):
            return ""

    model = _Model()
    gen_at, _ = steering_core.build_steer_generator(
        model, _Tok(), _Structure(layer), [(0, FEATURE, STRENGTH, weight)],
        disable_cache=False, max_tokens=2, scope=scope)
    gen_at(dial, "p", arm, seed)
    return captured["hook"]


def _changed_positions(hook, prompt_len: int, *, cached: bool) -> list[int]:
    """Run the hook as a generation of six positions would call it; return the absolute positions it changed."""
    torch.manual_seed(1)
    full = torch.randn(1, 6, D)
    tracker = hook.scope_tracker
    tracker.begin(prompt_len)
    changed = set()
    if cached:
        calls = [(0, 4), (4, 5), (5, 6)]          # prefill, then two one-token decode steps
    else:
        calls = [(0, 4), (0, 5), (0, 6)]          # an uncached generation recomputes the whole sequence
    for a, b in calls:
        h = full[:, a:b, :].clone()
        before = h.clone()
        hook(None, None, (h,))
        diff = (h - before).abs().sum(-1)[0]
        for i, d in enumerate(diff.tolist()):
            if d > 0:
                changed.add(a + i)
    return sorted(changed)


@pytest.mark.parametrize("builder", ["service", "core"])
@pytest.mark.parametrize("cached", [True, False])
def test_all_changes_six_and_generated_changes_two(builder, cached):
    w = _weight()
    make = _service_hook if builder == "service" else _core_hook
    assert _changed_positions(make("all", w), 4, cached=cached) == [0, 1, 2, 3, 4, 5]
    assert _changed_positions(make("generated", w), 4, cached=cached) == [4, 5]


def test_all_is_byte_equal_to_todays_expression():
    """IC-4: under `all` both hooks add exactly what they added before 057."""
    w = _weight()
    torch.manual_seed(2)
    h0 = torch.randn(2, 6, D)
    vec = w[:, FEATURE]

    service = h0.clone()
    _service_hook("all", w)(None, None, (service,))
    total = torch.zeros(D, dtype=h0.dtype)
    total.add_(STRENGTH * vec)
    expected_service = h0.clone()
    expected_service.add_(total.unsqueeze(0).unsqueeze(0).expand(2, 6, -1))
    assert torch.equal(service, expected_service)

    core = h0.clone()
    _core_hook("all", w, dial=1.5)(None, None, (core,))
    expected_core = h0.clone()
    expected_core.add_(1.5 * STRENGTH * vec)
    assert torch.equal(core, expected_core)


@pytest.mark.parametrize("builder", ["service", "core"])
def test_two_prompts_in_a_row_restart_their_positions(builder):
    """Trap T5: the second generation's prompt is longer; with begin() it steers from ITS prompt length."""
    w = _weight()
    hook = (_service_hook if builder == "service" else _core_hook)("generated", w)
    assert _changed_positions(hook, 4, cached=True) == [4, 5]
    assert _changed_positions(hook, 5, cached=True) == [5]


def test_begin_scope_trackers_resets_every_registered_hook():
    """What `_generate_text` calls before each generation (its call is pinned by the tiny-model test in
    test_reply_perplexity_unsteered.py, which runs the real `_generate_text`)."""
    layer = _Layer()
    model = nn.Sequential(layer)
    hook = _service_hook("generated", _weight())
    layer.register_forward_hook(hook)
    hook.scope_tracker.prompt_len, hook.scope_tracker.next_pos = 99, 7
    assert steering_scope.begin_scope_trackers(model, 4) == 1
    assert hook.scope_tracker.prompt_len == 4 and hook.scope_tracker.next_pos == 0


@pytest.mark.parametrize("scope", ["image_token", "prompt", None])
def test_unserved_scopes_refuse(scope):
    with pytest.raises(steering_scope.SteeringRefusal) as e:
        steering_scope.ScopeTracker(scope)
    assert e.value.code == "steering_scope_not_supported"
    with pytest.raises(steering_scope.SteeringRefusal):
        _service_hook(scope, _weight())


def test_scope_positions_rule():
    pos = torch.arange(6).unsqueeze(0)
    assert steering_scope.scope_positions("generated", pos, torch.tensor([4])).tolist() == [[False] * 4 + [True] * 2]
    assert steering_scope.scope_positions("all", pos, torch.tensor([4])).all()


# ── The three submit routes refuse a reserved scope before anything is queued (FR-057.16) ─────────────────

@pytest.mark.asyncio
@pytest.mark.parametrize("route_name, schema_name", [
    ("submit_async_steering_comparison", "SteeringComparisonRequest"),
    ("submit_async_strength_sweep", "SteeringStrengthSweepRequest"),
    ("submit_async_combined_steering", "CombinedSteeringRequest"),
])
async def test_each_submit_route_refuses_image_token(route_name, schema_name):
    from unittest.mock import MagicMock

    from fastapi import HTTPException

    from src.api.v1.endpoints import steering as routes
    from src.schemas import steering as schemas

    request = getattr(schemas, schema_name).model_construct(scope="image_token")
    db = MagicMock()
    with pytest.raises(HTTPException) as e:
        await getattr(routes, route_name)(request, MagicMock(), db=db)
    assert e.value.detail["code"] == "steering_scope_not_supported"
    assert not db.mock_calls, "the route touched the database before refusing"
