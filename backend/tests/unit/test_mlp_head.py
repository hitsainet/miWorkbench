"""The MLP probe head (069 FR-069.5) and the shared MLP cases (FR-069.18)."""
from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from src.ml import probe_architectures as pa
from src.ml import probe_monitor_model as pmm
from src.ml.mlp_head import ACTIVATIONS, C1_ACTIVATIONS, MlpHead, activation_fn
from src.ml.probe_monitor_model import ProbeHead, combine

D64 = torch.float64
CASES = json.loads(
    (Path(__file__).resolve().parents[3] / "docs" / "schemas" / "mlp-probe-cases.json").read_text()
)["cases"]


def _t(values):
    return torch.tensor(values, dtype=D64)


def _two_layer_head(**kw):
    # d=2 -> hidden 2 (relu) -> 1
    return MlpHead(
        layers=((_t([[1.0, -1.0], [0.5, 2.0]]), _t([0.0, -1.0])), (_t([[2.0, -3.0]]), _t([0.5]))),
        activation="relu",
        mean=_t([1.0, 0.0]),
        std=_t([2.0, 1.0]),
        **kw,
    )


def _random_head(norm="none", activation="gelu", d=5, widths=(4, 3), seed=0, degenerate=None):
    g = torch.Generator().manual_seed(seed)
    dims = (d, *widths, 1)
    layers = tuple((torch.randn(dims[i + 1], dims[i], generator=g, dtype=D64),
                    torch.randn(dims[i + 1], generator=g, dtype=D64)) for i in range(len(dims) - 1))
    norms = ()
    if norm == "layernorm":
        norms = tuple((1 + 0.3 * torch.randn(w, generator=g, dtype=D64), 0.2 * torch.randn(w, generator=g, dtype=D64))
                      for w in widths)
    std = 0.5 + torch.rand(d, generator=g, dtype=D64)
    if degenerate is not None:
        std[degenerate] = 0.0
    return MlpHead(layers=layers, activation=activation, norms=norms, norm_eps=1e-2,
                   mean=torch.randn(d, generator=g, dtype=D64), std=std)


def test_aliases_are_the_registry_definitions():
    assert ACTIVATIONS is pa.ACTIVATIONS and C1_ACTIVATIONS is pa.C1_ACTIVATIONS
    with pytest.raises(ValueError):
        activation_fn("tanh")


def test_hand_written_two_layer_fixture():
    head = _two_layer_head()
    h = _t([[3.0, 1.0], [1.0, -1.0]])
    # token 0: z = (1, 1); pre = (0, 1.5); relu -> (0, 1.5); s = 0 - 4.5 + 0.5 = -4.0
    # token 1: z = (0, -1); pre = (1, -3); relu -> (1, 0);  s = 2 + 0.5 = 2.5
    assert torch.allclose(head.token_scores(h), _t([-4.0, 2.5]), atol=1e-6)
    assert torch.allclose(head.hidden(h, 0), _t([[0.0, 1.5], [1.0, 0.0]]), atol=1e-6)
    assert head.parameter_count == 4 + 2 + 2 + 1 and head.d_model == 2 and head.type == "mlp"


def test_shape_chain_is_checked():
    W, b = _t([[1.0, 2.0]]), _t([0.0])
    with pytest.raises(ValueError, match="width 1"):
        MlpHead(layers=((_t([[1.0, 2.0]] * 2), _t([0.0, 0.0])), (_t([[1.0, 1.0]] * 2), _t([0.0, 0.0]))), activation="relu")
    with pytest.raises(ValueError, match="chain"):
        MlpHead(layers=((_t([[1.0, 2.0]] * 3), _t([0.0] * 3)), (W, b)), activation="relu")
    with pytest.raises(ValueError, match="mean"):
        MlpHead(layers=((_t([[1.0, 2.0]] * 2), _t([0.0, 0.0])), (W, b)), activation="relu", mean=_t([0.0] * 3))
    with pytest.raises(ValueError, match="norms"):
        MlpHead(layers=((_t([[1.0, 2.0]] * 2), _t([0.0, 0.0])), (W, b)), activation="relu",
                norms=((_t([1.0, 1.0]), _t([0.0, 0.0])),) * 2)


def test_degenerate_channel_is_zeroed_like_linear():
    head = _random_head(degenerate=2)
    linear = ProbeHead(weight=torch.ones(5, dtype=D64), mean=head.mean, std=head.std)
    h = torch.randn(3, 5, dtype=D64, generator=torch.Generator().manual_seed(1))
    drifted = h.clone()
    drifted[:, 2] += 0.001          # a drift on a channel that never varied must change nothing
    assert torch.equal(head.token_scores(h), head.token_scores(drifted))
    assert torch.equal(linear.token_scores(h), linear.token_scores(drifted))
    assert torch.all(head.grad(h)[..., 2] == 0)


def test_training_and_scoring_standardise_identically():
    import src.ml.mlp_head as mlp_mod
    assert mlp_mod.standardise_with is pmm.standardise_with
    head = _random_head(degenerate=1)
    h = torch.randn(4, 5, dtype=D64)
    linear = ProbeHead(weight=torch.ones(5, dtype=D64), mean=head.mean, std=head.std)
    assert torch.equal(linear.standardise(h), pmm.standardise_with(h, head.mean, head.std, head.eps))


@pytest.mark.parametrize("norm", ["none", "layernorm"])
@pytest.mark.parametrize("activation", ACTIVATIONS)
def test_grad_matches_finite_differences(norm, activation):
    head = _random_head(norm=norm, activation=activation, degenerate=4)
    h = torch.randn(2, 3, 5, dtype=D64, generator=torch.Generator().manual_seed(7))
    grad = head.grad(h)
    assert grad.shape == h.shape and grad.dtype == D64
    step = 1e-6
    numeric = torch.zeros_like(h)
    for j in range(5):
        e = torch.zeros(5, dtype=D64)
        e[j] = step
        numeric[..., j] = (head.token_scores(h + e) - head.token_scores(h - e)) / (2 * step)
    assert torch.allclose(grad, numeric, atol=1e-4)
    assert not h.requires_grad


def test_layernorm_fixture_matches_reference():
    head = _random_head(norm="layernorm", activation="silu")
    h = torch.randn(4, 5, dtype=D64)
    z = pmm.standardise_with(h, head.mean, head.std, head.eps)
    out = z
    for i, (W, b) in enumerate(head.layers[:-1]):
        x = out @ W.T + b
        mu = x.mean(-1, keepdim=True)
        var = ((x - mu) ** 2).mean(-1, keepdim=True)
        gamma, beta = head.norms[i]
        out = F.silu(gamma * (x - mu) / torch.sqrt(var + head.norm_eps) + beta)
    W, b = head.layers[-1]
    assert torch.allclose(head.token_scores(h), (out @ W.T + b).squeeze(-1), atol=1e-10)


def test_gelu_is_the_exact_form():
    x = torch.linspace(-4, 4, 101, dtype=D64)
    assert torch.equal(activation_fn("gelu")(x), F.gelu(x, approximate="none"))
    manual = 0.5 * x * (1 + torch.erf(x / math.sqrt(2)))
    assert torch.allclose(activation_fn("gelu")(x), manual, atol=1e-12)
    assert torch.equal(activation_fn("gelu_tanh")(x), F.gelu(x, approximate="tanh"))
    assert not torch.allclose(activation_fn("gelu")(x), activation_fn("gelu_tanh")(x), atol=1e-5)


def test_batched_input_matches_rows():
    head = _random_head(norm="layernorm")
    h = torch.randn(3, 4, 5, dtype=D64)
    batched = head.token_scores(h)
    assert batched.shape == (3, 4)
    for i in range(3):
        assert torch.allclose(batched[i], head.token_scores(h[i]), atol=1e-12)


@pytest.mark.parametrize("norm", ["none", "layernorm"])
def test_tensor_round_trip_and_names(norm):
    head = _random_head(norm=norm, activation="gelu_tanh")
    tensors = head.to_tensors()
    manifest = pa.tensor_manifest("mlp", head.params_dict(), head.d_model)
    assert list(tensors) == [t.name for t in manifest]
    assert [tuple(v.shape) for v in tensors.values()] == [t.shape for t in manifest]
    assert head.parameter_count == pa.parameter_count("mlp", head.params_dict(), head.d_model)
    back = MlpHead.from_tensors(head.params_dict(), tensors, layer=7)
    h = torch.randn(2, 5, dtype=D64)
    assert torch.equal(back.token_scores(h), head.token_scores(h)) and back.layer == 7
    with pytest.raises(ValueError):
        MlpHead.from_tensors(head.params_dict(), {k: v for k, v in tensors.items() if k != "layers.0.bias"})


def test_linear_head_type_is_a_classvar():
    import dataclasses
    assert ProbeHead.type == "linear"
    assert "type" not in {f.name for f in dataclasses.fields(ProbeHead)}
    assert "type" not in {f.name for f in dataclasses.fields(MlpHead)}


def test_cases_cover_every_activation_norm_and_rule():
    combos = {(c["params"]["activation"], c["params"]["norm"], c["rule"]) for c in CASES}
    rules = pa.PROBE_ARCHITECTURES["mlp"].allowed_rules
    assert combos == {(a, n, r) for a in ACTIVATIONS for n in ("none", "layernorm") for r in rules}
    assert any("kink" in c for c in CASES)


@pytest.mark.parametrize("case", CASES, ids=[c["name"] for c in CASES])
def test_shared_cases(case):
    tensors = {k: _t(v) for k, v in case["tensors"].items()}
    head = MlpHead.from_tensors(case["params"], tensors)
    acts = _t(case["activations"])
    scores = head.token_scores(acts)
    expected = _t(case["expected_token_scores"])
    assert torch.allclose(scores, expected, rtol=1e-6, atol=1e-7), case["name"]
    row = combine(case["rule"], scores, **case["rule_params"])
    assert math.isclose(float(row), case["expected_row_score"], rel_tol=1e-6, abs_tol=1e-7)
    if "kink" in case:
        k = case["kink"]
        pre = head.hidden(acts, 0)  # post-relu; the unit sits just above 0
        assert 0 < float(pre[k["token"], k["unit"]]) < 1e-6


def test_mlp_head_is_never_vouched_for_the_packed_fast_path():
    # The packed scorer reproduces ProbeHead's arithmetic only; an MlpHead must take the slow path that calls its own
    # `token_scores` (which standardises with the shared `standardise_with`).
    from src.services.packed_scoring import vouched

    head = _random_head()
    for rule in ("mean", "max"):
        assert vouched(head, rule, head.d_model) is False
