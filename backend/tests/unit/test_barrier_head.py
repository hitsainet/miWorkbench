"""070 FR-070.6 head half (FTASKS 1.3, 2.4): `BarrierHead` scores, gradients, tensors, size, and the published cases."""
from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from scripts.generate_barrier_cases import build_barrier_head
from src.ml import probe_architectures as arch
from src.ml.barrier import BarrierHead, compose, composition_weights
from src.ml.probe_monitor_model import standardise_with

CASES = Path(__file__).resolve().parents[3] / "docs" / "schemas" / "barrier-probe-cases.json"


def _head(**kw):
    kw.setdefault("k", 2)
    kw.setdefault("seed", 11)
    kw.setdefault("delta", 0.05)
    kw.setdefault("degenerate", 3)
    return build_barrier_head(**kw)


def _x(head, n=6, seed=5):
    gen = torch.Generator().manual_seed(seed)
    return head.mean + torch.randn(n, head.d_model, generator=gen, dtype=torch.float64) * 1.5


def _reference_b(head, x):
    """An independent forward per barrier: torch modules, LayerNorm after every hidden linear layer."""
    z = standardise_with(x, head.mean, head.std, head.eps)
    act = {"gelu": lambda t: F.gelu(t), "relu": torch.relu, "silu": F.silu,
           "gelu_tanh": lambda t: F.gelu(t, approximate="tanh")}
    out = []
    for barrier in head.barriers:
        a = z
        for i, (w, b) in enumerate(barrier.layers[:-1]):
            a = a @ w.T + b
            g, beta = barrier.norms[i]
            a = torch.nn.functional.layer_norm(a, (a.shape[-1],), g, beta, barrier.norm_eps)
            a = act[barrier.activation](a)
        w, b = barrier.layers[-1]
        out.append((a @ w.T + b).squeeze(-1))
    return torch.stack(out, dim=-1)


def test_token_scores_are_minus_composed():
    head = _head()
    x = _x(head)
    assert torch.allclose(head.token_scores(x), -compose(head.b_values(x), head.kappa, head.delta), atol=1e-7)
    assert torch.equal(head.token_scores(x), -head.composed(x))


def test_b_values_match_an_independent_reference_with_layernorm():
    head = _head(norm="layernorm")
    x = _x(head)
    assert torch.allclose(head.b_values(x), _reference_b(head, x), atol=1e-10)


def test_per_barrier_token_scores_are_delta_minus_b():
    head = _head()
    x = _x(head)
    assert torch.equal(head.per_barrier_token_scores(x), head.delta - head.b_values(x))


def test_composition_weights_sum_to_one():
    head = _head(k=3)
    w = head.weights(_x(head))
    assert torch.allclose(w.sum(-1), torch.ones(w.shape[0], dtype=w.dtype), atol=1e-12)
    assert torch.allclose(w, composition_weights(head.b_values(_x(head)), head.kappa, head.delta))


@pytest.mark.parametrize("norm", ["layernorm", "none"])
@pytest.mark.parametrize("k", [1, 2])
def test_grad_B_matches_finite_differences(norm, k):
    """Through the shared standardisation (1/std) in float64; channel 3 is degenerate (gradient 0)."""
    head = _head(k=k, norm=norm, kappa=20.0)
    x = _x(head, n=3)
    grad = head.grad_B(x)
    step = 1e-6
    fd = torch.zeros_like(x)
    for j in range(x.shape[-1]):
        e = torch.zeros_like(x)
        e[:, j] = step
        fd[:, j] = (head.composed(x + e) - head.composed(x - e)) / (2 * step)
    assert torch.allclose(grad, fd, atol=1e-7), (grad - fd).abs().max()
    assert torch.equal(grad[:, 3], torch.zeros(3, dtype=grad.dtype))
    # ∇B = Σ_k w_k ∇b_k
    assert torch.allclose(grad, (head.weights(x).unsqueeze(-1) * head.grad_b(x)).sum(-2), atol=1e-12)


def test_one_standardisation():
    """Every barrier reads ONE standardisation (mean/std on the head, None on each barrier)."""
    head = _head()
    assert all(b.mean is None and b.std is None for b in head.barriers)
    with pytest.raises(ValueError, match="standardises once"):
        dataclasses.replace(head, barriers=(dataclasses.replace(head.barriers[0], mean=head.mean, std=head.std),
                                            head.barriers[1]))
    # b_values equals each barrier applied to the head's own standardisation (and NOT to the raw activations).
    x = _x(head)
    z = standardise_with(x, head.mean, head.std, head.eps)
    expected = torch.stack([b.token_scores(z) for b in head.barriers], -1)
    assert torch.equal(head.b_values(x), expected)
    assert not torch.allclose(head.b_values(x), torch.stack([b.token_scores(x) for b in head.barriers], -1))


def test_tensors_round_trip_through_the_registry():
    head = _head(k=3, norm="layernorm")
    params = {**head.params_dict(), "per_barrier": {**head.params_dict()["per_barrier"]}}
    tensors = head.to_tensors()
    manifest = arch.tensor_manifest("barrier_mlp", params, head.d_model)
    assert list(tensors) == [t.name for t in manifest]
    assert [tuple(t.shape) for t in tensors.values()] == [t.shape for t in manifest]
    again = arch.head_from_tensors("barrier_mlp", params, tensors, layer=4)
    assert isinstance(again, BarrierHead) and again.layer == 4 and again.k == 3
    x = _x(head)
    assert torch.equal(again.token_scores(x), head.token_scores(x))
    extra = dict(tensors, stray=torch.zeros(1))
    with pytest.raises(ValueError, match="unexpected"):
        BarrierHead.from_tensors(params, extra)


def test_tensor_names():
    names = [t.name for t in arch.tensor_manifest("barrier_mlp", {"k": 2}, 16)]
    assert names[:2] == ["mean", "std"]
    assert names[2:4] == ["barrier.0.layers.0.weight", "barrier.0.layers.0.bias"]
    assert "barrier.1.layers.3.norm.bias" in names and "barrier.1.layers.4.norm.weight" not in names
    assert len(names) == 2 + 2 * 18


def test_paper_parameter_count():
    """The paper's Appendix C barrier: 5,910,017 numbers per head at d = 1536; 11,152,897 at d = 4096."""
    assert arch.parameter_count("barrier_mlp", {"k": 1}, 1536) == 5_910_017
    assert arch.parameter_count("barrier_mlp", {"k": 1}, 4096) == 11_152_897
    assert arch.parameter_count("barrier_mlp", {}, 4096) == 4 * 11_152_897
    assert arch.head_bytes("barrier_mlp", {"k": 1}, 4096) == 44_644_356
    assert arch.head_bytes("barrier_mlp", {}, 4096) == 178_479_120
    assert arch.head_bytes("barrier_mlp", {"k": 14}, 4096) == 624_595_000
    assert len(arch.tensor_manifest("barrier_mlp", {"k": 1}, 4096)) == 20
    assert len(arch.tensor_manifest("barrier_mlp", {}, 4096)) == 74
    # a built head agrees with the formula
    head = build_barrier_head(k=1, d=1536, widths=(2048, 1024, 512, 256), seed=1)
    assert head.parameter_count == 5_910_017


def _load_cases():
    return json.loads(CASES.read_text())["cases"]


def _case_head(case) -> BarrierHead:
    tensors = {k: torch.tensor(v, dtype=torch.float32) for k, v in case["tensors"].items()}
    return BarrierHead.from_tensors(case["params"], tensors)


@pytest.mark.parametrize("case", _load_cases(), ids=lambda c: c["name"])
def test_cases(case):
    """A consumer's view: float32 tensors from the file, computed in float64, within 1e-6."""
    head = _case_head(case)
    x = torch.tensor(case["activations"], dtype=torch.float64)
    e = case["expected"]
    head64 = dataclasses.replace(
        head,
        barriers=tuple(dataclasses.replace(b, layers=tuple((w.double(), bb.double()) for w, bb in b.layers),
                                           norms=tuple((g.double(), be.double()) for g, be in b.norms))
                       for b in head.barriers),
        mean=head.mean.double(), std=head.std.double())

    def close(got, want):
        assert torch.allclose(got, torch.tensor(want, dtype=torch.float64), atol=1e-6, rtol=0), (got, want)

    close(head64.b_values(x), e["b"])
    close(head64.composed(x), e["B"])
    close(head64.token_scores(x), e["token_scores"])
    close(head64.per_barrier_token_scores(x), e["per_barrier_token_scores"])
    close(head64.grad_B(x), e["grad_B"])
    row = float(head64.token_scores(x).max())
    assert row == pytest.approx(e["row_score"], abs=1e-6)
    assert (row > 0) == e["fires"]


def test_the_edge_rows_are_exact():
    by_name = {c["name"]: c for c in _load_cases()}
    zero, below = by_name["b-zero-exact"], by_name["b-next-float32-below-zero"]
    assert zero["expected"]["B"] == [0.0] and zero["expected"]["fires"] is False
    assert below["expected"]["B"][0] < 0 and below["expected"]["fires"] is True
    assert below["expected"]["B"][0] == float(torch.nextafter(torch.tensor(0.0), torch.tensor(-1.0)))
    assert {c["params"]["k"] for c in by_name.values()} >= {1, 2, 3, 14}
    assert {c["params"]["per_barrier"]["activation"] for c in by_name.values()} == set(arch.ACTIVATIONS)
    assert {c["params"]["per_barrier"]["norm"] for c in by_name.values()} == {"none", "layernorm"}
