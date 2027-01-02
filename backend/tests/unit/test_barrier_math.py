"""070 FR-070.3/.4 (FTASKS 1.1): composition and the CBF hinge loss, against hand-computed numbers."""
from __future__ import annotations

import math

import pytest
import torch

from src.ml.barrier import cbf_hinge_loss, compose, composition_weights

# 3 tokens, K = 2. Token 0 safe, tokens 1 and 2 unsafe (concepts 0 and 1).
B_FIX = torch.tensor([[0.5, -0.2], [0.3, 0.1], [-0.4, 0.6]], dtype=torch.float64)
UNSAFE = torch.tensor([False, True, True])
CONCEPT = torch.tensor([0, 0, 1])
EPS, LAM, DELTA = 0.1, 2.0, 0.05


def _hand(mode: str) -> float:
    relu = lambda x: max(0.0, x)  # noqa: E731
    m = [[b - DELTA for b in row] for row in B_FIX.tolist()]
    safe = sum(relu(-x) for x in m[0])                         # token 0: relu(-0.45) + relu(0.25) = 0.25
    if mode == "joint":
        unsafe = relu(min(m[1]) + EPS) + relu(min(m[2]) + EPS)  # relu(0.15) + relu(-0.35) = 0.15
    else:
        unsafe = relu(m[1][0] + EPS) + relu(m[2][1] + EPS)       # relu(0.35) + relu(0.65) = 1.0
    return (safe + LAM * unsafe) / 3


@pytest.mark.parametrize("mode", ["joint", "independent"])
def test_loss_hand_fixture(mode):
    got = cbf_hinge_loss(B_FIX, UNSAFE, CONCEPT, eps=EPS, lam=LAM, delta=DELTA, mode=mode)
    expected = {"joint": (0.25 + 2 * 0.15) / 3, "independent": (0.25 + 2 * 1.0) / 3}[mode]
    assert _hand(mode) == pytest.approx(expected, abs=1e-12)
    assert float(got) == pytest.approx(expected, abs=1e-6)


def test_k1_modes_identical():
    gen = torch.Generator().manual_seed(1)
    b = torch.randn(50, 1, generator=gen, dtype=torch.float64)
    unsafe = torch.rand(50, generator=gen) > 0.5
    joint = cbf_hinge_loss(b, unsafe, None, eps=0.1, lam=5.0, delta=0.2, mode="joint")
    indep = cbf_hinge_loss(b, unsafe, None, eps=0.1, lam=5.0, delta=0.2, mode="independent")
    assert float(joint) == float(indep)
    assert float(joint) > 0


@pytest.mark.parametrize("k", [1, 2, 14])
def test_composed_nonnegative_implies_every_barrier_safe(k):
    gen = torch.Generator().manual_seed(k)
    delta = 0.3
    b = torch.randn(10_000, k, generator=gen, dtype=torch.float64) + 0.8
    B = compose(b, 100.0, delta)
    safe_points = B >= 0
    assert safe_points.any() and (~safe_points).any()
    assert bool(((b - delta) >= 0).all(dim=-1)[safe_points].all())
    # B is a lower bound of min_k (b_k − δ)
    assert bool((B <= (b - delta).min(dim=-1).values + 1e-12).all())


def test_kappa_1e4_does_not_overflow():
    b = torch.tensor([[-50.0, 3.0, 40.0], [10.0, 20.0, 30.0]], dtype=torch.float32)
    B = compose(b, 1e4, 0.0)
    assert torch.isfinite(B).all()
    assert float(B[0]) == pytest.approx(-50.0, abs=1e-3)
    assert float(B[1]) == pytest.approx(10.0, abs=1e-3)
    assert torch.isfinite(composition_weights(b, 1e4, 0.0)).all()


def test_k1_equals_b_minus_delta():
    b = torch.tensor([[0.7], [-1.25], [0.0]], dtype=torch.float64)
    assert torch.equal(compose(b, 100.0, 0.25), (b - 0.25).squeeze(-1))


def test_k1_is_exact_in_float32():
    """FR-070: "exactly", in the precision a head runs in, not only on values that survive the trip through κ."""
    b = torch.randn(4096, 1, generator=torch.Generator().manual_seed(0)) * 5
    assert torch.equal(compose(b, 100.0, 0.05), (b - 0.05)[:, 0])


def test_composition_weights_sum_to_one_and_favour_the_most_violated():
    b = torch.tensor([0.1, -0.3, 0.5], dtype=torch.float64)
    w = composition_weights(b, 10.0, 0.0)
    assert float(w.sum()) == pytest.approx(1.0, abs=1e-12)
    assert int(w.argmax()) == 1
    # w = ∂B/∂b by autograd
    x = b.clone().requires_grad_(True)
    (g,) = torch.autograd.grad(compose(x, 10.0, 0.0), x)
    assert torch.allclose(g, w, atol=1e-12)


def test_compose_closed_form():
    b = torch.tensor([0.2, -0.1], dtype=torch.float64)
    kappa, delta = 5.0, 0.05
    expected = -math.log(math.exp(-kappa * (0.2 - delta)) + math.exp(-kappa * (-0.1 - delta))) / kappa
    assert float(compose(b, kappa, delta)) == pytest.approx(expected, abs=1e-12)
