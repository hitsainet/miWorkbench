"""070 FR-070.7 (FTASKS 2.1, 2.4): the steering rule `mi.barrier-steer/1` and its published cases."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from scripts.generate_barrier_cases import build_barrier_head
from src.ml.barrier import BarrierHead
from src.ml.barrier_steer import MERGE_RULES, STEER_RULE, steer_step

CASES = Path(__file__).resolve().parents[3] / "docs" / "schemas" / "barrier-steer-cases.json"


def _points(head, seed, n, want_violated, scale=1.5):
    """n seeded float32 points with B < −0.01 (violated) or B > 0.01 (safe); bounded search."""
    gen = torch.Generator().manual_seed(seed)
    found = []
    for _ in range(5000):
        x = (head.mean + torch.randn(head.d_model, generator=gen, dtype=torch.float64) * scale).float()
        B = float(head.composed(x.double()))
        if (B < -0.01) if want_violated else (B > 0.01):
            found.append(x)
            if len(found) == n:
                return found
    raise AssertionError("fixture search exhausted")


def _balanced(k, seed, **kw):
    """A head whose B is negative on about half of the seeded points (the last biases shifted by B's median)."""
    head = build_barrier_head(k=k, seed=seed, **kw)
    gen = torch.Generator().manual_seed(seed)
    B = head.composed(head.mean + torch.randn(400, head.d_model, generator=gen, dtype=torch.float64) * 1.5)
    return build_barrier_head(k=k, seed=seed, offset=-float(B.median()), **kw)


def _violated(head, seed, n=1):
    return _points(head, seed, n, True)


def test_rule_name():
    assert STEER_RULE == "mi.barrier-steer/1"
    assert MERGE_RULES == ("lse", "top2", "qp")


@pytest.mark.parametrize("rule", MERGE_RULES)
def test_unviolated_token_is_identical(rule):
    head = build_barrier_head(k=2, seed=3, offset=2.0)
    (h,) = _points(head, 9, 1, False)
    out, record = steer_step(h + 1, h, head, 0.5, rule)
    assert out is h
    assert not record.violated and not record.steered and record.B_new is None
    batch = torch.stack([h, h])
    out, records = steer_step(batch, batch, head, 0.5, rule)
    assert out is batch and len(records) == 2


@pytest.mark.parametrize("rule", MERGE_RULES)
@pytest.mark.parametrize("k", [1, 2, 3])
def test_constraint_holds_after_step(rule, k):
    """lse: ∇Bᵀu* + αB ≥ −1e-6; top2/qp: every constraint they enforce, g_kᵀu* + α(b_k − δ) ≥ −1e-6."""
    head = _balanced(k, 20 + k, delta=0.05)
    head64 = head
    alpha = 0.5
    for seed, h_t in enumerate(_violated(head, 100 + k, n=4)):
        gen = torch.Generator().manual_seed(seed)
        h_prev = h_t + 0.3 * torch.randn(head.d_model, generator=gen).float()
        out, record = steer_step(h_prev, h_t, head, alpha, rule)
        x = h_t.double()
        u = out.double() - h_prev.double()
        if rule == "lse":
            g = head64.grad_B(x)
            assert float(g @ u) + alpha * record.B_t >= -1e-6
        else:
            G = head64.grad_b(x)
            m = head64.b_values(x) - head64.delta
            idx = range(k) if rule == "qp" else sorted(range(k), key=lambda j: (float(m[j]), j))[:2]
            for j in idx:
                assert float(G[j] @ u) + alpha * float(m[j]) >= -1e-6, (rule, j)


def test_degenerate_gradient_counted():
    import dataclasses

    head = build_barrier_head(k=1, seed=4)
    b = head.barriers[0]
    w, _ = b.layers[-1]
    b = dataclasses.replace(b, layers=(*b.layers[:-1], (torch.zeros_like(w), torch.tensor([-0.5], dtype=w.dtype))))
    head = dataclasses.replace(head, barriers=(b,))
    h = head.mean.float()
    for rule in MERGE_RULES:
        out, record = steer_step(h, h, head, 0.5, rule)
        assert out is h
        assert record.violated and record.degenerate_gradient and not record.steered


def test_top2_k1_equals_lse():
    head = build_barrier_head(k=1, seed=31, offset=0.05)
    for h_t in _violated(head, 7, n=3):
        h_prev = h_t + 0.2
        a, ra = steer_step(h_prev, h_t, head, 0.4, "lse")
        b, rb = steer_step(h_prev, h_t, head, 0.4, "top2")
        assert torch.allclose(a, b, atol=1e-7)
        assert ra.lambda_ == pytest.approx(rb.lambda_)


def test_qp_matches_top2_when_k2():
    head = build_barrier_head(k=2, seed=41, offset=-0.05)
    for h_t in _violated(head, 8, n=5):
        a, ra = steer_step(h_t, h_t, head, 1.0, "top2")
        b, rb = steer_step(h_t, h_t, head, 1.0, "qp")
        assert torch.allclose(a, b, atol=1e-6)
        assert ra.active_set == rb.active_set
        assert rb.qp_converged


def test_qp_returns_a_multiplier_to_zero_when_another_barriers_correction_satisfies_it():
    """Review round 2 (070 FTASKS 4.1): the QP's projection λ_k ≥ 0 (`max(0.0, …)`) survived mutation, because no
    fixture above, nor any qp case of `barrier-steer-cases.json`, has a barrier whose multiplier must come back to 0.
    Here barrier 0 is corrected first (u_x ≥ 1), then barrier 1's correction (2u_x + u_y ≥ 5) over-satisfies it: the
    QP solution keeps only barrier 1 active, u = (2, 1), as `top2` finds in closed form. Without the projection λ_0
    goes negative (−0.2), the solve still reports convergence, and u = (1.96, 1.08) is not the least change."""
    from src.ml import barrier_steer

    G = torch.tensor([[1.0, 0.0], [2.0, 1.0]], dtype=torch.float64)
    margins = torch.tensor([-1.0, -5.0], dtype=torch.float64)
    v = torch.zeros(2, dtype=torch.float64)
    u, lam, active, degenerate, _sweeps, converged = barrier_steer._qp(G, margins, v, 1.0)
    assert converged and not degenerate
    assert min(lam) >= 0.0 and lam[0] == 0.0 and active == [1], lam
    assert torch.allclose(u, torch.tensor([2.0, 1.0], dtype=torch.float64), atol=1e-9), u
    u2, lam2, active2, _ = barrier_steer._top2(G, margins, v, 1.0)
    assert torch.allclose(u, u2, atol=1e-9) and active == active2


def test_batched_form_matches_rows_and_never_writes_in_place():
    head = build_barrier_head(k=2, seed=51, offset=0.05)
    violated = _violated(head, 9, n=2)
    (safe,) = _points(head, 2, 1, False)
    batch = torch.stack([violated[0], safe, violated[1]])
    before = batch.clone()
    out, records = steer_step(batch, batch, head, 0.5, "lse")
    assert torch.equal(batch, before) and out is not batch
    assert [r.steered for r in records] == [True, False, True]
    assert torch.equal(out[1], batch[1])
    for row in (0, 2):
        single, _ = steer_step(batch[row], batch[row], head, 0.5, "lse")
        assert torch.equal(out[row], single)


def test_one_cast_back_to_the_input_dtype():
    head = build_barrier_head(k=2, seed=61, offset=0.05)
    (h,) = _violated(head, 10)
    out, record = steer_step(h.to(torch.bfloat16), h.to(torch.bfloat16), head, 0.5, "lse")
    assert out.dtype == torch.bfloat16
    assert record.steered


def _cases():
    return json.loads(CASES.read_text())["cases"]


@pytest.mark.parametrize("case", _cases(), ids=lambda c: c["name"])
def test_cases_file_reproduces(case):
    tensors = {k: torch.tensor(v, dtype=torch.float32) for k, v in case["tensors"].items()}
    head = BarrierHead.from_tensors(case["params"], tensors)
    h_prev = torch.tensor(case["h_prev"], dtype=torch.float32)
    h_t = torch.tensor(case["h_t"], dtype=torch.float32)
    out, record = steer_step(h_prev, h_t, head, case["alpha"], case["merge_rule"])
    e = case["expected"]
    assert torch.allclose(out, torch.tensor(e["h_new"], dtype=torch.float32), atol=1e-6, rtol=0)
    assert record.steered == e["steered"] and record.violated == e["violated"]
    assert record.degenerate_gradient == e["degenerate_gradient"]
    assert record.active_set == e["active_set"]
    assert record.B_t == pytest.approx(e["B_t"], abs=1e-6)
    assert record.lambda_ == pytest.approx(e["lambda"], abs=1e-6, rel=1e-6)
    if e["B_new"] is None:
        assert record.B_new is None
        assert out is h_t
    else:
        assert record.B_new == pytest.approx(e["B_new"], abs=1e-6)


def test_the_file_covers_what_the_spec_names():
    cases = _cases()
    names = {c["name"] for c in cases}
    assert {"unviolated-identity", "violated-already-recovering", "qp-several-sweeps", "b-zero-exact-identity",
            "unviolated-below-delta"} <= names
    below = next(c for c in cases if c["name"] == "unviolated-below-delta")
    assert 0 < below["expected"]["B_t"] < below["params"]["delta"] and not below["expected"]["violated"]
    zero = next(c for c in cases if c["name"] == "b-zero-exact-identity")
    assert zero["expected"]["B_t"] == 0.0 and not zero["expected"]["violated"]
    assert {c["K"] for c in cases} >= {1, 2, 3}
    assert {c["merge_rule"] for c in cases} == set(MERGE_RULES)
    assert {c["norm"] for c in cases} == {"none", "layernorm"}
    recovering = next(c for c in cases if c["name"] == "violated-already-recovering")
    assert recovering["expected"]["violated"] and not recovering["expected"]["steered"]
    assert any(c["h_prev"] == c["h_t"] and c["expected"]["steered"] for c in cases)
    assert any(c["expected"]["degenerate_gradient"] for c in cases)
    assert next(c for c in cases if c["name"] == "qp-several-sweeps")["expected"]["qp_sweeps"] >= 3


def test_float64_cache_holds_one_head_and_a_second_evicts_the_first():
    """The float64 copy is cached for the last head only: a paper-shaped head is ~360 MB in float64, so a
    multi-entry cache held gigabytes in a long-lived process (integration fix, 2026-12-28)."""
    import weakref

    from src.ml import barrier_steer

    first, second = build_barrier_head(k=2, seed=3), build_barrier_head(k=2, seed=4)
    a64 = barrier_steer._float64(first)
    assert barrier_steer._float64(first) is a64, "the same head reuses its copy"
    gone = weakref.ref(a64)
    b64 = barrier_steer._float64(second)
    assert len(barrier_steer._HEAD64) == 1
    assert [entry[0] for entry in barrier_steer._HEAD64.values()] == [second]
    del a64
    import gc

    gc.collect()
    assert gone() is None, "the first head's float64 copy is still held"
    assert barrier_steer._float64(second) is b64
    assert barrier_steer._float64(first) is not b64, "identity: another head never gets this copy"
