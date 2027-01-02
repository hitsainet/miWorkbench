"""The barrier steering rule `mi.barrier-steer/1` (070 FR-070.7; FTDD §7, D070-17).

At a steered position t (the last prompt position, then each generated one), with h_prev the value written at the
previous steered position (h_t itself at the first step, so v = 0: Algorithm 1's h_{−1} ← h_0):

    B_t = B(h_t).  If B_t ≥ 0: return h_t — THE SAME OBJECT, no arithmetic (bit-identical; the hook writes nothing).
    v = h_t − h_prev
    lse:  g = ∇B(h_t); c = gᵀv + α·B_t; c ≥ 0 → no change (already recovering); ‖g‖² < 1e-12 → no change, counted
          as a degenerate gradient; else h_new = h_t − (c/‖g‖²)·g   (v projected onto {u : gᵀu + αB_t ≥ 0})
    top2: the two barriers with the smallest b_k − δ; min ‖u − v‖² s.t. g_kᵀu + α(b_k − δ) ≥ 0 for both, by active set
          in the fixed order none, {i}, {j}, {i, j}; the feasible candidate nearest v wins, ties to the earlier.
    qp:   all K constraints; Hildreth's dual coordinate ascent from λ = 0, index order, ≤ QP_MAX_SWEEPS; stops when
          feasible AND complementary (λ_k > 0 ⇒ |residual_k| ≤ QP_TOL), so the answer is the projection.
    h_new = h_prev + u*.

Everything inside runs in float64 and is cast back to the activation dtype ONCE. Pinned for miServer 056 by
`docs/schemas/barrier-steer-cases.json` (`backend/scripts/generate_barrier_cases.py`).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Union

import torch

from .barrier import BarrierHead

__all__ = [
    "DEGENERATE_EPS",
    "MERGE_RULES",
    "QP_MAX_SWEEPS",
    "QP_TOL",
    "STEER_RULE",
    "StepRecord",
    "steer_step",
]

STEER_RULE = "mi.barrier-steer/1"
MERGE_RULES: Tuple[str, ...] = ("lse", "top2", "qp")
DEGENERATE_EPS = 1e-12
QP_MAX_SWEEPS = 200
QP_TOL = 1e-7
#: Feasibility slack for top2's candidates (float64 rounding of an exactly active constraint).
_FEASIBLE_TOL = 1e-9


@dataclass
class StepRecord:
    """What one steered position did (one per row in the batched form). `lambda_` and `active_set` are what miServer
    056 records in its ledger: for `lse` the one multiplier of B's constraint and `["B"]` when it projected; for
    `top2`/`qp` a multiplier PER BARRIER (length K, zero for a barrier not used) and the ascending indices of the
    barriers with a positive multiplier. Empty when the gradient was degenerate."""

    violated: bool
    steered: bool
    degenerate_gradient: bool
    qp_sweeps: int
    B_t: float
    B_new: Optional[float]
    lambda_: List[float] = field(default_factory=list)
    active_set: List[Union[int, str]] = field(default_factory=list)
    qp_converged: bool = True


_HEAD64: Dict[int, Tuple[BarrierHead, BarrierHead]] = {}


def _float64(head: BarrierHead) -> BarrierHead:
    """The head with every tensor in float64, cached for the LAST head only.

    One entry, not many: a paper-shaped head (K=4, d=4096) is ~360 MB in float64, so a multi-entry cache in a
    long-lived build or worker process held gigabytes. The entry keeps a strong reference to the head it was made
    from and is checked by identity, so a recycled `id()` never returns another head's copy."""
    hit = _HEAD64.get(id(head))
    if hit is not None and hit[0] is head:
        return hit[1]
    import dataclasses

    def cast(t: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
        return None if t is None else t.detach().to(torch.float64)

    barriers = tuple(
        dataclasses.replace(
            b,
            layers=tuple((cast(w), cast(bb)) for w, bb in b.layers),
            norms=tuple((cast(g), cast(be)) for g, be in b.norms),
        )
        for b in head.barriers
    )
    head64 = dataclasses.replace(head, barriers=barriers, mean=cast(head.mean), std=cast(head.std))
    _HEAD64.clear()
    _HEAD64[id(head)] = (head, head64)
    return head64


def _lse(g: torch.Tensor, B_t: float, v: torch.Tensor, alpha: float):
    """One constraint gᵀu + αB_t ≥ 0. Returns (u or None for no change, λ list, active set, degenerate)."""
    c = float(g @ v) + alpha * B_t
    if c >= 0:
        return None, [0.0], [], False
    gg = float(g @ g)
    if gg < DEGENERATE_EPS:
        return None, [], [], True
    lam = -c / gg
    return v + lam * g, [lam], ["B"], False


def _top2(G: torch.Tensor, margins: torch.Tensor, v: torch.Tensor, alpha: float):
    """The two most-violated barriers (smallest b_k − δ; stable order, ties to the lower index)."""
    K = margins.shape[0]
    order = sorted(range(K), key=lambda k: (float(margins[k]), k))
    chosen = order[:2]
    if len(chosen) == 1:
        (i,) = chosen
        u, lam, active, degenerate = _lse(G[i], float(margins[i]), v, alpha)
        return u, lam, ([i] if active else []), degenerate

    def per_barrier(pairs: Dict[int, float]) -> List[float]:
        return [float(pairs.get(k, 0.0)) for k in range(K)]
    i, j = chosen
    gi, gj = G[i], G[j]
    beta = torch.stack([margins[i], margins[j]])
    Gs = torch.stack([gi, gj])

    def feasible(u: torch.Tensor) -> bool:
        return bool(((Gs @ u) + alpha * beta >= -_FEASIBLE_TOL).all())

    rhs = -(Gs @ v + alpha * beta)
    candidates = []   # (distance², u, λ, active) in the fixed order
    if feasible(v):
        return None, per_barrier({}), [], False
    nii, njj = float(gi @ gi), float(gj @ gj)
    for k, gk, nkk, r in ((i, gi, nii, rhs[0]), (j, gj, njj, rhs[1])):
        if nkk < DEGENERATE_EPS:
            continue
        lam = float(r) / nkk
        if lam < 0:
            continue
        u = v + lam * gk
        if feasible(u):
            candidates.append((float((u - v) @ (u - v)), u, per_barrier({k: lam}), [k]))
    gram = Gs @ Gs.T
    det = float(torch.linalg.det(gram))
    if det > 1e-12 * nii * njj and nii >= DEGENERATE_EPS and njj >= DEGENERATE_EPS:
        lam2 = torch.linalg.solve(gram, rhs)
        if bool((lam2 >= 0).all()):
            u = v + Gs.T @ lam2
            if feasible(u):
                candidates.append((float((u - v) @ (u - v)), u, per_barrier({i: float(lam2[0]), j: float(lam2[1])}),
                                   sorted((i, j))))
    if not candidates:
        return None, [], [], True
    best = candidates[0]
    for cand in candidates[1:]:
        if cand[0] < best[0]:
            best = cand
    return best[1], best[2], best[3], False


def _qp(G: torch.Tensor, margins: torch.Tensor, v: torch.Tensor, alpha: float):
    """Hildreth's dual coordinate ascent over all K constraints g_kᵀu + α(b_k − δ) ≥ 0, from λ = 0, index order.
    A constraint whose multiplier is 0 and whose residual is ≥ −QP_TOL is skipped (inactive within the tolerance).
    Returns (u or None, λ, active set, degenerate, sweeps, converged)."""
    K = G.shape[0]
    norms = (G * G).sum(dim=-1)
    usable = [k for k in range(K) if float(norms[k]) >= DEGENERATE_EPS]
    offset = alpha * margins

    def violation(u: torch.Tensor) -> float:
        return float(torch.clamp(-(G @ u + offset), min=0.0)[usable].max()) if usable else 0.0

    def kkt_gap(u: torch.Tensor) -> float:
        """Primal feasibility AND complementary slackness: a constraint with λ_k > 0 must be active (residual ≈ 0).
        Feasibility alone would stop on an over-satisfied constraint whose multiplier is still too large."""
        residual = G @ u + offset
        gap = 0.0
        for k in usable:
            r = float(residual[k])
            gap = max(gap, -r, abs(r) if float(lam[k]) > 0.0 else 0.0)
        return gap

    u = v.clone()
    lam = torch.zeros(K, dtype=torch.float64)
    if not usable:
        return None, [], [], True, 0, True
    if violation(u) <= QP_TOL:
        return None, [0.0] * K, [], False, 0, True
    sweeps, converged = 0, False
    while sweeps < QP_MAX_SWEEPS:
        sweeps += 1
        for k in usable:
            r = float(G[k] @ u) + float(offset[k])
            if float(lam[k]) == 0.0 and r >= -QP_TOL:
                continue   # inactive and satisfied within the tolerance: no rounding-sized multiplier
            new = max(0.0, float(lam[k]) - r / float(norms[k]))
            step = new - float(lam[k])
            if step != 0.0:
                u = u + step * G[k]
                lam[k] = new
        if kkt_gap(u) <= QP_TOL:
            converged = True
            break
    active = [k for k in range(K) if float(lam[k]) > 0.0]
    return u, [float(x) for x in lam], active, False, sweeps, converged


def _one(h_prev: torch.Tensor, h_t: torch.Tensor, head64: BarrierHead, alpha: float, merge_rule: str
         ) -> Tuple[Optional[torch.Tensor], StepRecord]:
    """One position; returns (h_new in float64, or None for "write nothing"), record."""
    x = h_t.detach().to(torch.float64)
    B_t = float(head64.composed(x))
    if B_t >= 0:
        return None, StepRecord(False, False, False, 0, B_t, None)
    v = x - h_prev.detach().to(torch.float64)
    sweeps, converged = 0, True
    if merge_rule == "lse":
        u, lam, active, degenerate = _lse(head64.grad_B(x), B_t, v, alpha)
    else:
        G = head64.grad_b(x)
        margins = head64.b_values(x).detach() - head64.delta
        if merge_rule == "top2":
            u, lam, active, degenerate = _top2(G, margins, v, alpha)
        else:
            u, lam, active, degenerate, sweeps, converged = _qp(G, margins, v, alpha)
    if u is None:
        return None, StepRecord(True, False, degenerate, sweeps, B_t, None, lam, active, converged)
    h_new = h_prev.detach().to(torch.float64) + u
    B_new = float(head64.composed(h_new))
    return h_new, StepRecord(True, True, False, sweeps, B_t, B_new, lam, active, converged)


def steer_step(h_prev: torch.Tensor, h_t: torch.Tensor, head: BarrierHead, alpha: float, merge_rule: str
               ) -> Tuple[torch.Tensor, Union[StepRecord, List[StepRecord]]]:
    """Apply `mi.barrier-steer/1` at one position `(d,)` (→ one record) or a batch `(n, d)` (→ one record per row).

    An unviolated position (and a violated one needing no change) is returned AS THE INPUT OBJECT for `(d,)`; the
    batched form returns `h_t` itself when no row changed, else a NEW tensor (never written in place).
    """
    if merge_rule not in MERGE_RULES:
        raise ValueError(f"merge_rule must be one of {MERGE_RULES}, got {merge_rule!r}")
    if not 0 < alpha <= 1:
        raise ValueError(f"alpha must be in (0, 1], got {alpha}")
    if h_t.shape != h_prev.shape:
        raise ValueError(f"h_prev {tuple(h_prev.shape)} and h_t {tuple(h_t.shape)} differ in shape")
    head64 = _float64(head)
    dtype = h_t.dtype
    if h_t.ndim == 1:
        new, record = _one(h_prev, h_t, head64, alpha, merge_rule)
        if new is None:
            return h_t, record
        return new.to(dtype), record
    if h_t.ndim != 2:
        raise ValueError(f"h_t must be (d,) or (n, d), got {tuple(h_t.shape)}")
    records: List[StepRecord] = []
    rows: Dict[int, torch.Tensor] = {}
    for r in range(h_t.shape[0]):
        new, record = _one(h_prev[r], h_t[r], head64, alpha, merge_rule)
        records.append(record)
        if new is not None:
            rows[r] = new
    if not rows:
        return h_t, records
    out = h_t.clone()
    for r, new in rows.items():
        out[r] = new.to(dtype)
    return out, records
