"""
Circuit validation math (Feature 017, IDL-34 — A.5/A.7 normative).

Pure functions: effect size, shuffled-non-edge null, sign-consistency gate,
survival/uplift, necessity/sufficiency. No GPU, no DB — the GPU services
(intervention/faithfulness) supply the measured Δ arrays and these decide
the verdicts, so every statistical rule is unit-pinned on synthetic inputs.

Rung semantics (feature 057 FR-057.15, method ``057.rung2``): an edge reaches
rung 2 (causally_validated) iff it has at least ``min_prompts`` prompts, |ES|
exceeds the shuffled-non-edge null percentile, AND its exact two-sided sign
test, Holm-adjusted over the edges of the run, is at most alpha; else it
records tested_and_failed (history, never a demotion — 018's ladder rule).
Manifests written before 057 carry no method and replay under the legacy rule
(``METHOD_LEGACY``: sign consistency ≥ ``sign_frac``, no minimum, no Holm).
"""

import math
from dataclasses import dataclass, replace
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

DEFAULT_NULL_PERCENTILE = 95.0
# Legacy rule only: at the legacy default of 8 prompts per edge this needs 7 of 8 to agree in sign (not "8 of 10").
DEFAULT_SIGN_FRAC = 0.8
MIN_NULL_SAMPLES = 10     # below this the null is underpowered → cannot validate
DEFAULT_MIN_PROMPTS = 8   # BRD-ENH-018 E10
DEFAULT_EDGE_ALPHA = 0.05  # BRD-ENH-018 E10; operator Q-OP-23 (2026-12-16)
CORRECTION = "holm"
METHOD_HOLM = "057.rung2"
METHOD_LEGACY = "legacy_sign_frac"
INSUFFICIENT_PROMPTS = "insufficient_prompts"


@dataclass
class EdgeVerdict:
    effect_size: float
    sign_consistency: float
    null_percentile_value: float
    passed: bool
    reason: str
    sign_p: Optional[float] = None
    entered: bool = False         # reached the sign test (counts in Holm's family)
    effect_passed: bool = False   # |ES| above the null percentile


def effect_size(delta_p: Sequence[float], sigma_d: float) -> float:
    """ES = mean_p(Δ_p) / σ_d — Δ_p is per-prompt (clean − intervened) a_d over
    clean-fire tokens; σ_d is the downstream feature's activation SD from the
    SAME capture store (never a fresh corpus — that silently rescales ES)."""
    dp = np.asarray(delta_p, dtype=np.float64)
    if len(dp) == 0 or sigma_d == 0:
        return 0.0
    return float(dp.mean() / sigma_d)


def sign_consistency(delta_p: Sequence[float]) -> float:
    """Fraction of prompts whose Δ agrees with the mean sign (a genuine causal
    edge pushes the same direction across prompts; noise doesn't)."""
    dp = np.asarray(delta_p, dtype=np.float64)
    if len(dp) == 0:
        return 0.0
    m = np.sign(dp.mean())
    if m == 0:
        return 0.0
    return float((np.sign(dp) == m).mean())


def sign_test_p(delta_p: Sequence[float]) -> float:
    """Exact two-sided sign test against zero; zero deltas are dropped."""
    pos = sum(1 for d in delta_p if d > 0)
    neg = sum(1 for d in delta_p if d < 0)
    n = pos + neg
    if n == 0:
        return 1.0
    k = max(pos, neg)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k, n + 1)) / 2 ** n)


def holm(pvalues: Sequence[float], alpha: float) -> List[bool]:
    """Holm's step-down: reject in ascending order while p ≤ alpha / (m − rank)."""
    pvalues = list(pvalues)
    order = sorted(range(len(pvalues)), key=pvalues.__getitem__)
    passed = [False] * len(pvalues)
    for rank, i in enumerate(order):
        if pvalues[i] > alpha / (len(pvalues) - rank):
            break
        passed[i] = True
    return passed


def prompts_required(k_edges: int, alpha: float, min_prompts: int) -> int:
    """The smallest n at which n agreeing prompts can pass Holm's first step over k edges: 2/2^n ≤ alpha/k."""
    return max(min_prompts, math.ceil(math.log2(2 * k_edges / alpha)))


def edge_verdict(delta_p: Sequence[float], sigma_d: float,
                 null_effect_sizes: Sequence[float], *,
                 percentile: float = DEFAULT_NULL_PERCENTILE,
                 sign_frac: float = DEFAULT_SIGN_FRAC,
                 method: str = METHOD_HOLM,
                 min_prompts: int = DEFAULT_MIN_PROMPTS,
                 alpha: float = DEFAULT_EDGE_ALPHA) -> EdgeVerdict:
    """One edge, before the run's correction. ``METHOD_HOLM``: n ≥ min_prompts, |ES| > null percentile and an
    unadjusted sign-test p ≤ alpha (``family_verdicts`` applies Holm over the run). ``METHOD_LEGACY``: |ES| > null
    percentile AND sign-consistent ≥ sign_frac."""
    if method == METHOD_LEGACY:
        return _legacy_verdict(delta_p, sigma_d, null_effect_sizes, percentile, sign_frac)
    es = effect_size(delta_p, sigma_d)
    sc = sign_consistency(delta_p)
    n = len(delta_p)
    if n < min_prompts:
        return EdgeVerdict(es, sc, 0.0, False, f"{INSUFFICIENT_PROMPTS} ({n} < {min_prompts} prompts)")
    null = np.asarray(null_effect_sizes, dtype=np.float64)
    if len(null) < MIN_NULL_SAMPLES:
        return EdgeVerdict(
            es, sc, 0.0, False,
            f"null underpowered ({len(null)} < {MIN_NULL_SAMPLES} samples) — "
            f"cannot validate this edge")
    thresh = float(np.percentile(np.abs(null), percentile))
    p = sign_test_p(delta_p)
    effect_ok = abs(es) > thresh
    if not effect_ok:
        return EdgeVerdict(es, sc, thresh, False,
                           f"|ES|={abs(es):.3f} ≤ null p{percentile}={thresh:.3f}", p, True, False)
    if p > alpha:
        return EdgeVerdict(es, sc, thresh, False, f"sign test p={p:.4f} > {alpha}", p, True, True)
    return EdgeVerdict(es, sc, thresh, True,
                       f"|ES|={abs(es):.3f} > null p{percentile}={thresh:.3f}, sign test p={p:.4f} ≤ {alpha}",
                       p, True, True)


def family_verdicts(verdicts: Sequence[EdgeVerdict], alpha: float) -> Tuple[List[EdgeVerdict], int]:
    """Holm over every edge that reached the sign test; returns (final verdicts, n_tests). An edge passes iff its
    effect gate passed and Holm rejects its sign-test null. No edge entered: nothing passes, n_tests 0 (T8)."""
    entered = [i for i, v in enumerate(verdicts) if v.entered]
    rejected = holm([verdicts[i].sign_p for i in entered], alpha)
    holm_ok = {i: r for i, r in zip(entered, rejected)}
    out = []
    for i, v in enumerate(verdicts):
        if not v.entered:
            out.append(replace(v, passed=False))
            continue
        ok = v.effect_passed and holm_ok[i]
        reason = v.reason
        if v.effect_passed and not holm_ok[i]:
            reason = f"sign test p={v.sign_p:.4f} not significant after holm over {len(entered)} edges (alpha {alpha})"
        out.append(replace(v, passed=ok, reason=reason))
    return out, len(entered)


def _legacy_verdict(delta_p, sigma_d, null_effect_sizes, percentile, sign_frac) -> EdgeVerdict:
    """The rule before 057 (kept so old manifests reproduce): |ES| > null percentile AND sign-consistent ≥
    sign_frac, no prompt minimum, no correction."""
    es = effect_size(delta_p, sigma_d)
    sc = sign_consistency(delta_p)
    null = np.asarray(null_effect_sizes, dtype=np.float64)
    # Missing OR underpowered null ⇒ CANNOT validate (R1 #1 / Q1): a missing
    # null used to give thresh=0.0, so any nonzero ES passed on ZERO evidence
    # — a false-positive rung-2 (the worst possible failure in front of AI
    # scientists). Too few null samples ⇒ an unreliable threshold that also
    # lets real edges pass too easily. An unvalidatable edge FAILS.
    if len(null) < MIN_NULL_SAMPLES:
        return EdgeVerdict(
            es, sc, 0.0, False,
            f"null underpowered ({len(null)} < {MIN_NULL_SAMPLES} samples) — "
            f"cannot validate this edge")
    thresh = float(np.percentile(np.abs(null), percentile))
    if abs(es) <= thresh:
        return EdgeVerdict(es, sc, thresh, False,
                           f"|ES|={abs(es):.3f} ≤ null p{percentile}={thresh:.3f}")
    if sc < sign_frac:
        return EdgeVerdict(es, sc, thresh, False,
                           f"sign-consistency {sc:.2f} < {sign_frac}")
    return EdgeVerdict(es, sc, thresh, True,
                       f"|ES|={abs(es):.3f} > null p{percentile}={thresh:.3f}, "
                       f"sign {sc:.2f} ≥ {sign_frac}")


def survival_rate(passed_flags: Sequence[bool]) -> Optional[float]:
    flags = list(passed_flags)
    return (sum(flags) / len(flags)) if flags else None


def uplift(attr_survival: Optional[float],
           coact_survival: Optional[float]) -> Optional[float]:
    """Survival-rate uplift = survival(attr order) − survival(coact order) at
    EQUAL K. None if either tier had nothing to test (016's whole point:
    does attribution re-ranking raise the ablation survival rate?)."""
    if attr_survival is None or coact_survival is None:
        return None
    return round(attr_survival - coact_survival, 4)


# ── faithfulness (A.7) ───────────────────────────────────────────────────

def necessity(b_clean: float, b_ablate_m: float, b_ablate_all: float) -> Optional[float]:
    """(B_clean − B_ablate_M) / (B_clean − B_ablate_all) — how much of the
    total ablatable behavior the circuit's members account for."""
    denom = b_clean - b_ablate_all
    # denom <= 0 (ablating everything didn't lower behavior) ⇒ the ratio
    # inverts sign / explodes — a nonsense "necessity = -3.2" (R1 #13). Not a
    # score: return None.
    if denom <= 0:
        return None
    return round((b_clean - b_ablate_m) / denom, 4)


def sufficiency(b_ablate_nonmembers: float, b_ablate_all: float,
                b_clean: float) -> Optional[float]:
    """(B_ablate_topk_nonmembers − B_ablate_all) / (B_clean − B_ablate_all) —
    how much behavior survives when ONLY non-members are ablated."""
    denom = b_clean - b_ablate_all
    if denom <= 0:  # sign-inversion guard (R1 #13)
        return None
    return round((b_ablate_nonmembers - b_ablate_all) / denom, 4)
