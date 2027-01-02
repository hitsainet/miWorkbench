"""Rung-2 family-wise false passes (feature 057 FR-057.15; T1, N7; FTID section 4).

1,000 simulated runs of K = 20 null edges (20,000 edges) through the real ``edge_verdict`` and ``family_verdicts``.
Edge and null deltas are the same noise; null features use the edge's prompt count (matched). With Holm at
alpha = 0.05 at most 5% of runs may hold any false rung 2 (the shipped rule gave 21%, findings T1).
Control (057 controls review, parent 7.0): remove Holm (family_verdicts keeps the unadjusted pass) -> red.
"""
from __future__ import annotations

import numpy as np

from src.services.circuit_validation_math import (
    DEFAULT_EDGE_ALPHA,
    DEFAULT_MIN_PROMPTS,
    edge_verdict,
    family_verdicts,
    prompts_required,
)

K = 20
RUNS = 1000
NULL_FEATURES = 20


def _run(rng, n, planted=None):
    verdicts = []
    for e in range(K):
        deltas = rng.standard_normal(n)
        if planted is not None and e == 0:
            deltas = planted
        null = rng.standard_normal((NULL_FEATURES, n)).mean(axis=1)
        verdicts.append(edge_verdict(deltas, 1.0, null))
    return family_verdicts(verdicts, DEFAULT_EDGE_ALPHA)


def test_family_wise_false_rung2_at_most_alpha():
    n = prompts_required(K, DEFAULT_EDGE_ALPHA, DEFAULT_MIN_PROMPTS)
    assert n == 10
    rng = np.random.default_rng(20261216)
    runs_with_a_false_pass = 0
    edges = 0
    for _ in range(RUNS):
        final, n_tests = _run(rng, n)
        edges += len(final)
        assert n_tests == K
        runs_with_a_false_pass += any(v.passed for v in final)
    assert edges == 20_000
    assert runs_with_a_false_pass / RUNS <= DEFAULT_EDGE_ALPHA, runs_with_a_false_pass


def test_planted_effect_passes_at_n10_k20():
    n = prompts_required(K, DEFAULT_EDGE_ALPHA, DEFAULT_MIN_PROMPTS)
    planted = np.array([1.2, 0.8, 1.5, 0.9, 1.1, 1.3, 0.7, 1.0, 1.4, 0.6])
    assert len(planted) == n
    final, n_tests = _run(np.random.default_rng(7), n, planted=planted)
    assert n_tests == K and final[0].passed, final[0].reason
