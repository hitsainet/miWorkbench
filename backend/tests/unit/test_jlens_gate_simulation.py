"""057 FR-057.27 (T3): the acceptance gate passes on the lower bound of the paired interval, not on `lens > logit`.

A 2,000-draw simulation through the real code (`jlens_pass_at_k.figures` and `gate_block`): two equal lenses on the
93-item multihop set used to pass 45-47% of the time on noise alone; now at most 5%. A lens 3 points worse passes at
most 1%.

Mutation control (FR NC): restore `lens > logit` in `gate_passes`/`gate_block`; the equal-lens simulation fails.
"""
from __future__ import annotations

import numpy as np

from src.services import jlens_pass_at_k as pk

N_ITEMS = 93
DRAWS = 2000


def _ranks(hits):
    return [[1] if h else [1000] for h in hits]


def _pass_rate(p_lens: float, p_logit: float, seed: int) -> float:
    rng = np.random.default_rng(seed)
    passed = 0
    for _ in range(DRAWS):
        lens = rng.random(N_ITEMS) < p_lens
        logit = rng.random(N_ITEMS) < p_logit
        multihop = {"jlens": pk.figures(_ranks(lens)), "logit": pk.figures(_ranks(logit))}
        passed += bool(pk.gate_block(multihop, [0, 1])["passed"])
    return passed / DRAWS


def test_equal_lenses_pass_at_most_5_percent():
    assert _pass_rate(0.5, 0.5, seed=11) <= 0.05


def test_a_lens_3_points_worse_passes_at_most_1_percent():
    assert _pass_rate(0.47, 0.5, seed=12) <= 0.01


def test_a_clearly_better_lens_still_passes():
    assert _pass_rate(0.8, 0.4, seed=13) >= 0.95


def test_the_record_stores_the_interval_method_and_rule():
    lens, logit = _ranks([True] * 80 + [False] * 13), _ranks([True] * 30 + [False] * 63)
    block = pk.gate_block({"jlens": pk.figures(lens), "logit": pk.figures(logit)}, [0, 1])
    interval = block["interval"]
    assert interval["method"] == "paired_percentile_bootstrap/1" and interval["n"] == N_ITEMS
    assert (interval["resamples"], interval["alpha"], interval["seed"]) == (2000, 0.05, 0)
    assert block["passed"] is interval["excludes_zero"] is True
    assert "lower bound" in block["rule"] and "95% paired percentile bootstrap" in block["rule"]
    assert block["rule"] == pk.GATE_RULE
