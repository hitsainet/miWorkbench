"""057 FR-057.27 (T3): `paired_bootstrap_interval` is the one interval for paired comparisons; `auroc_group_bootstrap`
resamples groups (FTID section 7).

Mutation controls: `0xcc/reviews/057_implementation_controls_*.md` (phase 10).
"""
from __future__ import annotations

import numpy as np
import pytest

from src.services.paired_interval import (
    PAIRED_ALPHA, PAIRED_RESAMPLES, PAIRED_SEED, auroc_group_bootstrap, paired_bootstrap_interval)


def test_defaults_are_the_register_values():
    assert (PAIRED_RESAMPLES, PAIRED_ALPHA, PAIRED_SEED) == (2000, 0.05, 0)


def test_answer_shape_and_method():
    out = paired_bootstrap_interval([1, 1, 0, 1], [0, 1, 0, 0])
    assert set(out) == {"diff", "low", "high", "n", "n_groups", "resamples", "alpha", "seed", "method",
                        "excludes_zero"}
    assert out["method"] == "paired_percentile_bootstrap/1"
    assert out["diff"] == pytest.approx(0.5) and out["n"] == 4 and out["n_groups"] == 4
    assert out["low"] <= out["diff"] <= out["high"]


def test_same_seed_same_interval_other_seed_may_differ():
    rng = np.random.default_rng(3)
    a, b = rng.random(50), rng.random(50)
    assert paired_bootstrap_interval(a, b, seed=4) == paired_bootstrap_interval(a, b, seed=4)


def test_a_clear_win_excludes_zero_and_a_tie_does_not():
    assert paired_bootstrap_interval([1.0] * 40, [0.0] * 40)["excludes_zero"] is True
    tie = paired_bootstrap_interval([1, 0] * 20, [0, 1] * 20)
    assert tie["excludes_zero"] is False and tie["low"] < 0 < tie["high"]


def test_lower_is_better_reads_the_high_end():
    out = paired_bootstrap_interval([0.0] * 30, [1.0] * 30, higher_is_better=False)
    assert out["excludes_zero"] is True and out["high"] < 0


def test_quantiles_are_the_conservative_order_statistics():
    """low uses method='lower', high 'higher' (auroc_ci's index rule): recompute the draws and compare."""
    a = np.array([1, 0, 1, 1, 0, 1, 0, 1, 1, 1], dtype=float)
    b = np.array([0, 0, 1, 0, 0, 1, 1, 0, 1, 0], dtype=float)
    out = paired_bootstrap_interval(a, b, resamples=500, seed=9)
    rng = np.random.default_rng(9)
    means = (a - b)[rng.integers(0, 10, size=(500, 10))].mean(axis=1)
    assert out["low"] == float(np.quantile(means, 0.025, method="lower"))
    assert out["high"] == float(np.quantile(means, 0.975, method="higher"))


def test_groups_resample_whole_groups():
    """Two groups of items that move together: the group interval is the two-point bootstrap of the group means."""
    claim = [1, 1, 1, 0, 0, 0]
    control = [0, 0, 0, 0, 0, 0]
    out = paired_bootstrap_interval(claim, control, groups=["g1"] * 3 + ["g2"] * 3)
    assert out["n_groups"] == 2 and out["n"] == 6
    assert out["low"] == 0.0 and out["high"] == 1.0 and out["excludes_zero"] is False


def test_refuses_unpaired_input():
    with pytest.raises(ValueError):
        paired_bootstrap_interval([1, 0], [1])
    with pytest.raises(ValueError):
        paired_bootstrap_interval([], [])


def test_auroc_group_bootstrap_counts_skipped_single_class_draws():
    scores = [0.9, 0.8, 0.2, 0.1]
    labels = [1, 1, 0, 0]
    out = auroc_group_bootstrap(scores, labels, ["p", "p", "n", "n"], resamples=200)
    assert out["method"] == "auroc_group_bootstrap" and out["groups"] == 2
    assert out["skipped"] > 0 and out["low"] == out["high"] == 1.0
    assert set(out) == {"low", "high", "resamples", "skipped", "groups", "alpha", "seed", "method"}
