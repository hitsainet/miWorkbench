"""The one interval for paired comparisons, and AUROC's group bootstrap (feature 057, FTID section 7; FR-057.27).

`paired_bootstrap_interval` is a percentile bootstrap of mean(claim − control) over paired items, or over groups of
items when `groups` is given. It replaces "claim > control" point comparisons: with 93 items, two equal lenses are
"strictly better" about half the time on noise alone (finding T3, 45-47% in simulation). A claim now holds only when
the interval excludes zero in the claimed direction.

`auroc_group_bootstrap` resamples GROUPS with replacement, so rows that share a group (a pair, a template, a source
document) never land on both sides of a draw independently; the row bootstrap (`probe_monitor_metrics.auroc_ci`)
treats them as independent and is too narrow when they are not (X38).

Quantiles use `numpy.quantile(..., method="lower")` for the low end and `"higher"` for the high end: conservative,
matching `auroc_ci`'s index rule.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

import numpy as np

#: 057 FTDD section 9 defaults; 068 reuses them.
PAIRED_RESAMPLES = 2000
PAIRED_ALPHA = 0.05
PAIRED_SEED = 0

PAIRED_METHOD = "paired_percentile_bootstrap/1"
AUROC_GROUP_METHOD = "auroc_group_bootstrap"


def _check_alpha(alpha: float, resamples: int) -> None:
    if not 0.0 < float(alpha) < 1.0:
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    if int(resamples) < 1:
        raise ValueError("resamples must be at least 1")


def paired_bootstrap_interval(claim: Sequence[float], control: Sequence[float], *,
                              groups: Optional[Sequence[str]] = None, resamples: int = PAIRED_RESAMPLES,
                              alpha: float = PAIRED_ALPHA, seed: int = PAIRED_SEED,
                              higher_is_better: bool = True) -> Dict[str, Any]:
    """Percentile bootstrap of mean(claim − control) over paired items (or over groups of items when given).

    Returns {diff, low, high, n, n_groups, resamples, alpha, seed, method: "paired_percentile_bootstrap/1",
    excludes_zero}. excludes_zero = low > 0 when higher_is_better else high < 0."""
    _check_alpha(alpha, resamples)
    a = np.asarray(claim, dtype=np.float64)
    b = np.asarray(control, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 1:
        raise ValueError(f"claim and control must be paired 1-D sequences of one length, got {a.shape} and {b.shape}")
    n = int(a.shape[0])
    if n == 0:
        raise ValueError("a paired interval needs at least one item")
    d = a - b
    rng = np.random.default_rng(seed)
    if groups is None:
        draws = rng.integers(0, n, size=(int(resamples), n))
        means = d[draws].mean(axis=1)
        n_groups = n
    else:
        if len(groups) != n:
            raise ValueError("groups must name one group per item")
        keys: Dict[str, List[int]] = {}
        for i, g in enumerate(groups):
            keys.setdefault(str(g), []).append(i)
        members = list(keys.values())
        n_groups = len(members)
        sums = np.array([d[m].sum() for m in members])
        counts = np.array([len(m) for m in members], dtype=np.float64)
        picks = rng.integers(0, n_groups, size=(int(resamples), n_groups))
        means = sums[picks].sum(axis=1) / counts[picks].sum(axis=1)
    low = float(np.quantile(means, alpha / 2, method="lower"))
    high = float(np.quantile(means, 1 - alpha / 2, method="higher"))
    return {"diff": float(d.mean()), "low": low, "high": high, "n": n, "n_groups": n_groups,
            "resamples": int(resamples), "alpha": float(alpha), "seed": int(seed), "method": PAIRED_METHOD,
            "excludes_zero": bool(low > 0) if higher_is_better else bool(high < 0)}


def auroc_group_bootstrap(scores, labels, groups, *, resamples=2000, alpha=0.05, seed=0) -> dict | None:
    """Resample groups with replacement; AUROC over all rows of the drawn groups; skip a draw with one class
    and count it. Returns {low, high, resamples, skipped, groups, alpha, seed, method: "auroc_group_bootstrap"}."""
    from .probe_monitor_metrics import auroc

    if not (len(scores) == len(labels) == len(groups)):
        raise ValueError(f"scores ({len(scores)}), labels ({len(labels)}) and groups ({len(groups)}) differ in length")
    members: Dict[str, List[int]] = {}
    for index, group in enumerate(groups):
        if group is None:
            raise ValueError("every row needs a group key; resample rows when some have none")
        members.setdefault(str(group), []).append(index)
    keys = sorted(members)
    if len(keys) < 2:
        return None
    rng = np.random.default_rng(seed)
    draws: List[float] = []
    skipped = 0
    for _ in range(resamples):
        rows: List[int] = []
        for g in rng.integers(0, len(keys), size=len(keys)):
            rows.extend(members[keys[int(g)]])
        drawn_labels = [int(labels[i]) for i in rows]
        value: Optional[float] = None
        if 0 < sum(drawn_labels) < len(drawn_labels):
            value = auroc([float(scores[i]) for i in rows], drawn_labels)
        if value is None:
            skipped += 1
            continue
        draws.append(value)
    if not draws:
        return None
    ordered = np.asarray(draws)
    low = float(np.quantile(ordered, alpha / 2, method="lower"))
    high = float(np.quantile(ordered, 1 - alpha / 2, method="higher"))
    return {"low": low, "high": high, "resamples": resamples, "skipped": skipped, "groups": len(keys),
            "alpha": alpha, "seed": seed, "method": "auroc_group_bootstrap"}
