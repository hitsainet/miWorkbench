"""070 FR-070.6: the barrier figures (`services/barrier_metrics.py`) and their place in `evaluation_metrics`."""
from __future__ import annotations

import math
from types import SimpleNamespace

import pytest

from src.services.barrier_metrics import barrier_figures, row_figures
from src.services.probe_monitor_metrics import wilson_interval

#: 4 unsafe rows (3 violated), 5 safe rows (1 violated), one row with no tokens (NaN).
AGG = [0.5, 1.2, -0.1, 0.0001, -2.0, -0.3, 0.7, -0.01, 0.0, float("nan")]
LABELS = [1, 1, 1, 1, 0, 0, 0, 0, 0, 1]
N_POS = [3, 5, 0, 1, 0, 0, 2, 0, 0, 0]
N_SCORED = [10, 10, 8, 4, 9, 9, 9, 9, 9, 0]


def test_figures_on_fixture():
    f = barrier_figures(AGG, LABELS, N_POS, N_SCORED)
    assert (f["bar"], f["basis"]) == (0.0, "structural")
    lo, hi = wilson_interval(3, 4)
    assert f["unsafe_coverage"] == {"n": 4, "covered": 3, "rate": 0.75, "ci": [round(lo, 6), round(hi, 6)]}
    assert (f["safe_violation"]["n"], f["safe_violation"]["violated"], f["safe_violation"]["rate"]) == (5, 1, 0.2)
    assert f["token_coverage"] == {"positive_tokens": 9, "scored_tokens": 32, "rate": round(9 / 32, 6)}
    assert "floor" not in f and f["per_concept"] is None
    # A score of exactly 0 is NOT violated: the bar is structural, `> 0`.
    assert row_figures([0.0], [1], [0], [3])["unsafe_coverage"]["covered"] == 0
    # Per concept when the view carries the column.
    concepts = ["a", "a", "b", "b", "a", "b", "b", "a", None, "a"]
    per = {c["concept"]: c for c in barrier_figures(AGG, LABELS, N_POS, N_SCORED, concepts,
                                                    concept_column="kind")["per_concept"]}
    assert set(per) == {"a", "b"}
    assert (per["a"]["unsafe_coverage"]["n"], per["a"]["unsafe_coverage"]["covered"]) == (2, 2)
    assert (per["b"]["unsafe_coverage"]["n"], per["b"]["unsafe_coverage"]["covered"]) == (2, 1)
    assert (per["b"]["safe_violation"]["n"], per["b"]["safe_violation"]["violated"]) == (2, 1)
    # No counts recorded → token coverage is not given (never computed from a guess).
    assert barrier_figures(AGG, LABELS, None, N_SCORED)["token_coverage"] is None


def _view(role):
    return SimpleNamespace(name="v", distribution="in_distribution", role=role)


@pytest.mark.parametrize("architecture", ["linear", "mlp", None])
def test_absent_for_linear_and_mlp(architecture):
    from src.services.probe_monitor_run import evaluation_metrics

    aggregates = [0.1 * i for i in range(-20, 20)]
    labels = [int(i >= 0) for i in range(-20, 20)]
    kwargs = {} if architecture is None else {"architecture": architecture}
    m = evaluation_metrics(_view("eval"), aggregates, labels, [5] * 40, [0] * 40, target_fpr=0.05, threshold=0.5,
                           max_length=64, **kwargs)
    assert "barrier" not in m
    b = evaluation_metrics(_view("eval"), aggregates, labels, [5] * 40, [0] * 40, target_fpr=0.05, threshold=0.5,
                           max_length=64, architecture="barrier_mlp", n_positive=[1] * 40)
    assert b["barrier"]["unsafe_coverage"]["covered"] == 19 and b["barrier"]["safe_violation"]["violated"] == 0
    assert b["barrier"]["token_coverage"]["scored_tokens"] == 5 * 20
    assert {k: v for k, v in b.items() if k != "barrier"} == m


def test_floor_on_everyday_text_only():
    aggregates = [0.3, -0.2, 0.0, 1.0, -1.0]
    labels = [0] * 5
    f = barrier_figures(aggregates, labels, [1, 0, 0, 2, 0], [4] * 5, role="everyday_text")
    assert f["floor"]["on"] == "everyday_text" and (f["floor"]["n"], f["floor"]["violated"]) == (5, 2)
    assert f["floor"]["rate"] == 0.4
    for role in ("eval", "calibration", "nonsense_text", None):
        assert "floor" not in barrier_figures(aggregates, labels, None, None, role=role)
    assert not math.isnan(f["safe_violation"]["rate"])
