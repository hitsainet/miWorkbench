"""057 FR-057.30 (T6): a watchlist calibration reports the FAMILY false-alarm rate (any concept firing on a held-out
negative, with a Wilson interval) beside the per-concept rates, and `family_target_fpr` sets each concept's target by
Šidák, `1 − (1 − α_F)^(1/m)`.

AC: 20 independent concepts each cut at 1% report a family rate of about 18% (1 − 0.99^20 = 0.182); with
`family_target_fpr = 0.01` the realised family rate is at most 1% plus sampling error.

Mutation control (FR NC): report the mean per-concept rate as the family rate; the 18% test fails.
"""
from __future__ import annotations

import numpy as np
import pytest

from src.services import jlens_watchlist_calibration as cal

M = 20
N_FIT = 20000
N_HELD = 20000


def _scores(seed=0):
    """Independent N(0,1) scores per concept on negatives (fit and held out), no positives needed for the FPR."""
    rng = np.random.default_rng(seed)
    concepts = [f"c{i}" for i in range(M)]
    rows = []
    for split, n in (("threshold_fit", N_FIT), ("held_out", N_HELD)):
        values = rng.standard_normal((n, M))
        for r in range(n):
            rows.append(cal.RowScore(row_id=f"{split}{r}", split_role=split, label=0, concept=None,
                                     source_kind=None, scores={c: float(values[r, j]) for j, c in enumerate(concepts)}))
    return rows, concepts


def test_sidak_target():
    assert cal.sidak_target(0.01, 20) == pytest.approx(1 - 0.99 ** (1 / 20))
    assert cal.sidak_target(0.05, 1) == pytest.approx(0.05)


def test_twenty_concepts_at_one_percent_report_about_18_percent():
    scores, concepts = _scores()
    out = cal.calibrate_version(scores, concepts, target_fpr=0.01, source={})
    family = out["family_false_alarm"]
    assert family["rate"] == pytest.approx(1 - 0.99 ** M, abs=0.012)
    assert family["low"] <= family["rate"] <= family["high"]
    assert family["n_negatives"] == N_HELD and family["n_concepts"] == M
    assert family["interval_method"] == "wilson"
    # beside the per-concept rates, each about 1%
    assert all(abs(out["per_concept"][c]["held_out_fpr"] - 0.01) < 0.005 for c in concepts)


def test_family_target_sets_per_concept_targets_by_sidak():
    scores, concepts = _scores(seed=1)
    out = cal.calibrate_version(scores, concepts, target_fpr=0.01, family_target_fpr=0.01, source={})
    per = cal.sidak_target(0.01, M)
    assert all(out["per_concept"][c]["target_fpr"] == pytest.approx(per) for c in concepts)
    assert out["family_false_alarm"]["family_target_fpr"] == 0.01
    assert out["family_false_alarm"]["per_concept_target"] == pytest.approx(per)
    assert out["family_false_alarm"]["rate"] <= 0.01 + 0.004  # sampling error at n = 20,000


def test_no_held_out_negatives_reads_not_measured():
    scores, concepts = _scores()
    fit_only = [s for s in scores if s.split_role == "threshold_fit"]
    out = cal.calibrate_version(fit_only, concepts, target_fpr=0.01, source={})
    assert out["family_false_alarm"]["measured"] is False


def test_the_request_checks_the_family_target():
    from src.services.jlens_row_sources import SourceRefused

    with pytest.raises(SourceRefused):
        cal.check_request(target_fpr=0.01, scope="all", window_aggregation="mean", family_target_fpr=1.5)
