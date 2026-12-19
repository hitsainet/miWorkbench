"""Pins for the validation math (017, A.5/A.7): ES, sign gate, null
threshold, survival/uplift, necessity/sufficiency.

Feature 057 FR-057.15 (T1, N7): an edge needs at least ``min_prompts`` prompts, the effect gate, and a Holm-adjusted
exact two-sided sign test at alpha over the edges of the run. The edge-verdict tests below were rewritten from 2 to 5
prompts to 10 (T1: keep the names so history reads).
Controls (057 controls review, parent 7.0): remove the minimum -> test_one_prompt_is_insufficient red.
"""
import math

import numpy as np
import pytest

from src.services.circuit_validation_math import (
    DEFAULT_EDGE_ALPHA,
    DEFAULT_MIN_PROMPTS,
    METHOD_LEGACY,
    edge_verdict,
    effect_size,
    family_verdicts,
    holm,
    prompts_required,
    sign_test_p,
    necessity,
    sign_consistency,
    sufficiency,
    survival_rate,
    uplift,
)


class TestEffectSize:
    def test_es_is_mean_over_sigma(self):
        assert effect_size([2.0, 4.0], sigma_d=2.0) == pytest.approx(1.5)

    def test_zero_sigma_is_zero(self):
        assert effect_size([1.0], 0.0) == 0.0

    def test_empty(self):
        assert effect_size([], 1.0) == 0.0


class TestSignConsistency:
    def test_all_agree(self):
        assert sign_consistency([1.0, 2.0, 3.0]) == 1.0

    def test_split(self):
        assert sign_consistency([1.0, 1.0, 1.0, -1.0]) == pytest.approx(0.75)


class TestEdgeVerdict:
    # A real null needs >= MIN_NULL_SAMPLES (10) samples (R1 Q1) — a tight,
    # adequately-sized null distribution.
    _TIGHT_NULL = [0.1, -0.2, 0.15, -0.05, 0.08, -0.11, 0.05, -0.09, 0.12, -0.03, 0.07]
    _BIG_NULL = [0.5, -0.6, 0.55, -0.5, 0.6, -0.55, 0.52, -0.58, 0.48, -0.62, 0.5]

    def test_strong_consistent_edge_passes(self):
        # ES big vs a tight (adequately-sized) null, all prompts same sign
        v = edge_verdict([3.0, 3.2, 2.8, 3.1, 3.0, 2.9, 3.3, 3.0, 3.1, 2.9], sigma_d=1.0,
                         null_effect_sizes=self._TIGHT_NULL)
        assert v.passed and v.effect_size > 2
        assert v.sign_consistency == 1.0
        assert v.sign_p == pytest.approx(2 / 2 ** 10)

    def test_below_null_fails(self):
        v = edge_verdict([0.1] * 10, sigma_d=1.0,
                         null_effect_sizes=self._BIG_NULL)
        assert not v.passed and "null" in v.reason

    def test_sign_inconsistent_fails(self):
        # big magnitude but prompts disagree → not causal
        v = edge_verdict([3.0, -3.0, 3.0, -3.0, 0.1, 3.0, -3.0, 3.0, -3.0, 0.1], sigma_d=1.0,
                         null_effect_sizes=[0.01] * 11)
        assert not v.passed and "sign" in v.reason

    def test_underpowered_null_cannot_validate(self):
        # R1 Q1: too few null samples → CANNOT validate (not a silent pass).
        v = edge_verdict([5.0] * 10, sigma_d=1.0, null_effect_sizes=[0.01, 0.02])
        assert not v.passed and "underpowered" in v.reason

    def test_empty_null_cannot_validate(self):
        v = edge_verdict([5.0] * 10, sigma_d=1.0, null_effect_sizes=[])
        assert not v.passed and "underpowered" in v.reason


    def test_one_prompt_is_insufficient(self):
        # N7: one prompt gave sign consistency 1.0 and passed.
        v = edge_verdict([0.5], sigma_d=1.0, null_effect_sizes=[0.01] * 20)
        assert not v.passed and v.reason.startswith("insufficient_prompts")
        assert v.sign_p is None and not v.entered

    def test_seven_prompts_are_insufficient_eight_enter(self):
        null = [0.01] * 20
        assert not edge_verdict([3.0] * (DEFAULT_MIN_PROMPTS - 1), 1.0, null).entered
        v = edge_verdict([3.0] * DEFAULT_MIN_PROMPTS, 1.0, null)
        assert v.entered and v.passed

    def test_unadjusted_sign_test_at_alpha(self):
        # 8 of 10 agree: two-sided p = 0.109 > 0.05 fails even with a huge effect (the old 0.8 fraction passed it).
        v = edge_verdict([3.0] * 8 + [-0.1] * 2, 1.0, [0.01] * 20)
        assert v.entered and not v.passed and "sign" in v.reason
        assert v.sign_p == pytest.approx(2 * (1 + 10 + 45) / 1024)

    def test_legacy_method_keeps_the_old_rule(self):
        # Old manifests replay under their recorded method: one prompt passes the legacy fraction gate.
        v = edge_verdict([0.5], 1.0, [0.01] * 20, method=METHOD_LEGACY)
        assert v.passed and v.sign_p is None


class TestSignTest:
    def test_all_ten_agree(self):
        assert sign_test_p([1.0] * 10) == pytest.approx(2 / 1024)

    def test_zeros_dropped(self):
        assert sign_test_p([1.0] * 10 + [0.0] * 5) == pytest.approx(2 / 1024)

    def test_no_nonzero_is_one(self):
        assert sign_test_p([]) == 1.0 and sign_test_p([0.0, 0.0]) == 1.0

    def test_seven_of_eight(self):
        assert sign_test_p([1.0] * 7 + [-1.0]) == pytest.approx(2 * 9 / 256)

    def test_symmetric_and_capped(self):
        assert sign_test_p([-1.0] * 6) == sign_test_p([1.0] * 6)
        assert sign_test_p([1.0, -1.0]) == 1.0


class TestHolm:
    def test_step_down(self):
        # sorted: 0.01 <= 0.05/3 passes; 0.03 > 0.05/2 stops.
        assert holm([0.01, 0.04, 0.03], 0.05) == [True, False, False]

    def test_all_pass(self):
        assert holm([0.001, 0.02, 0.04], 0.05) == [True, True, True]

    def test_stops_at_first_failure(self):
        assert holm([0.001, 0.3, 0.02], 0.05) == [True, False, True]
        assert holm([0.03, 0.001, 0.04, 0.2], 0.05) == [False, True, False, False]

    def test_empty(self):
        assert holm([], 0.05) == []


class TestPromptsRequired:
    def test_k20_needs_ten(self):
        assert prompts_required(20, 0.05, 8) == 10
        assert math.ceil(math.log2(2 * 20 / 0.05)) == 10

    def test_small_k_keeps_minimum(self):
        assert prompts_required(1, 0.05, 8) == 8

    def test_ten_agreeing_prompts_can_pass_holm_at_k20(self):
        n = prompts_required(20, DEFAULT_EDGE_ALPHA, DEFAULT_MIN_PROMPTS)
        assert sign_test_p([1.0] * n) <= DEFAULT_EDGE_ALPHA / 20
        assert sign_test_p([1.0] * (n - 1)) > DEFAULT_EDGE_ALPHA / 20


class TestFamily:
    _NULL = [0.01] * 20

    def test_holm_over_entered_edges(self):
        strong = edge_verdict([3.0] * 10, 1.0, self._NULL)            # p = 0.00195
        nine = edge_verdict([3.0] * 9 + [-0.1], 1.0, self._NULL)      # p = 0.0215: passes alone, not after Holm
        short = edge_verdict([3.0] * 3, 1.0, self._NULL)              # insufficient: does not count
        mixed = edge_verdict([3.0] * 5 + [-3.0] * 5 + [0.1], 1.0, self._NULL)  # p = 1, entered
        assert nine.passed
        # m = 4 entered: 0.00195 <= 0.05/4 passes; 0.0215 > 0.05/3 stops.
        final, n_tests = family_verdicts([strong, nine, short, mixed, mixed], 0.05)
        assert n_tests == 4
        assert [v.passed for v in final] == [True, False, False, False, False]
        assert "holm" in final[1].reason and final[2].reason.startswith("insufficient_prompts")
        # With only two entered, Holm's second step is alpha / 1 and the 9-of-10 edge passes.
        assert [v.passed for v in family_verdicts([strong, nine], 0.05)[0]] == [True, True]

    def test_zero_edges_entered(self):
        # T8: no edge reaches the sign test -> nothing passes, n_tests 0, no division by zero.
        final, n_tests = family_verdicts([edge_verdict([1.0], 1.0, self._NULL)], 0.05)
        assert n_tests == 0 and not final[0].passed
        assert family_verdicts([], 0.05) == ([], 0)

    def test_effect_gate_still_applies_after_holm(self):
        weak = edge_verdict([0.001] * 10, 1.0, [0.5] * 20)
        final, n_tests = family_verdicts([weak], 0.05)
        assert n_tests == 1 and not final[0].passed and "null" in final[0].reason


class TestSurvivalUplift:
    def test_survival(self):
        assert survival_rate([True, True, False, False]) == 0.5
        assert survival_rate([]) is None

    def test_uplift(self):
        assert uplift(0.6, 0.4) == 0.2
        assert uplift(None, 0.4) is None

    def test_uplift_can_be_negative_or_zero(self):
        assert uplift(0.3, 0.5) == -0.2
        assert uplift(0.5, 0.5) == 0.0


class TestFaithfulness:
    def test_necessity(self):
        # members account for 80% of the ablatable behavior
        assert necessity(b_clean=1.0, b_ablate_m=0.2, b_ablate_all=0.0) == 0.8

    def test_necessity_zero_denominator(self):
        assert necessity(1.0, 0.5, 1.0) is None

    def test_sufficiency(self):
        assert sufficiency(b_ablate_nonmembers=0.9, b_ablate_all=0.0,
                           b_clean=1.0) == 0.9


def test_rung2_constants_are_pinned_with_their_register_entries():
    # Surviving mutation 9 (FTDD section 12): the sign fraction, null percentile and prompt count were caught by no
    # test. Each is pinned here beside its labelled register entry.
    from src.core import gate_thresholds as gt
    from src.services import circuit_intervention_service as svc
    from src.services import circuit_validation_math as m

    assert m.DEFAULT_NULL_PERCENTILE == 95.0 and gt.value(gt.BY_NAME["edge_null_percentile"]) == 95.0
    assert m.DEFAULT_SIGN_FRAC == 0.8  # legacy rule only
    assert svc.DEFAULT_PROMPTS_PER_EDGE == 8 and svc.DEFAULT_NULL_SAMPLES == 20 and svc.DEFAULT_K == 20
    assert m.DEFAULT_MIN_PROMPTS == 8 and gt.value(gt.BY_NAME["edge_min_prompts"]) == 8
    assert m.DEFAULT_EDGE_ALPHA == 0.05 and gt.value(gt.BY_NAME["edge_alpha"]) == 0.05
