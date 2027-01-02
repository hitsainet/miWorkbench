"""Gate thresholds by reference (feature 057, FR-057.40, BR-004; IC-6).

Every entry resolves to a live module value and carries a source. The value is read at call time, not copied.
Control (057 controls review, Phase A): blank one entry's source_ref -> test_every_entry_has_a_source red.
"""
from __future__ import annotations

import numbers

import pytest

from src.core import gate_thresholds as gt


def test_the_register_holds_the_section_10_constants_that_exist_today():
    names = {t.name for t in gt.THRESHOLDS}
    assert {"standard_anthropic_l1_default", "edge_null_percentile", "edge_null_samples", "edge_k", "edge_window",
            "cluster_law_a", "cluster_law_b", "cluster_law_m", "cluster_law_M", "cluster_law_gamma",
            "cluster_cohesion_gate", "cluster_g_floor", "probe_rung1_chance", "probe_rung2_min_recall",
            "capture_epsilon", "capture_floor", "paired_resamples", "paired_alpha", "paired_seed",
            "control_seeds"} <= names


def test_rung2_minimum_and_alpha_are_registered():
    # 057 FR-057.15: the minimum and alpha carry the operator's sources; the values are the live ones.
    assert gt.value(gt.BY_NAME["edge_min_prompts"]) == 8 and gt.value(gt.BY_NAME["edge_alpha"]) == 0.05
    assert gt.BY_NAME["edge_alpha"].source_kind == "operator_decision"


@pytest.mark.parametrize("entry", gt.THRESHOLDS, ids=lambda t: t.name)
def test_every_entry_resolves_to_a_live_value(entry):
    v = gt.value(entry)
    values = v if isinstance(v, tuple) else (v,)
    if entry.name in gt.CATEGORICAL:  # a named choice (057 9.6: the edge correction reads "holm")
        assert isinstance(v, str) and v.strip(), (entry, v)
        return
    assert values and all(isinstance(x, numbers.Real) and not isinstance(x, bool) for x in values), (entry, v)


@pytest.mark.parametrize("entry", gt.THRESHOLDS, ids=lambda t: t.name)
def test_every_entry_has_a_source(entry):
    assert entry.source_kind in gt.SOURCE_KINDS
    assert entry.source_ref.strip(), entry.name
    assert entry.gate.strip(), entry.name


def test_values_are_read_at_call_time(monkeypatch):
    from src.services import circuit_validation_math as m

    entry = gt.BY_NAME["edge_null_percentile"]
    monkeypatch.setattr(m, "DEFAULT_NULL_PERCENTILE", 12.5)
    assert gt.value(entry) == 12.5


def test_a_dotted_path_reads_the_mapping(monkeypatch):
    from src.core import framework_defaults as fd

    entry = gt.Threshold("t", "src.core.framework_defaults", "FRAMEWORK_DEFAULTS.topk.default_top_k", "g",
                         "paper", "e")
    assert gt.value(entry) == fd.FRAMEWORK_DEFAULTS["topk"]["default_top_k"]


def test_the_anthropic_default_entry_is_the_numerator_the_advice_divides():
    from src.core.l1_advice import advice

    assert gt.value(gt.BY_NAME["standard_anthropic_l1_default"]) * 1 / 64 == advice("standard_anthropic", 64, 256).default


def test_a_missing_attribute_raises():
    bad = gt.Threshold("x", "src.services.circuit_validation_math", "NO_SUCH", "g", "to_be_measured", "e")
    with pytest.raises(AttributeError):
        gt.value(bad)
