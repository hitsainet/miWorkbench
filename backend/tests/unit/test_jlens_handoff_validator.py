"""051 FR-051.3: the handoff validator's rules R1 to R7, one invalid fixture each (the cases file's), a valid one.

Controls (0xcc/reviews/051_implementation_controls_2026-12-10.md): M2 delete R3's digest comparison → `test_r3` red;
M3 delete R1 → `test_r1` red; M4 drop the clamp requirement (R5) → `test_r5_clamp` red; M20 accept a pull-back count
mismatch, then mixed positions → `test_r5_pullback_vector_count`, `test_r5_positions` red.
"""
from __future__ import annotations

import json

import pytest

from src.services.jlens_handoff_validator import RULES, validate
from tests.support import make_jlens_handoff_cases as gen

CASES = {c["name"]: c for c in json.loads(gen.CASES_PATH.read_text(encoding="utf-8"))["handoff_cases"]}


def _rules(name: str) -> list[str]:
    return [v["rule"] for v in validate(CASES[name]["document"])]


def test_valid():
    for name in ("valid_go", "valid_ungated_with_override", "valid_unembedding_one_shared_vector"):
        assert validate(CASES[name]["document"]) == [], name


def test_r1():
    assert _rules("r1_no_go_without_override") == ["R1"]


def test_r2():
    assert _rules("r2_gate_without_decision") == ["R2"]
    assert _rules("r2_lens_gate_not_the_gates") == ["R2"]


def test_r3():
    assert _rules("r3_gate_bound_to_another_file") == ["R3"]
    assert _rules("r3_publication_of_another_file") == ["R3"]


def test_r4():
    assert _rules("r4_override_bound_to_another_file") == ["R4"]


def test_r5_clamp():
    assert _rules("r5_clamp_without_clamp") == ["R5"]


def test_r5_pullback_vector_count():
    assert _rules("r5_pullback_vector_count") == ["R5"]
    assert _rules("r5_unembedding_vector_count") == ["R5"]


def test_r5_positions():
    assert _rules("r5_mixed_positions") == ["R5"]


def test_r5_vectors_and_lens():
    for name in ("r5_vector_sha256_mismatch", "r5_layer_without_vector", "r5_no_direction_tolerance",
                 "r5_profile_names_other_shipped_bytes"):
        assert _rules(name) == ["R5"], name


def test_r6():
    for name in ("r6_unknown_definition", "r6_aggregation_differs_from_calibration", "r6_calibration_without_scope",
                 "r6_zero_tolerance"):
        assert _rules(name) == ["R6"], name


def test_r7():
    assert _rules("r7_concept_indices_not_contiguous") == ["R7"]


def test_every_rule_has_an_invalid_case():
    assert {c["rule"] for c in CASES.values()} - {None} == set(RULES)


def test_structure_is_refused_before_the_rules():
    doc = CASES["valid_go"]["document"] | {"unexpected": 1}
    assert [v["rule"] for v in validate(doc)] == ["structure"]


@pytest.mark.parametrize("kind", ["miworkbench.jlens-intervention-profile/v1"])
def test_a_profile_document_alone_is_validated(kind):
    profile = CASES["valid_go"]["document"]["profiles"][0]
    assert profile["kind"] == kind and validate(profile) == []
    broken = CASES["r5_pullback_vector_count"]["document"]["profiles"][0]
    assert [v["rule"] for v in validate(broken)] == ["R5"]
