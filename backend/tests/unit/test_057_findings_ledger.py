"""Findings ledger (feature 057, FR-057.37, BR-001).

Every finding id of the ENH-018 miWorkbench findings report (``specs/ENH-018-math-corrections/research/
miWorkbench-findings.md``, section 1, 41 rows) with its verdict. Each CONFIRMED or PARTIAL finding (and M12f, a
convention with a residue) names the test node that reproduces it; the withdrawn and convention findings name their
evidence and the declaration that closes them.

A reproducing node may read ``PENDING`` until FTASKS 14.0, which sets ``LEDGER_CLOSED = True``; from then a pending
node fails. A node that is named must exist now: the file must exist and define the test (read by ``ast``).
"""
from __future__ import annotations

import ast
from pathlib import Path

import pytest

from src.core.math_fixes import FIXES

BACKEND = Path(__file__).resolve().parents[2]
PENDING = "pending"
#: FTASKS 14.0 flips this; from then every reproducing node must be named.
LEDGER_CLOSED = False

#: id -> (verdict, reproducing node or PENDING)
REPRODUCED: dict[str, tuple[str, str]] = {
    "M2a": ("PARTIAL", PENDING), "M2b": ("CONFIRMED", PENDING), "N1": ("CONFIRMED", PENDING),
    "M3a": ("CONFIRMED", PENDING), "M3b": ("CONFIRMED", PENDING), "M3c": ("CONFIRMED", PENDING),
    "M3d": ("CONFIRMED", PENDING), "M3e": ("CONFIRMED", PENDING), "N2": ("CONFIRMED", "tests/unit/test_sae_encode_normalization.py::test_the_helper_gives_forwards_codes_for_every_architecture"),
    "N3": ("CONFIRMED", "tests/unit/test_topk_roundtrip.py::test_circuit_capture_loader_builds_the_recorded_k"), "M8a": ("CONFIRMED", PENDING), "M8b": ("PARTIAL", PENDING),
    # 057 phase B, parent 4.0 (SAE training).
    "M2a": ("PARTIAL", "tests/unit/test_loss_convention_recorded.py::test_a_created_training_row_records_it"),
    "M2b": ("CONFIRMED", "tests/unit/test_l1_advice.py::test_the_default_trains_to_more_than_one_active_latent"),
    "N1": ("CONFIRMED",
           "tests/unit/test_l1_advice.py::test_the_saelens_ui_value_of_n1_is_flagged_and_the_table_value_is_not"),
    "M3a": ("CONFIRMED", "tests/unit/test_topk_loss_space.py::test_one_direction_at_three_norms_costs_the_same_main_loss"),
    "M3b": ("CONFIRMED",
            "tests/unit/test_topk_loss_space.py::test_the_main_over_aux_ratio_does_not_move_with_the_scale"),
    "M3c": ("CONFIRMED", "tests/unit/test_topk_dead_window.py::"
                         "test_a_latent_silent_in_one_batch_but_active_within_the_window_is_not_dead"),
    "M3d": ("CONFIRMED", "tests/unit/test_topk_dead_window.py::test_aux_k_default_is_a_power_of_two_near_half_d"),
    "M3e": ("CONFIRMED",
            "tests/unit/test_centre_input.py::test_the_per_sample_mean_is_zero_when_on_and_unchanged_when_off"),
    "N4": ("CONFIRMED", PENDING), "N5": ("CONFIRMED", PENDING), "N6": ("CONFIRMED", PENDING),
    "T1": ("PARTIAL", PENDING), "N7": ("CONFIRMED", PENDING), "M5a": ("CONFIRMED", PENDING),
    "M5b": ("CONFIRMED", PENDING), "M5c": ("PARTIAL", PENDING), "M5d": ("PARTIAL", PENDING),
    "M4a": ("PARTIAL", PENDING),
    # M4b: FR-057.49's node (missing probe maximum refuses).
    "M4b": ("PARTIAL", PENDING),
    "T2": ("CONFIRMED", PENDING), "N8": ("CONFIRMED", PENDING), "N9": ("CONFIRMED", PENDING),
    "M12e": ("CONFIRMED", PENDING), "M12f": ("CONVENTION", PENDING), "T3": ("CONFIRMED", PENDING),
    "T4": ("CONFIRMED", PENDING), "T5": ("CONFIRMED", PENDING), "T6": ("CONFIRMED", PENDING),
    "T7": ("PARTIAL", PENDING), "T8": ("CONFIRMED", PENDING),
    # 057 phase B, parent 6.0 (circuit evidence).
    "M8a": ("CONFIRMED", "tests/unit/test_faithfulness_full_complement.py::"
                         "test_default_is_the_full_complement_and_sufficiency_is_zero"),
    "M8b": ("PARTIAL", "tests/unit/test_circuit_faithfulness_service.py::"
                       "TestManifest057::test_manifest_records_method_ablation_and_complement"),
    "N4": ("CONFIRMED", "tests/unit/test_faithfulness_full_complement.py::test_member_without_a_path_has_necessity_zero"),
    "N5": ("CONFIRMED", "tests/unit/test_circuit_intervention_hooks.py::"
                        "TestSuppressionScale::test_projection_is_zero_after_suppression_at_every_norm"),
    "N6": ("CONFIRMED", "tests/unit/test_corpus_mean_baseline.py::test_four_six_and_eight_zeros_give_one"),
    "M4b": ("PARTIAL", "tests/unit/test_capture_missing_max.py::test_non_positive_maximum_stores_no_event"),
}

#: id -> (verdict, evidence, declaration). FR-057.37 lists exactly these seven.
CLOSED_WITHOUT_FIX: dict[str, tuple[str, str, str]] = {
    "M2c": ("CONVENTION", "findings report M2c: matches the verified Towards-Monosemanticity form",
            "loss_convention l1_elementmean_mse (core/math_names.py)"),
    "M4c": ("REFUTED", "findings report M4c: X-1 closed 2026-10-24; 50,000 random tables, 0 disagreements",
            "no change; miServer docstring correction is miServer 049's"),
    "M12a": ("REFUTED", "findings report M12a: config.yaml records the aggregation fields",
             "residue (dropped fields) is fix 057.jlens_document"),
    "M12b": ("CONVENTION", "findings report M12b: sum over t', mean over t matches the verified pseudocode",
             "aggregation sum_tprime_mean_t (core/math_names.py)"),
    "M12c": ("REFUTED", "findings report M12c: outlier exclusion made no difference on text",
             "text: none; vision is ENH-007's"),
    "M12d": ("CONVENTION", "findings report M12d: centring is defined for visual states (2611.26590)",
             "text: none; vision is ENH-007's"),
    "W13": ("CONVENTION", "findings report W13: W_dec @ W_U, the cited equation is unverified",
            "declared convention of the feature logit lens"),
}

VERDICTS = {"CONFIRMED", "PARTIAL", "REFUTED", "CONVENTION"}
#: Fix-registry findings that come from other ENH-018 sources (cross-chain log, BRD), not this report.
EXTERNAL_FINDINGS = {"N-4", "F-09", "X38", "BR-108"}


def _all():
    return {**{k: v[0] for k, v in REPRODUCED.items()}, **{k: v[0] for k, v in CLOSED_WITHOUT_FIX.items()}}


def test_every_report_finding_is_listed_once_with_the_reports_counts():
    assert not set(REPRODUCED) & set(CLOSED_WITHOUT_FIX)
    verdicts = _all()
    assert len(verdicts) == 41
    assert set(verdicts.values()) <= VERDICTS
    counts = {v: list(verdicts.values()).count(v) for v in VERDICTS}
    assert counts == {"CONFIRMED": 25, "PARTIAL": 8, "REFUTED": 3, "CONVENTION": 5}


def test_closed_findings_name_evidence_and_declaration():
    assert set(CLOSED_WITHOUT_FIX) == {"M2c", "M4c", "M12a", "M12b", "M12c", "M12d", "W13"}
    for fid, (_, evidence, declaration) in CLOSED_WITHOUT_FIX.items():
        assert evidence.strip() and declaration.strip(), fid


def test_every_fix_cites_a_ledger_or_external_finding():
    cited = {f for fix in FIXES.values() for f in fix.findings}
    assert cited <= set(_all()) | EXTERNAL_FINDINGS, cited - set(_all()) - EXTERNAL_FINDINGS


def _defines(path: Path, name: str) -> bool:
    cls, _, func = name.rpartition("::")
    tree = ast.parse(path.read_text())
    scope = tree.body
    if cls:
        found = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == cls]
        if not found:
            return False
        scope = found[0].body
    return any(isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == func for n in scope)


@pytest.mark.parametrize("fid", sorted(REPRODUCED))
def test_a_named_node_exists_and_pending_ends_at_14(fid):
    _, node = REPRODUCED[fid]
    if node == PENDING:
        assert not LEDGER_CLOSED, f"{fid}: no reproducing node after FTASKS 14.0"
        return
    file, _, name = node.partition("::")
    path = BACKEND / file
    assert path.is_file(), f"{fid}: {file} does not exist"
    assert name and _defines(path, name), f"{fid}: {node} is not defined"


def test_the_node_check_can_fail(tmp_path):
    f = tmp_path / "t.py"
    f.write_text("def test_a():\n    pass\nclass TestB:\n    def test_c(self):\n        pass\n")
    assert _defines(f, "test_a") and _defines(f, "TestB::test_c")
    assert not _defines(f, "test_c") and not _defines(f, "TestB::test_a") and not _defines(f, "test_z")
