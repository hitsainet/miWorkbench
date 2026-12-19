"""The published weights-identity cases (050 FR-050.23, FTDD 4.4; BR-107): pinned to its generator, every case run.

* `docs/schemas/model-weights-identity-cases.json` equals `jlens_identity_cases.render()` byte for byte, so its
  `$defs` are `WeightsIdentity`'s schema as the code defines it (IC-3) and miServer and miForge can pin the bytes.
  Regenerate: `cd backend && MIWORKBENCH_WRITE_CONTRACTS=1 pytest tests/unit/test_model_weights_identity_cases.py`.
* Every case goes through `jlens_identity.compare`; the runner's count equals the file's case count and a failing
  case names itself.

Controls (050_implementation_controls): M21 (runner loop body deleted -> the count assertion), M21a (rule 2 deleted
-> the two `instantiated` cases), M21b (a current `revision: null` read as not_checked -> the flat-download case).
"""
from __future__ import annotations

import json

import pytest

from src.services import jlens_identity_cases as source
from src.services.jlens_identity import CASES_PATH, WeightsIdentity, compare
from tests.support.cross_repo import test_env

REGENERATE = "cd backend && MIWORKBENCH_WRITE_CONTRACTS=1 pytest tests/unit/test_model_weights_identity_cases.py"


@pytest.fixture(scope="module")
def published() -> dict:
    if test_env("MIWORKBENCH_WRITE_CONTRACTS", "MISTUDIO_WRITE_CONTRACTS") == "1":
        CASES_PATH.write_text(source.render(), encoding="utf-8")
    assert CASES_PATH.exists(), f"{CASES_PATH} is missing; {REGENERATE}"
    return json.loads(CASES_PATH.read_text(encoding="utf-8"))


def test_the_file_is_its_generator_byte_for_byte(published):
    assert CASES_PATH.read_text(encoding="utf-8") == source.render(), f"out of sync; {REGENERATE}"


def test_the_defs_are_the_identity_model(published):
    schema = WeightsIdentity.model_json_schema(ref_template="#/$defs/{model}")
    nested = schema.pop("$defs", {})
    assert published["$defs"]["WeightsIdentity"] == schema
    for name, body in nested.items():
        assert published["$defs"][name] == body


def _run(cases: list) -> tuple[int, list[str]]:
    ran, failures = 0, []
    for case in cases:
        lens = None if case["lens"] is None else WeightsIdentity.model_validate(case["lens"])
        current = WeightsIdentity.model_validate(case["current"])
        got = compare(lens, current)
        ran += 1
        if (got.result, got.changed) != (case["expected"]["check"], case["expected"]["changed"]):
            failures.append(f"{case['name']}: expected {case['expected']}, got {got.result} {got.changed}")
    return ran, failures


def test_every_case_passes_through_the_comparer(published):
    ran, failures = _run(published["cases"])
    assert ran == len(published["cases"]) > 0
    assert failures == []


def test_the_cases_the_reconciliation_named_are_present(published):
    names = {c["name"] for c in published["cases"]}
    assert {"flat_download_current", "instantiated_current", "instantiated_current_with_recorded_revision",
            "lens_identity_absent", "weights_sha256_alone_differs", "miforge_checkpoint_against_base_lens"} <= names
    flat = next(c for c in published["cases"] if c["name"] == "flat_download_current")
    assert flat["expected"] == {"check": "stale", "changed": ["revision"]}
    for name in ("instantiated_current", "instantiated_current_with_recorded_revision"):
        case = next(c for c in published["cases"] if c["name"] == name)
        assert case["current"]["origin"] is None and case["current"]["unrecorded"]["origin"] == "instantiated"
        assert case["expected"] == {"check": "not_checked", "changed": []}


def test_case_names_are_unique(published):
    names = [c["name"] for c in published["cases"]]
    assert len(names) == len(set(names))


# ── miForge's golden and the quantization rule (D-050-1 closed, 2026-12-09) ──────────────────────────────────────


def test_the_miforge_case_is_miforges_golden_verbatim(published):
    """The case's current identity is miForge's published golden checkpoint, value for value (024 FR-024.4). Reads
    the sibling's file when present; the constant is checked against the case either way."""
    from tests.support.cross_repo import REQUIRE_NEW, require_cross_repo
    from tests.support.sibling_repos import miforge_repo

    case = next(c for c in published["cases"] if c["name"] == "miforge_checkpoint_against_base_lens")
    assert case["current"] == source.MIFORGE_GOLDEN_CHECKPOINT
    assert case["current"]["base"] is None and case["current"]["quantization"] is None
    path = miforge_repo() / "docs" / "schemas" / "examples" / "weights-identity" / "expected-identity.json"
    if not path.is_file():
        message = (f"miForge's golden is not at {path} (set MIFORGE_REPO to a miForge checkout with 024). Skipping "
                   f"is expected on the public mirror; set {REQUIRE_NEW}=1 to make this a failure.")
        if require_cross_repo():
            pytest.fail(message)
        pytest.skip(message)
    assert json.loads(path.read_text(encoding="utf-8"))["checkpoint"] == source.MIFORGE_GOLDEN_CHECKPOINT


def test_the_quantization_rule_is_pinned_by_cases(published):
    """Weights at rest equal a full-precision load; a quantized load is stale; an unknown null is stale."""
    expected = {
        "miforge_checkpoint_loaded_unquantized": {"check": "match", "changed": []},
        "miforge_checkpoint_loaded_quantized": {"check": "stale", "changed": ["quantization"]},
        "full_precision_loads_compare_alike": {"check": "match", "changed": []},
        "quantization_unrecorded_is_stale": {"check": "stale", "changed": ["quantization"]},
    }
    got = {c["name"]: c["expected"] for c in published["cases"] if c["name"] in expected}
    assert got == expected
