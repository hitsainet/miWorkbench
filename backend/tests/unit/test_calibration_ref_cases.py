"""miDataworks' `midataworks-calibration-ref-cases.json` run through miWorkbench's own validator (057 FTASKS 17.3,
FR-057.48; push 027-DV-W).

miDataworks owns the case file and publishes it beside `midataworks-dataset-version-v1.json` (027-P1). Each case's
`document_fragment` is put into a minimal valid manifest (target `calibration`: the one entry of `content.calibration`
of `dataworks_fakes.version_manifest()`; target `overlap`: the overlap object of the J-Lens mark in the `fit_corpus`
fixture, byte-equal to miDataworks' own) and run through `services.dataset_version_manifest.validate`, the validator
the app uses on every manifest it reads. `expect` is what that validator must answer.

Controls (recorded in the 057 controls review): one byte changed in the vendored schema (sync red); one case's `expect`
flipped (runner red); the pre-027 schema restored (the `paired_rater` accept case red).
"""
from __future__ import annotations

import copy
import json
import pathlib
from typing import Any

import pytest

from src.services import dataset_version_manifest as M
from tests.support import dataworks_fakes, jlens_manifest_fixtures
from tests.support.cross_repo import require_cross_repo
from tests.support.sibling_repos import midataworks_repo

REPO = pathlib.Path(__file__).resolve().parents[3]
NAME = "midataworks-calibration-ref-cases.json"
CASES_PATH = REPO / "docs" / "schemas" / NAME
CASES: dict[str, Any] = json.loads(CASES_PATH.read_bytes())
#: The file held 14 cases at miDataworks 027-P1 (`6751514f`); a runner that reads none must fail.
MIN_CASES = 14


def _manifest(case: dict[str, Any]) -> dict[str, Any]:
    fragment = copy.deepcopy(case["document_fragment"])
    if case["target"] == "calibration":
        doc = dataworks_fakes.version_manifest()
        doc["content"]["calibration"] = [fragment]
        return doc
    assert case["target"] == "overlap", case["name"]
    doc = jlens_manifest_fixtures.manifest("fit_corpus")
    marks = [s["jlens"] for s in doc["content"]["splits"] if s.get("jlens")]
    assert marks, "the fit_corpus fixture has no J-Lens mark to put the overlap in"
    marks[0]["overlap"] = fragment
    return doc


def _accepted(doc: dict[str, Any]) -> bool:
    try:
        M.validate(doc)
    except M.ManifestInvalid:
        return False
    return True


def test_the_case_file_names_the_schema_the_app_validates_against():
    assert CASES["version"] == 1
    assert CASES["schema"] == M.SCHEMA_FILE
    assert len(CASES["cases"]) >= MIN_CASES
    assert {c["expect"] for c in CASES["cases"]} == {"accept", "refuse"}
    assert {c["target"] for c in CASES["cases"]} == {"calibration", "overlap"}


def test_both_wrappers_are_valid_without_a_case():
    assert _accepted(dataworks_fakes.version_manifest())
    assert _accepted(jlens_manifest_fixtures.manifest("fit_corpus"))


@pytest.mark.parametrize("case", CASES["cases"], ids=lambda c: c["name"])
def test_each_case(case: dict[str, Any]):
    accepted = _accepted(_manifest(case))
    assert accepted == (case["expect"] == "accept"), f"{case['name']}: {case['reason']}"


def test_the_case_file_is_byte_identical_to_miDataworks():
    root = midataworks_repo()
    theirs = root / "docs" / "schemas" / NAME
    if not theirs.is_file():
        message = f"miDataworks' {NAME} is not at {theirs} (set MIDATAWORKS_REPO)."
        if require_cross_repo():
            pytest.fail(message)
        pytest.skip(message)
    assert CASES_PATH.read_bytes() == theirs.read_bytes(), f"copy {theirs} into {CASES_PATH}; never edit it here"
