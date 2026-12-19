"""057 (ENH-018) FTASKS 12.5 and 12.6, FR-057.46: miForge 028's shared WSP scoring tolerance cases, vendored.

miForge OWNS `docs/schemas/wsp-scoring-tolerance-cases.json` (028 FR-028.24, push 028-0). miWorkbench carries two
copies, both copied byte for byte and never regenerated here: `docs/schemas/…` (the contract) and
`backend/src/schemas/vendored/…` (the package copy the image reads for the parity tolerances).

Vendored from miForge commit `ba2843e2` (push 028-0), unchanged on miForge `origin/main` `5798e2c3` (2026-12-18);
sha256 `bd836e281c26…`. `miforge-wsp-run-v1.json` and `miforge-wsp-bundle-v1.json` were already re-vendored at 028-0
(`test_vendored_wsp_schemas.py`); their bytes equal miForge `5798e2c3`'s.

This file pins:
1. the copies: byte identity with miForge (cross-repo; skips loudly without a sibling), docs == package, a sha256 pin
   (CI has no miForge checkout);
2. miWorkbench's own scorer (`probe_monitor_run._aggregate_rows`, the path a bundle's `parity.scores` come from)
   reaches every case's verdict under the file's rule;
3. the bundle `parity` object: `relative_tolerance` absent with `wsp_relative_tolerance_enabled` off (FTID T13), the
   case file's value with it on, and both builders take it.
"""
from __future__ import annotations

import base64
import hashlib
import json
import pathlib
from types import SimpleNamespace

import numpy as np
import pytest

from tests.support.cross_repo import REQUIRE_NEW, require_cross_repo
from tests.support.sibling_repos import miforge_repo

REPO = pathlib.Path(__file__).resolve().parents[3]
NAME = "wsp-scoring-tolerance-cases.json"
DOCS = REPO / "docs" / "schemas" / NAME
PACKAGE = REPO / "backend" / "src" / "schemas" / "vendored" / NAME
#: Moves only with a re-vendor from miForge, in miForge's push order.
CASES_SHA256 = "bd836e281c266c8380ceb1f1982f187e9ab8ae0525e85c7f8d3fdebf5e93aeab"

DOC = json.loads(PACKAGE.read_text(encoding="utf-8"))
CASES = DOC["cases"]


# ── 1. the copies ──────────────────────────────────────────────────────────────────────────────────────────────

def test_the_package_copy_equals_the_docs_copy():
    assert DOCS.read_bytes() == PACKAGE.read_bytes()


def test_the_copies_are_the_recorded_revision():
    for path in (DOCS, PACKAGE):
        assert hashlib.sha256(path.read_bytes()).hexdigest() == CASES_SHA256, path


def test_it_is_byte_identical_to_miForge():
    theirs = miforge_repo() / "docs" / "schemas" / NAME
    if not theirs.is_file():
        message = (f"miForge's {NAME} is not at {theirs} (set MIFORGE_REPO to a miForge checkout). Skipping is "
                   f"expected on the public mirror; set {REQUIRE_NEW}=1 to make this a failure.")
        if require_cross_repo():
            pytest.fail(message)
        pytest.skip(message)
    assert PACKAGE.read_bytes() == theirs.read_bytes(), (
        f"Copy miForge's file FROM {theirs} INTO {DOCS} and {PACKAGE}; never edit it here.")


def test_the_file_states_the_rule_this_app_applies():
    assert DOC["rule"] == "abs(got - expected) <= tolerance + relative_tolerance * abs(expected)"
    assert {c["verdict"] for c in CASES} == {"pass", "fail"}


# ── 2. miWorkbench's scorer reaches every verdict ─────────────────────────────────────────────────────────────

def _passes(got: float, expected: float, tol: float, rtol: float) -> bool:
    return abs(got - expected) <= tol + rtol * abs(expected)


def _scores(case: dict) -> list:
    import torch

    from src.ml.probe_monitor_model import ProbeHead
    from src.services.probe_monitor_run import _aggregate_rows

    raw = np.frombuffer(base64.b64decode(case["activations_f16_b64"]), dtype="<f2").reshape(-1, case["d_model"])
    head = case["head"]
    probe = ProbeHead(weight=torch.tensor(head["weight"], dtype=torch.float32), bias=float(head["bias"]),
                      mean=torch.tensor(head["mean"], dtype=torch.float32),
                      std=torch.tensor(head["std"], dtype=torch.float32),
                      attention_query=torch.tensor(head["attention_query"], dtype=torch.float32))
    o = case["offsets"]
    rows = [raw[o[r]:o[r + 1]] for r in case["rows"]]
    scores = _aggregate_rows(probe, case["rule"], {"tau": case["tau"], "window": case["window"]}, rows)
    # A `fail` case's perturbation is already in its `expected_f64` (miForge's reference); the scorer is honest.
    return [float(np.float32(s)) for s in scores]


@pytest.mark.parametrize("case", CASES, ids=[c["id"] for c in CASES])
def test_the_scorer_reaches_every_verdict(case):
    got = _scores(case)
    ok = all(_passes(g, case["expected_f64"][i], DOC["tolerance"], DOC["relative_tolerance"])
             for i, g in enumerate(got))
    assert ("pass" if ok else "fail") == case["verdict"], (case["id"], got, case["expected_f64"])


# ── 3. the bundle parity object ───────────────────────────────────────────────────────────────────────────────

def test_relative_tolerance_is_absent_when_off_and_the_files_value_when_on():
    from src.services.wsp_bundle_schema import parity_tolerances

    assert parity_tolerances(False) == {"tolerance": DOC["tolerance"]}
    assert parity_tolerances(True) == {"tolerance": DOC["tolerance"], "relative_tolerance": DOC["relative_tolerance"]}


def test_the_values_follow_the_vendored_file(monkeypatch):
    """A re-vendor that moves the numbers moves the bundle's: nothing is typed in."""
    from src.services import wsp_bundle_schema

    monkeypatch.setattr(wsp_bundle_schema, "load_tolerance_cases", lambda: {"tolerance": 3e-4, "relative_tolerance": 7e-3})
    assert wsp_bundle_schema.parity_tolerances(True) == {"tolerance": 3e-4, "relative_tolerance": 7e-3}


def test_the_setting_is_off_by_default():
    from src.core.config import Settings

    assert Settings.model_fields["wsp_relative_tolerance_enabled"].default is False


@pytest.mark.parametrize("enabled", [False, True])
def test_both_parity_builders_follow_the_setting(monkeypatch, enabled):
    from src.core.config import settings
    from src.services import wsp_bundle
    from src.services.wsp_bundle_schema import load_validator

    monkeypatch.setattr(settings, "wsp_relative_tolerance_enabled", enabled, raising=False)
    calls = []
    monkeypatch.setattr("src.services.probe_monitor_run._aggregate_rows",
                        lambda head, rule, params, rows: calls.append(len(rows)) or [0.5] * len(rows))
    trained = SimpleNamespace(rule="mean", rule_params={})
    practice = SimpleNamespace(positions=list(range(20)), rows=lambda rows: [None] * len(rows))
    supplement = SimpleNamespace(rows=20, view=SimpleNamespace(id="v"), token_rows=lambda rows: [None] * len(rows))
    blocks = [wsp_bundle.parity_block(None, trained, None, practice, 7),
              wsp_bundle.supplement_parity(trained, None, supplement, 7)]
    assert calls == [16, 16]
    parity_schema = load_validator().schema["$defs"]["Parity"]
    from jsonschema import Draft202012Validator

    for block in blocks:
        assert set(block) == ({"rows", "scores", "tolerance", "relative_tolerance"} if enabled
                              else {"rows", "scores", "tolerance"})
        assert block["tolerance"] == DOC["tolerance"]
        if enabled:
            assert block["relative_tolerance"] == DOC["relative_tolerance"]
        assert not list(Draft202012Validator(parity_schema).iter_errors(block))


def test_no_tolerance_literal_in_the_bundle_writer():
    """The values come from the vendored file, so a re-vendor moves them; a typed-in 1e-5 would not."""
    text = (REPO / "backend" / "src" / "services" / "wsp_bundle.py").read_text(encoding="utf-8")
    assert "1e-5" not in text and "0.00001" not in text and "PARITY_TOLERANCE" not in text



def test_the_relative_part_is_load_bearing_for_this_scorer():
    """Under the absolute-only rule (every bundle before 028) this float32 scorer is refused on the large-score cases:
    the reason the relative part exists (miForge F-12)."""
    refused = [c["id"] for c in CASES if c["verdict"] == "pass"
               and not all(_passes(g, c["expected_f64"][i], DOC["tolerance"], 0.0) for i, g in enumerate(_scores(c)))]
    assert refused and all("w1_large" in i for i in refused), refused
