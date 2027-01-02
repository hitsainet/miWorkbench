"""051 FR-051.5 / FR-051.5a (R9): `docs/schemas/jlens-readout-cases.json` and the SEMANTIC case read from it.

Controls (0xcc/reviews/051_implementation_controls_2026-12-10.md, M26): the loader ignores `per_model` (always the
default) → `test_per_model_case_is_read` red; `_semantic_check` passes a hard-coded prompt → the same test red.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.services import jlens_readout_cases
from src.services.jlens_readout_cases import CASES_PATH, semantic_case

REPO = Path(__file__).resolve().parents[3]
PUBLISHED = REPO / "docs" / "schemas" / "jlens-readout-cases.json"

#: The text of the three constants the file replaced (`api/v1/endpoints/jlens.py`, before 051), verbatim.
DELETED_CONSTANTS = {
    "prompt": "The number of legs on the animal that spins webs is",
    "expected_intermediate": "spider",
    "control_prompt": "The interest rate set by the central bank was raised to",
}


def _doc() -> dict:
    return json.loads(PUBLISHED.read_text(encoding="utf-8"))


def _semantic_entries(doc: dict) -> list[dict]:
    return [doc["semantic"]["default"], *doc["semantic"]["per_model"]]


def check_file(doc: dict) -> None:
    """The file's own rules; a case that breaks one raises."""
    assert set(doc) == {"version", "about", "acceptance", "semantic", "cases"}, sorted(doc)
    assert doc["version"] == 2, "v2 (ENH-016 B3) added `acceptance` and made `semantic` informational"
    assert set(doc["acceptance"]) == {"rule", "set", "k", "comparison", "layers", "eval_sets", "eval_sets_commit",
                                      "recorded_in"}, doc["acceptance"]
    assert set(doc["semantic"]) == {"default", "per_model"}
    assert isinstance(doc["semantic"]["per_model"], list), "per_model is a LIST (a dict resolves duplicates last-wins)"
    assert set(doc["semantic"]["default"]) == {"prompt", "expected_intermediate", "control_prompt"}
    repos = []
    for entry in doc["semantic"]["per_model"]:
        assert set(entry) == {"model_repo", "prompt", "expected_intermediate", "control_prompt", "source"}, entry
        repos.append(entry["model_repo"])
    assert len(repos) == len(set(repos)), f"duplicate model_repo in per_model: {repos}"
    for entry in _semantic_entries(doc):
        intermediate = entry["expected_intermediate"].lower()
        assert intermediate and intermediate not in entry["prompt"].lower(), entry
        assert intermediate not in entry["control_prompt"].lower(), entry
    for case in doc["cases"]:
        for field in ("model_repo", "revision", "lens_slug", "lens_sha256", "shipped_lens_sha256", "prompt", "layer",
                      "mode", "k", "expected_top_k_ids", "expected_top_k_tokens", "rank_tie_tolerance"):
            assert field in case, (field, case)


def test_the_published_file_keeps_its_rules():
    check_file(_doc())


def test_the_acceptance_block_names_the_gate_the_code_runs():
    """The contract's `acceptance` names the rule `jlens_pass_at_k.gate_check` applies: set, k, strict comparison, and
    the vendored sets' commit (ENH-016 B3)."""
    from src.services import jlens_eval_sets
    from src.services.jlens_eval_sets import GATE_K, GATE_SET

    acceptance = _doc()["acceptance"]
    assert (acceptance["set"], acceptance["k"], acceptance["comparison"]) == (GATE_SET, GATE_K, "strictly_greater")
    assert acceptance["eval_sets_commit"] == jlens_eval_sets.commit()


def test_the_package_copy_is_byte_equal_to_the_published_file():
    assert CASES_PATH.read_bytes() == PUBLISHED.read_bytes(), (
        "re-copy docs/schemas/jlens-readout-cases.json to backend/src/schemas/vendored/")


def test_the_default_case_is_the_deleted_constants_text():
    assert _doc()["semantic"]["default"] == DELETED_CONSTANTS
    case = semantic_case("no/such-model")
    assert (case.prompt, case.expected_intermediate, case.control_prompt, case.source) == (
        DELETED_CONSTANTS["prompt"], DELETED_CONSTANTS["expected_intermediate"], DELETED_CONSTANTS["control_prompt"],
        "default")


@pytest.mark.parametrize("breaks", ["intermediate_in_prompt", "intermediate_in_control", "duplicate_repo"])
def test_a_case_breaking_a_rule_fails_the_file_check(breaks):
    doc = _doc()
    entry = {"model_repo": "org/a", "prompt": "p", "expected_intermediate": "zebra", "control_prompt": "c",
             "source": "test"}
    if breaks == "intermediate_in_prompt":
        entry["prompt"] = "the Zebra runs"
        doc["semantic"]["per_model"] = [entry]
    elif breaks == "intermediate_in_control":
        entry["control_prompt"] = "a zebra"
        doc["semantic"]["per_model"] = [entry]
    else:
        doc["semantic"]["per_model"] = [entry, dict(entry)]
    with pytest.raises(AssertionError):
        check_file(doc)


@pytest.fixture
def per_model_file(tmp_path, monkeypatch):
    doc = _doc()
    doc["semantic"]["per_model"] = [{"model_repo": "org/model", "prompt": "Per-model prompt about eight-legged",
                                     "expected_intermediate": "arachnid", "control_prompt": "Per-model control",
                                     "source": "test fixture"}]
    path = tmp_path / "jlens-readout-cases.json"
    path.write_text(json.dumps(doc), encoding="utf-8")
    monkeypatch.setattr(jlens_readout_cases, "CASES_PATH", path)
    jlens_readout_cases._load.cache_clear()
    yield path
    jlens_readout_cases._load.cache_clear()


def test_per_model_case_is_read(per_model_file, monkeypatch):
    """The payload `check_semantic` receives is the per-model case for the artifact's model (exact repo id), and the
    default for any other model."""
    from src.api.v1.endpoints import jlens
    from src.services import jlens_readout_service, jlens_validation
    from src.services.jlens_validation import CheckClass, CheckResult, CheckStatus

    received = []

    def fake_check_semantic(readout, prompt, layers, expected_intermediate, top_k=8, control_prompt=None):
        received.append({"prompt": prompt, "expected_intermediate": expected_intermediate,
                         "control_prompt": control_prompt})
        return CheckResult(CheckClass.SEMANTIC, CheckStatus.PASS, "stubbed")

    class _Svc:
        def _load_payload(self, ref):
            return {1: None}

        def layer_scales(self, ref):
            return {}

    monkeypatch.setattr(jlens_validation, "check_semantic", fake_check_semantic)
    monkeypatch.setattr(jlens_readout_service, "ReadoutService", lambda **kw: object())
    monkeypatch.setattr(jlens_readout_service, "JacobianTransport", lambda j, **kw: object())
    monkeypatch.setattr(jlens, "_service", lambda: _Svc())

    class _Loaded:
        d_model = 8
        n_layers = 2
        n_vocab = 16
        model = tokenizer = structure = object()
        unembedding = None

        def __init__(self, name):
            self.name = name

    jlens._semantic_check(_Loaded("org/model"), object(), [1])
    jlens._semantic_check(_Loaded("ORG/model"), object(), [1])  # case-sensitive: not the per-model entry
    assert received == [
        {"prompt": "Per-model prompt about eight-legged", "expected_intermediate": "arachnid",
         "control_prompt": "Per-model control"},
        DELETED_CONSTANTS,
    ]


def test_the_acquire_task_reads_the_case_for_its_model(per_model_file, tmp_path):
    """The acquire task's validation runs the case for the model the lens is attached to (`record.repo_id`), as the
    probe the semantic check receives (payload and call count)."""
    from unittest.mock import patch

    from src.services.jlens_validation import CheckClass, CheckResult, CheckStatus
    from tests.unit.test_jlens_acquire_worker import _harness, _run

    with _harness(tmp_path) as h, patch(
        "src.workers.jlens_fit_tasks._run_semantic_check",
        return_value=CheckResult(CheckClass.SEMANTIC, CheckStatus.PASS, "stub"),
    ) as check:
        _run(h)
    assert check.call_count == 1
    assert check.call_args.kwargs["probe"] == {"prompt": "Per-model prompt about eight-legged",
                                               "expected_intermediate": "arachnid",
                                               "control_prompt": "Per-model control"}
