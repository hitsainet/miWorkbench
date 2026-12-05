"""`docs/schemas/miworkbench-error-codes-v1.json` is the registry's document (train W-4, WB-ERROR-CODES-DOC).

The document is GENERATED (`src/api/error_codes_document.py`) from `src/core/error_codes.py`, so it moves when a code
does, and this test goes red until the committed file is regenerated
(`MIWORKBENCH_WRITE_CONTRACTS=1 pytest tests/unit/test_error_codes_document.py`). The writer refuses a breaking change
(a code or a relay removed): that needs `miworkbench-error-codes-v2.json` beside v1. Regeneration is the moment a
consumer's copy (miAssist, `tests/unit/test_error_codes_consumers.py`) must move too.

The answer contract does not move with it: `test_the_answer_contract_does_not_reference_it` and the answer contract's
own pin test (`test_answers_contract.py`, which regenerates it with this file present).
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from src.api import contract_tools
from src.api.error_codes_document import (
    DEFAULT_PATH,
    DOCUMENT_FILENAME,
    DOCUMENT_ID,
    KIND,
    BreakingErrorCodeChange,
    body_of,
    classify,
    document_body,
    problems,
    write_document,
)
from src.core import error_codes
from tests.support.cross_repo import test_env

BACKEND = Path(__file__).resolve().parents[2]
DOCUMENT = DEFAULT_PATH
REGENERATE = "cd backend && MIWORKBENCH_WRITE_CONTRACTS=1 pytest tests/unit/test_error_codes_document.py"


@pytest.fixture(scope="module")
def generated() -> dict:
    body = document_body()
    if test_env("MIWORKBENCH_WRITE_CONTRACTS", "MISTUDIO_WRITE_CONTRACTS") == "1":
        write_document(DOCUMENT, body)
    return body


@pytest.fixture(scope="module")
def committed(generated: dict) -> dict:  # noqa: ARG001 (written first, when asked)
    assert DOCUMENT.is_file(), f"{DOCUMENT} is missing; run {REGENERATE}"
    return json.loads(DOCUMENT.read_text(encoding="utf-8"))


def test_the_committed_document_is_the_registrys(generated: dict, committed: dict):
    assert body_of(committed) == generated, (
        f"{DOCUMENT.name} no longer matches src/core/error_codes.py. Regenerate it ({REGENERATE}); then miAssist "
        "re-vendors it.")


def test_the_committed_bytes_are_the_rendered_form(committed: dict):
    assert DOCUMENT.read_text(encoding="utf-8") == contract_tools.render(committed), (
        f"{DOCUMENT.name} is not in its rendered form (sorted keys, two-space indent, newline): {REGENERATE}")


def test_its_digest_and_revision_hold(committed: dict):
    assert problems(committed) == []


def test_the_digest_is_the_answer_contracts_form(committed: dict):
    body = {k: v for k, v in committed.items() if k not in ("revision", "content_sha256")}
    expected = hashlib.sha256(contract_tools.render(body).encode("utf-8")).hexdigest()
    assert committed["content_sha256"] == expected == contract_tools.content_digest(committed)


def test_a_hand_edit_is_caught(committed: dict):
    edited = json.loads(json.dumps(committed))
    first = sorted(edited["codes"])[0]
    edited["codes"][first]["meaning"] = "edited by hand"
    assert any("content_sha256" in p for p in problems(edited)), problems(edited)


def test_a_one_byte_edit_of_the_file_is_caught(committed: dict, tmp_path):
    raw = DOCUMENT.read_bytes()
    at = raw.index(b'"meaning": "') + len(b'"meaning": "')
    edited = raw[:at] + (b"X" if raw[at:at + 1] != b"X" else b"Y") + raw[at + 1:]
    doc = json.loads(edited)
    assert problems(doc), "a one-byte edit of a meaning left the digest valid"
    assert body_of(doc) != document_body()


def test_its_identity(committed: dict):
    assert DOCUMENT_FILENAME == "miworkbench-error-codes-v1.json"
    assert committed["$id"] == DOCUMENT_ID == "https://hitsai.net/schemas/miworkbench-error-codes-v1.json"
    assert committed["kind"] == KIND == "miworkbench.error-codes/v1"
    assert isinstance(committed["revision"], int) and committed["revision"] >= 1


def test_every_registered_code_is_in_it_with_its_entry(committed: dict):
    assert set(committed["codes"]) == set(error_codes.CODES)
    for code, entry in error_codes.CODES.items():
        row = committed["codes"][code]
        assert row["statuses"] == list(entry.statuses) and row["meaning"] == entry.meaning
        assert row["families"] == list(entry.families) and row.get("reserved") == entry.reserved
    assert committed["$defs"]["code"]["enum"] == sorted(error_codes.CODES)
    assert set(committed["relayed"]) == set(error_codes.RELAYED)


def test_it_is_a_schema_whose_code_definition_checks_a_key(committed: dict):
    from jsonschema import Draft202012Validator
    from referencing import Registry, Resource
    from referencing.jsonschema import DRAFT202012

    Draft202012Validator.check_schema(committed)
    registry = Registry().with_resource(DOCUMENT_ID, Resource.from_contents(committed,
                                                                           default_specification=DRAFT202012))
    code = Draft202012Validator({"$ref": DOCUMENT_ID + "#/$defs/code"}, registry=registry)
    assert code.is_valid("unknown_body_field")
    assert not code.is_valid("invalid_body")  # miAssist's own name for FastAPI's 422, never miWorkbench's


def test_the_file_name_is_written_in_the_writer_only():
    hits = sorted(p.relative_to(BACKEND).as_posix() for p in (BACKEND / "src").rglob("*.py")
                  if DOCUMENT_FILENAME in p.read_text(encoding="utf-8"))
    assert hits == ["src/api/error_codes_document.py"], hits


def test_rendering_is_deterministic_across_hash_seeds():
    code = ("import hashlib, sys\n"
            "from src.api.contract_tools import render\n"
            "from src.api.error_codes_document import document_body\n"
            "sys.stdout.write('DIGEST=' + hashlib.sha256(render(document_body()).encode()).hexdigest())\n")
    digests = []
    for seed in ("1", "2"):
        proc = subprocess.run([sys.executable, "-c", code], cwd=BACKEND, env={**os.environ, "PYTHONHASHSEED": seed},
                              capture_output=True, text=True, timeout=300)
        assert proc.returncode == 0, proc.stderr[-3000:]
        digests.append(proc.stdout.rsplit("DIGEST=", 1)[1].strip())
    assert digests[0] == digests[1] and len(digests[0]) == 64


# ── the writer's rule ──────────────────────────────────────────────────────────────────────────────


def test_a_new_code_is_additive_and_bumps_the_revision(committed: dict, tmp_path):
    path = tmp_path / DOCUMENT_FILENAME
    path.write_text(DOCUMENT.read_text(encoding="utf-8"), encoding="utf-8")
    body = json.loads(json.dumps(body_of(committed)))
    body["codes"]["a_new_code"] = {"statuses": [409], "meaning": "m", "families": ["wsp"]}
    written = write_document(path, body)
    assert written["revision"] == committed["revision"] + 1
    assert problems(json.loads(path.read_text(encoding="utf-8"))) == []


def test_an_equal_body_writes_nothing(committed: dict, tmp_path):
    path = tmp_path / DOCUMENT_FILENAME
    path.write_text(DOCUMENT.read_text(encoding="utf-8"), encoding="utf-8")
    before = path.read_bytes()
    assert write_document(path, body_of(committed))["revision"] == committed["revision"]
    assert path.read_bytes() == before


@pytest.mark.parametrize("section", ["codes", "relayed"])
def test_a_removed_entry_is_breaking_and_refused(committed: dict, tmp_path, section):
    path = tmp_path / DOCUMENT_FILENAME
    path.write_text(DOCUMENT.read_text(encoding="utf-8"), encoding="utf-8")
    before = path.read_bytes()
    body = json.loads(json.dumps(body_of(committed)))
    body[section].pop(sorted(body[section])[0])
    with pytest.raises(BreakingErrorCodeChange):
        write_document(path, body)
    assert path.read_bytes() == before


def test_a_changed_meaning_or_status_is_additive(committed: dict):
    body = json.loads(json.dumps(body_of(committed)))
    first = sorted(body["codes"])[0]
    body["codes"][first]["meaning"] = "reworded"
    body["codes"][first]["statuses"] = body["codes"][first]["statuses"] + [499]
    breaking, additive = classify(body_of(committed), body)
    assert breaking == [] and additive == [f"codes: {first!r} changed"]


def test_a_changed_id_is_breaking(committed: dict):
    body = json.loads(json.dumps(body_of(committed)))
    body["$id"] = "https://hitsai.net/schemas/elsewhere.json"
    assert classify(body_of(committed), body)[0] == ["$id changed"]


# ── the answer contract is unchanged ───────────────────────────────────────────────────────────────


def test_the_answer_contract_does_not_reference_it():
    """W-3 finding item 5 (candidate H), pinned: the answer contract's `external` lists only the documents an answer
    references, and no answer references this one. (`test_answers_contract.py` regenerates the contract with this
    file present and requires it to equal the committed one.)"""
    from src.api.answers_contract import DEFAULT_PATH as ANSWERS
    from src.api.answers_contract import _external_files

    assert DOCUMENT_ID in _external_files()  # the writer sees the file ...
    answers = json.loads(ANSWERS.read_text(encoding="utf-8"))
    assert DOCUMENT_ID not in answers["external"]  # ... and the committed contract does not name it
    assert DOCUMENT_ID not in json.dumps(answers)
