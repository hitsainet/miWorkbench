"""miDataworks' answer contract, `midataworks.answer-contract/v1`, is VENDORED byte-identical, never generated (046
FR-046.29, FTASKS 11.1 and 11.3; pinned as FR-046.25 pins miServer's).

miDataworks OWNS `docs/schemas/midataworks-answers-v1.json` (its 023, FR-023.20). miWorkbench carries ONE copy,
`backend/src/mcp_server/vendored/midataworks-answers-v1.json` (the path miDataworks' `CONSUMERS["miWorkbench"]`
names, `backend/tests/unit/contract/test_answers_contract_consumers.py`). There is no `docs/schemas/` copy: the file
is an input of `scripts/generate_output_schemas.py` and of the fake check (`tests/support/contract_fakes.py`) only,
and the MCP pod does not read it.

TAKEN FROM: miDataworks commit `f0980a54` on `main` (ENH-016 026, ENH016-DW-ANS1, 2026-12-09; revision 10,
`content_sha256` 6df6e31b…, file sha256 4e132a40…; re-vendored by ENH-016 revendor-W). Before it: `642316c4`.
Earlier: `c01f637a` (train D-4, 2026-11-29, on `origin/main` at `992741f7`; revision 6,
`content_sha256` fb88b290…, file sha256 74210ba3…; revisions 5 and 6 add `RevisionOut.carried_declarations`, always
sent, and the route `POST /api/v1/recipes/{recipe_id}/revisions/lower-floor`, both additive; re-vendored by the
combined release round's review, debt D4-DEBT-2). Before it, commit `edd7caf0` (train CL, 2026-11-29; revision 4,
`content_sha256` 0a03b801…, file sha256 bd75815d…; revision 4 types the approval id's `pattern`). Before it, commit `f2c850f6` (revision 3, `content_sha256` f69d54aa…, file sha256
9e5d2f6c…; revision 3 types `token_tier`, the journey `step` and the publish check `outcome` as the code's sets), on
miDataworks `origin/main` once its train-CL commits are pushed. Before it: `2e172f65` (train D-1, pushed 2026-11-28; revision 2,
`content_sha256` b5582651…, file sha256 6941c28f…; revision 2 adds `visibility_floor` to the version reads, ENH-011
DW-2). History, the same day: first vendored from the train branch `train/d1-2026-11-28` at `334f68ce` (revision 1,
c2791db1…), then from its review branch `review/d1-2026-11-28` at `647348f3` (revision 2, these bytes), which D-1's
push brought to `main` unchanged.

Two checks, as for miServer's copy:
* the cross-repo pin, through `MIDATAWORKS_REPO` (default: the `miDataworks` sibling), in three states: present →
  the bytes must match; absent → a LOUD skip naming the path and the switch; absent with
  `MIWORKBENCH_REQUIRE_CROSS_REPO_CHECKS=1` (or `MISTUDIO_…`) → fail.  (p9: keep, the suite-wide switch)
* the OFFLINE digest: the copy's own `content_sha256`, recomputed by miDataworks' rule (miServer's TD11: sha256 of the
  rendered document without `revision` and `content_sha256`; sorted keys, two-space indent, `ensure_ascii=False`, a
  trailing newline). It needs no sibling, so the public mirror still proves the copy is intact.

Controls (046 FTASKS 11.3; 0xcc/reviews/train_w1_2026-11-28.md, part 2):
  edit one byte of the vendored copy             → test_the_offline_digest_matches and test_it_is_byte_identical_to_miDataworks red
  remove one route from a planted sibling copy   → test_a_sibling_copy_that_differs_fails (built in)
"""
from __future__ import annotations

import hashlib
import json
import pathlib

import pytest

from tests.support.cross_repo import REQUIRE_NEW, REQUIRE_SWITCH, require_cross_repo
from tests.support.sibling_repos import midataworks_repo

BACKEND = pathlib.Path(__file__).resolve().parents[2]
NAME = "midataworks-answers-v1.json"
COPY = BACKEND / "src" / "mcp_server" / "vendored" / NAME
FLAG = REQUIRE_NEW
#: The miDataworks commit and ref the copy is pinned to (046 FTASKS 11.1: train D-1, on `origin/main`).
SOURCE_COMMIT = "f0f6a561"
SOURCE_REF = "origin/main"
UNDIGESTED = ("revision", "content_sha256")


def _render(doc: dict) -> str:
    return json.dumps(doc, indent=2, sort_keys=True, ensure_ascii=False) + "\n"


def _digest(doc: dict) -> str:
    return hashlib.sha256(_render({k: v for k, v in doc.items() if k not in UNDIGESTED}).encode("utf-8")).hexdigest()


def _theirs(root: pathlib.Path) -> pathlib.Path:
    return root / "docs" / "schemas" / NAME


def _compare_with_sibling(root: pathlib.Path) -> None:
    theirs = _theirs(root)
    if not theirs.is_file():
        message = (
            f"miDataworks' {NAME} is not at {theirs} (set MIDATAWORKS_REPO to a miDataworks checkout; this copy was taken "
            f"from {SOURCE_REF} at {SOURCE_COMMIT}). Skipping is expected on the public mirror; set {FLAG}=1 to make "
            "this a failure."
        )
        if require_cross_repo():
            pytest.fail(message)
        pytest.skip(message)
    assert COPY.read_bytes() == theirs.read_bytes(), (
        f"miWorkbench's vendored {NAME} differs from miDataworks' at {theirs}. Copy miDataworks' file INTO {COPY}, update "
        "SOURCE_COMMIT here, and regenerate output_schemas.json (python -m scripts.generate_output_schemas --write): "
        "never edit the copy by hand; miDataworks owns the contract."
    )


def test_the_copy_is_the_contract_it_claims():
    doc = json.loads(COPY.read_text(encoding="utf-8"))
    assert doc["$id"] == "https://hitsai.net/schemas/" + NAME
    assert doc["kind"] == "midataworks.answer-contract/v1"
    assert doc["revision"] >= 1
    assert COPY.read_text(encoding="utf-8") == _render(doc), "the copy is not in the committed byte form"


def test_the_offline_digest_matches():
    """Needs no sibling: on the public mirror this is what proves the copy is intact."""
    doc = json.loads(COPY.read_text(encoding="utf-8"))
    assert _digest(doc) == doc["content_sha256"], (
        f"{COPY}'s content no longer matches its own content_sha256: it was edited by hand. Re-copy miDataworks' file.")


def test_it_is_byte_identical_to_miDataworks():
    # Skips on the public mirror by design (no sibling there) — see the module docstring.
    _compare_with_sibling(midataworks_repo())


def test_an_absent_sibling_SKIPS_loudly(tmp_path, monkeypatch):
    for switch in REQUIRE_SWITCH:
        monkeypatch.delenv(switch, raising=False)
    with pytest.raises(pytest.skip.Exception) as skipped:
        _compare_with_sibling(tmp_path)
    assert str(_theirs(tmp_path)) in str(skipped.value) and FLAG in str(skipped.value)
    assert SOURCE_COMMIT in str(skipped.value)


def test_an_absent_sibling_FAILS_under_the_flag(tmp_path, monkeypatch):
    monkeypatch.setenv(FLAG, "1")
    with pytest.raises(pytest.fail.Exception):
        _compare_with_sibling(tmp_path)


def test_a_sibling_copy_that_differs_fails(tmp_path):
    """FR-046.25 NC1, built in: a planted sibling copy with one field removed fails the pin."""
    doc = json.loads(COPY.read_text(encoding="utf-8"))
    key = sorted(doc["responses"])[0]
    del doc["responses"][key]
    planted = _theirs(tmp_path)
    planted.parent.mkdir(parents=True)
    planted.write_text(_render(doc), encoding="utf-8")
    with pytest.raises(AssertionError, match="differs from miDataworks'"):
        _compare_with_sibling(tmp_path)


def test_the_mirror_keeps_the_vendored_copy():
    """The copy is under `backend/src/`, which the mirror ships; the strip step must not name it."""
    workflow = (BACKEND.parent / ".github" / "workflows" / "sync-to-clean.yml").read_text(encoding="utf-8")
    assert "mcp_server/vendored" not in workflow and NAME not in workflow


def test_the_copy_is_miDataworks_file_at_its_source_commit():
    """046 FTASKS 11.1: the pinned commit's file, read from miDataworks' own history, is these bytes. Under the switch an
    absent sibling (or a sibling that lacks the commit) fails; otherwise it skips loudly."""
    import subprocess

    root = midataworks_repo()
    shown = subprocess.run(["git", "-C", str(root), "show", f"{SOURCE_COMMIT}:docs/schemas/{NAME}"],
                           capture_output=True, timeout=60)
    if shown.returncode != 0:
        message = f"miDataworks at {root} cannot show {SOURCE_COMMIT}:docs/schemas/{NAME} (set MIDATAWORKS_REPO)"
        if require_cross_repo():
            pytest.fail(message)
        pytest.skip(message)
    assert shown.stdout == COPY.read_bytes(), f"the vendored copy is not miDataworks' file at {SOURCE_COMMIT}"
