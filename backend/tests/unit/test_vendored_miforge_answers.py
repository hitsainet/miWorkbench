"""miForge's answer contract, `miforge.answer-contract/v1`, is VENDORED byte-identical, never generated (046 MF6,
FR-046.31, FTASKS 13.2; pinned as FR-046.25 pins miServer's).

miForge OWNS `docs/schemas/miforge-answers-v1.json` (its 021, FR-021.19). miWorkbench carries ONE copy,
`backend/src/mcp_server/vendored/miforge-answers-v1.json` (the path miForge's `CONSUMERS["miWorkbench"]` names,
`backend/tests/contract/test_answers_contract_consumers.py`). Unlike miServer's and miDataworks' copies, THE MCP POD
READS IT: `src/mcp_server/miforge_client.py` checks every miForge answer the two readers (`gpu_preflight`,
`import_wsp_candidate`) receive against it at run time (operator decision Q3, 2026-11-28). It is also an input of the
generator and of the fake check.

TAKEN FROM (071 barrier branch, 2026-12-28): miForge `review/034-B` `424e1cd8` (revision 52, `content_sha256` 2453369c…;
D50b: barrier `merge` is `lse` only); NOT on miForge `main` until 034-B merges, so the byte-identity test is red by design
until the train re-vendors from `main`. Before it: `review/034-B` `27903d97` (revision 51). Before it: miForge commit `2d9554fa` on `main` (re-verdict routes, `WspReverdictDocument`, approval action `wsp_reverdict`,
2026-12-21; revision 28, `content_sha256` 8f40dcfd…, file sha256 c39fa628…). Before it: miForge commit `e43c5c3c` on `batch/2026-12-19` (miForge batch 2 after its test round, 2026-12-19; revision 27,
`content_sha256` e1ef115b…, file sha256 b347e9ce…; re-cut from producer main at train time: miForge pushes first and this pin is
re-cut to the commit on its `origin/main`). Before it: miForge commit `473c1256` on `a2-build` (A2 integration, 2026-12-19; revision 28, `content_sha256`
524b0a18…, file sha256 0f78663c…; NOT yet on `origin/main`: the train re-copies from main). Before it: miForge commit `230dc93d` on `main` (E7 F1, 2026-12-18; revision 21, `content_sha256`
f86fcc2f…, file sha256 9055d982…; an ancestor of `origin/main` `5798e2c3`). Before it: `14fc6d2c` on `main` (E7 K1, 2026-12-18; revision 20, `content_sha256`
cdbb028f…, file sha256 0578986c…; an ancestor of `origin/main` `c1f9c042`). Before it: `4e658946` on `main` (ENH-018 028-1 CI fix, 2026-12-17; revision 19, `content_sha256`
d1a5ebd2…, file sha256 144c7a2d…; an ancestor of `origin/main` `f42c8c7a`). Before it: `709566b0` on `main` (WSP pre-vision E7 wiring, 2026-12-12; revision 12, `content_sha256`
5e23d458…, file sha256 ae2902ca…; an ancestor of `origin/main` `95835775`). Before it: `eb3244a8` (ENH-016 024-2, 2026-12-10; revision 11, `content_sha256` 489572bf…,
file sha256 fcd30c22…; re-vendored by ENH-016 revendor-W). Before it: `75698c79`. Earlier: `3309e795` (revision 8, ENH-014 PW4: purge routes, `ApprovalViewDoc`, `ApproveBatchResult`; re-vendored 2026-11-30 after the final cross-repo run found the copy one revision behind. Before it: `cc787516` (revision 7, `content_sha256` a53ba125…, file sha256 1cc33876…; revision 7 types
the approval id's `pattern`, train CL, 2026-11-29). Before it, commit `8ea48c4b` (revision 6, `content_sha256` 3c93b9d3…, file sha256 5aba8f5a…; revision 6
types the approval `status` as the code's set, train CL, 2026-11-29), on miForge `origin/main` once its train-CL
commit is pushed. Revision 5 was `e2bba567` (`editor_wait_since`, train F-1, 2026-11-28).

Two checks, as for miServer's copy:
* the cross-repo pin, through `MIFORGE_REPO` (default: the `miForge` sibling), in three states: present → the bytes
  must match; absent → a LOUD skip naming the path and the switch; absent with `MIWORKBENCH_REQUIRE_CROSS_REPO_CHECKS=1`
  (or `MISTUDIO_…`) → fail.  (p9: keep, the suite-wide switch)
* the OFFLINE digest: the copy's own `content_sha256`, recomputed by miForge's rule (FR-021.19, the same as miServer's
  TD11). It needs no sibling, so the public mirror still proves the copy is intact.

Controls (046 FTASKS 13.2; 0xcc/reviews/train_w1_2026-11-28.md, part 2):
  edit one byte of the vendored copy             → test_the_offline_digest_matches and test_it_is_byte_identical_to_miForge red
  remove one route from a planted sibling copy   → test_a_sibling_copy_that_differs_fails (built in)
"""
from __future__ import annotations

import hashlib
import json
import pathlib

import pytest

from tests.support.cross_repo import REQUIRE_NEW, REQUIRE_SWITCH, require_cross_repo
from tests.support.sibling_repos import miforge_repo

BACKEND = pathlib.Path(__file__).resolve().parents[2]
NAME = "miforge-answers-v1.json"
COPY = BACKEND / "src" / "mcp_server" / "vendored" / NAME
FLAG = REQUIRE_NEW
#: The miForge commit and ref the copy is pinned to (revision 12, E7 wiring `709566b0`, an ancestor of miForge
#: `origin/main` `95835775`; before: `eb3244a8`; 046 FTASKS 13.1 pinned revision 5, `e2bba567`, train F-1).
#: 2026-12-21: revision 29 from miForge main e79460aa.
#: 2026-12-23: revision 32 from miForge main 619e668f (save-base answers; byte-identical at 233e6efe).
#: 2026-12-25: revision 39 from miForge main bde09b2d (HF token, agent test repos, save-base jobs).
#: 2026-12-25: revision 40 from miForge main 4570b801 (CheckpointIndexRow.signal_source nullable).
#: 2026-12-25: revision 41 from miForge main e734cbcc (save-base approval action renamed `base_save`).
#: 2026-12-26: revision 42 from miForge main 6afb6155 (submissions, re-scores);
#: 2026-12-27: revision 45 from miForge main cffe0133 (re-score jobs: read, cancel; GPU re-score).
#: 2026-12-27: revision 46 from miForge main be5c550c (verdict measure_device, run practice_device, bundle parity_device).
#: 2026-12-27: revision 47 from miForge main 104feb58.
#: 2026-12-28 (071 barrier branch): revision 52 from miForge review/034-B 424e1cd8 (D50b); NOT on main until 034-B
#: merges: the train re-vendors from main and moves both lines back to `main`.
#: 2026-12-29: revision 57 from miForge main 5ae4bae8 (034-B merged: admission rule, CPU fallback, evaluate_request).
SOURCE_COMMIT = "5ae4bae817f84a35e9e2a1dc5b059f9de6c1b5a3"
SOURCE_REF = "main"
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
            f"miForge's {NAME} is not at {theirs} (set MIFORGE_REPO to a miForge checkout; this copy was taken "
            f"from {SOURCE_REF} at {SOURCE_COMMIT}). Skipping is expected on the public mirror; set {FLAG}=1 to make "
            "this a failure."
        )
        if require_cross_repo():
            pytest.fail(message)
        pytest.skip(message)
    assert COPY.read_bytes() == theirs.read_bytes(), (
        f"miWorkbench's vendored {NAME} differs from miForge's at {theirs}. Copy miForge's file INTO {COPY}, update "
        "SOURCE_COMMIT here, and regenerate output_schemas.json (python -m scripts.generate_output_schemas --write): "
        "never edit the copy by hand; miForge owns the contract."
    )


def test_the_copy_is_the_contract_it_claims():
    doc = json.loads(COPY.read_text(encoding="utf-8"))
    assert doc["$id"] == "https://hitsai.net/schemas/" + NAME
    assert doc["kind"] == "miforge.answer-contract/v1"
    assert doc["revision"] >= 1
    assert COPY.read_text(encoding="utf-8") == _render(doc), "the copy is not in the committed byte form"


def test_the_offline_digest_matches():
    """Needs no sibling: on the public mirror this is what proves the copy is intact."""
    doc = json.loads(COPY.read_text(encoding="utf-8"))
    assert _digest(doc) == doc["content_sha256"], (
        f"{COPY}'s content no longer matches its own content_sha256: it was edited by hand. Re-copy miForge's file.")


def test_it_is_byte_identical_to_miForge():
    # Skips on the public mirror by design (no sibling there) — see the module docstring.
    _compare_with_sibling(miforge_repo())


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
    with pytest.raises(AssertionError, match="differs from miForge's"):
        _compare_with_sibling(tmp_path)


def test_the_mirror_keeps_the_vendored_copy():
    """The copy is under `backend/src/`, which the mirror ships; the strip step must not name it."""
    workflow = (BACKEND.parent / ".github" / "workflows" / "sync-to-clean.yml").read_text(encoding="utf-8")
    assert "mcp_server/vendored" not in workflow and NAME not in workflow


def test_the_copy_is_miForge_file_at_its_source_commit():
    """046 FTASKS 13.1: the pinned commit's file, read from miForge's own history, is these bytes. Under the switch an
    absent sibling (or a sibling that lacks the commit) fails; otherwise it skips loudly."""
    import subprocess

    root = miforge_repo()
    shown = subprocess.run(["git", "-C", str(root), "show", f"{SOURCE_COMMIT}:docs/schemas/{NAME}"],
                           capture_output=True, timeout=60)
    if shown.returncode != 0:
        message = f"miForge at {root} cannot show {SOURCE_COMMIT}:docs/schemas/{NAME} (set MIFORGE_REPO)"
        if require_cross_repo():
            pytest.fail(message)
        pytest.skip(message)
    assert shown.stdout == COPY.read_bytes(), f"the vendored copy is not miForge's file at {SOURCE_COMMIT}"
