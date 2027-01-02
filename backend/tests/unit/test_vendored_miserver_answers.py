"""miServer's answer contract, `miserver.answer-contract/v1`, is VENDORED byte-identical, never generated (046
FR-046.25, MW12, BR-5).

miServer OWNS `docs/schemas/miserver-answers-v1.json`. miWorkbench carries ONE copy,
`backend/src/mcp_server/vendored/miserver-answers-v1.json` (the path miServer's FR-044.17 `CONSUMERS["miWorkbench"]`
names, TD13). There is no `docs/schemas/` copy: the file is an input of `scripts/generate_output_schemas.py` only, and
the MCP pod does not read it.

TAKEN FROM: miServer commit `4af5c385` on `feat/probe-type-filter` (2026-12-29, operator request: filter probe lists by
head type; revision 31: `architecture`, `hf_id`, `layer` on GET /api/probes and `architecture` on GET /api/probes/events,
rows carry `architecture`; additive). NOT YET ON miServer's main: the ancestor check is red until miServer merges it, and
the pin is then moved to the commit main holds (pin-the-producers-main-commit). Before it: `735274d6` on `main`
(2026-12-28, ENH-019 056 with the 055 barrier halves; revision 30:
barrier steering routes, `ArmedProbeStatus.definition_kind`/`.architecture_type`, `ProbeParityRecord.base_epoch` and
`steer_parity`, the steer-parity sidecar upload; additive). Before it:
`c48133cb` on `main` (2026-12-27, ENH-019 055; revision 29: nonlinear probe fields, head ceiling, weights upload,
additive). Before that: `bff4de51` on `main` (2026-12-13, train 4; revision 12: D2's `context_window` (stated |
no_model | not_stated) on `GET /api/health/inference`, additive). Before it: `847b6000` on `main` (ENH-016 B2, 2026-12-12; revision 11: pseudoinverse swap, workspace-band
budget, pass@k mount acceptance; descriptions only, additive). Before it: `524dd15c` on `main` (ENH-016 048-1 rebased onto 047, 2026-12-10; revision 9,
`content_sha256` c7f87a0f…, file sha256 0727a829…; adds `jlens_claims` (D63) and the BR-121 profile kind; re-vendored
by ENH-016 revendor-W). Before it: `45befbff`. Earlier: `e470051b` on `main` (PW1-S as pushed, 2026-11-30; byte-identical to the train commit
`205c78ef` it was first copied from, which the rebase before the push left off `main`, so CI's checkout could not
show it: run 46507277932, 2026-11-30; revision 5,
`content_sha256` b2010fb5…, file sha256 7a5ab67b…; revision 5 declares the pending `202` of the two newly gated deletes,
`DELETE /api/probes/sessions/{session_id}` and `DELETE /v1/files/{file_id}`, ENH-014 PW1), re-vendored by train PW1r;
re-copy at PW1-S's final head before the push. Before it: `60f3c161` (train CL, 2026-11-29; revision 4,
`content_sha256` f4b6c80b…, file sha256 ff7d9225…; revision 4 types the approval id's `pattern`). Before that: `fbd3ce36` (revision 3, `content_sha256` 994d7e61…; train S-2, pushed
2026-11-28 ET), re-vendored 2026-11-28 by the W1 review. Revision 3 is additive: a `rule_runner` block in
`GET /api/health/detailed`'s answer. History: revision 2 from `05672754` (ENH-011 X-2, 2026-11-28 05:39 ET), which moved
only `external`'s circuit and cluster definition pins to the bytes miWorkbench publishes since X-2 (`7fad8daa…`,
`93d7abf8…`), so `docs/schemas/pinned/` was deleted with it; revision 1 from `origin/main` `4a09a469` (044-1, train S1, live 2026-11-25 22:42 ET),
first copied from branch `feat/044-typed-answers` at `a8ff9281` (046 FTASKS 0.6: byte-identical, `a9178d8a…`).

Two checks:
* the cross-repo pin, through `MISERVER_REPO` (default: the `miServer` sibling), in three states: present → the bytes
  must match; absent → a LOUD skip naming the path and the switch; absent with `MIWORKBENCH_REQUIRE_CROSS_REPO_CHECKS=1`
  (or `MISTUDIO_…`) → fail.  (p9: keep, the suite-wide switch)
* the OFFLINE digest: the copy's own `content_sha256`, recomputed as miServer's TD11 defines it (sha256 of the rendered
  document without `revision` and `content_sha256`; sorted keys, two-space indent, `ensure_ascii=False`, a trailing
  newline). It needs no sibling, so the public mirror still proves the copy is intact.

Controls (046 FTASKS 2.1, M32; 0xcc/reviews/046_controls_2026-11-25.md):
  edit one byte of the vendored copy             → test_the_offline_digest_matches and test_it_is_byte_identical_to_miServer red
  remove one field from a planted sibling copy   → test_a_sibling_copy_that_differs_fails (built in)
"""
from __future__ import annotations

import hashlib
import json
import pathlib

import pytest

from tests.support.cross_repo import REQUIRE_NEW, REQUIRE_SWITCH, require_cross_repo
from tests.support.sibling_repos import miserver_repo

BACKEND = pathlib.Path(__file__).resolve().parents[2]
NAME = "miserver-answers-v1.json"
COPY = BACKEND / "src" / "mcp_server" / "vendored" / NAME
FLAG = REQUIRE_NEW
#: The miServer commit and ref the copy is pinned to (046 FTASKS 2.1; 0.6: 044-1; 2026-11-28: X-2's revision 2, then
#: S-2's revision 3).
#: ENH-014 PW1 (train PW1r): revision 5 from PW1-S.
#: J-Lens write scope (2026-12-19): revision 25 (miServer feat/jlens-write-scope; re-pin if it is rebased).
#: Batch 2026-12-19: revision 26 (miServer batch `258453de`, MCP v1.52; re-cut from producer main at train time).
#: Demo gaps 2026-12-19: revision 27 (miServer feat/demo-gaps-1219 `13216d41`, MCP v1.53, rebased onto main ba537b63;
#: re-pin to the commit miServer's main holds once it is pushed).
#: Operator adapter path 2026-12-23: revision 28 (miServer feat/operator-adapter-apply `eabe430c`, MCP v1.54; re-pin to
#: the commit miServer's main holds once it is pushed: the ancestor check is red until then).
#: ENH-019 070 follow-up (2026-12-28): revision 30 from miServer 056 (`feat/056` `ded54d3f`); re-pin to miServer's main
#: commit once 056 is pushed (pin-the-producers-main-commit).
#: Probe type filter (2026-12-29): revision 31 from miServer feat/probe-type-filter `4af5c385`; re-pin to miServer's main
#: commit once it is pushed (the ancestor check is red until then).
#: ENH-020 057 (2027-01-01): revision 32 from miServer main `f94aba47` (agent status route; additive).
#: ENH-020 058 and later (revendored by script): revision 34 from miServer `66a75840`; new: `POST /v1/messages`,
#: `POST /v1/messages/count_tokens`, `POST /v1/responses`.
SOURCE_COMMIT = "66a75840c0a0133fcf2848904a475b51c00a7c18"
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
            f"miServer's {NAME} is not at {theirs} (set MISERVER_REPO to a miServer checkout; this copy was taken "
            f"from {SOURCE_REF} at {SOURCE_COMMIT}). Skipping is expected on the public mirror; set {FLAG}=1 to make "
            "this a failure."
        )
        if require_cross_repo():
            pytest.fail(message)
        pytest.skip(message)
    assert COPY.read_bytes() == theirs.read_bytes(), (
        f"miWorkbench's vendored {NAME} differs from miServer's at {theirs}. Copy miServer's file INTO {COPY}, update "
        "SOURCE_COMMIT here, and regenerate output_schemas.json (python -m scripts.generate_output_schemas --write): "
        "never edit the copy by hand; miServer owns the contract."
    )


def test_the_copy_is_the_contract_it_claims():
    doc = json.loads(COPY.read_text(encoding="utf-8"))
    assert doc["$id"] == "https://hitsai.net/schemas/" + NAME
    assert doc["kind"] == "miserver.answer-contract/v1"
    assert doc["revision"] >= 1
    assert COPY.read_text(encoding="utf-8") == _render(doc), "the copy is not in the committed byte form"


def test_the_offline_digest_matches():
    """Needs no sibling: on the public mirror this is what proves the copy is intact."""
    doc = json.loads(COPY.read_text(encoding="utf-8"))
    assert _digest(doc) == doc["content_sha256"], (
        f"{COPY}'s content no longer matches its own content_sha256: it was edited by hand. Re-copy miServer's file.")


def test_it_is_byte_identical_to_miServer():
    # Skips on the public mirror by design (no sibling there) — see the module docstring.
    _compare_with_sibling(miserver_repo())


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
    with pytest.raises(AssertionError, match="differs from miServer's"):
        _compare_with_sibling(tmp_path)


def test_the_mirror_keeps_the_vendored_copy():
    """The copy is under `backend/src/`, which the mirror ships; the strip step must not name it."""
    workflow = (BACKEND.parent / ".github" / "workflows" / "sync-to-clean.yml").read_text(encoding="utf-8")
    assert "mcp_server/vendored" not in workflow and NAME not in workflow


def test_the_copy_is_the_one_on_miServers_main_at_its_source_commit():
    """046 FTASKS 0.6: the pinned commit's file, read from miServer's own history, is these bytes. Under the switch an
    absent sibling (or a sibling that lacks the commit) fails; otherwise it skips loudly."""
    import subprocess

    root = miserver_repo()
    shown = subprocess.run(["git", "-C", str(root), "show", f"{SOURCE_COMMIT}:docs/schemas/{NAME}"],
                           capture_output=True, timeout=60)
    if shown.returncode != 0:
        message = f"miServer at {root} cannot show {SOURCE_COMMIT}:docs/schemas/{NAME} (set MISERVER_REPO)"
        if require_cross_repo():
            pytest.fail(message)
        pytest.skip(message)
    assert shown.stdout == COPY.read_bytes(), f"the vendored copy is not miServer's file at {SOURCE_COMMIT}"
    # The commit must be ON miServer's main, not merely present in this clone: a train commit that a rebase left off
    # main is in a local clone and absent from CI's checkout (run 46507277932, 2026-11-30, pinned `205c78ef`).
    main = next((ref for ref in ("origin/main", "main")
                 if subprocess.run(["git", "-C", str(root), "rev-parse", "--verify", "-q", f"{ref}^{{commit}}"],
                                   capture_output=True, timeout=60).returncode == 0), None)
    assert main is not None, f"miServer at {root} has neither origin/main nor main"
    on_main = subprocess.run(["git", "-C", str(root), "merge-base", "--is-ancestor", SOURCE_COMMIT, main],
                             capture_output=True, timeout=60)
    assert on_main.returncode == 0, (
        f"{SOURCE_COMMIT} is not on miServer's {main} at {root}: pin the commit on miServer's main that holds these "
        "bytes (a train commit can be rebased away before its push). If the sibling's main is stale, fetch it.")
