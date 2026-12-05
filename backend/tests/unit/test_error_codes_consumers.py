"""Each consumer's copy of miWorkbench's error-code document is the committed file, or behind it additively (train W-4,
WB-ERROR-CODES-DOC). The same shape as `test_answers_contract_consumers.py`.

`CONSUMERS` names each app that vendors `docs/schemas/miworkbench-error-codes-v1.json`, with its path and state:
* `pending`: the consumer has not vendored it yet; an absent copy passes (W-4 shipped miAssist pending);
* `vendored`: an absent copy fails. miAssist is `vendored` since train W-6 (2026-11-30): its copy is on its main from
  M-4 (`3de5bcd`, pushed 2026-11-29 8:27 PM ET), byte-identical to the committed file. Re-verified by ENH-015 helper A
  (item 6, 2026-12-01): miAssist M-5 (`origin/main` `eef3fe6`) holds revision 2, sha256 `a64c6fe6…`, byte-identical to
  this repository's committed document, which this branch does not move.

A present copy is compared with the committed document through the writer's own rule (`error_codes_document.classify`):
equal passes; an additive difference passes and says the consumer must re-vendor; a breaking one (a code the copy has
and the committed file does not) fails, because a breaking change needs `miworkbench-error-codes-v2.json`. Without the
sibling the test skips loudly; under the cross-repo switch it fails instead.

Beside the copy: every `miworkbench.*` key of miAssist's `src/miassist/guidance/app_errors.yaml` is a registered code,
except `invalid_body`, miAssist's own name for FastAPI's 422 (no code), which must NOT be registered.
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import pytest

from src.api import contract_tools
from src.api.error_codes_document import DOCUMENT_FILENAME, body_of, classify
from src.core import error_codes
from tests.support.cross_repo import require_cross_repo
from tests.support.sibling_repos import miassist_repo

ROOT = Path(__file__).resolve().parents[3]
COMMITTED = ROOT / "docs" / "schemas" / DOCUMENT_FILENAME

#: app -> (its copy's path in its repository, state). miAssist vendors under `docs/schemas/` (its 006 FTID §3.1).
CONSUMERS = {
    "miAssist": ("docs/schemas/" + DOCUMENT_FILENAME, "vendored"),
}
_REPOS = {"miAssist": miassist_repo}
#: miAssist's guidance keys for miWorkbench's errors, and the one that is miAssist's own (no miWorkbench code).
GUIDANCE = "src/miassist/guidance/app_errors.yaml"
MIASSIST_OWN = frozenset({"invalid_body"})


def require_or_skip(message: str) -> None:
    if require_cross_repo():
        pytest.fail(message)
    pytest.skip(message)


def compare(committed: dict, copy: dict | None, state: str) -> tuple[bool, str]:
    """(passes, message) for one consumer's copy."""
    if copy is None:
        if state == "pending":
            return True, "not vendored yet (pending)"
        return False, "the consumer's copy is missing, and it is vendored"
    if copy.get("$id") != committed["$id"]:
        return False, f"the copy's $id is {copy.get('$id')!r}, not {committed['$id']!r}"
    breaking, additive = classify(body_of(copy), body_of(committed))
    if breaking:
        return False, ("breaking under the same major (a breaking change needs miworkbench-error-codes-v2.json):\n"
                       + "\n".join(f"  {c}" for c in breaking))
    if not additive:
        return True, "equal"
    return True, (f"additive: the consumer must re-vendor (its revision {copy.get('revision')}, committed "
                  f"{committed.get('revision')})")


def _repo(app: str) -> Path:
    repo = _REPOS[app]()
    if not repo.is_dir():
        require_or_skip(f"{app} is not checked out beside this repository ({repo}); set its _REPO path")
    return repo


@pytest.mark.parametrize("app", sorted(CONSUMERS))
def test_each_consumers_copy_is_the_committed_document_or_behind_it_additively(app: str):
    path, state = CONSUMERS[app]
    repo = _repo(app)
    committed = json.loads(COMMITTED.read_text(encoding="utf-8"))
    vendored = repo / path
    copy = json.loads(vendored.read_text(encoding="utf-8")) if vendored.is_file() else None
    ok, message = compare(committed, copy, state)
    assert ok, f"{app} ({vendored}): {message}"
    if message.startswith("additive"):
        warnings.warn(f"{app}: {message}", stacklevel=1)


def miworkbench_keys(text: str) -> set[str]:
    import yaml

    doc = yaml.safe_load(text) or {}
    return {key.split(".", 1)[1] for key in (doc.get("errors") or {}) if key.startswith("miworkbench.")}


def test_miassists_guidance_keys_are_registered_codes():
    """miAssist's 5.6a, from this side: each `miworkbench.<code>` guidance key names a code this registry holds."""
    guidance = _repo("miAssist") / GUIDANCE
    if not guidance.is_file():
        require_or_skip(f"miAssist has no {GUIDANCE}")
    keys = miworkbench_keys(guidance.read_text(encoding="utf-8"))
    assert keys, f"{guidance} has no miworkbench.* key: the read found nothing"
    unknown = sorted(keys - set(error_codes.CODES) - MIASSIST_OWN)
    assert not unknown, f"miAssist keys guidance on miWorkbench codes that are not registered: {unknown}"


# ── the comparison itself, on planted copies (no sibling needed) ───────────────────────────────────


@pytest.fixture(scope="module")
def committed() -> dict:
    return json.loads(COMMITTED.read_text(encoding="utf-8"))


def test_an_equal_copy_passes(committed):
    assert compare(committed, json.loads(json.dumps(committed)), "vendored") == (True, "equal")


def test_a_copy_behind_by_a_new_code_passes_and_says_re_vendor(committed):
    behind = json.loads(json.dumps(committed))
    behind["codes"].pop(sorted(behind["codes"])[0])  # the committed file ADDS this code
    ok, message = compare(committed, behind, "vendored")
    assert ok and "re-vendor" in message, message


def test_a_copy_with_a_code_the_committed_file_dropped_fails(committed):
    ahead = json.loads(json.dumps(committed))
    ahead["codes"]["a_code_miworkbench_dropped"] = {"statuses": [409], "meaning": "m", "families": ["wsp"]}
    ok, message = compare(committed, ahead, "vendored")
    assert not ok and "breaking" in message, message


def test_a_copy_under_another_id_fails(committed):
    other = {**json.loads(json.dumps(committed)), "$id": "https://hitsai.net/schemas/elsewhere.json"}
    ok, message = compare(committed, other, "vendored")
    assert not ok and "$id" in message, message


def test_an_absent_copy_passes_only_while_pending(committed):
    assert compare(committed, None, "pending")[0] is True
    assert compare(committed, None, "vendored")[0] is False


def test_the_states_are_this_pushs():
    """W-4 shipped miAssist `pending`; W-6 flips it to `vendored`, its copy being on miAssist's main since M-4
    (`3de5bcd`). Pinned so a flip back to `pending` (which would let a missing copy pass) is seen."""
    assert {app: state for app, (_, state) in CONSUMERS.items()} == {"miAssist": "vendored"}


def test_each_consumer_path_names_this_majors_file():
    for app, (path, _state) in CONSUMERS.items():
        assert Path(path).name == DOCUMENT_FILENAME, app


def test_the_guidance_read_finds_keys_and_drops_the_others():
    text = ("version: 1\nerrors:\n  miworkbench.unknown_body_field: {fix: a}\n  miworkbench.invalid_body: {fix: b}\n"
            "  approval_spent: {fix: c}\n")
    assert miworkbench_keys(text) == {"unknown_body_field", "invalid_body"}


def test_no_sibling_skips_loudly_or_fails_under_the_switch(monkeypatch, tmp_path):
    import tests.unit.test_error_codes_consumers as me
    from tests.support.cross_repo import REQUIRE_NEW, REQUIRE_OLD

    monkeypatch.setitem(me._REPOS, "miAssist", lambda: tmp_path / "absent")
    for switch in (REQUIRE_NEW, REQUIRE_OLD):
        monkeypatch.delenv(switch, raising=False)
    for test in (lambda: me.test_each_consumers_copy_is_the_committed_document_or_behind_it_additively("miAssist"),
                 me.test_miassists_guidance_keys_are_registered_codes):
        with pytest.raises(pytest.skip.Exception):
            test()
    monkeypatch.setenv(REQUIRE_OLD, "1")
    for test in (lambda: me.test_each_consumers_copy_is_the_committed_document_or_behind_it_additively("miAssist"),
                 me.test_miassists_guidance_keys_are_registered_codes):
        with pytest.raises(pytest.fail.Exception):
            test()


def test_the_render_is_the_contract_tools_one(committed):
    assert COMMITTED.read_text(encoding="utf-8") == contract_tools.render(committed)
