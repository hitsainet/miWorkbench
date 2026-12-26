"""ENH-015: the vendored suite contract `mistudio.mcp-client-approval/v1` and its conformance cases (FTDD 049 §3).

Three pins, per file:

1. offline, always: the committed form (sorted keys, two-space indent, `ensure_ascii=False`, trailing newline) and its
   `content_sha256` (sha256 of that rendering without `revision` and `content_sha256`), plus the cases' pin to the
   contract's digest;
2. byte identity with the suite repo's file at `SOURCE_COMMIT` and at the suite checkout (`tests.support.sibling_repos.suite_root()`);
3. `SOURCE_COMMIT` is an ancestor of the suite's `origin/main` (`git merge-base --is-ancestor`): a contract taken from
   an unmerged branch is refused.

Without the suite checkout (the public mirror) 2 and 3 skip loudly; under the cross-repo switch (`tests.support.cross_repo.require_cross_repo()`)
they fail instead.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

import pytest

from tests.support.sibling_repos import REPO_ROOT

SOURCE_COMMIT = "471ab2e2"
FILES = {
    "docs/schemas/mistudio-mcp-client-approval-v1.json": (
        "a0c044f99f36bb035d1dd977e63eb2a4802fb071f04d7e1ff5e3a2fe2339b97f",
        "689141196708d05e50beba1eec03acf76cec3d585008bcc54ac0b376679350a6"),
    "docs/schemas/mistudio-mcp-client-approval-cases-v1.json": (
        "7af23c078ec3bffcd43d7ff23f80a3ae945606d9b787ecaadcc450c0f7b296a5",
        "3c64907bbcae15bf278c856a1abfc49e5aa30e00bdaed54f80e049e6e91e00aa"),
}


def _render(doc) -> str:
    return json.dumps(doc, indent=2, sort_keys=True, ensure_ascii=False) + "\n"


def _digest(doc) -> str:
    body = {k: v for k, v in doc.items() if k not in ("revision", "content_sha256")}
    return hashlib.sha256(_render(body).encode("utf-8")).hexdigest()


def _required() -> bool:
    from tests.support.cross_repo import require_cross_repo

    return require_cross_repo()


def _suite() -> Path:
    from tests.support.sibling_repos import suite_root

    root = suite_root()
    if not (root / ".git").exists():
        message = f"the suite repo is not checked out at {root} (set MISUITE_REPO)"
        if _required():
            pytest.fail(message)
        pytest.skip(message)
    return root


@pytest.mark.parametrize("rel", sorted(FILES))
def test_committed_form_and_content_digest(rel):
    text = (REPO_ROOT / rel).read_text(encoding="utf-8")
    doc = json.loads(text)
    assert text == _render(doc), f"{rel} is not in the committed form"
    content, file_sha = FILES[rel]
    assert doc["content_sha256"] == content == _digest(doc)
    assert hashlib.sha256(text.encode("utf-8")).hexdigest() == file_sha


def test_cases_pin_this_contract():
    contract = json.loads((REPO_ROOT / "docs/schemas/mistudio-mcp-client-approval-v1.json").read_text())
    cases = json.loads((REPO_ROOT / "docs/schemas/mistudio-mcp-client-approval-cases-v1.json").read_text())
    assert cases["contract"]["content_sha256"] == contract["content_sha256"]
    assert cases["contract"]["kind"] == contract["kind"] == "mistudio.mcp-client-approval/v1"
    assert contract["apps"]["miworkbench"]["token_prefix"] == "mwb"
    assert contract["apps"]["miworkbench"]["agent_header"] == "X-MiStudio-Agent"


@pytest.mark.parametrize("rel", sorted(FILES))
def test_byte_identical_with_the_suite(rel):
    suite = _suite()
    ours = (REPO_ROOT / rel).read_bytes()
    at_commit = subprocess.run(["git", "-C", str(suite), "show", f"{SOURCE_COMMIT}:{rel}"], capture_output=True,
                               check=True).stdout
    assert ours == at_commit, f"{rel} differs from the suite's file at {SOURCE_COMMIT}"
    assert ours == (suite / rel).read_bytes(), f"{rel} differs from the suite checkout's file"


def test_source_commit_is_on_the_suites_main():
    suite = _suite()
    r = subprocess.run(["git", "-C", str(suite), "merge-base", "--is-ancestor", SOURCE_COMMIT, "origin/main"],
                       capture_output=True)
    assert r.returncode == 0, f"{SOURCE_COMMIT} is not an ancestor of the suite's origin/main: {r.stderr!r}"
