"""The cross-repo tests find their siblings from this checkout, not from a home directory.

See `tests/support/sibling_repos.py` for why: the suite moved directories on 2026-10-16 and a
hardcoded default would have turned every byte-identity check into a silent skip.
"""
from __future__ import annotations

import re

import pytest

from tests.support import sibling_repos
from tests.support.sibling_repos import REPO_ROOT, miserver_repo, sibling_repo
from tests.support.source_tree import python_sources

# A suite checkout directly under a home directory's app/. Paths on the k8s node (e.g.
# `/home/sean/app/k8s-millm...`) are remote and not checkouts, so only the repo names match.  # p9: keep, a retired host, named as retired
# Assembled so this file does not match its own scan.
_HOME_APP = re.compile("/home/" + r"[^/\s]+" + "/app/" + r"mi(Studio|LLM|Dataworks|Forge)\b")


def test_repo_root_is_this_checkout():
    assert (REPO_ROOT / "backend" / "tests" / "support" / "sibling_repos.py").is_file()
    assert (REPO_ROOT / "docs" / "schemas").is_dir()


def _expected_default() -> object:
    # miServer's folder (the only candidate since ENH-009 P7; the old `miLLM` folder is not consulted).  # p9: keep, retired-name test
    return sibling_repos.checkouts_parent() / "miServer"


def test_default_is_the_sibling_directory(monkeypatch):
    monkeypatch.delenv("MISERVER_REPO", raising=False)
    assert miserver_repo() == _expected_default()
    assert sibling_repo("miDataworks", "MIDATAWORKS_REPO_UNSET_FOR_TEST") == (
        sibling_repos.checkouts_parent() / "miDataworks"
    )


def test_env_override_wins(monkeypatch, tmp_path):
    monkeypatch.setenv("MISERVER_REPO", str(tmp_path))
    assert miserver_repo() == tmp_path


def test_empty_override_falls_back_to_the_sibling(monkeypatch):
    monkeypatch.setenv("MISERVER_REPO", "")
    assert miserver_repo() == _expected_default()


# ── 042 FR-042.10 (FTASKS 5.1, 18.7): miServer found under its new name only since P7 ────────────────────
@pytest.fixture
def suite_parent(tmp_path, monkeypatch):
    """A temporary parent directory holding this checkout; no sibling env var set."""
    me = tmp_path / "miWorkbench"
    me.mkdir()
    monkeypatch.setattr(sibling_repos, "REPO_ROOT", me)
    monkeypatch.delenv("MISERVER_REPO", raising=False)
    return tmp_path


def test_new_folder_found(suite_parent):
    (suite_parent / "miLLM").mkdir()
    (suite_parent / "miServer").mkdir()
    assert sibling_repos.miserver_repo() == suite_parent / "miServer"


def test_old_folder_not_consulted(suite_parent):
    """INVERTED at P7 (was `test_old_folder_found`): `test_legacy_retired.py::test_millm_repo_alias_gone`."""  # p9: keep, retired-name test
    (suite_parent / "miLLM").mkdir()
    assert sibling_repos.miserver_repo() == suite_parent / "miServer"


def test_missing_sibling_names_the_new_folder(suite_parent):
    assert sibling_repos.miserver_repo() == suite_parent / "miServer"


def test_env_before_folders(suite_parent, monkeypatch, tmp_path):
    (suite_parent / "miServer").mkdir()
    monkeypatch.setenv("MISERVER_REPO", str(tmp_path / "pinned"))
    assert sibling_repos.miserver_repo() == tmp_path / "pinned"


def test_no_test_or_script_hardcodes_a_home_app_path():
    """A checkout path under a home directory breaks the next time the suite moves.

    systemd units are exempt: systemd requires absolute paths. Everything else derives its
    location from its own file.
    """
    offenders = []
    # The test tree through `python_sources` (a transient file another xdist worker deletes is left out).
    candidates = python_sources(REPO_ROOT / "backend" / "tests")
    assert len(candidates) > 500, f"only {len(candidates)} test files found: the scan drifted"
    shells = list(REPO_ROOT.glob("*.sh")) + list((REPO_ROOT / "scripts").rglob("*.sh"))
    candidates += [(path, path.read_text(errors="replace")) for path in shells]
    for path, text in candidates:
        for lineno, line in enumerate(text.splitlines(), 1):
            if _HOME_APP.search(line):
                offenders.append(f"{path.relative_to(REPO_ROOT)}:{lineno}: {line.strip()}")
    assert not offenders, "\n".join(offenders)



# ── debt2 item 5: a linked worktree finds its siblings beside the MAIN checkout ──────────────────────────────────
def _linked_worktree(tmp_path, relative: bool):
    """`suite/miWorkbench` (main, `.git` a directory) and `worktrees/wb-x` (linked, `.git` a `gitdir:` file)."""
    suite = tmp_path / "suite"
    main = suite / "miWorkbench"
    admin = main / ".git" / "worktrees" / "wb-x"
    admin.mkdir(parents=True)
    (admin / "commondir").write_text("../..\n")
    linked = tmp_path / "worktrees" / "wb-x"
    linked.mkdir(parents=True)
    gitdir = str(admin) if not relative else "../../suite/miWorkbench/.git/worktrees/wb-x"
    (linked / ".git").write_text(f"gitdir: {gitdir}\n")
    return suite, main, linked


@pytest.mark.parametrize("relative", [False, True])
def test_a_linked_worktree_resolves_siblings_beside_the_main_checkout(tmp_path, monkeypatch, relative):
    suite, main, linked = _linked_worktree(tmp_path, relative)
    for var in ("MISERVER_REPO", "MIDATAWORKS_REPO", "MIASSIST_REPO", *sibling_repos.SUITE_REPO_ENV):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(sibling_repos, "REPO_ROOT", linked)
    assert sibling_repos.main_worktree(linked) == main
    assert sibling_repos.checkouts_parent() == suite
    assert sibling_repos.miserver_repo() == suite / "miServer"
    assert sibling_repos.midataworks_repo() == suite / "miDataworks"
    assert sibling_repos.miassist_repo() == suite / "miAssist"
    assert sibling_repos.suite_root() == suite


def test_a_main_checkout_is_its_own_parent(tmp_path, monkeypatch):
    _suite, main, _linked = _linked_worktree(tmp_path, relative=False)
    monkeypatch.setattr(sibling_repos, "REPO_ROOT", main)
    assert sibling_repos.main_worktree(main) is None
    assert sibling_repos.checkouts_parent() == main.parent


def test_a_submodule_checkout_is_not_a_linked_worktree(tmp_path, monkeypatch):
    """debt2 review: a submodule's `.git` is a `gitdir:` file too, but its git dir (`<super>/.git/modules/<name>`)
    has no `commondir`. It is no linked worktree: its siblings are the ones beside it, not beside the superproject."""
    sub = tmp_path / "super" / "vendor" / "miWorkbench"
    sub.mkdir(parents=True)
    modules = tmp_path / "super" / ".git" / "modules" / "miWorkbench"
    modules.mkdir(parents=True)
    (sub / ".git").write_text("gitdir: ../../.git/modules/miWorkbench\n")
    monkeypatch.setattr(sibling_repos, "REPO_ROOT", sub)
    assert sibling_repos.main_worktree(sub) is None
    assert sibling_repos.checkouts_parent() == sub.parent


def test_a_worktree_of_a_bare_repository_has_no_main_checkout(tmp_path, monkeypatch):
    """debt2 review: a linked worktree of a BARE repository (`commondir` names `<x>.git`, not a `.git` inside a
    checkout) has no main checkout to sit beside; it falls back to its own parent, never to the bare repo's."""
    bare = tmp_path / "store" / "miWorkbench.git"
    admin = bare / "worktrees" / "wb-y"
    admin.mkdir(parents=True)
    (admin / "commondir").write_text("../..\n")
    linked = tmp_path / "worktrees" / "wb-y"
    linked.mkdir(parents=True)
    (linked / ".git").write_text(f"gitdir: {admin}\n")
    monkeypatch.setattr(sibling_repos, "REPO_ROOT", linked)
    assert sibling_repos.main_worktree(linked) is None
    assert sibling_repos.checkouts_parent() == linked.parent


def test_the_suite_root_variables_new_name_first(tmp_path, monkeypatch):
    monkeypatch.setenv("MISUITE_REPO", str(tmp_path / "old"))
    monkeypatch.setenv("MISTUDIO_SUITE_REPO", str(tmp_path / "new"))
    assert sibling_repos.suite_root() == tmp_path / "new"
    monkeypatch.setenv("MISTUDIO_SUITE_REPO", "")
    assert sibling_repos.suite_root() == tmp_path / "old"
