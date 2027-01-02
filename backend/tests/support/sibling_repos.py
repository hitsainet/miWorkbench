"""Where a sibling suite repo is checked out, for the cross-repo tests.

The suite repos (miWorkbench, miServer, miDataworks, miForge) are checked out side by
side under one parent directory. A cross-repo test compares a file here with its
vendored twin over there, so it needs the sibling's path — and it must find it
from THIS checkout, never from an absolute home-directory path. On 2026-10-16
every repo moved from `~/app/<repo>` to `~/app/miSuite/<repo>` with no symlink  (p9: keep, the suite's old name (history) or its locator variable)
left behind; a hardcoded default would have pointed at a directory that no
longer exists, and every byte-identity check would have SKIPPED rather than
compared — green while checking nothing.

The env override stays: `MISERVER_REPO` points a test at a miServer worktree, which is
how a branch is checked against the miServer it will co-release with. (The old `MILLM_REPO`  (p9: keep, an old variable name, still read or refused by name)
and the old `miLLM` folder name were accepted until ENH-009 P7.)  (p9: keep, rename history)
"""
from __future__ import annotations

import os
import sys
from collections.abc import Sequence
from pathlib import Path

#: This checkout's root: `backend/tests/support/sibling_repos.py` → parents[3].
REPO_ROOT = Path(__file__).resolve().parents[3]


def main_worktree(root: Path) -> Path | None:
    """The main checkout when `root` is a LINKED git worktree (`root/.git` is a `gitdir:` file whose directory's
    `commondir` names the main repository's `.git`), else None. Read from the files, not by running git."""
    dotgit = Path(root) / ".git"
    if not dotgit.is_file():
        return None
    first = dotgit.read_text(encoding="utf-8", errors="replace").strip().splitlines()[:1]
    if not first or not first[0].startswith("gitdir:"):
        return None
    gitdir = Path(first[0][len("gitdir:"):].strip())
    gitdir = gitdir if gitdir.is_absolute() else (Path(root) / gitdir)
    commondir = gitdir / "commondir"
    if not commondir.is_file():
        return None
    common = Path(commondir.read_text(encoding="utf-8").strip())
    common = (common if common.is_absolute() else gitdir / common).resolve()
    return common.parent if common.name == ".git" else None


def checkouts_parent() -> Path:
    """The directory the suite's checkouts sit in: `REPO_ROOT.parent`, or, when this checkout is a linked worktree
    (e.g. `~/app/worktrees/<name>`, where nothing sits beside it), the parent of the main checkout git's common
    directory belongs to (debt2 item 5: 21 cross-repo and doc tests failed or skipped from a worktree)."""
    main = main_worktree(REPO_ROOT)
    return (main if main is not None else REPO_ROOT).parent


def sibling_repo(name: str, env_var: str) -> Path:
    """`$env_var` when it is set and non-empty, else `checkouts_parent() / name`."""
    override = os.environ.get(env_var)
    return Path(override) if override else checkouts_parent() / name


def sibling_repo_of(candidates: Sequence[tuple[str, str]]) -> Path:
    """The first sibling found among `(folder, env_var)` candidates (042 FTID §3.12, FR-042.10).

    Every candidate's env var is tried first (the first non-empty wins), then every folder
    `checkouts_parent() / folder` that exists; with neither, the FIRST candidate's folder, so a
    missing sibling still names the expected path in the skip message. During the rebrand a
    sibling may be checked out under its new or its old name (ENH-009 P1 renames the repos).
    """
    if not candidates:
        raise ValueError("sibling_repo_of needs at least one candidate")
    for _folder, env_var in candidates:
        override = os.environ.get(env_var)
        if override:
            return Path(override)
    parent = checkouts_parent()
    for folder, _env_var in candidates:
        if (parent / folder).is_dir():
            return parent / folder
    return parent / candidates[0][0]


#: miServer (formerly miLLM). The old candidate (`$MILLM_REPO`, the `miLLM` folder) went at ENH-009 P7 (FTASKS 18.7).  # p9: keep, an old variable name, still read or refused by name
MISERVER_CANDIDATES: tuple[tuple[str, str], ...] = (("miServer", "MISERVER_REPO"),)


def miserver_repo() -> Path:
    """The miServer checkout: `$MISERVER_REPO`, else the `miServer` sibling."""
    return sibling_repo_of(MISERVER_CANDIDATES)


#: The variables that name a sibling's interpreter. A worktree or a fresh clone of a sibling has no
#: `venv/` of its own, so a cross-repo test that runs the sibling's code takes its interpreter from here.
MISERVER_PYTHON_ENV = "MISERVER_PYTHON"
MIDATAWORKS_PYTHON_ENV = "MIDATAWORKS_PYTHON"
MIASSIST_PYTHON_ENV = "MIASSIST_PYTHON"


def miserver_python(repo: Path | None = None) -> Path:
    """miServer's interpreter: `$MISERVER_PYTHON` when set and non-empty, else `<repo>/venv/bin/python`.

    The one place a test builds that path (`test_sibling_interpreters.py` fails on another). Until
    2026-11-28 five files built `<repo>/venv/bin/python` themselves and ignored the variable, so
    under the cross-repo switch they FAILED against a sibling clone with no venv (train W5, 13 items).
    """
    override = os.environ.get(MISERVER_PYTHON_ENV)
    if override:
        return Path(override)
    return Path(miserver_repo() if repo is None else repo) / "venv" / "bin" / "python"


#: miServer's package. It was renamed at ENH-009 P8 (miServer 041, 2026-11-14); the lookup read either name until
#: 2026-11-27 (042 FR-042.36), when the old name's branch was dropped (after-P9 §G item 25, register DR-20). A tree
#: holding only the old package is now not a miServer checkout: the caller skips loudly, or fails under the switch.
MISERVER_PACKAGE = "miserver"


def miserver_package(repo: Path) -> str | None:
    """`"miserver"` when miServer's tree holds its package (`miserver/main.py`), else None."""
    return MISERVER_PACKAGE if (Path(repo) / MISERVER_PACKAGE / "main.py").is_file() else None


def miserver_path(repo: Path, *parts: str) -> Path:
    """`<repo>/miserver/<parts…>`; raises when the tree does not hold the package."""
    pkg = miserver_package(repo)
    if pkg is None:
        raise FileNotFoundError(f"{repo} holds no miserver/main.py")
    return Path(repo).joinpath(pkg, *parts)


def miserver_path_or_none(repo: Path, *parts: str) -> Path | None:
    """`miserver_path(repo, *parts)`, or None when the tree does not hold the package (a missing sibling,
    which the caller skips loudly or fails on under the cross-repo switch)."""
    return None if miserver_package(repo) is None else miserver_path(repo, *parts)


def miserver_import(module: str, repo: Path | None = None) -> str:
    """The dotted module name in miServer's package: `"core.errors"` → `"miserver.core.errors"`. A name already
    starting with `miserver.` is kept as it is; `"main"` is the package's own main module."""
    pkg = miserver_package(miserver_repo() if repo is None else repo)
    if pkg is None:
        raise FileNotFoundError("miServer's checkout holds no miserver package")
    if module.startswith(pkg + "."):
        module = module[len(pkg) + 1:]
    if module == pkg:
        return pkg
    return f"{pkg}.{module}"


#: The suite repo's locator: the new name first, then the old one (both read; neither is operator configuration).
SUITE_REPO_ENV = ("MISTUDIO_SUITE_REPO", "MISUITE_REPO")  # p9: keep, the suite's old name (history) or its locator variable


def suite_root() -> Path:
    """The suite planning repo the app repos sit in: `$MISTUDIO_SUITE_REPO`, else `$MISUITE_REPO`, else  (p9: keep, the suite's old name (history) or its locator variable)
    `checkouts_parent()` (the main checkout's parent when this checkout is a linked worktree).

    Since 2026-10-16 the suite-wide agent instructions (the GPU-node SSH route, the
    certificate procedure, the password-auth directive) live in `miSuite/CLAUDE.md`,  (p9: keep, the suite's old name (history) or its locator variable)
    not in each app's. A public mirror has no suite directory around it.
    """
    for env_var in SUITE_REPO_ENV:
        override = os.environ.get(env_var)
        if override:
            return Path(override)
    return checkouts_parent()


def midataworks_repo() -> Path:
    """The miDataworks checkout: `$MIDATAWORKS_REPO`, else the `miDataworks` sibling."""
    return sibling_repo("miDataworks", "MIDATAWORKS_REPO")


def midataworks_python(repo: Path | None = None) -> Path:
    """miDataworks' interpreter: `$MIDATAWORKS_PYTHON` when set and non-empty, else
    `<repo>/backend/.venv/bin/python`."""
    override = os.environ.get(MIDATAWORKS_PYTHON_ENV)
    if override:
        return Path(override)
    return Path(midataworks_repo() if repo is None else repo) / "backend" / ".venv" / "bin" / "python"


#: miForge (the trainer; owns the WSP bundle, patch and run schemas, 044 task 2.3).
MIFORGE_CANDIDATES: tuple[tuple[str, str], ...] = (("miForge", "MIFORGE_REPO"),)


def miforge_repo() -> Path:
    """The miForge checkout: `$MIFORGE_REPO`, else the `miForge` sibling."""
    return sibling_repo_of(MIFORGE_CANDIDATES)


MIFORGE_PYTHON_ENV = "MIFORGE_PYTHON"


def miforge_python(repo: Path | None = None) -> Path:
    """miForge's interpreter: `$MIFORGE_PYTHON` when set and non-empty, else `<repo>/.venv/bin/python`."""
    override = os.environ.get(MIFORGE_PYTHON_ENV)
    if override:
        return Path(override)
    return Path(miforge_repo() if repo is None else repo) / ".venv" / "bin" / "python"


def miassist_repo() -> Path:
    """The miAssist checkout: `$MIASSIST_REPO`, else the `miAssist` sibling (045 FR-6: miAssist owns
    `mistudio.result-language/v1`)."""
    return sibling_repo("miAssist", "MIASSIST_REPO")


def miassist_python() -> Path:
    """The interpreter that loads miAssist's route registry: `$MIASSIST_PYTHON` when set and non-empty, else THIS
    interpreter. miAssist's registry (`miassist.adapters.routes`) imports only httpx (with its dependencies) and the
    standard library at load, which this backend's environment holds, and a miAssist clone has no venv (train W-3)."""
    override = os.environ.get(MIASSIST_PYTHON_ENV)
    return Path(override) if override else Path(sys.executable)
