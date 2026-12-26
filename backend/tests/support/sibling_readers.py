"""The test files that read miForge's or miDataworks' tree, for `backend-tests.yml`'s `sibling-cross-repo` job
(operator decision, 2026-12-21: the private CI checks out the siblings so these run instead of skipping).

The shards check out no sibling, so every one of these files SKIPS its sibling half there (loudly). The job checks out
`Onegaishimas/miForge`, `Onegaishimas/miDataworks` and `Onegaishimas/miServer`, builds miDataworks' interpreter, sets
`MIWORKBENCH_REQUIRE_CROSS_REPO_CHECKS=1` and runs exactly the files this module lists: there, an absent or unreadable
sibling is a failure, never a skip. miServer readers run in `miserver-cross-repo` (`tests/support/miserver_readers.py`);
a file that reads miServer AND miForge/miDataworks is listed here too, and miServer is checked out here for it.

DERIVED, not listed, by the rules of `miserver_readers` with the miForge and miDataworks names: a test file is a reader
when it imports or reads one of their locators (`miforge_repo`, `MIFORGE_CANDIDATES`, `midataworks_repo`,
`midataworks_python`, `MIDATAWORKS_PYTHON_ENV`), names their variables as strings, builds a path with a `"miForge"`
or `"miDataworks"` part, or imports a support module that does. Read with `ast`.

Run as `python -m tests.support.sibling_readers` (from `backend/`): the paths, one per line.
"""
from __future__ import annotations

import ast
import sys
from pathlib import Path

from tests.support import miserver_readers as mr
from tests.support.source_tree import python_sources

LOCATORS = frozenset({"miforge_repo", "miforge_python", "MIFORGE_PYTHON_ENV", "MIFORGE_CANDIDATES", "midataworks_repo", "midataworks_python",
                      "MIDATAWORKS_PYTHON_ENV"})
VARIABLES = frozenset({"MIFORGE_REPO", "MIFORGE_PYTHON", "MIDATAWORKS_REPO", "MIDATAWORKS_PYTHON"})
FOLDERS = frozenset({"miForge", "miDataworks"})
#: The locator module and the selectors name every locator by definition; neither makes its importers readers.
NOT_READING_MODULES = frozenset({"sibling_repos", "miserver_readers", "sibling_readers", "cross_repo", "source_tree"})

#: Readers this job cannot run, with the reason.
NEEDS_MORE_THAN_THE_CHECKOUTS: dict[str, str] = {
    "test_old_pages_path_is_unlinked.py": "reads all six suite repositories (hitsai.net and miStudioMarket too) and "
                                          "the suite repo's rebrand census",
}


def _is_folder(node: ast.AST) -> bool:
    return isinstance(node, ast.Constant) and node.value in FOLDERS


def _builds_sibling_path(tree: ast.AST) -> bool:
    for node in ast.walk(tree):
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
            if any(_is_folder(op) for op in mr._div_operands(node)):
                return True
        if isinstance(node, ast.Call):
            fn = node.func
            name = fn.id if isinstance(fn, ast.Name) else fn.attr if isinstance(fn, ast.Attribute) else None
            if name in mr.PATH_CALLS and any(_is_folder(a) for a in node.args):
                return True
    return False


def _reads_sibling(tree: ast.AST, reading_modules: frozenset[str] = frozenset()) -> bool:
    imported = mr._imported(tree)
    if set(imported) & reading_modules:
        return True
    if imported.get("sibling_repos", set()) & LOCATORS:
        return True
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr in LOCATORS:
            return True
        if isinstance(node, ast.Constant) and node.value in VARIABLES:
            return True
    return _builds_sibling_path(tree)


def reading_modules() -> frozenset[str]:
    sources = {p.stem: ast.parse(text, filename=str(p)) for p, text in python_sources(mr.SUPPORT, recursive=False)
               if p.stem not in NOT_READING_MODULES and not p.name.startswith("test_")}
    found: frozenset[str] = frozenset()
    while True:
        more = frozenset(m for m, tree in sources.items() if _reads_sibling(tree, found))
        if more == found:
            return found
        found = more


def readers() -> list[str]:
    """Every test file that reads miForge's or miDataworks' tree, as `tests/<…>/<name>` (relative to `backend/`)."""
    modules = reading_modules()
    return sorted(rel for rel, tree in mr._test_sources() if _reads_sibling(tree, modules))


def job_files() -> list[str]:
    return [f for f in readers() if Path(f).name not in NEEDS_MORE_THAN_THE_CHECKOUTS]


def main() -> int:
    files = job_files()
    if not files:
        print("no miForge- or miDataworks-reading test file found: the selector is blind", file=sys.stderr)
        return 1
    print("\n".join(files))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
