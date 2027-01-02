"""The test files that read miServer's tree, for `backend-tests.yml`'s `miserver-cross-repo` job (train W-7, 2026-11-30;
ENH-014 PW0 Q-E2, decision ENH014-D11a).

No other job checks out miServer, so in the shards every one of these files SKIPS its miServer half (loudly). The job
checks out `Onegaishimas/miServer`, builds miServer's interpreter, sets `MIWORKBENCH_REQUIRE_CROSS_REPO_CHECKS=1` and
runs exactly the files this module lists: there, an absent or unreadable miServer is a failure, never a skip.
`test_mcp_miserver_route_parity.py` (miServer's live routes against this repo's deployed relays) is among them; until
W-7 it had never run in CI.

DERIVED, not listed. A test file under `backend/tests/` (not `integration/`, which no CI job runs) is a reader when it
* imports one of `tests/support/sibling_repos.py`'s miServer locators, or reads one as an attribute;
* imports a support module that is itself a reader by these rules (derived too: `miserver_hints` today);
* names a miServer variable (`MISERVER_REPO`, `MISERVER_PYTHON`) as a string; or
* builds a path with a `"miServer"` part (an operand of `/`, or an argument of `Path`, `joinpath`, `os.path.join`).
Read with `ast`, so a comment or a docstring naming a locator selects nothing.

FAIL, NEVER OMIT (W-7 review): a selector over source cannot see every way a test reaches a sibling, so it also
classifies every file that reads the cross-repo switch (`tests/support/cross_repo.py`, the switch's only reader by
`test_cross_repo_flag.py`) or a locator that can reach ANY sibling (`sibling_repo`, `sibling_repo_of`, `suite_root`).
Each must be a miServer reader, name another sibling's own locator, or carry a reason in `NOT_MISERVER`. Anything else
is UNCLASSIFIED: `python -m tests.support.miserver_readers` then exits non-zero (the CI job fails before pytest runs)
and `test_miserver_cross_repo_job.py` is red in every shard, instead of the file silently skipping its miServer half
everywhere. `NEEDS_MORE_THAN_MISERVER` holds the readers that also need siblings this job does not check out.

Run as `python -m tests.support.miserver_readers` (from `backend/`): the paths, one per line.
"""
from __future__ import annotations

import ast
import sys
from pathlib import Path

from tests.support.source_tree import python_sources

BACKEND = Path(__file__).resolve().parents[2]
TESTS = BACKEND / "tests"
SUPPORT = TESTS / "support"
#: No CI job runs these (`backend-tests.yml` passes `--ignore=tests/integration`).
NOT_SCANNED = frozenset({"integration"})

#: `tests/support/sibling_repos.py`'s miServer locators.
LOCATORS = frozenset({"miserver_repo", "miserver_python", "miserver_package", "miserver_path", "miserver_path_or_none",
                      "miserver_import", "MISERVER_CANDIDATES", "MISERVER_PYTHON_ENV"})
#: The miServer variables a test could read itself instead of through a locator.
VARIABLES = frozenset({"MISERVER_REPO", "MISERVER_PYTHON"})
#: Another sibling's own locators: a switch reader that names one of these reads that sibling.
OTHER_LOCATORS = frozenset({"midataworks_repo", "midataworks_python", "MIDATAWORKS_PYTHON_ENV", "miforge_repo",
                            "MIFORGE_CANDIDATES", "miassist_repo", "miassist_python", "MIASSIST_PYTHON_ENV"})
#: Locators that can reach any sibling, miServer included (`suite_root() / "miServer"`).
GENERIC_LOCATORS = frozenset({"sibling_repo", "sibling_repo_of", "suite_root"})
#: The cross-repo switch's readers (`tests/support/cross_repo.py`).
SWITCH = frozenset({"require_cross_repo", "REQUIRE_NEW", "REQUIRE_OLD", "REQUIRE_SWITCH"})
FOLDER = "miServer"
PATH_CALLS = frozenset({"Path", "PurePath", "joinpath", "join"})
#: The locator module and this module name every locator by definition; neither makes its importers readers.
NOT_READING_MODULES = frozenset({"sibling_repos", "miserver_readers", "cross_repo", "source_tree"})

#: Readers this job cannot run, with the reason (they run where every sibling is checked out).
NEEDS_MORE_THAN_MISERVER: dict[str, str] = {
    "test_old_pages_path_is_unlinked.py": "reads all six suite repositories (miDataworks, miForge, hitsai.net, "
                                          "miStudioMarket too) and the suite repo's rebrand census",
}

#: Files that read the switch or a generic locator and read nothing of miServer's, each with the reason. Checked by
#: `test_miserver_cross_repo_job.py`: an entry must still be such a file, and must not be a reader.
NOT_MISERVER: dict[str, str] = {
    "test_mcp_client_approval_contract_pin.py": "suite_root() for the suite repo's ENH-015 contract and its origin/main (the pin's byte identity and ancestry), not miServer",
    "test_cross_repo_flag.py": "the switch's own guard: it reads every test file's switch names, not a sibling's tree",
    "test_sibling_cross_repo_job.py": "pins the sibling-cross-repo CI job's workflow text (switch, secrets, paths), not a "
                                      "sibling's tree",
    "test_docs_match_behaviour.py": "suite_root() for the suite repo's CLAUDE.md (the GPU-node access text), not miServer",
    "test_legacy_identifiers_export.py": "suite_root() for the suite's rebrand census, which regenerates THIS repo's "
                                         "legacy-identifier export (MISTUDIO_REPO is this checkout), not miServer's",
}


def _imported(tree: ast.AST) -> dict[str, set[str]]:
    """`{support module: names}` this file takes from `tests.support` (a module imported whole is under its own name,
    with the name `*`), plus attribute reads `<module>.<name>` on a name bound to a support module."""
    out: dict[str, set[str]] = {}
    bound: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            if node.module == "tests.support":
                for a in node.names:
                    out.setdefault(a.name, set()).add("*")
                    bound[a.asname or a.name] = a.name
            elif node.module.startswith("tests.support."):
                out.setdefault(node.module.split(".")[2], set()).update(a.name for a in node.names)
        elif isinstance(node, ast.Import):
            for a in node.names:
                if a.name.startswith("tests.support."):
                    mod = a.name.split(".")[2]
                    out.setdefault(mod, set()).add("*")
                    if a.asname:
                        bound[a.asname] = mod
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            base = node.value
            if isinstance(base, ast.Name) and base.id in bound:
                out.setdefault(bound[base.id], set()).add(node.attr)
            elif (isinstance(base, ast.Attribute) and isinstance(base.value, ast.Attribute)
                  and isinstance(base.value.value, ast.Name) and base.value.value.id == "tests"
                  and base.value.attr == "support"):
                out.setdefault(base.attr, set()).add(node.attr)
    return out


def _div_operands(node: ast.AST) -> list[ast.AST]:
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
        return _div_operands(node.left) + _div_operands(node.right)
    return [node]


def _is_folder(node: ast.AST) -> bool:
    return isinstance(node, ast.Constant) and node.value == FOLDER


def _builds_miserver_path(tree: ast.AST) -> bool:
    for node in ast.walk(tree):
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
            if any(_is_folder(op) for op in _div_operands(node)):
                return True
        if isinstance(node, ast.Call):
            fn = node.func
            name = fn.id if isinstance(fn, ast.Name) else fn.attr if isinstance(fn, ast.Attribute) else None
            if name in PATH_CALLS and any(_is_folder(a) for a in node.args):
                return True
    return False


def _names(tree: ast.AST) -> set[str]:
    """Every name this file takes from any support module, by import or by attribute."""
    return {n for names in _imported(tree).values() for n in names}


def _reads_miserver(tree: ast.AST, reading_modules: frozenset[str] = frozenset({"miserver_hints"})) -> bool:
    imported = _imported(tree)
    if set(imported) & reading_modules:
        return True
    if imported.get("sibling_repos", set()) & LOCATORS:
        return True
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr in LOCATORS:
            return True
        if isinstance(node, ast.Constant) and node.value in VARIABLES:
            return True
    return _builds_miserver_path(tree)


def reading_modules() -> frozenset[str]:
    """The support modules that read miServer's tree themselves (by the same rules), to a fixed point."""
    sources = {p.stem: ast.parse(text, filename=str(p)) for p, text in python_sources(SUPPORT, recursive=False)
               if p.stem not in NOT_READING_MODULES and not p.name.startswith("test_")}
    found: frozenset[str] = frozenset()
    while True:
        more = frozenset(m for m, tree in sources.items() if _reads_miserver(tree, found))
        if more == found:
            return found
        found = more


def _test_sources() -> list[tuple[str, ast.AST]]:
    out = []
    for path, text in python_sources(TESTS, "test_*.py"):
        rel = path.relative_to(BACKEND)
        if rel.parts[1] in NOT_SCANNED or path.parent == SUPPORT:
            continue
        out.append((rel.as_posix(), ast.parse(text, filename=str(path))))
    return out


def readers() -> list[str]:
    """Every test file that reads miServer's tree, as `tests/<…>/<name>` (relative to `backend/`)."""
    modules = reading_modules()
    return sorted(rel for rel, tree in _test_sources() if _reads_miserver(tree, modules))


def unclassified() -> list[str]:
    """Files that read the cross-repo switch or a generic locator but are not a miServer reader, name no other
    sibling's locator and carry no `NOT_MISERVER` reason: the files this selector could be silently omitting."""
    modules = reading_modules()
    out = []
    for rel, tree in _test_sources():
        names = _names(tree)
        if not names & (SWITCH | GENERIC_LOCATORS) or _reads_miserver(tree, modules):
            continue
        if Path(rel).name in NOT_MISERVER:
            continue
        if names & GENERIC_LOCATORS or not names & OTHER_LOCATORS:
            out.append(rel)
    return sorted(out)


def job_files() -> list[str]:
    """The files the `miserver-cross-repo` job runs: every reader but `NEEDS_MORE_THAN_MISERVER`."""
    return [f for f in readers() if Path(f).name not in NEEDS_MORE_THAN_MISERVER]


def main() -> int:
    stray = unclassified()
    if stray:
        print("cross-repo test files this selector cannot classify (a miServer reader it would omit?): "
              + ", ".join(stray) + ". Read miServer through tests/support/sibling_repos.py's miServer locators, or "
              "add the file to NOT_MISERVER in tests/support/miserver_readers.py with its reason.", file=sys.stderr)
        return 1
    files = job_files()
    if not files:
        print("no miServer-reading test file found: the selector is blind", file=sys.stderr)
        return 1
    print("\n".join(files))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
