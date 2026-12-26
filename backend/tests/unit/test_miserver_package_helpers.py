"""miServer's package is found under its one name (042 FR-042.36; FTID §3.12; FTASKS 5.5, control K-5.13).

miServer renamed its package at ENH-009 P8 (miServer 041, 2026-11-14). Until 2026-11-27 the helpers in
`tests/support/sibling_repos.py` resolved either name; the old name's branch was then dropped (after-P9 §G item 25,
register DR-20), so a tree holding only the pre-P8 package is NOT a miServer checkout. The two drivers that run inside
miServer's interpreter take the package as an argument instead of guessing, and refuse any other name.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from tests.support import sibling_repos as S

SUPPORT = Path(__file__).resolve().parents[1] / "support"
NEW = S.MISERVER_PACKAGE  # never literals here: test_miserver_package_is_located_by_helper.py
OLD = "mil" "lm"         # the pre-P8 name, only ever as a value the helpers must NOT resolve
DRIVERS = ("miserver_decision_driver.py", "miserver_definition_driver.py")


def _tree(tmp_path: Path, *packages: str) -> Path:
    for pkg in packages:
        (tmp_path / pkg / "services").mkdir(parents=True)
        (tmp_path / pkg / "main.py").write_text("")
    return tmp_path


@pytest.mark.parametrize("layout", [(NEW,), (OLD, NEW)], ids=["miserver-only", "leftover-old-folder"])
def test_package_name_path_import(tmp_path, layout):
    repo = _tree(tmp_path, *layout)
    assert S.miserver_package(repo) == NEW
    assert S.miserver_path(repo, "services", "x.py") == repo / NEW / "services" / "x.py"
    assert S.miserver_path_or_none(repo, "main.py") == repo / NEW / "main.py"
    assert S.miserver_import("core.errors", repo) == f"{NEW}.core.errors"
    assert S.miserver_import(f"{NEW}.services.x", repo) == f"{NEW}.services.x"
    assert S.miserver_import("main", repo) == f"{NEW}.main"
    assert S.miserver_import(NEW, repo) == NEW


def test_a_tree_with_only_the_old_package_is_not_found(tmp_path):
    """The dropped branch (DR-20, 2026-11-27): the pre-P8 package alone resolves to nothing, never to itself."""
    repo = _tree(tmp_path, OLD)
    assert S.miserver_package(repo) is None
    assert S.miserver_path_or_none(repo, "main.py") is None
    with pytest.raises(FileNotFoundError):
        S.miserver_path(repo, "main.py")
    with pytest.raises(FileNotFoundError):
        S.miserver_import("core.errors", repo)


def test_neither_package(tmp_path):
    assert S.miserver_package(tmp_path) is None
    assert S.miserver_path_or_none(tmp_path, "main.py") is None
    with pytest.raises(FileNotFoundError):
        S.miserver_path(tmp_path, "main.py")
    with pytest.raises(FileNotFoundError):
        S.miserver_import("main", tmp_path)


def test_a_folder_without_main_py_is_not_the_package(tmp_path):
    (tmp_path / NEW).mkdir()          # e.g. a half-applied checkout
    assert S.miserver_package(tmp_path) is None


def test_the_package_name():
    assert S.MISERVER_PACKAGE == "miserver"
    assert not hasattr(S, "MISERVER_PACKAGES") and not hasattr(S, "both_packages")


@pytest.mark.parametrize("driver", DRIVERS)
@pytest.mark.parametrize("argv", [[], ["mistudio"], [OLD], [f"{NEW}.main"]],
                         ids=["none", "other-name", "pre-P8-name", "dotted"])
def test_drivers_refuse_missing_argument(tmp_path, driver, argv):
    """Run as the calling tests run them (`python -c <source> …`), outside any miServer checkout."""
    source = (SUPPORT / driver).read_text(encoding="utf-8")
    args = [*argv, str(tmp_path / "cases.json")] if driver == DRIVERS[0] and argv else argv
    proc = subprocess.run([sys.executable, "-I", "-c", source, *args], cwd=tmp_path,
                          capture_output=True, text=True, timeout=60)
    assert proc.returncode == 2, (proc.returncode, proc.stderr[-500:])
    assert "usage:" in proc.stderr and f"{NEW} <" in proc.stderr and OLD not in proc.stderr
