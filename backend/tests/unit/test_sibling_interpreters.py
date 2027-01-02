"""A cross-repo test takes a sibling's interpreter from one helper, which honours `MISERVER_PYTHON` / `MIDATAWORKS_PYTHON`.

Train W5 (2026-11-27): five files built `<miServer>/venv/bin/python` themselves and ignored `MISERVER_PYTHON`, so
under the cross-repo switch 13 items FAILED against a sibling clone (a clone has no `venv/`) while the files beside
them, which read the variable, ran. Every such path now comes from `tests.support.sibling_repos.miserver_python` /
`midataworks_python`. The scan below fails when a test builds a `venv` interpreter path anywhere else.

The scan reads the tree through `source_tree.python_sources` (a transient file another xdist worker deletes is skipped)
and parses each file; it looks for a `/` path join or an `os.path.join` with a `"venv"` / `".venv"` part. It is not
allowed to pass by matching nothing: `test_the_scan_sees_the_helpers_own_path` requires it to find the helper's own
joins, and `test_the_scan_flags_a_hard_coded_interpreter` feeds it the exact form the five files used.
"""
from __future__ import annotations

import ast
from pathlib import Path

import pytest

from tests.support import sibling_repos
from tests.support.sibling_repos import midataworks_python, miforge_python, miserver_python
from tests.support.source_tree import python_sources

TESTS = Path(__file__).resolve().parents[1]
HELPER = TESTS / "support" / "sibling_repos.py"
#: The helper builds the two paths; this file spells them out to check the helper and the scan.
EXEMPT = {HELPER, Path(__file__).resolve()}
VENV_PARTS = {"venv", ".venv"}


def _div_operands(node: ast.AST) -> list[ast.AST]:
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
        return _div_operands(node.left) + _div_operands(node.right)
    return [node]


def _is_venv_part(node: ast.AST) -> bool:
    return isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value in VENV_PARTS


def venv_joins(text: str) -> list[int]:
    """Line numbers of every `a / "venv" / …` or `os.path.join(…, "venv", …)` in `text`."""
    lines = []
    tree = ast.parse(text)
    seen: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div) and id(node) not in seen:
            operands = _div_operands(node)
            # Mark the nested BinOps of this chain so one chain counts once.
            stack = [node]
            while stack:
                n = stack.pop()
                if isinstance(n, ast.BinOp) and isinstance(n.op, ast.Div):
                    seen.add(id(n))
                    stack += [n.left, n.right]
            if any(_is_venv_part(o) for o in operands):
                lines.append(node.lineno)
        elif isinstance(node, ast.Call):
            func = node.func
            name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", "")
            if name in {"join", "joinpath", "Path", "PurePath"} and any(_is_venv_part(a) for a in node.args):
                lines.append(node.lineno)
        elif isinstance(node, ast.JoinedStr):
            if any(isinstance(v, ast.Constant) and "venv/bin/" in str(v.value) for v in node.values):
                lines.append(node.lineno)
    return sorted(lines)


def test_no_test_builds_a_sibling_interpreter_path_itself():
    sources = python_sources(TESTS)
    assert len(sources) > 1000, f"the scan read only {len(sources)} files under {TESTS}"
    offenders = {str(path.relative_to(TESTS)): hits for path, text in sources if path not in EXEMPT
                 for hits in [venv_joins(text)] if hits}
    assert not offenders, (
        "build a sibling's interpreter with tests.support.sibling_repos.miserver_python / midataworks_python, which "
        f"honour MISERVER_PYTHON / MIDATAWORKS_PYTHON (a clone has no venv): {offenders}")


def test_the_scan_sees_the_helpers_own_path():
    # The positive control in the real tree: the helpers' three joins (miServer, miDataworks, miForge) are the only legitimate ones.
    assert len(venv_joins(HELPER.read_text())) == 3


@pytest.mark.parametrize("form", [
    'python = root / "venv" / "bin" / "python"',
    'subprocess.run([str(repo / "venv" / "bin" / "python"), "-c", code])',
    'p = Path(os.environ.get("MISERVER_PYTHON") or str(MISERVER / "venv" / "bin" / "python"))',
    'p = repo / "backend" / ".venv" / "bin" / "python"',
    'p = os.path.join(repo, "venv", "bin", "python")',
    'p = Path(repo).joinpath("venv", "bin", "python")',
    'p = Path(repo, "venv", "bin", "python")',
    'cmd = f"{repo}/venv/bin/python -m pytest"',
])
def test_the_scan_flags_a_hard_coded_interpreter(form):
    assert venv_joins(form) == [1]


def test_the_scan_ignores_a_directory_filter():
    # `"venv" not in p.parts` (test_no_direct_category_union) and docstrings that name the path are not joins.
    assert venv_joins('xs = [p for p in ps if "venv" not in p.parts]\n"""run venv/bin/python here"""') == []


class TestTheHelpers:
    def test_miserver_python_honours_the_variable(self, monkeypatch, tmp_path):
        monkeypatch.setenv("MISERVER_PYTHON", "/opt/sib/bin/python")
        assert miserver_python(tmp_path) == Path("/opt/sib/bin/python")

    @pytest.mark.parametrize("value", [None, ""])
    def test_miserver_python_falls_back_to_the_checkouts_venv(self, monkeypatch, tmp_path, value):
        if value is None:
            monkeypatch.delenv("MISERVER_PYTHON", raising=False)
        else:
            monkeypatch.setenv("MISERVER_PYTHON", value)
        assert miserver_python(tmp_path) == tmp_path / "venv" / "bin" / "python"

    def test_miserver_python_defaults_to_the_located_sibling(self, monkeypatch, tmp_path):
        monkeypatch.delenv("MISERVER_PYTHON", raising=False)
        monkeypatch.setenv("MISERVER_REPO", str(tmp_path))
        assert miserver_python() == tmp_path / "venv" / "bin" / "python"

    def test_midataworks_python_honours_the_variable(self, monkeypatch, tmp_path):
        monkeypatch.setenv("MIDATAWORKS_PYTHON", "/opt/dw/bin/python")
        assert midataworks_python(tmp_path) == Path("/opt/dw/bin/python")
        monkeypatch.delenv("MIDATAWORKS_PYTHON")
        assert midataworks_python(tmp_path) == tmp_path / "backend" / ".venv" / "bin" / "python"

    def test_miforge_python_honours_the_variable(self, monkeypatch, tmp_path):
        monkeypatch.setenv("MIFORGE_PYTHON", "/opt/mf/bin/python")
        assert miforge_python(tmp_path) == Path("/opt/mf/bin/python")
        monkeypatch.delenv("MIFORGE_PYTHON")
        assert miforge_python(tmp_path) == tmp_path / ".venv" / "bin" / "python"

    def test_the_variable_names(self):
        assert (sibling_repos.MISERVER_PYTHON_ENV, sibling_repos.MIDATAWORKS_PYTHON_ENV) == (
            "MISERVER_PYTHON", "MIDATAWORKS_PYTHON")
