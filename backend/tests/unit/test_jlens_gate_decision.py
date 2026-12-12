"""050 P1 (FR-050.1, D18): GO-AT-LARGER-SCALE opens use, and the decision is read as blocking in ONE place.

* `GateRecord.is_blocking()` is true for NO-GO only.
* No live MCP tool description (the deployed server's `list_tools()`, the text an agent reads) says that
  GO-AT-LARGER-SCALE blocks.
* No module under `src/` compares a value with `GateDecision.GO` outside `is_blocking()` (an AST walk, not a text
  search: a comment or docstring naming it cannot trip it, and a comparison spelled any way is seen).

Controls (050_implementation_controls): M1, `is_blocking` back to `is not GateDecision.GO` -> red here and in
`test_jlens_band_report.py::test_go_at_larger_scale_opens_use_like_go`.
"""
from __future__ import annotations

import ast
import asyncio
import re
from pathlib import Path

import pytest

from src.services.jlens_band_report import GateDecision, GateRecord, build_band_report

SRC = Path(__file__).resolve().parents[2] / "src"


def _record(decision: GateDecision) -> GateRecord:
    return GateRecord("m1", decision, "why", build_band_report("m1", [], control_seed=0))


@pytest.mark.parametrize(
    ("decision", "blocks"),
    [(GateDecision.GO, False), (GateDecision.GO_AT_LARGER_SCALE, False), (GateDecision.NO_GO, True)],
)
def test_only_no_go_blocks(decision: GateDecision, blocks: bool) -> None:
    assert _record(decision).is_blocking() is blocks


#: A description that says GO-AT-LARGER-SCALE blocks. Matched per sentence, so "opens use like GO" passes and
#: "GO_AT_LARGER_SCALE, which still BLOCKS" fails.
_BLOCKS = re.compile(r"(larger[ _-]scale)[^.]*\b(still )?block", re.IGNORECASE)


def test_no_live_tool_description_says_go_at_larger_scale_blocks(monkeypatch) -> None:
    from src.mcp_server.server import build_server
    from tests.support.live_registry import deployed_settings

    mcp, _client = build_server(deployed_settings(monkeypatch), stdio=True)
    tools = asyncio.run(mcp.list_tools())
    assert any(t.name == "record_jlens_gate" for t in tools), "record_jlens_gate is not deployed; the guard reads nothing"
    offenders = []
    for tool in tools:
        texts = [tool.description or ""]
        for prop in (getattr(tool, "input_schema", None) or getattr(tool, "inputSchema", None) or {}).get("properties", {}).values():
            texts.append(str(prop.get("description", "")))
        for text in texts:
            for sentence in re.split(r"(?<=[.;])\s", text):
                if _BLOCKS.search(sentence) and "does not block" not in sentence and "opens use" not in sentence:
                    offenders.append(f"{tool.name}: {sentence.strip()[:160]}")
    assert offenders == [], offenders


def _compares_go(node: ast.AST) -> bool:
    """`<x> is/==/!=/is not GateDecision.GO` (either side), or `GateDecision.GO in (...)`."""
    if not isinstance(node, ast.Compare):
        return False
    operands = [node.left, *node.comparators]
    for operand in operands:
        if (isinstance(operand, ast.Attribute) and operand.attr == "GO"
                and isinstance(operand.value, ast.Name) and operand.value.id == "GateDecision"):
            return True
        if isinstance(operand, (ast.Tuple, ast.List, ast.Set)) and any(
            isinstance(e, ast.Attribute) and e.attr == "GO"
            and isinstance(e.value, ast.Name) and e.value.id == "GateDecision" for e in operand.elts
        ):
            return True
    return False


def test_gate_decision_go_is_compared_only_inside_is_blocking() -> None:
    offenders: list[str] = []
    scanned = 0
    for path in sorted(SRC.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        scanned += 1
        allowed: set[int] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name == "is_blocking" and path.name == "jlens_band_report.py":
                allowed |= {id(n) for n in ast.walk(node)}
        for node in ast.walk(tree):
            if _compares_go(node) and id(node) not in allowed:
                offenders.append(f"{path.relative_to(SRC)}:{node.lineno}")
    assert scanned > 100, "the walk read almost nothing; it would assert nothing"
    assert offenders == [], f"compare the decision only through GateRecord.is_blocking(): {offenders}"


def test_the_guard_sees_a_comparison() -> None:
    """The detector itself: a comparison it misses would make the guard above vacuous."""
    for text in ("d is GateDecision.GO", "d != GateDecision.GO", "GateDecision.GO == d", "d in (GateDecision.GO,)"):
        assert _compares_go(ast.parse(text, mode="eval").body), text
    assert not _compares_go(ast.parse("d is GateDecision.NO_GO", mode="eval").body)
