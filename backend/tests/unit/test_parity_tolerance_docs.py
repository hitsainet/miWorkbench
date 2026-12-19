"""057 FR-057.35 (F-13): the parity tolerance is stated as the code has it.

The `TestVectors` docstring, the manual and the MCP contract each say the document's `tolerance` is a suggestion and
that miServer judges by its rule `miserver.parity-rule/1` (miServer 049 FTDD 4.6): the larger of that tolerance and a
per-kind floor, inclusive. They cite the rule by name and state no floor value (the floor is miServer's).
"""
from __future__ import annotations

import re
from pathlib import Path

from src.schemas.probe_definition import TestVectors as _TestVectors

RULE = "miserver.parity-rule/1"
REPO = Path(__file__).resolve().parents[3]
#: A floor stated as a number: any decimal or exponent literal near the word "floor".
_FLOOR_NUMBER = re.compile(r"floor[^.\n]{0,40}?\b\d+(?:\.\d+)?(?:e-?\d+)?\b|\b\d+(?:\.\d+)?(?:e-?\d+)?\b[^.\n]{0,20}floor",
                           re.IGNORECASE)


def _manual_section() -> str:
    text = (REPO / "docs" / "miWorkbench_Manual.md").read_text()
    start = text.index("#### Probe Definitions and Parity")
    end = text.index("\n#", start + 1)
    return text[start:end]


def _contract_row() -> str:
    [row] = [line for line in (REPO / "docs" / "mcp-contract.md").read_text().splitlines()
             if line.startswith("| `export_probe_definition`")]
    return row


def _texts():
    return {"TestVectors": _TestVectors.__doc__ or "", "manual": _manual_section(), "mcp contract": _contract_row()}


def test_all_three_cite_the_rule_by_name():
    for where, text in _texts().items():
        assert RULE in text, f"{where} does not cite {RULE}"


def test_none_states_a_floor_value_or_the_old_figure():
    for where, text in _texts().items():
        assert "1e-3" not in text and "0.001" not in text, where
        assert not _FLOOR_NUMBER.search(text), f"{where} states a floor value: {_FLOOR_NUMBER.search(text).group(0)}"


def test_the_tolerance_is_called_a_suggestion():
    for where, text in _texts().items():
        assert "suggestion" in text.lower(), where


def test_the_mcp_tool_docstring_is_the_contract_source():
    """The contract row is generated from the tool; the tool's own text carries the rule too."""
    from src.mcp_server.contract import collect

    rows = [r for rows in collect().values() for r in rows if r["name"] == "export_probe_definition"]
    assert rows and RULE in rows[0]["summary"]
