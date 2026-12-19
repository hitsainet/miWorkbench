"""miWorkbench's `tools/list` ceiling (ENH-014 D17 item 4; PW0 FPRD FR-23, Q-G1 (a), Q-G2 (a); decision ENH014-FPRD-ALL,
operator 2026-11-29: 2,600,000 bytes; raised by ENH016-TOOLS-CEILING, operator 2026-12-09:
1,000,000,000 bytes, "I don't want to be wasteful, but i want full capability").

Measured as Q-G1 (a) says, miForge's `measure_tools_list.py` form, on what production serves: the real server built
from the deployed manifest (W-7's `deployed_settings()`: the manifest's categories under D11a, its switches, every
product address it sets), `list_tools()`, each tool dumped with `model_dump(mode="json", by_alias=True,
exclude_none=True)`, and the UTF-8 length of compact JSON (`separators=(",", ":")`) of `{"tools": [...]}`.

A breach is the operator's decision (a new figure in a dated decision), never a workaround: raising `CEILING` alone
is red, because the figure is pinned twice (FR-23).
"""
from __future__ import annotations

import asyncio
import json

from tests.support import live_registry as lr

CEILING = 1_000_000_000
#: The operator's figure, from the decision that set it. Change both lines only with a new dated decision.
OPERATOR_FIGURE = ("ENH016-TOOLS-CEILING (operator, 2026-12-09)", 1_000_000_000)


def tools_list_bytes(monkeypatch, env=None) -> tuple[int, int]:
    """`(bytes, tools)` of the deployed server's `tools/list`."""
    from src.mcp_server.server import build_server

    mcp, _client = build_server(lr.deployed_settings(monkeypatch, env), stdio=True)
    tools = asyncio.run(mcp.list_tools())
    body = {"tools": [t.model_dump(mode="json", by_alias=True, exclude_none=True) for t in tools]}
    return len(json.dumps(body, separators=(",", ":"), ensure_ascii=False).encode("utf-8")), len(tools)


def test_the_ceiling_is_the_operators_figure():
    assert CEILING == OPERATOR_FIGURE[1] == 1_000_000_000, "the ceiling changes only with a dated operator decision"


def test_the_deployed_tools_list_is_under_the_ceiling(monkeypatch):
    size, count = tools_list_bytes(monkeypatch)
    assert count > 300, count
    assert size <= CEILING, (
        f"tools/list on the deployed server is {size:,} bytes for {count} tools, over the {CEILING:,} ceiling. "
        "The fix is the operator's decision (D17: family tools, output schemas by reference), not a workaround."
    )


def test_the_measurement_reads_the_deployed_manifest(monkeypatch):
    """FR-23's third AC: the figure is the DEPLOYED set's. The same build with one category dropped from the manifest
    measures smaller, so the measurement follows the manifest, not every category the code has."""
    full, n_full = tools_list_bytes(monkeypatch)
    env = dict(lr.manifest_env())
    env["MCP_TOOL_CATEGORIES"] = ",".join(c for c in env["MCP_TOOL_CATEGORIES"].split(",") if c != "probe_monitors")
    less, n_less = tools_list_bytes(monkeypatch, env)
    assert n_less < n_full and less < full, (n_full, full, n_less, less)
