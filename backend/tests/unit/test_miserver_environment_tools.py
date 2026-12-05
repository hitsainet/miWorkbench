"""`miserver_get_environment` / `miserver_get_environment_history` (ENH-003 D5 for miServer, 2026-10-21).

miServer hosts no MCP server, so the read of its runtime settings is a `miserver_*` tool here. The one
write is `miserver_set_telemetry` (telemetry keys only, gated in miServer; test_miserver_set_telemetry.py);
PUT/DELETE /api/environment/{key} carry written exemptions in `test_mcp_miserver_route_parity.py`,
which (with the miServer sibling present) proves the routes are served and covered.

Driven through the LIVE registry of the built server and the REAL MiServerClient (envelope unwrap) over
`httpx.MockTransport`.

Control (review record `0xcc/reviews/2026-10-21_mcp-gaps.md`): delete the `miserver_get_environment`
registration (its `@mcp.tool()` line) → test_the_tools_are_on_the_built_server red.
"""
import asyncio
import json
from unittest.mock import AsyncMock, MagicMock

import httpx

from tests.support.external_ctx import make_ctx
from tests.support.miserver_fakes import as_sent


def test_the_tools_are_on_the_built_server(monkeypatch):
    from src.mcp_server.config import MCPSettings
    from src.mcp_server.server import build_server

    monkeypatch.setenv("MISERVER_API_URL", "http://millm.test")
    mcp, _ = build_server(MCPSettings(tool_categories="miserver_runtime", allow_anonymous=True),
                          stdio=True)
    names = {t.name for t in asyncio.run(mcp.list_tools())}
    assert {"miserver_get_environment", "miserver_get_environment_history"} <= names


def test_absent_without_miserver(monkeypatch):
    from src.mcp_server.config import MCPSettings
    from src.mcp_server.server import build_server

    monkeypatch.delenv("MILLM_API_URL", raising=False)
    mcp, _ = build_server(MCPSettings(tool_categories="read,miserver_runtime", allow_anonymous=True),
                          stdio=True)
    assert "miserver_get_environment" not in {t.name for t in asyncio.run(mcp.list_tools())}


def _tools(handler, gate_open=True):
    from mcp.server.mcpserver import MCPServer

    from src.mcp_server.miserver_client import MiServerClient
    from src.mcp_server.tools import miserver_runtime

    client = MiServerClient("http://millm.test")
    client._http = httpx.AsyncClient(base_url="http://millm.test",  # noqa: SLF001
                                     transport=httpx.MockTransport(as_sent(handler)))
    gate = MagicMock()
    gate.check = AsyncMock(return_value=(gate_open, None if gate_open else "down"))
    gate.invalidate = MagicMock()
    mcp = MCPServer("t")
    miserver_runtime.register(mcp, client, gate, make_ctx())
    return mcp._tool_manager  # noqa: SLF001


def _recording():
    def handler(request):
        handler.seen.append((request.method, request.url.path, dict(request.url.params),
                             request.content))
        # 046: each route's own `data`, in miServer's contract shape (the fake check judges it)
        data = {"/api/environment": {"settings": [], "counts": {"k": 1}, "runtime_keys": []},
                "/api/environment/history": {"changes": []}}[request.url.path]
        return httpx.Response(200, json={"success": True, "data": data})
    handler.seen = []
    return handler


def test_read_issues_one_GET_and_unwraps_the_envelope():
    handler = _recording()
    out = asyncio.run(_tools(handler).call_tool("miserver_get_environment", {}, context=None))
    assert handler.seen == [("GET", "/api/environment", {}, b"")]
    assert out == {"settings": [], "counts": {"k": 1}, "runtime_keys": []}


def test_history_sends_its_limit():
    handler = _recording()
    asyncio.run(_tools(handler).call_tool("miserver_get_environment_history", {"limit": 7}, context=None))
    assert handler.seen == [("GET", "/api/environment/history", {"limit": "7"}, b"")]


def test_a_closed_gate_is_structured_unavailable_and_sends_nothing():
    handler = _recording()
    out = asyncio.run(_tools(handler, gate_open=False).call_tool("miserver_get_environment", {}, context=None))
    assert handler.seen == []
    assert json.loads(json.dumps(out))["unavailable"] == "miserver"


def test_the_only_miserver_setting_write_is_the_telemetry_save():
    """D5 as amended by ENH-006 D75-D76 (miServer contract v1.23): the one write route a registered
    tool calls is `PUT /api/environment`. A tool calling PUT/DELETE /api/environment/{key} would
    contradict the parity exemptions' reason. Since ENH-014 PW1 (miServer contract v1.35) two tools
    call the bulk save, each with its own key check and each refusing the other's keys
    (`miserver_set_telemetry`: telemetry only; `miserver_set_environment`: never telemetry;
    test_miserver_parity_wave1_tools.py), so no telemetry write escapes `telemetry_write`."""
    import pytest

    # A prohibition: over every tool the build can register, deployed or not (W-7 review F2).
    from tests.support.live_registry import called_routes, every_category_tools

    mp = pytest.MonkeyPatch()
    try:
        covered = called_routes(every_category_tools(mp), "miserver")
    finally:
        mp.undo()
    writes = {k: sorted(v) for k, v in covered.items()
              if k[1].startswith("/api/environment") and k[0] != "GET"}
    assert writes == {("PUT", "/api/environment"): ["miserver_set_environment", "miserver_set_telemetry"]}, writes
    assert ("GET", "/api/environment") in covered
