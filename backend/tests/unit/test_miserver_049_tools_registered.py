"""miServer 049's serving-math routes as miWorkbench relay tools (057-D, FTASKS 13.5-13.7; FR-057.47).

`miserver_get_serving_math` relays `GET /api/serving-math`, `miserver_list_rerun_items` relays
`GET /api/serving-math/rerun`. Each must be in the LIVE deployed registry (`deployed_tools()`, not an import), and each
call sends exactly one GET to its route through the REAL MiServerClient, with an answer in miServer's contract shape
(`as_sent` checks it against the vendored answers document).

Controls (2026-12-18): delete either tool's `@mcp.tool()` line in `mcp_server/tools/miserver_runtime.py` → that
tool's tests red; change a relayed path → that tool's call test red.
"""
import asyncio
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest

from tests.support.external_ctx import make_ctx
from tests.support.miserver_fakes import as_sent

ROUTES = {
    "miserver_get_serving_math": ("/api/serving-math", {
        "fix_version": "049.1", "conventions": {"sae_encode": "x"}, "thresholds": [],
        "encode_rules": [{"architecture": "standard", "activation_fn": None, "rule": "relu"}]}),
    "miserver_list_rerun_items": ("/api/serving-math/rerun", {
        "fix_version": "049.1",
        "kinds": [{"kind": "probe_event", "label": "computed before 049.1", "count": 1, "ids": ["e1"],
                   "truncated": False, "next": {"ui": "/probes", "tool": "miserver_probe_events"}}],
        "refused_saes": [{"sae_id": "s1", "reason": "SAE_ENCODE_UNSUPPORTED"}],
        "steering_changed": [{"id": "c1", "kind": "cluster", "max_abs": 250.0, "max_servable_intensity": 1.2,
                              "outcome": "served_differently"}]}),
}


@pytest.mark.parametrize("tool", sorted(ROUTES))
def test_the_tool_is_in_the_deployed_registry(tool, monkeypatch):
    from tests.support.live_registry import deployed_tools

    assert tool in deployed_tools(monkeypatch)


def _tools(handler):
    from mcp.server.mcpserver import MCPServer

    from src.mcp_server.miserver_client import MiServerClient
    from src.mcp_server.tools import miserver_runtime

    client = MiServerClient("http://miserver.test")
    client._http = httpx.AsyncClient(base_url="http://miserver.test",  # noqa: SLF001
                                     transport=httpx.MockTransport(as_sent(handler)))
    gate = MagicMock()
    gate.check = AsyncMock(return_value=(True, None))
    gate.invalidate = MagicMock()
    mcp = MCPServer("t")
    miserver_runtime.register(mcp, client, gate, make_ctx())
    return mcp._tool_manager  # noqa: SLF001


@pytest.mark.parametrize("tool", sorted(ROUTES))
def test_one_GET_to_its_route_and_the_data_unwrapped(tool):
    path, data = ROUTES[tool]
    seen = []

    def handler(request):
        seen.append((request.method, request.url.path, dict(request.url.params), request.content))
        return httpx.Response(200, json={"success": True, "data": data})

    out = asyncio.run(_tools(handler).call_tool(tool, {}, context=None))
    assert seen == [("GET", path, {}, b"")]
    assert out == data
