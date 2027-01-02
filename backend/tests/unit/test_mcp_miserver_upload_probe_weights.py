"""069 FR-069.21 (FTASKS 9.7; FTID §7 item 8f): `miserver_upload_probe_weights(probe_id, mistudio_probe_id)` is in
the live registry and relays ONE `POST /probe-monitors/probes/{mistudio_probe_id}/send-weights-to-miserver` with
`{miserver_probe_id: probe_id}`, answering miWorkbench's report verbatim. No tensor byte crosses the MCP pod, and the
tool never posts to miServer itself."""
from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, MagicMock

import httpx

from src.mcp_server.tools import miserver_probes as probe_tools
from tests.support.external_ctx import make_ctx

PM = "pm_8b2c68df722a"
ROUTE = "/api/v1/probe-monitors/probes/{}/send-weights-to-miserver"
REPORT = {"probe_id": PM, "miserver_probe_id": "pr_d9a97e20b7a4", "definition_kind": "mistudio.probe-definition/v2",
          "head_state": "ready", "bytes_sent": 4096, "import_answer": None,
          "weights_answer": {"id": "pr_d9a97e20b7a4", "head_state": "ready"},
          "weights_seconds": 0.512, "weights_bytes_per_s": 8000.0,
          # 070 follow-up: the sidecar keys `ProbeSendReport` always carries (a linear or MLP probe names none).
          "steer_parity_file": None, "steer_parity_state": None, "steer_parity_answer": None,
          "steer_parity_bytes_sent": 0, "steer_parity_seconds": None, "steer_parity_bytes_per_s": None, "next": None}


def _registered():
    from mcp.server.mcpserver import MCPServer

    from src.mcp_server.client import MiWorkbenchClient
    from src.mcp_server.miserver_client import MiServerClient
    from tests.support.mcp_drive import RouteBackend, transport_for

    ms, wb = RouteBackend(), RouteBackend()
    wb.answer("POST", ROUTE, REPORT)
    miserver = MiServerClient("http://millm.test")
    miserver._http = httpx.AsyncClient(base_url="http://millm.test", transport=httpx.MockTransport(ms.handler))  # noqa: SLF001
    miworkbench = MiWorkbenchClient("http://miworkbench.test")
    miworkbench._http = httpx.AsyncClient(base_url="http://miworkbench.test/api/v1",  # noqa: SLF001
                                          transport=transport_for(wb.handler))
    gate = MagicMock()
    gate.check = AsyncMock(return_value=(True, None))
    mcp = MCPServer("test")
    probe_tools.register(mcp, miserver, gate, make_ctx(miworkbench))
    return mcp, ms, wb, gate


def _call(mcp, **kwargs):
    return asyncio.run(mcp._tool_manager._tools["miserver_upload_probe_weights"].fn(**kwargs))  # noqa: SLF001


def test_the_tool_is_in_the_live_registry(monkeypatch):
    from tests.support.live_registry import deployed_tools

    assert "miserver_upload_probe_weights" in deployed_tools(monkeypatch)


def test_relays_once_with_payload():
    mcp, ms, wb, _gate = _registered()
    out = _call(mcp, probe_id="pr_d9a97e20b7a4", mistudio_probe_id=PM)
    posts = [(p, body) for m, p, body in wb.calls if m == "POST"]
    assert posts == [(ROUTE.format(PM), {"miserver_probe_id": "pr_d9a97e20b7a4", "file": "weights"})]
    assert [c for c in ms.calls if c[0] != "GET"] == [], "the tool posted to miServer itself"
    assert out == REPORT


def test_an_invalid_miworkbench_id_sends_nothing():
    mcp, _ms, wb, gate = _registered()
    out = _call(mcp, probe_id="pr_1", mistudio_probe_id="../runs")
    assert "nothing was sent" in out["error"] and wb.calls == []
    assert gate.check.await_count == 0


def test_a_closed_gate_is_unavailable_and_sends_nothing():
    mcp, _ms, wb, gate = _registered()
    gate.check = AsyncMock(return_value=(False, "down"))
    out = _call(mcp, probe_id="pr_1", mistudio_probe_id=PM)
    assert out == {"unavailable": "miserver", "reason": "down"} and wb.calls == []


def test_the_steer_parity_file_relays_once_with_its_file():
    """070 follow-up (miServer 056's `next.file`): `file="steer_parity"` reaches miWorkbench's route in the payload,
    in ONE post; miWorkbench streams the sidecar. Control: the `file` key dropped from the payload → red."""
    mcp, ms, wb, _gate = _registered()
    out = _call(mcp, probe_id="pr_d9a97e20b7a4", mistudio_probe_id=PM, file="steer_parity")
    posts = [(p, body) for m, p, body in wb.calls if m == "POST"]
    assert posts == [(ROUTE.format(PM), {"miserver_probe_id": "pr_d9a97e20b7a4", "file": "steer_parity"})]
    assert [c for c in ms.calls if c[0] != "GET"] == []
    assert out == REPORT


def test_an_unknown_file_sends_nothing():
    mcp, _ms, wb, gate = _registered()
    out = _call(mcp, probe_id="pr_1", mistudio_probe_id=PM, file="head")
    assert "nothing was sent" in out["error"] and wb.calls == [] and gate.check.await_count == 0
