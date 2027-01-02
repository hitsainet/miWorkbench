"""The 057 MCP tools are in the LIVE, deployed registry, and each call sends exactly one request to its route
(feature 057, FR-057.1 and FR-057.39; coordinator D14; FTDD section 12 mutation 15).

Control: delete a tool's ``@mcp.tool()`` registration in ``mcp_server/tools/math_fixes.py``; its test goes red.
One test per tool: ``get_l1_advice``, ``list_math_fixes``, ``list_math_rerun_items``, ``get_math_fix_stamps``.
"""
from __future__ import annotations

import asyncio


def _server(monkeypatch):
    from src.mcp_server.server import build_server
    from tests.support.live_registry import deployed_settings

    return build_server(deployed_settings(monkeypatch), stdio=True)


def test_get_l1_advice_is_deployed_and_sends_one_get_with_its_arguments(monkeypatch):
    from tests.support.live_registry import deployed_tools

    assert "get_l1_advice" in deployed_tools(monkeypatch)

    mcp, client = _server(monkeypatch)
    calls = []

    async def get(path, **params):
        calls.append(("GET", path, params))
        return {"default": 0.078125}

    async def refuse(*a, **kw):  # any other verb is a wrong call
        calls.append(("OTHER", a, kw))
        return {}

    monkeypatch.setattr(client, "get", get)
    for verb in ("post", "put", "patch", "delete"):
        if hasattr(client, verb):
            monkeypatch.setattr(client, verb, refuse)
    out = asyncio.run(mcp._tool_manager.call_tool(  # noqa: SLF001
        "get_l1_advice", {"architecture": "standard_anthropic", "d_model": 64, "latent_dim": 256}, context=None))
    assert calls == [("GET", "/training/l1-advice",
                      {"architecture": "standard_anthropic", "d_model": 64, "latent_dim": 256})]
    assert out == {"default": 0.078125}


def _drive(monkeypatch, tool, args, answer):
    from tests.support.live_registry import deployed_tools

    assert tool in deployed_tools(monkeypatch)
    mcp, client = _server(monkeypatch)
    calls = []

    async def get(path, **params):
        calls.append(("GET", path, params))
        return answer

    async def refuse(*a, **kw):
        calls.append(("OTHER", a, kw))
        return {}

    monkeypatch.setattr(client, "get", get)
    for verb in ("post", "put", "patch", "delete"):
        if hasattr(client, verb):
            monkeypatch.setattr(client, verb, refuse)
    out = asyncio.run(mcp._tool_manager.call_tool(tool, args, context=None))  # noqa: SLF001
    return calls, out


def test_list_math_fixes_is_deployed_and_sends_one_get(monkeypatch):
    calls, out = _drive(monkeypatch, "list_math_fixes", {}, {"fixes": [], "counted_at": "t"})
    assert calls == [("GET", "/math-fixes", {})]
    assert out == {"fixes": [], "counted_at": "t"}


def test_list_math_rerun_items_is_deployed_and_sends_one_get_with_its_arguments(monkeypatch):
    calls, out = _drive(monkeypatch, "list_math_rerun_items", {"fix_id": "057.rung2", "limit": 5, "offset": 10},
                        {"fixes": [], "counted_at": "t"})
    assert calls == [("GET", "/math-fixes/rerun-list", {"fix_id": "057.rung2", "limit": 5, "offset": 10})]
    calls, _ = _drive(monkeypatch, "list_math_rerun_items", {}, {"fixes": [], "counted_at": "t"})
    assert calls == [("GET", "/math-fixes/rerun-list", {"limit": 50, "offset": 0})]


def test_get_math_fix_stamps_is_deployed_and_sends_one_get_with_its_arguments(monkeypatch):
    answer = {"kind": "circuit_run", "id": "r1", "stamps": [], "missing": []}
    calls, out = _drive(monkeypatch, "get_math_fix_stamps", {"kind": "circuit_run", "artifact_id": "r1"}, answer)
    assert calls == [("GET", "/math-fixes/stamps", {"kind": "circuit_run", "artifact_id": "r1"})]
    assert out == answer
