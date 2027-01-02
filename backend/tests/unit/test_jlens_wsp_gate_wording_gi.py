"""G-I, second half (2026-12-21): `build_jlens_wsp_bundle`, `capture_jlens_wsp_heldout` and `fit_jlens_wsp_baseline`
said they waited for the operator, but live calls on 2026-12-21 ran at once. Their routes' GPU gates exempt the MCP pod
(045 FR-13, as for fit_jlens_artifact and export_jlens_handoff); 056's spec does not require the always-wait shape
(the FPRD's "044's capture pattern" names the capture's mechanics, and the build chose the exempt gate on purpose), so
the descriptions, the howto and the server instructions were made true. This file pins gate and wording TOGETHER:
change either alone and it goes red.
"""
from __future__ import annotations

import asyncio

import pytest

TOOLS = {
    "build_jlens_wsp_bundle": ("/api/v1/jlens/artifacts/{slug}/wsp-bundles", "build_jlens_wsp_bundle"),
    "capture_jlens_wsp_heldout": ("/api/v1/jlens/wsp-bundles/{bundle_id}/heldout-capture", "capture_jlens_wsp_heldout"),
    "fit_jlens_wsp_baseline": ("/api/v1/jlens/wsp-bundles/{bundle_id}/refit-baseline", "fit_jlens_artifact"),
}


@pytest.fixture(scope="module")
def descriptions() -> dict:
    from tests.support import result_language_drive as drive

    mcp = drive.build("wsp")
    return {t.name: t.description or "" for t in asyncio.run(mcp.list_tools()) if t.name in TOOLS}


@pytest.mark.parametrize("tool", sorted(TOOLS))
def test_the_gate_exempts_the_pod_and_the_tool_says_it_queues_at_once(tool, descriptions):
    from src.core.approval_gate import MCP_POD_AGENTS, _flat_dependencies, iter_routes
    from src.main import app

    path, action = TOOLS[tool]
    gates = [dep.call for p, route in iter_routes(app) if p == path and "POST" in (route.methods or ())
             for dep in _flat_dependencies(route.dependant) if getattr(dep.call, "is_require_consumed_approval", False)]
    [gate] = gates
    assert gate.approval_action == action
    assert MCP_POD_AGENTS <= gate.exempt_agents  # the pod's call is not gated
    assert not (MCP_POD_AGENTS & gate.refuse_without_id)

    text = " ".join(descriptions[tool].split())
    assert "QUEUES AT ONCE" in text
    for old in ("GPU, waits for the operator", "so it waits for the operator"):  # the 056 wording, untrue for the pod
        assert old not in text


def test_the_guide_and_the_server_instructions_agree():
    from src.mcp_server import server
    from src.mcp_server.tools import howto

    guide = "\n".join(howto.TOPICS.values())
    assert "card and WAIT FOR THE OPERATOR (the route files the approval" not in guide
    assert "from this server each QUEUES AT\nONCE" in guide
    instructions = server.SERVER_INSTRUCTIONS
    assert "fit_jlens_wsp_baseline (GPU) wait for the operator" not in instructions
    assert "fit_jlens_wsp_baseline (GPU) queue at once (no approval)" in instructions
