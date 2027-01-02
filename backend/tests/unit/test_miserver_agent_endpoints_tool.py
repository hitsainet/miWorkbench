"""miServer's coding-agent endpoints, as an agent reaches them through miWorkbench (ENH-020 057, FTASKS 9.3; FR-057.30).

- `miserver_agent_endpoints_status` relays `GET /api/agent-endpoints/status`: in the LIVE deployed registry, one GET,
  and the answer through the SDK client, which checks it against the advertised output schema.
- `AGENT_MODEL_NAMES`, a LIST setting, is changed with the existing `miserver_set_environment`: the list reaches
  miServer as a list, and miServer's pending answer (an agent's write is gated `guard_setting_write`) is relayed.

Controls (2027-01-02, each run and restored):
  delete the tool's `@mcp.tool()` line           → test_the_tool_is_in_the_deployed_registry and the call tests red
  relay another path                             → test_one_GET_and_the_data_unwrapped red
"""
import pytest

from tests.support import mcp_drive
from tests.support.miserver_fakes import envelope, pending_data

TOOL = "miserver_agent_endpoints_status"
PATH = "/api/agent-endpoints/status"
STATUS = {
    "since": "2027-01-02T09:00:00Z",
    "model_names": ["claude-sonnet-5-6"],
    "endpoints": [{"endpoint": "messages", "requests": 3, "errors": {"AGENT_MODEL_UNKNOWN": 1}}],
    "mismatches": [{"tool": "Edit", "keyword": "required", "count": 2}],
    "prompt_tokens": {"total": 900, "read": 300, "reused": 600},
}
UNMEASURED = {**STATUS, "endpoints": [], "mismatches": [], "model_names": [],
              "prompt_tokens": {"total": 0, "read": None, "reused": None}}


def test_the_tool_is_in_the_deployed_registry(monkeypatch):
    from tests.support.live_registry import deployed_tools

    assert TOOL in deployed_tools(monkeypatch)


def _call(monkeypatch, tool, args, route, body, **answer):
    """`tool` called through the SDK client on the built `miserver_runtime` server; (answer, calls to miServer)."""
    backend = mcp_drive.RouteBackend()
    with mcp_drive.patched_routes(monkeypatch, backend):
        mcp = mcp_drive.build_category("miserver_runtime")
        backend.answer(*route, body, **answer)
        result = mcp_drive.call(mcp, tool, args)
    assert not result.is_error, result.content[0].text[:500]
    got = {k: v for k, v in result.structured_content.items() if k not in ("next_steps", "approval")}
    return got, [(m, p, sent) for m, p, sent in backend.calls if not p.endswith("/health")]


@pytest.mark.parametrize("data", [STATUS, UNMEASURED], ids=["counted", "nothing-measured"])
def test_one_GET_and_the_data_unwrapped(monkeypatch, data):
    got, calls = _call(monkeypatch, TOOL, {}, ("GET", PATH), envelope(data))
    assert calls == [("GET", PATH, None)]
    assert got == data, "null `read` and `reused` must stay null: nothing was measured, which is not 0"


def test_a_list_of_model_names_reaches_miserver_as_a_list_and_waits_for_the_operator(monkeypatch):
    names = ["claude-sonnet-5-6", "claude-haiku-5-5"]
    pending = pending_data(action="guard_setting_write", approval_id="apr_" + "a" * 32)
    got, calls = _call(monkeypatch, "miserver_set_environment",
                       {"values": {"AGENT_MODEL_NAMES": names}, "acknowledge_live_change": True},
                       ("PUT", "/api/environment"), envelope(pending), status=202,
                       headers={"X-miLLM-Approval": "pending"})
    assert calls == [("PUT", "/api/environment",
                      {"values": {"AGENT_MODEL_NAMES": names}, "reset": [], "reason": None})]
    assert got["approval_id"] == pending["approval_id"] and got["decide_in"] == "miserver", got
