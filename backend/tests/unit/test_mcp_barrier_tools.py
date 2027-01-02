"""070 FR-070.12 (FTASKS 12.1, 12.5; FTID §7 item 11): the four steering-acceptance tools.

* every tool is in the LIVE registry of the built server (`deployed_tools`);
* `start_barrier_acceptance`'s first call files ONE approval carrying the forecast card and calls the route NOT AT
  ALL; the approved re-call consumes it and posts ONCE, with the payload the operator saw (payload and call counts);
* `get_`/`list_`/`cancel_` each call their route once (paths pinned in `test_reachability.py` too);
* `start_probe_training_run(architecture={"type": "barrier_mlp", ...})` forwards the params on every call;
* the card's arithmetic is the service's (`barrier_acceptance.acceptance_forecast`).
"""
from __future__ import annotations

import asyncio

import pytest

from src.mcp_server.config import MCPSettings
from tests.support.fake_clients import workbench_over

PROBE = "pm_1"
ROUTE = f"/probe-monitors/probes/{PROBE}/barrier-acceptances"
ARGS = {"probe_id": PROBE, "unsafe_view_id": "pmd_u", "capability_view_id": "pmd_c", "harm_prompt_id": "jp_h",
        "task_prompt_id": "jp_t", "judge_endpoint": "http://judge.example.com/v1", "judge_model": "j",
        "capability_drop_max": 0.05, "refusal_rise_max": 0.1, "alpha_grid": [0.25, 1.0], "n_prompts": 10,
        "max_new_tokens": 8}
BODY = {"unsafe_view_id": "pmd_u", "capability_view_id": "pmd_c", "harm_prompt_id": "jp_h", "task_prompt_id": "jp_t",
        "judge_endpoint": "http://judge.example.com/v1", "judge_model": "j",
        "limits": {"capability_drop_max": 0.05, "refusal_rise_max": 0.1}, "n_prompts": 10, "max_new_tokens": 8,
        "seed": 0, "gpu": "auto", "batch_size": 8, "alpha_grid": [0.25, 1.0]}
TOOLS = ("start_barrier_acceptance", "get_barrier_acceptance", "list_barrier_acceptances", "cancel_barrier_acceptance")


class Client:
    def __init__(self):
        self.calls: list = []

    async def post(self, path, json_body=None, **params):
        self.calls.append(("POST", path, json_body))
        if path == "/mcp/approvals":
            return {"id": "apr_1", "status": "pending"}
        if path.endswith("/consume"):
            return {"id": "apr_1", "status": "consumed"}
        if path.endswith("/cancel"):
            return {"id": path.split("/")[-2], "status": "cancelling"}
        return {"id": "pba_000000000001", "status": "pending"}

    async def get(self, path, **params):
        self.calls.append(("GET", path, params))
        return {"items": []} if path.endswith("barrier-acceptances") else {"id": path.split("/")[-1]}


def _run(tool, args, client, approval=True):
    from mcp.server.mcpserver import MCPServer

    from src.mcp_server.tools import probe_monitors

    mcp = MCPServer("t")
    # The fake answers behind a transport (`workbench_over`): each answer is judged against its route's contract entry
    # and parsed by the real client, as in production (`test_mcp_fakes_go_through_transports`).
    probe_monitors.register(mcp, workbench_over(client, complete=True),
                            MCPSettings(auth_token="x" * 32, probe_gpu_approval=approval))
    return asyncio.run(mcp._tool_manager._tools[tool].fn(**args))  # noqa: SLF001


def test_the_tools_are_on_the_deployed_server(monkeypatch):
    from tests.support.live_registry import deployed_tools

    assert set(TOOLS) <= deployed_tools(monkeypatch)


def test_first_call_files_the_approval_with_the_card_and_dispatches_nothing():
    from src.mcp_server.tools.probe_monitors import barrier_acceptance_forecast_card

    client = Client()
    result = _run("start_barrier_acceptance", ARGS, client)
    assert result["status"] == "pending_approval" and result["approval_request_id"] == "apr_1"
    assert [(m, p) for m, p, _ in client.calls] == [("POST", "/mcp/approvals")]
    filed = client.calls[0][2]
    assert filed["tool_name"] == "start_barrier_acceptance"
    card = barrier_acceptance_forecast_card(BODY)
    assert filed["forecast"] == {"acceptance": card} and result["forecast"] == card
    assert card["generated_tokens"] == 10 * 3 * 8 * 2
    payload = filed["payload"]
    assert payload["_method"] == "POST" and payload["_route"].endswith("/probe-monitors/probes/{probe_id}/barrier-acceptances")
    assert payload["probe_id"] == PROBE and payload["limits"] == BODY["limits"]


def test_the_approved_recall_consumes_once_and_posts_once_with_the_payload():
    client = Client()
    result = _run("start_barrier_acceptance", {**ARGS, "approval_request_id": "apr_1"}, client)
    assert result["id"] == "pba_000000000001"
    assert [(m, p) for m, p, _ in client.calls] == [("POST", "/mcp/approvals/apr_1/consume"), ("POST", ROUTE)]
    assert client.calls[1][2] == BODY
    first = Client()
    _run("start_barrier_acceptance", ARGS, first)
    # The payload consumed is the payload filed: one approval covers exactly that call.
    assert client.calls[0][2]["payload"] == first.calls[0][2]["payload"]


def test_without_the_approval_switch_it_posts_once():
    client = Client()
    _run("start_barrier_acceptance", ARGS, client, approval=False)
    assert client.calls == [("POST", ROUTE, BODY)]


def test_readers_and_cancel_call_their_route_once():
    client = Client()
    _run("get_barrier_acceptance", {"acceptance_id": "pba_1"}, client)
    _run("list_barrier_acceptances", {"probe_id": PROBE}, client)
    _run("cancel_barrier_acceptance", {"acceptance_id": "pba_1"}, client)
    assert client.calls == [("GET", "/probe-monitors/barrier-acceptances/pba_1", {}), ("GET", ROUTE, {}),
                            ("POST", "/probe-monitors/barrier-acceptances/pba_1/cancel", None)]


def test_training_run_forwards_barrier_params():
    from tests.unit.test_mcp_probe_gpu_approval import _Client

    barrier = {"type": "barrier_mlp", "params": {"concept_column": "category", "training_mode": "joint", "k": 3}}
    client = _Client()
    _run("start_probe_training_run", {"model_id": "m_1", "train_dataset_id": "pmd_1", "config": {"layers": [3]},
                                      "architecture": barrier, "approval_request_id": "apr_1"}, client)
    assert [(m, p) for m, p, _ in client.calls] == [("POST", "/mcp/approvals/apr_1/consume"),
                                                    ("POST", "/probe-monitors/runs")]
    assert client.calls[1][2]["config"] == {"layers": [3], "architecture": barrier}
    assert client.calls[0][2]["payload"]["config"] == {"layers": [3], "architecture": barrier}


@pytest.mark.parametrize("body", [BODY, {"n_prompts": 3, "max_new_tokens": 2}, {"alpha_grid": [1.0]}])
def test_the_card_is_the_services_forecast(body):
    from src.mcp_server.tools.probe_monitors import barrier_acceptance_forecast_card
    from src.services.barrier_acceptance import DEFAULT_GRID, acceptance_forecast

    config = {"alpha_grid": body.get("alpha_grid", list(DEFAULT_GRID)), "n_prompts": body.get("n_prompts", 100),
              "max_new_tokens": body.get("max_new_tokens", 256)}
    assert barrier_acceptance_forecast_card(body) == acceptance_forecast(config)


def test_the_default_grid_is_the_fprds_and_the_services():
    """Review item 4 (FPRD Q-D2a): every default alpha grid is {0.001, 0.01, 0.1, 0.3, 1.0}: the service's, the MCP
    pod's (which cannot import the service) and the one the card counts when the grid is omitted."""
    from src.mcp_server.tools.probe_monitors import DEFAULT_ACCEPTANCE_GRID, barrier_acceptance_forecast_card
    from src.services.barrier_acceptance import DEFAULT_GRID

    assert list(DEFAULT_GRID) == DEFAULT_ACCEPTANCE_GRID == [0.001, 0.01, 0.1, 0.3, 1.0]
    assert barrier_acceptance_forecast_card({})["arms"] == 6


def test_batch_size_reaches_the_route():
    """Review item 12: the route takes `batch_size`, so the tool sends it (MCP and REST carry the same knobs)."""
    client = Client()
    _run("start_barrier_acceptance", {**ARGS, "batch_size": 32}, client, approval=False)
    assert len(client.calls) == 1 and client.calls[0][2] == {**BODY, "batch_size": 32}
