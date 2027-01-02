"""069 FR-069.13, FR-069.14 (FTASKS 9.1, 9.6; FTID §7 item 11): the MCP side of probe architectures.

* `list_probe_architectures` is in the LIVE registry of the built server and issues one `GET /probe-monitors/architectures`
  (its payload is pinned in `test_reachability.py` `EXPECTED_CALLS`);
* the `architecture` argument of `start_probe_training_run` and `forecast_probe_training_run` travels as
  `config.architecture` on every route the tool calls (forecast, approval filing, consume, the run), call counts asserted;
* a reserved or refused architecture is answered `{"refused": code}` from the forecast route's refusal BEFORE any
  approval is filed (no `POST /mcp/approvals`)."""
from __future__ import annotations

import asyncio

import pytest

from src.mcp_server.client import BackendError
from src.mcp_server.config import MCPSettings
from tests.unit.test_mcp_probe_gpu_approval import _Client

MLP = {"type": "mlp", "params": {"hidden_widths": [64]}}
RUN_ARGS = {"model_id": "m_1", "train_dataset_id": "pmd_1", "config": {"layers": [11], "rules": ["mean"]}}
CONFIG = {"layers": [11], "rules": ["mean"], "architecture": MLP}


def _run(tool, args, client):
    from mcp.server.mcpserver import MCPServer

    from src.mcp_server.tools import probe_monitors

    mcp = MCPServer("t")
    probe_monitors.register(mcp, client, MCPSettings(auth_token="x" * 32, probe_gpu_approval=True))
    return asyncio.run(mcp._tool_manager._tools[tool].fn(**args))  # noqa: SLF001


def test_list_probe_architectures_is_in_the_live_registry(monkeypatch):
    from tests.support.live_registry import deployed_tools

    assert "list_probe_architectures" in deployed_tools(monkeypatch)


def test_list_probe_architectures_calls_its_route_once():
    client = _Client()
    _run("list_probe_architectures", {}, client)
    assert client.calls == [("GET", "/probe-monitors/architectures", {})]


class TestArchitectureIsForwarded:
    def test_start_first_call_forecasts_and_files_with_it(self):
        client = _Client()
        result = _run("start_probe_training_run", {**RUN_ARGS, "architecture": MLP}, client)
        assert result["status"] == "pending_approval"
        assert [(m, p) for m, p, _ in client.calls] == [("POST", "/probe-monitors/runs/forecast"),
                                                        ("POST", "/mcp/approvals")]
        assert client.calls[0][2]["config"] == CONFIG
        assert client.calls[1][2]["payload"]["config"] == CONFIG

    def test_start_recall_consumes_and_runs_with_it(self):
        client = _Client()
        _run("start_probe_training_run", {**RUN_ARGS, "architecture": MLP, "approval_request_id": "apr_1"}, client)
        assert [(m, p) for m, p, _ in client.calls] == [("POST", "/mcp/approvals/apr_1/consume"),
                                                        ("POST", "/probe-monitors/runs")]
        assert client.calls[0][2]["payload"]["config"] == CONFIG
        assert client.calls[1][2]["config"] == CONFIG

    def test_forecast_sends_it_once(self):
        client = _Client()
        _run("forecast_probe_training_run", {**RUN_ARGS, "architecture": MLP}, client)
        assert client.calls == [("POST", "/probe-monitors/runs/forecast",
                                 {"model_id": "m_1", "train_dataset_id": "pmd_1", "config": CONFIG})]

    def test_a_bare_type_name_and_no_config(self):
        client = _Client()
        _run("forecast_probe_training_run", {"model_id": "m_1", "train_dataset_id": "pmd_1",
                                             "architecture": "mlp"}, client)
        assert client.calls[0][2]["config"] == {"architecture": {"type": "mlp"}}

    def test_omitted_leaves_config_untouched(self):
        client = _Client()
        _run("forecast_probe_training_run", RUN_ARGS, client)
        assert client.calls[0][2]["config"] == RUN_ARGS["config"]


@pytest.mark.parametrize("code", ["architecture_not_available", "architecture_rule_unsupported",
                                  "architecture_basis_unsupported", "head_too_large", "head_ceiling_unknown"])
def test_reserved_architecture_refused_before_approval(code):
    detail = {"code": code, "message": f"refused: {code}"}
    client = _Client(fail={"/probe-monitors/runs/forecast": BackendError(422, detail)})
    result = _run("start_probe_training_run", {**RUN_ARGS, "architecture": {"type": "kan"}}, client)
    assert result["refused"] == code and result["detail"] == detail
    assert [p for _, p, _ in client.calls] == ["/probe-monitors/runs/forecast"], "an approval was filed"


def test_another_forecast_error_still_files():
    """Only the architecture refusals stop the start; a forecast that could not run is not a no (unchanged)."""
    client = _Client(fail={"/probe-monitors/runs/forecast": BackendError(500, "boom")})
    result = _run("start_probe_training_run", RUN_ARGS, client)
    assert result["status"] == "pending_approval"


def test_documented_examples_parse_as_the_live_parameters():
    """Review 069-BC: the `architecture` argument's description and the probe-monitor guide showed
    `{"params": {"widths": [...]}}`; `MlpParams` forbids extra keys and the field is `hidden_widths`, so an agent
    copying the example got a 422 (and this module's fixture used the same wrong key, which the stubbed client never
    checked). Every `{"type": "mlp", ...}` example in the live texts must validate."""
    import json
    import re

    from src.mcp_server.tools import howto, probe_monitors
    from src.ml.probe_architectures import MlpParams

    texts = [probe_monitors.ARCHITECTURE_PARAMETER, howto.TOPICS["probe_monitors"]]
    examples = [json.loads(m) for text in texts for m in re.findall(r'\{"type": "mlp", "params": \{[^{}]*\}\}', text)]
    assert len(examples) >= 2
    for example in examples:
        MlpParams.model_validate(example["params"])
    MlpParams.model_validate(MLP["params"])
