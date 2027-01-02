"""MCP smoke tests for the Feature 016 circuit-discovery tools (R2 T4 /
SC-7). Each tool posts/gets the right path with the documented body shape,
via a mocked client. Uses the _register_and_get harness pattern."""

import anyio
import pytest

from src.mcp_server.config import MCPSettings


def _register_and_get(tool_name):
    """The tool on the REAL client over contract-shaped route fakes (046 FTASKS 7.5: no mock client), each verb
    recorded for the payload assertions."""
    from mcp.server.mcpserver import MCPServer

    from src.mcp_server.tools import circuits
    from tests.support.mcp_drive import recorded_workbench

    mcp = MCPServer("test")
    client, _backend = recorded_workbench()
    settings = MCPSettings(auth_token="t", _env_file=None)
    circuits.register(mcp, client, settings)
    return mcp._tool_manager._tools[tool_name], client  # noqa: SLF001


class TestCircuitDiscoveryToolSmoke:
    def test_start_circuit_capture_defaults_confirm_false(self):
        tool, client = _register_and_get("start_circuit_capture")
        anyio.run(lambda: tool.run({
            "dataset_id": "ds1", "layers": [{"layer": 13, "sae_id": "s1"}]}, context=None))
        args, kwargs = client.post.call_args
        assert args[0] == "/circuit-capture"
        assert kwargs["json_body"]["confirm"] is False
        assert kwargs["json_body"]["dataset_id"] == "ds1"

    def test_list_circuit_captures(self):
        tool, client = _register_and_get("list_circuit_captures")
        anyio.run(lambda: tool.run({}, context=None))
        client.get.assert_awaited_once_with("/circuit-capture")

    def test_run_circuit_discovery_passes_seed_refs(self):
        tool, client = _register_and_get("run_circuit_discovery")
        anyio.run(lambda: tool.run({
            "capture_run_id": "cap1", "mode": "seeded", "granularity": "cluster",
            "seed_refs": [{"layer": 13, "cluster_profile_id": "clp"}]}, context=None))
        args, kwargs = client.post.call_args
        assert args[0] == "/circuit-discovery"
        assert kwargs["json_body"]["seed_refs"] == [
            {"layer": 13, "cluster_profile_id": "clp"}]
        assert kwargs["json_body"]["mode"] == "seeded"

    def test_get_discovery_results_forwards_include_flag(self):
        tool, client = _register_and_get("get_discovery_results")
        anyio.run(lambda: tool.run({"run_id": "dsc1"}, context=None))
        args, kwargs = client.get.call_args
        assert args[0] == "/circuit-discovery/dsc1"
        assert kwargs.get("include_candidates") is True

    def test_run_attribution_pass(self):
        tool, client = _register_and_get("run_attribution_pass")
        anyio.run(lambda: tool.run({"run_id": "dsc1"}, context=None))
        args, _ = client.post.call_args
        assert args[0] == "/circuit-discovery/dsc1/attribution"


class TestValidationToolSmoke:
    """017 MCP tools (validation + manifests)."""

    def test_validate_circuit_edges(self):
        tool, client = _register_and_get("validate_circuit_edges")
        anyio.run(lambda: tool.run({"run_id": "dsc1", "ordering": "attr", "k": 10}, context=None))
        args, kwargs = client.post.call_args
        assert args[0] == "/circuit-discovery/dsc1/validate"
        assert kwargs["json_body"]["ordering"] == "attr"
        assert kwargs["json_body"]["k"] == 10

    def test_run_circuit_faithfulness(self):
        tool, client = _register_and_get("run_circuit_faithfulness")
        anyio.run(lambda: tool.run({"circuit_id": "crc_1", "mode": "both"}, context=None))
        args, kwargs = client.post.call_args
        assert args[0] == "/circuits/crc_1/faithfulness"
        assert kwargs["json_body"]["mode"] == "both"

    def test_run_circuit_faithfulness_057_defaults_and_baseline(self):
        """057 FR-057.10/.12: omitted truncation means the full complement (None reaches the API), and the
        baseline is sent through. One call, exact body."""
        tool, client = _register_and_get("run_circuit_faithfulness")
        anyio.run(lambda: tool.run({"circuit_id": "crc_1", "baseline": "corpus_mean"}, context=None))
        assert client.post.await_count == 1
        args, kwargs = client.post.call_args
        assert kwargs["json_body"] == {"mode": "both", "k_nonmembers": None, "ablate_all_n": None,
                                       "baseline": "corpus_mean", "n_prompts": 16, "seed": 0, "gpu": "auto"}

    def test_get_validation_manifest(self):
        tool, client = _register_and_get("get_validation_manifest")
        anyio.run(lambda: tool.run({"manifest_id": "vman_1"}, context=None))
        client.get.assert_awaited_once_with("/validation-manifests/vman_1")

    def test_reproduce_validation(self):
        tool, client = _register_and_get("reproduce_validation")
        anyio.run(lambda: tool.run({"manifest_id": "vman_1"}, context=None))
        args, kwargs = client.post.call_args
        assert args[0] == "/validation-manifests/vman_1/reproduce"
        # Omitted: no body, so the endpoint reuses the original run's request
        # rather than being told "auto".
        assert kwargs.get("json_body") is None

    @pytest.mark.parametrize("tool_name, path", [
        ("reproduce_validation", "/validation-manifests/vman_1/reproduce"),
        ("reproduce_calibration", "/circuits/calibration-manifests/vman_1/reproduce"),
    ])
    def test_reproduce_sends_the_card_it_is_given(self, tool_name, path):
        """MCP parity with the Manifest drawer's picker (review round 3).

        MUTATION CONTROL, verified red then restored: either tool posting no
        body regardless of `gpu` fails this test.
        """
        tool, client = _register_and_get(tool_name)
        anyio.run(lambda: tool.run({"manifest_id": "vman_1", "gpu": "GPU-abc"}, context=None))
        assert client.post.await_count == 1
        client.post.assert_awaited_once_with(path, json_body={"gpu": "GPU-abc"})

    def test_list_validation_manifests_filters(self):
        tool, client = _register_and_get("list_validation_manifests")
        anyio.run(lambda: tool.run({"circuit_id": "crc_1"}, context=None))
        args, kwargs = client.get.call_args
        assert args[0] == "/validation-manifests"
        assert kwargs.get("circuit_id") == "crc_1"
