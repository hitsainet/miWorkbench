"""The parity guards count the DEPLOYED registry (ENH-014 D11, D11a; PW0 FPRD FR-4, Q-F1, Q-F2; train W-7, 2026-11-30).

`tests/support/live_registry.deployed_tools()` builds the real server from `k8s/base/mcp.yaml`: a native tool counts
when its category is in `DEFAULT_CATEGORIES` and the manifest's `MCP_TOOL_CATEGORIES`; a relay counts when its
category is in the manifest and its product's address is set there; every other `MCP_*` switch is the manifest's.
Before W-7 the guards counted every category (the retired `admin` included, which no deployment enabled) and forced
`MCP_STEERING_APPROVAL=true` while the manifest sets `"false"`.

Controls (record `0xcc/reviews/train_w7_2026-11-30.md`): drop `probe_monitors` from the manifest's
`MCP_TOOL_CATEGORIES` → `test_mcp_route_parity.py` red; force `MCP_STEERING_APPROVAL=true` in `_deploy_env` →
`test_the_switches_are_the_manifests` red; count every category in `deployed_tools` → `test_every_counted_tool_is_in_
a_deployed_category` red (with a category off); put `admin` back in `VALID_CATEGORIES` → `test_admin_is_retired` red.
"""
from __future__ import annotations

import pytest

from tests.support import live_registry as lr


@pytest.fixture(scope="module")
def index() -> dict[str, str]:
    """`{tool: category}` from the live registry, one server per category (the howto tool's own index)."""
    from src.mcp_server.tools.howto import _all_tools

    return {name: category for category, entries in _all_tools().items() for name, _summary in entries}


def test_the_reader_sees_the_deployment():
    env = lr.manifest_env()
    assert "probe_monitors" in env["MCP_TOOL_CATEGORIES"] and "miserver_runtime" in env["MCP_TOOL_CATEGORIES"]
    assert env["MCP_STEERING_APPROVAL"] == "false" and env["MCP_PROBE_GPU_APPROVAL"] == "true"
    assert env["MISERVER_API_URL"].startswith("http://") and env["MIDATAWORKS_API_URL"].startswith("http://")
    assert "MCP_AUTH_TOKEN" not in env, "the token is a secretKeyRef: no literal value to read"


def test_the_deployed_categories_follow_D11a():
    from src.mcp_server.config import DEFAULT_CATEGORIES
    from src.mcp_server.tools import CATEGORY_MODULES, external_categories

    deployed = lr.deployed_categories()
    defaults = {c.strip() for c in DEFAULT_CATEGORIES.split(",")}
    assert {c for c in deployed if c in CATEGORY_MODULES} == defaults, "every default native category is deployed"
    assert {c for c in deployed if c in external_categories()} == set(external_categories()), \
        "every relay category is in the manifest with its address"


def test_a_relay_without_its_address_does_not_count(monkeypatch):
    env = {k: v for k, v in lr.manifest_env().items() if k != "MISERVER_API_URL"}
    assert not {c for c in lr.deployed_categories(env) if c.startswith("miserver_")}
    tools = lr.deployed_tools(monkeypatch, env)
    assert not [t for t in tools if t.startswith("miserver_")] and "dataworks_list_datasets" in tools


def test_a_native_category_outside_the_defaults_does_not_count(monkeypatch):
    """D11a (1): in the manifest is not enough. `wsp` taken out of the code's defaults stops counting."""
    from src.mcp_server import config

    monkeypatch.setattr(config, "DEFAULT_CATEGORIES", config.DEFAULT_CATEGORIES.replace(",wsp", ""))
    assert "wsp" not in lr.deployed_categories()
    assert "capture_wsp_heldout" not in lr.deployed_tools(monkeypatch)


def test_a_category_dropped_from_the_manifest_uncovers_its_routes(monkeypatch):
    """The BR-6 control, in-process: the manifest without `probe_monitors` serves none of its tools, and the route
    they call is uncovered."""
    env = dict(lr.manifest_env())
    env["MCP_TOOL_CATEGORIES"] = ",".join(c for c in env["MCP_TOOL_CATEGORIES"].split(",") if c != "probe_monitors")
    tools = lr.deployed_tools(monkeypatch, env)
    assert "start_probe_training_run" not in tools and "list_probe_monitors" not in tools
    assert ("POST", "/api/v1/probe-monitors/runs") not in lr.called_routes(tools, "miworkbench", "/api/v1")


def test_every_counted_tool_is_in_a_deployed_category(monkeypatch, index):
    """D11: every tool a coverage guard counts sits in a category production serves. A tool no category map holds
    cannot be attributed, and is a red too."""
    deployed = lr.deployed_categories()
    tools = lr.deployed_tools(monkeypatch)
    assert len(tools) > 300, len(tools)
    unattributed = sorted(t for t in tools if t not in index)
    assert not unattributed, unattributed
    outside = sorted((t, index[t]) for t in tools if index[t] not in deployed)
    assert not outside, outside


def test_the_two_deletes_count_and_admin_is_retired(monkeypatch, index):
    from src.mcp_server.config import MCPSettings, VALID_CATEGORIES
    from src.mcp_server.tools import all_categories

    assert "admin" not in VALID_CATEGORIES and "admin" not in all_categories()
    assert MCPSettings(tool_categories="read,admin", allow_anonymous=True).unknown_categories() == {"admin"}
    assert index["delete_extraction"] == "read" and index["delete_experiment"] == "experiments"
    tools = lr.deployed_tools(monkeypatch)
    assert {"delete_extraction", "delete_experiment"} <= tools
    covered = lr.called_routes(tools, "miworkbench", "/api/v1")
    assert covered[("DELETE", "/api/v1/extractions/{}")] == {"delete_extraction"}
    assert covered[("DELETE", "/api/v1/steering/experiments/{}")] == {"delete_experiment"}


def test_the_switches_are_the_manifests(monkeypatch):
    """Q-F2: every switch is read from the manifest, never forced, and the process's own environment does not leak
    into the deployed build."""
    monkeypatch.setenv("MCP_STEERING_APPROVAL", "true")
    monkeypatch.setenv("MCP_PROBE_GPU_APPROVAL", "false")
    monkeypatch.setenv("MCP_TOOL_CATEGORIES", "read")
    settings = lr.deployed_settings(monkeypatch)
    assert settings.steering_approval is False and settings.probe_gpu_approval is True
    assert settings.enabled_categories() == lr.deployed_categories()
    # It READS the value: a manifest that says true is true.
    flipped = {**lr.manifest_env(), "MCP_STEERING_APPROVAL": "true"}
    assert lr.deployed_settings(monkeypatch, flipped).steering_approval is True


def test_every_category_is_a_separate_reader(monkeypatch):
    """The registry guards (each tool walked, each relay typed) keep every category; it is not the coverage set."""
    every = lr.every_category_tools(monkeypatch)
    assert lr.deployed_tools(monkeypatch) <= every


# ── W-7 review: the reader's refusals and the process environment (survivors R1, R2, R5) ─────────────────────────


@pytest.mark.parametrize("broken", [
    "kind: Deployment\nmetadata: {name: miworkbench-mcp}\nspec: {template: {spec: {containers: [{name: mcp-server}]}}}\n",
    "kind: Deployment\nmetadata: {name: miworkbench-mcp}\nspec: {template: {spec: {containers: [{name: other, env: "
    "[{name: MCP_TOOL_CATEGORIES, value: read}]}]}}}\n",
    "kind: Service\nmetadata: {name: miworkbench-mcp}\n",
], ids=["no-env-list", "no-mcp-server-container", "no-deployment"])
def test_a_manifest_the_reader_cannot_place_is_an_error_not_an_empty_deployment(tmp_path, broken):
    """An empty env would deploy no category, count no tool and leave every route uncovered for a reason no one
    reads (survivor R1: the no-env refusal returned `{}` and nothing was red)."""
    path = tmp_path / "mcp.yaml"
    path.write_text(broken)
    with pytest.raises(AssertionError, match="miworkbench-mcp"):
        lr.manifest_env(path)


def test_a_process_setting_the_manifest_does_not_set_does_not_leak_in(monkeypatch):
    """The manifest leaves `MCP_STEERING_MAX_NEW_TOKENS` at the code's default; a developer shell's value must not
    reach the deployed build (survivor R2: the clearing loop removed, and every switch the manifest DOES set still
    read right, so nothing was red)."""
    from src.mcp_server.config import MCPSettings

    assert "MCP_STEERING_MAX_NEW_TOKENS" not in lr.manifest_env()
    monkeypatch.setenv("MCP_STEERING_MAX_NEW_TOKENS", "7")
    default = MCPSettings.model_fields["steering_max_new_tokens"].default
    assert lr.deployed_settings(monkeypatch).steering_max_new_tokens == default != 7


def test_a_literal_token_in_the_manifest_is_never_used(monkeypatch):
    """The token is a Secret in production; were a literal ever written into the manifest the test build stays
    anonymous on stdio rather than adopting it (survivor R5)."""
    env = {**lr.manifest_env(), "MCP_AUTH_TOKEN": "t" * 40}
    assert lr.deployed_settings(monkeypatch, env).auth_token == ""


#: Who may read `every_category_tools`: the guards about the registry ITSELF (every registered tool walked, every relay
#: typed), the PROHIBITIONS ("no tool may write the environment / purge a dataset / revoke a code rule", "only these
#: tools write these routes"), which must hold over every tool the build can register, deployed or not (W-7 review F2:
#: a tool in a category the manifest leaves off is one variable from live, which is how `admin`'s deletes sat), and
#: this file. Every other registry reader counts COVERAGE, and must read `deployed_tools` (D11a).
EVERY_CATEGORY_READERS = frozenset({
    "test_route_map.py", "test_relay_output_schemas.py", "test_deployed_registry.py",
    "test_code_rules_api.py", "test_mcp_environment_tool.py", "test_probe_dataset_lifecycle.py",
    "test_miserver_environment_tools.py", "test_miserver_operator_parity_tools.py",
    # ENH-014 PW1 (integration, train W-ENH014): its "exactly its tool" prohibition over every category, with a
    # deployment check beside it (as W-6's file).
    "test_miserver_parity_wave1_tools.py",
    # ENH-015 FR-8, FR-17 (BR-10): "no tool decides, lists, revokes or issues a client connection" is a prohibition over
    # every tool the build can register, deployed or not.
    "test_mcp_client_approval_conformance.py", "test_mcp_oauth_wiring.py",
    # 052: every existing miDataworks J-Lens relay is registered by the build, deployed or not (a registry guard).
    "test_dataworks_jlens_relays.py",
})


def test_only_the_registry_guards_read_every_category():
    """D11a: a coverage guard counts the deployed registry. Today the manifest enables every category, so a guard that
    read `every_category_tools` instead would pass unchanged (survivors R6, R7: the two route-parity guards switched
    to it, green) and would go on passing the day the deployment drops a category. So the reader is held to the
    registry guards and the prohibitions by import or attribute, aliases included, over `backend/tests/`."""
    import ast
    from pathlib import Path

    from tests.support.source_tree import python_sources

    tests = Path(__file__).resolve().parents[1]
    found = set()
    for path, text in python_sources(tests):
        for node in ast.walk(ast.parse(text, filename=str(path))):
            if (isinstance(node, ast.ImportFrom) and any(a.name == "every_category_tools" for a in node.names)) or (
                    isinstance(node, ast.Attribute) and node.attr == "every_category_tools"):
                found.add(path.name)
    found.discard("live_registry.py")
    assert found == EVERY_CATEGORY_READERS, (
        f"read every_category_tools outside the registry guards: {sorted(found - EVERY_CATEGORY_READERS)}; "
        f"listed but no longer reading it: {sorted(EVERY_CATEGORY_READERS - found)}")


#: A reader of `every_category_tools` that ALSO reads `deployed_tools`, and how many times: a deployment test beside
#: the prohibition (`test_the_six_tools_are_on_the_deployed_registry`). Every other prohibition file reads none.
DEPLOYED_BESIDE_A_PROHIBITION = {"test_miserver_operator_parity_tools.py": 1, "test_miserver_parity_wave1_tools.py": 1}


def test_no_prohibition_counts_the_deployed_set():
    """The other half of F2: a prohibition switched to `deployed_tools` while its file still imports
    `every_category_tools` for nothing passed the reader census (control F2-purge). So in each prohibition file,
    `deployed_tools` is read exactly as often as `DEPLOYED_BESIDE_A_PROHIBITION` says (by import or attribute)."""
    import ast
    from pathlib import Path

    unit = Path(__file__).resolve().parent
    registry_guards = {"test_route_map.py", "test_relay_output_schemas.py", "test_deployed_registry.py"}
    for name in sorted(EVERY_CATEGORY_READERS - registry_guards):
        tree = ast.parse((unit / name).read_text(encoding="utf-8"))
        reads = sum(1 for node in ast.walk(tree)
                    if (isinstance(node, ast.ImportFrom) and any(a.name == "deployed_tools" for a in node.names))
                    or (isinstance(node, ast.Attribute) and node.attr == "deployed_tools"))
        assert reads == DEPLOYED_BESIDE_A_PROHIBITION.get(name, 0), (
            f"{name} reads deployed_tools {reads} time(s): a prohibition must hold over every category")
