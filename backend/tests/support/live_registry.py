"""The LIVE tool registry, joined to the one route walker (`src/mcp_server/route_map.py`; 046 WT1).

Membership comes from the authority: each reader builds the REAL server and reads `list_tools()` — the same call an
agent makes. `route_map` only ENRICHES a registered tool with the routes it calls (`list_tools()` cannot report
endpoints); it never decides what is registered. A tool whose registration line is deleted therefore drops out of the
covered set and its routes go uncovered, which is the red the parity guards exist for (memory:
derive-from-the-registry-not-the-source, source-scrape-guards-fail-open).

TWO READERS, NAMED FOR WHAT THEY COUNT (ENH-014 D11a, train W-7, 2026-11-30):

* `deployed_tools()` — the set production serves, and the ONLY set a coverage guard may count. It is built from the
  manifest ArgoCD deploys (`k8s/base/mcp.yaml`, the `miworkbench-mcp` Deployment's `mcp-server` container): a native
  tool counts when its category is in `DEFAULT_CATEGORIES` AND in the manifest's `MCP_TOOL_CATEGORIES`; a relay counts
  when its category is in the manifest AND its product's server address is set there. Every other `MCP_*` value the
  manifest sets (`MCP_STEERING_APPROVAL`, `MCP_PROBE_GPU_APPROVAL`, …) is read from it, never forced. Until W-7 the
  guards counted every category, including `admin`, which no deployment enabled: two delete tools were "coverage" that
  no agent could call (PW0 FPRD FR-4).
* `every_category_tools()` — every category this build can register, every product address set. For a guard about
  the registry itself (every registered tool is walked, every relay is typed) and for a PROHIBITION ("no tool writes
  X", "only these tools call Y"), which must hold over every tool the build can register, deployed or not: a tool in
  a category the manifest leaves off is one variable away from live (W-7 review F2). Never for coverage.
  `test_deployed_registry.py::test_only_the_registry_guards_read_every_category` holds the list of its readers.

Moved from `tests/support/mcp_route_map.py` (deleted in 046 P1), whose walker moved into `src/mcp_server/route_map.py`.
"""
from __future__ import annotations

import asyncio
import os
from pathlib import Path
from typing import Any, Mapping, Optional

from src.mcp_server.route_map import normalise, tool_routes, unreadable_calls  # noqa: F401  (re-exported)

REPO_ROOT = Path(__file__).resolve().parents[3]
#: What ArgoCD deploys (`k8s/base` through kustomize); `test_reachability.py` pins the category list in it.
MANIFEST = REPO_ROOT / "k8s" / "base" / "mcp.yaml"
DEPLOYMENT = "miworkbench-mcp"
CONTAINER = "mcp-server"
#: Read from a Secret in production; the test server runs on stdio with anonymous access instead.
SECRET_ENV = frozenset({"MCP_AUTH_TOKEN"})


def manifest_env(path: Path = MANIFEST) -> dict[str, str]:
    """`{name: value}` of every env entry with a literal `value` in the MCP Deployment's server container.

    Parsed YAML, never a regex: a reader that matched nothing would deploy nothing and assert nothing. A manifest
    without the Deployment, the container or an env list is an error."""
    import yaml

    docs = [d for d in yaml.safe_load_all(path.read_text(encoding="utf-8")) if isinstance(d, dict)]
    deployments = [d for d in docs if d.get("kind") == "Deployment"
                   and (d.get("metadata") or {}).get("name") == DEPLOYMENT]
    if len(deployments) != 1:
        raise AssertionError(f"{path}: expected one Deployment {DEPLOYMENT!r}, found {len(deployments)}")
    containers = [c for c in deployments[0]["spec"]["template"]["spec"]["containers"] if c.get("name") == CONTAINER]
    if len(containers) != 1 or not containers[0].get("env"):
        raise AssertionError(f"{path}: the {DEPLOYMENT} Deployment has no {CONTAINER!r} container with an env list")
    # Loaded by FILE, not as `tests.support.k8s_env`: miServer's cross-repo parity guard imports this module from
    # miWorkbench's tree, where `tests.support` names miServer's own package (miServer CI, 2026-12-19).
    import importlib.util

    spec = importlib.util.spec_from_file_location("_miworkbench_k8s_env", Path(__file__).with_name("k8s_env.py"))
    assert spec is not None and spec.loader is not None
    k8s_env = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(k8s_env)
    container_env = k8s_env.container_env

    return {k: str(v) for k, v in container_env(containers[0], literal_only=True).items()}


def _categories(value: str) -> set[str]:
    from src.core.legacy_names import map_category

    return {map_category(c.strip()) for c in value.split(",") if c.strip()}


def deployed_categories(env: Optional[Mapping[str, str]] = None) -> set[str]:
    """The categories production serves (D11a): native ones in `DEFAULT_CATEGORIES` and the manifest, relay ones in
    the manifest with their product's address set there."""
    from src.mcp_server.config import DEFAULT_CATEGORIES
    from src.mcp_server.tools import CATEGORY_MODULES, external_categories

    env = manifest_env() if env is None else env
    requested = _categories(env.get("MCP_TOOL_CATEGORIES", ""))
    native = requested & _categories(DEFAULT_CATEGORIES) & set(CATEGORY_MODULES)
    relays = {c for c, product in external_categories().items()
              if c in requested and env.get(product.spec.url_env, "").strip()}
    return native | relays


def _deploy_env(monkeypatch, env: Mapping[str, str]) -> None:
    """This process's environment as the pod's: every `MCP_*` and product-address variable cleared, then the
    manifest's values set (the category list replaced by the deployed set)."""
    from src.mcp_server.products import PRODUCTS

    addresses = {spec.url_env for spec in PRODUCTS} | {k for k in env if k.endswith("_API_URL")}
    for name in list(os.environ):
        if name.startswith("MCP_") or name in addresses:
            monkeypatch.delenv(name, raising=False)
    for name, value in env.items():
        if name not in SECRET_ENV and (name.startswith("MCP_") or name in addresses):
            monkeypatch.setenv(name, value)
    monkeypatch.setenv("MCP_TOOL_CATEGORIES", ",".join(sorted(deployed_categories(env))))


def deployed_settings(monkeypatch, env: Optional[Mapping[str, str]] = None) -> Any:
    """The `MCPSettings` the pod builds from the manifest (anonymous on stdio; the token is a Secret there)."""
    from src.mcp_server.config import MCPSettings

    _deploy_env(monkeypatch, manifest_env() if env is None else env)
    return MCPSettings(allow_anonymous=True)


def deployed_tools(monkeypatch, env: Optional[Mapping[str, str]] = None) -> set[str]:
    """Every tool on the REAL server built as the deployed manifest builds it — the set a coverage guard counts."""
    from src.mcp_server.server import build_server

    mcp, _client = build_server(deployed_settings(monkeypatch, env), stdio=True)
    return {t.name for t in asyncio.run(mcp.list_tools())}


def every_category_tools(monkeypatch) -> set[str]:
    """Every tool on the REAL server with EVERY category enabled and every product's URL set. NOT coverage: a guard
    about the registry itself (each registered tool is walked, each relay typed) reads this."""
    from src.mcp_server.config import MCPSettings
    from src.mcp_server.products import PRODUCTS
    from src.mcp_server.server import build_server
    from src.mcp_server.tools import all_categories

    for spec in PRODUCTS:
        monkeypatch.setenv(spec.url_env, f"http://{spec.name}.test")
    settings = MCPSettings(
        tool_categories=",".join(sorted(all_categories())), allow_anonymous=True
    )
    mcp, _client = build_server(settings, stdio=True)
    return {t.name for t in asyncio.run(mcp.list_tools())}


def called_routes(registered: set[str], product: str, prefix: str = "") -> dict[tuple[str, str], set[str]]:
    """`{(METHOD, prefix + normalised path): {tools}}` for REGISTERED tools calling `product`."""
    routes = tool_routes()
    out: dict[tuple[str, str], set[str]] = {}
    for tool in registered:
        for prod, method, path in routes.get(tool, ()):
            if prod == product:
                out.setdefault((method, normalise(prefix + path)), set()).add(tool)
    return out
