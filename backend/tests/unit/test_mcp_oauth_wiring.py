"""ENH-015 wiring (FTDD 049 §3): each route is in the LIVE app, the pod's middleware is the one `build_http_app`
adds, the prune task is on the beat and in a worker, no MCP tool reaches the new routes, and the Ingress routes the
AS paths on the https MCP host only and `/internal` nowhere.

Removing any include, add_middleware, beat entry or Ingress path turns a test here red (controls in the review record).
"""
from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from tests.support.sibling_repos import REPO_ROOT

OAUTH_ROUTES = {
    ("GET", "/.well-known/oauth-authorization-server"), ("POST", "/register"), ("GET", "/authorize"),
    ("GET", "/authorize/status"), ("GET", "/authorize/continue"), ("POST", "/token"), ("POST", "/revoke"),
    ("POST", "/internal/mcp-auth/introspect"), ("POST", "/internal/mcp-auth/legacy-uses"),
}
CLIENT_ROUTES = {
    ("GET", "/api/v1/mcp/clients"), ("POST", "/api/v1/mcp/clients/{client_id}/revoke"),
    ("POST", "/api/v1/mcp/clients/keys"),
}
AS_PATHS = {("/.well-known/oauth-authorization-server", "Exact"), ("/authorize", "Prefix"), ("/token", "Exact"),
            ("/register", "Exact"), ("/revoke", "Exact")}
MANIFESTS = REPO_ROOT / "k8s" / "base"


def _served() -> set[tuple[str, str]]:
    from src.main import app

    return {(m.upper(), path) for path, ops in app.openapi()["paths"].items() for m in ops}


def test_every_oauth_route_is_served():
    served = _served()
    assert OAUTH_ROUTES <= served, sorted(OAUTH_ROUTES - served)
    assert CLIENT_ROUTES <= served, sorted(CLIENT_ROUTES - served)


def test_build_http_app_adds_the_oauth_middleware():
    from src.mcp_server.config import MCPSettings
    from src.mcp_server.oauth_resource import OAuthBearerMiddleware
    from src.mcp_server.server import build_http_app, build_server

    settings = MCPSettings(auth_token="t" * 40, _env_file=None, tool_categories="read")
    mcp, _ = build_server(settings)
    app = build_http_app(mcp, settings)
    added = [m for m in app.user_middleware if m.cls is OAuthBearerMiddleware]
    assert len(added) == 1
    assert added[0].kwargs["token"] == "t" * 40 and added[0].kwargs["state"] is mcp.legacy_token_state


def test_the_prune_beat_entry_is_wired():
    from src.core.celery_app import celery_app

    entry = celery_app.conf.beat_schedule["prune-mcp-oauth"]
    assert entry["task"] == "prune_mcp_oauth" and entry["schedule"] == 3600.0
    queue = entry["options"]["queue"]
    assert getattr(queue, "name", queue) == "low_priority" and entry["options"]["expires"] < 3600
    assert celery_app.conf.task_routes["prune_mcp_oauth"] == {"queue": "low_priority"}


def test_a_worker_registers_the_prune_task():
    """A worker registers only the include list's modules; looked up in a fresh interpreter's registry."""
    from tests.unit.test_training_evaluation_task_registered_in_worker import _worker_registry

    assert "prune_mcp_oauth" in _worker_registry()


def test_the_prune_task_runs_the_real_prune(monkeypatch):
    """The task calls `prune` once with its session and reports the count (payload and call count)."""
    from contextlib import contextmanager

    from src.services.mcp_client_auth import prune as prune_mod
    from src.workers import mcp_oauth_prune

    calls = []
    marker = object()

    def fake(session, now=None):
        calls.append(session)
        return ["mwb_cl_a", "mwb_cl_b"]

    @contextmanager
    def db():
        yield marker

    monkeypatch.setattr(prune_mod, "prune", fake)
    monkeypatch.setattr(mcp_oauth_prune.prune_mcp_oauth, "get_db", db, raising=False)
    assert mcp_oauth_prune.prune_mcp_oauth.run() == {"pruned_clients": 2}
    assert calls == [marker]


def test_no_mcp_tool_reaches_the_new_routes(monkeypatch):
    """BR-10: the live registry (every category) holds no tool calling `/mcp/clients*` or deciding approvals."""
    from src.mcp_server.route_map import tool_routes
    from tests.support.live_registry import every_category_tools

    tools = every_category_tools(monkeypatch)
    assert len(tools) > 300
    routes = tool_routes()
    hits = {t for t in tools for prod, _m, path in routes.get(t, ()) if prod == "miworkbench"
            and (path.startswith("/mcp/clients") or path.endswith("/approve") or path.endswith("/deny"))}
    assert not hits, hits


def _ingresses() -> list[dict]:
    docs = []
    for path in sorted(MANIFESTS.glob("*.yaml")):
        docs += [d for d in yaml.safe_load_all(path.read_text()) if d and d.get("kind") == "Ingress"]
    return docs


def _rules() -> list[tuple[str, str, str, str]]:
    out = []
    for ing in _ingresses():
        for rule in ing["spec"]["rules"]:
            for p in rule["http"]["paths"]:
                out.append((rule["host"], p["path"], p["pathType"], p["backend"]["service"]["name"]))
    return out


def test_the_as_paths_are_routed_on_the_https_mcp_host_only():
    rules = _rules()
    to_backend = {(h, p, t) for h, p, t, s in rules if s == "miworkbench-backend" and not p.startswith("/api")
                  and p != "/ws"}
    assert to_backend == {("mcp-workbench.hitsai.net", p, t) for p, t in AS_PATHS}, sorted(to_backend)


def test_no_ingress_routes_internal_to_the_backend():
    """The introspection and legacy-push routes are reachable only inside the cluster."""
    # Review 2026-12-02 (miForge F-6): the whole prefix, not only today's two routes.
    for target in ("/internal", "/internal/", "/internal/mcp-auth", "/internal/mcp-auth/introspect",
                   "/internal/mcp-auth/legacy-uses", "/internal/mcp-auth/anything-added-later"):
        for host in {h for h, *_ in _rules()}:
            matches = [(p, t, s) for h, p, t, s in _rules() if h == host and (
                (t == "Exact" and p == target) or (t == "Prefix" and (target == p or target.startswith(p.rstrip("/") + "/")
                                                                      or p == "/")))]
            if not matches:
                continue
            best = max(matches, key=lambda m: (m[1] == "Exact", len(m[0])))
            assert best[2] != "miworkbench-backend", (host, target, best)


async def test_no_one_files_a_client_connection_through_the_generic_route():
    """FR-6: only `GET /authorize` files `mcp_client_connect`; `POST /mcp/approvals` refuses it, agent or not."""
    import httpx

    from src.main import app

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as c:
        for headers in ({}, {"X-MiStudio-Agent": "mcp"}):
            r = await c.post("/api/v1/mcp/approvals", headers=headers,
                             json={"tool_name": "mcp_client_connect", "payload": {"client_id": "x"}})
            assert r.status_code == 422 and r.json()["detail"]["code"] == "approval_filed_by_its_route", r.text


@pytest.mark.parametrize("manifest, container", [("backend.yaml", "backend"), ("mcp.yaml", "mcp-server")])
def test_the_containers_name_the_trusted_proxies_and_the_tunnel_peer(manifest, container):
    """ENH015-F7-CFIP: the API container (/register, /authorize) and the MCP pod (introspection's "last seen from")
    both set MCP_OAUTH_TRUSTED_PROXIES and MCP_TUNNEL_PEERS to parseable, non-empty, non-'everyone' lists, and the
    tunnel peer is NOT inside the proxy list (else gate (b) would read the ingress's own address)."""
    import ipaddress

    deploy = next(d for d in yaml.safe_load_all((MANIFESTS / manifest).read_text())
                  if d and d.get("kind") == "Deployment")
    containers = {c["name"]: c for c in deploy["spec"]["template"]["spec"]["containers"]}
    env = {e["name"]: e.get("value") for e in containers[container].get("env", [])}
    parsed = {}
    for name in ("MCP_OAUTH_TRUSTED_PROXIES", "MCP_TUNNEL_PEERS"):
        value = env.get(name)
        assert value, f"{name} missing from the {container} container"
        parsed[name] = [ipaddress.ip_network(p.strip(), strict=False) for p in value.split(",") if p.strip()]
        assert parsed[name] and not any(n.prefixlen == 0 for n in parsed[name]), f"{name} must not be 'everyone'"
    assert not any(t.overlaps(p) for t in parsed["MCP_TUNNEL_PEERS"] for p in parsed["MCP_OAUTH_TRUSTED_PROXIES"])
