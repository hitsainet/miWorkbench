"""An id an agent passes cannot change which route a tool calls (train W-6 review, F1, 2026-11-30).

Tools put the ids they are given straight into the request path (`f"/api/saes/{sae_id}/detach"`), and httpx resolves
dot segments and splits off a query or a fragment before it sends. So before this review `miserver_detach_sae(
sae_id="../circuits/c1/activate#")` sent `POST /api/circuits/c1/activate`, and `miserver_delete_cluster(
cluster_id="../probes/events#", acknowledge_permanent=true)` sent `DELETE /api/probes/events` (every probe event, the
scope `miserver_clear_probe_events` insists on gone): any tool with an id in its path reached any route of its app,
past the tool's own checks. The six W-6 relays added a PATCH and a JSON-bodied POST to that set.

The refusal is `http_common.refuse_unsafe_path`, called on every way out of every MCP-side client (the miWorkbench,
miServer (three ways), miDataworks and miForge clients). These tests assert, through the built servers' tools and
through each client over a recording transport, that the request is NOT sent and the error is the contract's
`invalid_arguments`, and that ordinary ids, dotted ones included, still go through.

Controls (review record `0xcc/reviews/train_w6_review_2026-11-30.md`): each client's call removed, one at a time → red
here; the refusal's `?`/`#` or dot-segment test removed → red here.
"""
from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest
from mcp.server.mcpserver.exceptions import ToolError

from tests.support import mcp_drive

RECORDED = Path(__file__).resolve().parents[1] / "fixtures" / "miserver_answers_recorded_044.json"
BAD_IDS = ["../circuits/c1/activate#", "x/../../models/m1/unload", "..", ".", "a?scope=all", "a#b"]


# ── through the built servers: nothing is sent ──────────────────────────────────────────────────────────────────


@pytest.fixture(scope="module")
def world():
    with pytest.MonkeyPatch.context() as mp:
        backend = mcp_drive.RouteBackend()
        with mcp_drive.patched_routes(mp, backend):
            servers = {c: mcp_drive.build_category(c)
                       for c in ("miserver_runtime", "miserver_clusters", "circuits", "jlens")}
            yield backend, servers
            backend.unmapped.clear()


CASES = [
    # ENH-014 PW1 (train PW1r): attach and detach are acknowledged (D14b), so the id check is what refuses
    ("miserver_runtime", "miserver_detach_sae", "sae_id", {"acknowledge_live_change": True}),
    ("miserver_runtime", "miserver_attach_sae", "sae_id", {"layer": 1, "acknowledge_live_change": True}),
    ("miserver_runtime", "miserver_update_profile", "profile_id", {"name": "renamed"}),
    ("miserver_runtime", "miserver_delete_profile", "profile_id", {"acknowledge_permanent": True}),
    ("miserver_clusters", "miserver_delete_cluster", "cluster_id", {"acknowledge_permanent": True}),
    # the class, before W-6: a pre-existing relay, and a miWorkbench tool over its own backend
    ("miserver_clusters", "miserver_deactivate_cluster", "cluster_id", {}),
    ("circuits", "get_circuit", "circuit_id", {}),
    # ENH-014 PW1 (train PW1r): every new relay with an id in its path
    ("miserver_runtime", "miserver_sae", "sae_id", {"action": "cancel_download"}),
    ("miserver_runtime", "miserver_sae", "sae_id", {"action": "delete", "acknowledge_permanent": True}),
    ("miserver_runtime", "miserver_profile", "profile_id", {"action": "export"}),
    ("miserver_runtime", "miserver_reset_breaker", "name", {}),
    ("miserver_runtime", "miserver_set_intensity", "cluster_id", {"intensity": 0.5}),
]


@pytest.mark.parametrize("bad", BAD_IDS)
@pytest.mark.parametrize("category,tool,field,rest", CASES, ids=[c[1] for c in CASES])
def test_an_id_that_would_change_the_route_sends_nothing(world, category, tool, field, rest, bad):
    backend, servers = world
    backend.routes.clear(), backend.calls.clear(), backend.unmapped.clear()
    result = mcp_drive.call(servers[category], tool, {field: bad, **rest})
    sent = [(m, p) for m, p, _ in backend.calls if not p.endswith("/health")]
    assert sent == [], f"{tool}({field}={bad!r}) sent {sent}"
    assert result.is_error, result
    text = result.content[0].text
    assert text.startswith("invalid_arguments"), text[:300]
    assert "Nothing was sent" in text, text[:300]


def test_a_dotted_id_still_reaches_its_route(world):
    """miServer's SAE ids carry dots and `@` (`<repo>@<revision>--<dir>`): only a whole `.`/`..` segment is refused."""
    backend, servers = world
    backend.routes.clear(), backend.calls.clear(), backend.unmapped.clear()
    sae_id = "org--gemma-2.0-res@v1.5--layer_12"
    entry = json.loads(RECORDED.read_text(encoding="utf-8"))["answers"]["POST /api/saes/{sae_id}/detach"]
    backend.answer("POST", "/api/saes/{sae_id}/detach", entry["body"], status=int(entry["status"]))
    mcp_drive.call(servers["miserver_runtime"], "miserver_detach_sae", {"sae_id": sae_id, "acknowledge_live_change": True})
    sent = [(m, p) for m, p, _ in backend.calls if not p.endswith("/health")]
    assert sent == [("POST", f"/api/saes/{sae_id}/detach")], sent


# ── each way out of each client ─────────────────────────────────────────────────────────────────────────────────


class _Recorder:
    def __init__(self) -> None:
        self.requests: list[httpx.Request] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if request.url.host == "mf.invalid":
            # The miForge reader judges every 2xx against miForge's contract (it has no route like this one); a 404
            # is the tool's to read, so the reader's own check stays in place and the request is still recorded.
            return httpx.Response(404, json={"detail": "not found"})
        if request.url.path.endswith(".jsonl"):
            return httpx.Response(200, content=b'{"a": 1}\n', headers={"content-type": "application/jsonl"})
        return httpx.Response(200, json={"success": True, "data": {"ok": True}})


@pytest.fixture
def recorder(monkeypatch):
    from src.mcp_server import client as wb_client
    from src.mcp_server import dataworks_client, miforge_client, miserver_client

    rec = _Recorder()
    real = httpx._client.AsyncClient  # the class itself: this module's `world` fixture has patched `httpx.AsyncClient`

    def factory(*args, **kwargs):
        kwargs["transport"] = mcp_drive.transport_for(
            rec.handler, off_contract="W-6 review F1: a made-up path, to show only whether the client sends it")
        return real(*args, **kwargs)

    for module in (wb_client, miserver_client, dataworks_client, miforge_client):
        monkeypatch.setattr(module.httpx, "AsyncClient", factory)
    return rec


def _ways_out():
    """(name, a coroutine factory taking a path) for every way a request leaves an MCP-side client."""
    from src.mcp_server.client import MiWorkbenchClient
    from src.mcp_server.dataworks_client import DataworksClient
    from src.mcp_server.miforge_client import MiForgeReader
    from src.mcp_server.miserver_client import MiServerClient

    return {
        "miworkbench.request": lambda p: MiWorkbenchClient("http://wb.invalid").request("POST", p, json_body={}),
        "miserver.request_full": lambda p: MiServerClient("http://ms.invalid").request_full("PATCH", p, json_body={}),
        "miserver.get_jsonl": lambda p: MiServerClient("http://ms.invalid").get_jsonl(p),
        "miserver.raw_get": lambda p: MiServerClient("http://ms.invalid").raw_get(p),
        "dataworks.request": lambda p: DataworksClient("http://dw.invalid").request("DELETE", p),
        "miforge.get": lambda p: MiForgeReader("http://mf.invalid", 5.0, "t").get(p),
    }


WAYS = sorted(_ways_out())


@pytest.mark.parametrize("way", WAYS)
@pytest.mark.parametrize("bad", BAD_IDS)
def test_no_client_sends_a_path_an_id_has_redirected(recorder, way, bad):
    path = f"/api/things/{bad}/files.jsonl" if way == "miserver.get_jsonl" else f"/api/things/{bad}/act"
    with pytest.raises(ToolError) as caught:
        mcp_drive.run(_ways_out()[way](path))
    assert recorder.requests == [], [str(r.url) for r in recorder.requests]
    assert getattr(caught.value, "code", None) == "invalid_arguments"
    assert "Nothing was sent" in str(caught.value)


@pytest.mark.parametrize("way", WAYS)
def test_every_client_still_sends_an_ordinary_path(recorder, way):
    path = "/api/things/org--m-2.0@v1.5/files.jsonl" if way == "miserver.get_jsonl" else "/api/things/org--m-2.0@v1.5/act"
    mcp_drive.run(_ways_out()[way](path))
    assert len(recorder.requests) == 1
    assert recorder.requests[0].url.path.endswith(path)


def test_the_replication_report_sends_its_slug_as_a_query_parameter(world):
    """The one tool that wrote a query into its path now passes it as a parameter (so the refusal can hold)."""
    backend, servers = world
    backend.routes.clear(), backend.calls.clear(), backend.unmapped.clear(), backend.requests.clear()
    backend.answer("GET", "/api/v1/jlens/reports/replication", None, status=200)
    mcp_drive.call(servers["jlens"], "get_jlens_replication_report", {"slug": "s1&x=1"})
    sent = [r for r in backend.requests if not r.url.path.endswith("/health")]
    assert [(r.method, r.url.path, dict(r.url.params)) for r in sent] == [
        ("GET", "/api/v1/jlens/reports/replication", {"slug": "s1&x=1"})]
