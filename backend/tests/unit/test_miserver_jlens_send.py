"""Acceptance 2026-12-18, gaps G1 and G2: a stored handoff goes to miServer BY ID (miWorkbench posts the document
itself), and on request its watchlists and profiles too, each reported on its own.

Wiring held here: the live route, the deployed MCP tool's payload and call count, the service's three posts with their
bodies and call counts, and the miServer route names against miServer's own OpenAPI document (cross-repo)."""
from __future__ import annotations

import json
import os
import subprocess
import sys

import httpx
import pytest
from fastapi import HTTPException

from src.services import miserver_jlens_send as send
from src.services import miserver_read

HID = "ho_0123456789abcdef"
DOC = {"handoff_id": HID, "lens": {"slug": "org--m"},
       "watchlists": [{"document": {"name": "w0"}, "scoring": {}}, {"document": {"name": "w1"}, "scoring": {}}],
       "profiles": [{"profile_id": "p0"}]}


class FakeMiServer:
    def __init__(self, refuse_watchlist: int | None = None):
        self.calls: list[tuple[str, dict, dict]] = []
        self.refuse_watchlist = refuse_watchlist
        self.n_watch = 0

    def handler(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        self.calls.append((request.url.path, dict(request.url.params), body))
        if request.url.path == send.LENS_IMPORT_ROUTE:
            return httpx.Response(200, json={"success": True, "data": {
                "id": "jl_000000000001", "import_status": "importing", "lens_sha256": None}})
        if request.url.path == send.WATCHLIST_IMPORT_ROUTE:
            i = self.n_watch
            self.n_watch += 1
            if i == self.refuse_watchlist:
                return httpx.Response(409, json={"success": False, "error": {
                    "code": "WATCHLIST_CONFLICT", "message": "same entry again", "details": {}}})
            return httpx.Response(200, json={"success": True, "data": {"watchlist_id": f"jw_{i:012d}",
                                                                       "name": body["document"]["name"]}})
        if request.url.path == send.PROFILE_IMPORT_ROUTE:
            return httpx.Response(200, json={"success": True, "data": {
                "id": "jp_000000000001", "name": "p0", "scope": request.url.params.get("scope", "block_output")}})
        if request.url.path.endswith("/scope") and request.url.path.startswith("/api/jlens/profiles/"):
            if request.url.path == "/api/jlens/profiles/jp_active/scope":
                return httpx.Response(409, json={"success": False, "error": {
                    "code": "JLENS_PROFILE_ACTIVE", "message": "deactivate first", "details": {}}})
            return httpx.Response(200, json={"success": True, "data": {
                "id": request.url.path.split("/")[4], "name": "p0", "scope": body["scope"], "active": False,
                "primitive": "projective_ablation"}})
        return httpx.Response(404, json={"detail": "no route"})


@pytest.fixture
def fake(monkeypatch):
    from src.core.config import settings

    server = FakeMiServer(refuse_watchlist=1)
    monkeypatch.setattr(settings, "miserver_api_url", "http://miserver.test")
    monkeypatch.setattr(miserver_read, "_transport_factory", lambda: httpx.MockTransport(server.handler))
    return server


def test_lens_only_by_default(fake):
    report = send.send_handoff(DOC)
    assert [c[0] for c in fake.calls] == [send.LENS_IMPORT_ROUTE]
    assert fake.calls[0][2] == {"handoff": DOC}
    assert report["lens"]["lens_id"] == "jl_000000000001" and report["lens"]["status"] == "imported"
    assert report["not_sent"] == {"watchlists": 2, "profiles": 1}
    assert report["watchlists"] == [] and report["profiles"] == []


def test_entries_sent_each_with_its_own_result(fake):
    report = send.send_handoff(DOC, include_watchlists=True, include_profiles=True, on_conflict="fail")
    paths = [c[0] for c in fake.calls]
    assert paths == [send.LENS_IMPORT_ROUTE, send.WATCHLIST_IMPORT_ROUTE, send.WATCHLIST_IMPORT_ROUTE,
                     send.PROFILE_IMPORT_ROUTE]
    assert fake.calls[1][2] == DOC["watchlists"][0] and fake.calls[1][1] == {"on_conflict": "fail"}
    assert fake.calls[3][2] == DOC["profiles"][0] and fake.calls[3][1] == {}  # no scope asked: miServer's default
    assert report["profiles"][0]["scope"] == "block_output"
    # one refused entry does not stop the next
    assert [w["status"] for w in report["watchlists"]] == ["imported", "refused"]
    assert report["watchlists"][0]["watchlist_id"] == "jw_000000000000"
    assert report["watchlists"][1]["error"]["miserver_code"] == "WATCHLIST_CONFLICT"
    assert report["profiles"][0]["profile_id"] == "jp_000000000001"
    assert report["not_sent"] == {"watchlists": 0, "profiles": 0}
    assert (report["imported"], report["refused"]) == (3, 1)
    assert send.lens_poll_hint(report)["tool"] == "miserver_get_jlens_lens"


def test_the_profile_scope_rides_each_profile_import(fake):
    """miServer v1.51: `profile_scope` is sent as each profile import's `scope` query, and the report shows it."""
    report = send.send_handoff(DOC, include_profiles=True, profile_scope="write")
    [profile_call] = [c for c in fake.calls if c[0] == send.PROFILE_IMPORT_ROUTE]
    assert profile_call[1] == {"scope": "write"} and profile_call[2] == DOC["profiles"][0]
    assert report["profiles"][0]["scope"] == "write"


def test_set_profile_scope_posts_once_and_passes_refusals(fake):
    answer = send.set_profile_scope("jp_000000000001", "write")
    assert fake.calls == [("/api/jlens/profiles/jp_000000000001/scope", {}, {"scope": "write"})]
    assert answer == {"profile_id": "jp_000000000001", "name": "p0", "scope": "write", "active": False,
                      "primitive": "projective_ablation"}
    with pytest.raises(send.Refused) as caught:
        send.set_profile_scope("jp_active", "write")
    assert caught.value.error["miserver_code"] == "JLENS_PROFILE_ACTIVE" and caught.value.error["http_status"] == 409


def test_the_scope_route_is_live_and_relays(fake):
    from fastapi.testclient import TestClient

    from src.main import app

    with TestClient(app) as client:
        ok = client.post("/api/v1/jlens/miserver-profiles/jp_000000000001/scope", json={"scope": "write"})
        refused = client.post("/api/v1/jlens/miserver-profiles/jp_active/scope", json={"scope": "block_output"})
        bad = client.post("/api/v1/jlens/miserver-profiles/jp_000000000001/scope", json={"scope": "elsewhere"})
    assert ok.status_code == 200 and ok.json()["scope"] == "write", ok.text
    assert refused.status_code == 409
    assert refused.json()["detail"]["code"] == "miserver_refused"
    assert refused.json()["detail"]["miserver_code"] == "JLENS_PROFILE_ACTIVE"
    assert bad.status_code == 422
    assert [c[0] for c in fake.calls] == ["/api/jlens/profiles/jp_000000000001/scope",
                                          "/api/jlens/profiles/jp_active/scope"]


def test_not_configured_sends_nothing(monkeypatch):
    from src.core.config import settings

    monkeypatch.setattr(settings, "miserver_api_url", "")
    with pytest.raises(send.NotConfigured):
        send.send_handoff(DOC)


# ── the route ─────────────────────────────────────────────────────────────────────────────────────────────────────


def test_the_route_is_live():
    from src.core.approval_gate import iter_routes
    from src.main import app

    assert any(p == "/api/v1/jlens/handoffs/{handoff_id}/send-to-miserver" and "POST" in (r.methods or ())
               for p, r in iter_routes(app))


def _route_with(monkeypatch, read):
    from types import SimpleNamespace

    from src.api.v1.endpoints import jlens as endpoints
    from src.services import jlens_handoff_builder as hb, jlens_identity

    monkeypatch.setattr(endpoints, "_service", lambda: SimpleNamespace(
        list_artifacts=lambda: [SimpleNamespace(directory="d", lens_path="p")]))
    monkeypatch.setattr(jlens_identity, "file_digest", lambda path: "1" * 64)
    monkeypatch.setattr(hb, "read_handoff", lambda directory, handoff_id, lens_sha256: read)
    return endpoints.send_handoff_route


def test_the_route_sends_the_stored_document(monkeypatch, fake):
    from src.schemas.jlens import HandoffSendRequest

    route = _route_with(monkeypatch, {"document": DOC, "stale": False, "stale_reasons": [], "violations": [],
                                      "warning": None})
    answer = route(HID, HandoffSendRequest(include_watchlists=True))
    assert fake.calls[0][2] == {"handoff": DOC}
    assert len(fake.calls) == 3 and answer.not_sent == {"watchlists": 0, "profiles": 1}
    assert answer.next and answer.next[0].tool == "miserver_get_jlens_lens"


def test_a_stale_handoff_is_refused_and_nothing_sent(monkeypatch, fake):
    from src.schemas.jlens import HandoffSendRequest

    route = _route_with(monkeypatch, {"document": DOC, "stale": True, "stale_reasons": ["lens_changed"],
                                      "violations": [], "warning": "stale"})
    with pytest.raises(HTTPException) as caught:
        route(HID, HandoffSendRequest())
    assert caught.value.status_code == 409 and caught.value.detail["code"] == "jlens_handoff_stale"
    assert fake.calls == []


# ── the deployed MCP tool ─────────────────────────────────────────────────────────────────────────────────────────


def test_the_tool_posts_the_route_once_with_its_payload(monkeypatch):
    from tests.support import result_language_drive as drive
    from tests.support.live_registry import deployed_tools

    assert "send_jlens_handoff_to_miserver" in deployed_tools(monkeypatch)
    with drive.routed(monkeypatch) as router:
        router.on("POST", rf"/api/v1/jlens/handoffs/{HID}/send-to-miserver$", status=200, body={
            "handoff_id": HID, "lens": {"status": "imported", "lens_id": "jl_1", "import_status": "imported",
                                        "lens_sha256": None, "error": None},
            "watchlists": [], "profiles": [], "not_sent": {"watchlists": 0, "profiles": 0}, "imported": 1,
            "refused": 0, "next": []})
        mcp = drive.build("read,jlens")
        result = drive.call(mcp, "send_jlens_handoff_to_miserver",
                            {"handoff_id": HID, "include_watchlists": True, "include_profiles": True})
    assert not result.is_error, result.content
    [post] = router.calls("POST", r"/jlens/")
    assert router.body(post) == {"include_watchlists": True, "include_profiles": True, "on_conflict": "rename"}


def test_the_tool_passes_the_profile_scope(monkeypatch):
    from tests.support import result_language_drive as drive

    with drive.routed(monkeypatch) as router:
        router.on("POST", rf"/api/v1/jlens/handoffs/{HID}/send-to-miserver$", status=200, body={
            "handoff_id": HID, "lens": {"status": "imported", "lens_id": "jl_1", "import_status": "imported",
                                        "lens_sha256": None, "error": None},
            "watchlists": [], "profiles": [], "not_sent": {"watchlists": 0, "profiles": 0}, "imported": 1,
            "refused": 0, "next": []})
        mcp = drive.build("read,jlens")
        result = drive.call(mcp, "send_jlens_handoff_to_miserver",
                            {"handoff_id": HID, "include_profiles": True, "profile_scope": "write"})
    assert not result.is_error, result.content
    [post] = router.calls("POST", r"/jlens/")
    assert router.body(post) == {"include_watchlists": False, "include_profiles": True, "on_conflict": "rename",
                                 "profile_scope": "write"}


# ── the route names are miServer's (cross-repo) ────────────────────────────────────────────────────────────────────


def test_import_routes_pinned_against_miserver_openapi():
    from tests.support.cross_repo import require_cross_repo
    from tests.support.sibling_repos import miserver_package, miserver_python, miserver_repo

    repo = miserver_repo()
    pkg = miserver_package(repo)
    if pkg is None:
        message = f"miServer is not checked out at {repo} (set MISERVER_REPO)"
        if require_cross_repo():
            pytest.fail(message)
        pytest.skip(message)
    code = (f"import json; from {pkg}.main import create_app; app = create_app(); "
            "print(json.dumps({p: sorted(v) for p, v in app.openapi()['paths'].items()}))")
    python = miserver_python(repo)
    out = subprocess.run([str(python) if python.is_file() else sys.executable, "-c", code], cwd=repo,
                         capture_output=True, text=True, timeout=180, env={**os.environ})
    if out.returncode != 0:
        message = f"miServer's app could not be imported here ({out.stderr.strip()[-300:]})"
        if require_cross_repo():
            pytest.fail(message)
        pytest.skip(message)
    paths = json.loads(out.stdout.splitlines()[-1])
    missing = [p for p in (send.LENS_IMPORT_ROUTE, send.WATCHLIST_IMPORT_ROUTE, send.PROFILE_IMPORT_ROUTE,
                           send.PROFILE_SCOPE_ROUTE)
               if "post" not in paths.get(p, [])]
    assert not missing, missing


def test_the_scope_tool_posts_the_route_once_with_its_payload(monkeypatch):
    from tests.support import result_language_drive as drive
    from tests.support.live_registry import deployed_tools

    assert "set_sent_jlens_profile_scope" in deployed_tools(monkeypatch)
    with drive.routed(monkeypatch) as router:
        router.on("POST", r"/api/v1/jlens/miserver-profiles/jp_1/scope$", status=200, body={
            "profile_id": "jp_1", "name": "p", "scope": "write", "active": False, "primitive": "coordinate_swap"})
        mcp = drive.build("read,jlens")
        result = drive.call(mcp, "set_sent_jlens_profile_scope", {"profile_id": "jp_1", "scope": "write"})
    assert not result.is_error, result.content
    [post] = router.calls("POST", r"/jlens/")
    assert router.body(post) == {"scope": "write"}
