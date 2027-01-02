"""Hub profiles (operator 2026-12-18): every wiring line read from the LIVE app and the DEPLOYED MCP registry, never
from source; each tool's request asserted by method, path, payload and call count.

Controls (`0xcc/reviews/hub_profiles_controls_2026-12-18.md`): removing the route decorators, the approval dependency,
the REST-gated action, a tool's `@mcp.tool()`, or changing a tool's path or payload turns a test here red.
"""
from __future__ import annotations

import pytest

ROUTE = "/api/v1/jlens/handoffs/{handoff_id}/hub-documents"


def _deps(path, method):
    from src.core.approval_gate import iter_routes
    from src.main import app

    for p, route in iter_routes(app):
        if p == path and method in (route.methods or ()):
            return [d.call for d in route.dependant.dependencies]
    raise AssertionError(f"{method} {path} is not a live route")


def test_the_publish_route_is_live_and_spends_its_approval():
    calls = _deps(ROUTE, "POST")
    actions = [c.approval_action for c in calls if getattr(c, "is_require_consumed_approval", False)]
    assert actions == ["publish_jlens_handoff_to_hub"]
    _deps(ROUTE, "GET")


def test_the_approval_action_is_rest_gated_and_caller_executed():
    from src.api.v1.endpoints import mcp_approvals

    assert "publish_jlens_handoff_to_hub" in mcp_approvals.REST_GATED_ACTIONS
    assert mcp_approvals.APPROVABLE_TOOLS["publish_jlens_handoff_to_hub"] == (mcp_approvals.Execution.CALLER, None)


def test_the_tools_are_on_the_deployed_server(monkeypatch):
    from tests.support.live_registry import deployed_tools

    assert {"publish_jlens_handoff_to_hub", "list_jlens_hub_documents_publications",
            "miserver_list_jlens_hub_documents", "miserver_import_jlens_hub_document"} <= deployed_tools(monkeypatch)


PUBLICATION = {"repo": "o/r", "revision": "f" * 40, "path_in_repo": "m/jlens/s", "handoff_id": "ho_0123456789abcdef",
               "lens_sha256": "2" * 64, "files": [{"file": "profiles/a.json", "kind": "profile", "sha256": "3" * 64}],
               "index_sha256": "4" * 64, "published_at": "2026-12-18T00:00:00+00:00", "published_by": "operator"}


def test_the_workbench_tools_send_their_payloads_once_each(monkeypatch):
    from tests.support import result_language_drive as drive

    with drive.routed(monkeypatch) as router:
        router.on("POST", r"/api/v1/jlens/handoffs/ho_0123456789abcdef/hub-documents$", status=200, body=PUBLICATION)
        router.on("GET", r"/api/v1/jlens/handoffs/ho_0123456789abcdef/hub-documents$", status=200,
                  body={"handoff_id": "ho_0123456789abcdef", "publications": [PUBLICATION]})
        mcp = drive.build("read,jlens")
        results = [
            drive.call(mcp, "publish_jlens_handoff_to_hub", {"handoff_id": "ho_0123456789abcdef",
                                                              "access_token": "hf_x", "include_watchlists": True}),
            drive.call(mcp, "publish_jlens_handoff_to_hub", {"handoff_id": "ho_0123456789abcdef"}),
            drive.call(mcp, "list_jlens_hub_documents_publications", {"handoff_id": "ho_0123456789abcdef"}),
        ]
    assert not any(r.is_error for r in results), [r.content for r in results]
    posts = router.calls("POST", r"/jlens/")
    assert [router.body(p) for p in posts] == [
        {"include_profiles": True, "include_watchlists": True, "access_token": "hf_x"},
        {"include_profiles": True, "include_watchlists": False}]
    assert [r.url.path for r in router.calls("GET", r"/jlens/")] == [
        "/api/v1/jlens/handoffs/ho_0123456789abcdef/hub-documents"]


def test_the_relay_list_sends_its_query_once():
    from tests.support import mcp_drive
    from tests.unit.test_miserver_parity_wave1_tools import _answer

    with pytest.MonkeyPatch.context() as mp:
        backend = mcp_drive.RouteBackend()
        with mcp_drive.patched_routes(mp, backend):
            mcp = mcp_drive.build_category("miserver_jlens")
            status, answer = _answer("GET /api/jlens/hub-documents")
            backend.answer("GET", "/api/jlens/hub-documents", answer, status=status)
            result = mcp_drive.call(mcp, "miserver_list_jlens_hub_documents",
                                    {"repo_id": "o/r", "path_in_repo": "m/jlens/s", "revision": "v1"})
    assert not result.is_error, result.content[0].text[:500]
    sent = [r for r in backend.requests if r.url.path == "/api/jlens/hub-documents"]
    assert len(sent) == 1
    assert dict(sent[0].url.params) == {"repo_id": "o/r", "path_in_repo": "m/jlens/s", "revision": "v1"}
