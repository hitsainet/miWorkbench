"""051-B tasks 3.4, 3.5 (FR-051.12, FR-051.13, FR-051.19): every wiring line of the handoff export, read from the LIVE
app, Celery app and deployed MCP registry, never from source.

Controls (`0xcc/reviews/051_implementation_controls_2026-12-12.md`), M14: remove the Celery include line, the task
route line, the `export_jlens_handoff` approval action, each tool's `@mcp.tool()`; each turns a test here red. M12
(gate dependency removed or moved after the approval gate) turns `::test_the_route_runs_the_gate_first` red.
"""
from __future__ import annotations

import fnmatch

ROUTE = "/api/v1/jlens/handoffs"


def _deps(path, method):
    """The route's own dependencies IN DECLARATION ORDER (the order FastAPI resolves them), read from the live app."""
    from src.core.approval_gate import iter_routes
    from src.main import app

    for p, route in iter_routes(app):
        if p == path and method in (route.methods or ()):
            return [d.call for d in route.dependant.dependencies]
    raise AssertionError(f"{method} {path} is not a live route")


def test_the_route_runs_the_gate_first_then_the_approval():
    calls = _deps(ROUTE, "POST")
    marks = [("gate", c.jlens_path_class) if getattr(c, "is_require_jlens_gate", False)
             else ("approval", c.approval_action) for c in calls
             if getattr(c, "is_require_jlens_gate", False) or getattr(c, "is_require_consumed_approval", False)]
    assert marks == [("gate", "export_miserver"), ("approval", "export_jlens_handoff")]


def test_the_br104_walk_names_the_route_export_miserver():
    from src.api.v1.endpoints.jlens_gate_deps import jlens_gated_routes
    from src.main import app

    assert jlens_gated_routes(app)[("POST", ROUTE)] == "export_miserver"


def test_the_approval_action_is_caller_executed():
    from src.api.v1.endpoints import mcp_approvals

    assert "export_jlens_handoff" in mcp_approvals.REST_GATED_ACTIONS
    assert mcp_approvals.APPROVABLE_TOOLS["export_jlens_handoff"] == (mcp_approvals.Execution.CALLER, None)


def test_the_reads_are_live_routes():
    for path in ("/api/v1/jlens/artifacts/{slug}/handoffs", "/api/v1/jlens/handoffs/{handoff_id}"):
        _deps(path, "GET")


def test_the_task_is_registered_included_and_routed_to_the_gpu_queue():
    from src.core.celery_app import celery_app
    from src.services.gpu_dispatch import gpu_job_spec

    name = "src.workers.jlens_handoff_tasks.build_jlens_handoff"
    from tests.support.celery_introspection import assert_autodiscovered

    assert_autodiscovered("src.workers.jlens_handoff_tasks")
    task = celery_app.tasks[name]
    assert gpu_job_spec(task).kind == "jlens_handoff_export"
    queues = [cfg.get("queue") for pattern, cfg in (celery_app.conf.task_routes or {}).items()
              if fnmatch.fnmatch(name, pattern)]
    assert queues == ["extraction"]


def test_the_tools_are_on_the_deployed_server(monkeypatch):
    from tests.support.live_registry import deployed_tools

    assert {"export_jlens_handoff", "list_jlens_handoffs", "get_jlens_handoff"} <= deployed_tools(monkeypatch)


def test_the_live_tools_send_the_routes_payloads_once_each(monkeypatch):
    from tests.support import result_language_drive as drive

    with drive.routed(monkeypatch) as router:
        router.on("POST", r"/api/v1/jlens/handoffs$", status=202,
                  body={"task_id": "t1", "model_id": "m1", "slug": "org--m", "queue": "extraction"})
        router.on("GET", r"/api/v1/jlens/artifacts/org--m/handoffs$", status=200,
                  body={"slug": "org--m", "handoffs": [], "readiness": {
                      "lens_sha256": "1" * 64, "published": False, "publication_current": False, "publication": None,
                      "refusal": "jlens_not_published", "profiles": [], "watchlist_store": False}})
        router.on("GET", r"/api/v1/jlens/handoffs/ho_0123456789abcdef$", status=200,
                  body={"document": {}, "gate": None, "stale": False, "stale_reasons": [], "violations": [],
                        "warning": None})
        mcp = drive.build("read,jlens")
        results = [
            drive.call(mcp, "export_jlens_handoff", {
                "model_id": "m1", "lens_id": "org--m@neuronpedia", "profile_record_keys": ["ir_0123456789abcdef"],
                "acknowledge_unvalidated": {"ir_0123456789abcdef": "demo"},
                "positions_scope": {"ir_0123456789abcdef": "generated"}, "watchlist_ids": ["wl_1"],
                "test_vector_tolerance": 0.01, "acknowledge_ungated": True, "override_reason": "why"}),
            drive.call(mcp, "list_jlens_handoffs", {"slug": "org--m"}),
            drive.call(mcp, "get_jlens_handoff", {"handoff_id": "ho_0123456789abcdef"}),
        ]
    assert not any(r.is_error for r in results), [r.content for r in results]
    [export] = router.calls("POST", r"/jlens/")
    assert router.body(export) == {
        "model_id": "m1", "lens_id": "org--m@neuronpedia", "gpu": "auto", "watchlist_ids": ["wl_1"],
        "profile_record_keys": ["ir_0123456789abcdef"], "acknowledge_unvalidated": {"ir_0123456789abcdef": "demo"},
        "positions_scope": {"ir_0123456789abcdef": "generated"}, "test_vector_tolerance": 0.01,
        "acknowledge_ungated": True, "override_reason": "why"}
    reads = router.calls("GET", r"/jlens/")
    assert [r.url.path for r in reads] == ["/api/v1/jlens/artifacts/org--m/handoffs",
                                           "/api/v1/jlens/handoffs/ho_0123456789abcdef"]


def test_a_default_lens_export_sends_no_lens_id(monkeypatch):
    from tests.support import result_language_drive as drive

    with drive.routed(monkeypatch) as router:
        router.on("POST", r"/api/v1/jlens/handoffs$", status=202,
                  body={"task_id": "t1", "model_id": "m1", "slug": "org--m", "queue": "extraction"})
        mcp = drive.build("read,jlens")
        result = drive.call(mcp, "export_jlens_handoff", {"model_id": "m1"})
    assert not result.is_error, result.content
    [export] = router.calls("POST", r"/jlens/")
    assert router.body(export) == {"model_id": "m1", "gpu": "auto", "watchlist_ids": [], "profile_record_keys": [],
                                   "acknowledge_unvalidated": {}, "positions_scope": {}}
