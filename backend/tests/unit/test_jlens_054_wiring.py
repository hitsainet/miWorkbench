"""054 FR-6 (BR-128, BR-132): every new route, tool, approval class and Celery task is wired in the LIVE registries,
and each tool sends its route's payload exactly once. Removing any registration turns a test here red."""
from __future__ import annotations

import pytest

NEW_TOOLS = {
    "list_jlens_watchlists", "get_jlens_watchlist", "new_jlens_watchlist_version", "calibrate_jlens_watchlist",
    "save_jlens_swap_demo", "list_jlens_swap_demos", "run_jlens_swap_demo", "import_jlens_annotation_labels",
}

ROUTES = {
    ("GET", "/api/v1/jlens/watchlists"), ("GET", "/api/v1/jlens/watchlists/{watchlist_id}"),
    ("POST", "/api/v1/jlens/watchlists/{watchlist_id}/versions"),
    ("POST", "/api/v1/jlens/watchlists/{watchlist_id}/calibrate"),
    ("POST", "/api/v1/jlens/swap-demos"), ("GET", "/api/v1/jlens/swap-demos"),
    ("POST", "/api/v1/jlens/swap-demos/{demo_id}/runs"), ("POST", "/api/v1/jlens/annotations/import-labels"),
}


def _live_routes():
    from src.core.approval_gate import iter_routes
    from src.main import app

    return {(m, path): route for path, route in iter_routes(app) for m in (route.methods or ())}


def test_every_route_is_served():
    served = _live_routes()
    assert ROUTES <= set(served), sorted(ROUTES - set(served))


@pytest.mark.parametrize("path,action,gate", [
    ("/api/v1/jlens/watchlists/{watchlist_id}/calibrate", "calibrate_jlens_watchlist", "watchlist"),
    ("/api/v1/jlens/swap-demos/{demo_id}/runs", "run_jlens_intervention", "intervention"),
])
def test_gated_routes_carry_the_gate_then_the_approval(path, action, gate):
    from src.api.v1.endpoints.mcp_approvals import APPROVABLE_TOOLS, REST_GATED_ACTIONS
    from src.core.approval_gate import _flat_dependencies

    route = _live_routes()[("POST", path)]
    deps = [d.call for d in _flat_dependencies(route.dependant)]
    approvals = [d.approval_action for d in deps if getattr(d, "is_require_consumed_approval", False)]
    gates = [d.jlens_path_class for d in deps if getattr(d, "is_require_jlens_gate", False)]
    assert approvals == [action] and gates == [gate]
    assert action in REST_GATED_ACTIONS and action in APPROVABLE_TOOLS


def test_the_calibration_task_is_routed_and_discovered():
    from src.core.celery_app import celery_app

    name = "src.workers.jlens_watchlist_tasks.calibrate_watchlist"
    import src.workers.jlens_watchlist_tasks  # noqa: F401

    assert name in celery_app.tasks
    routes = celery_app.conf.task_routes
    assert routes["src.workers.jlens_watchlist_tasks.*"] == {"queue": "extraction"}


def test_the_tools_are_on_the_deployed_server(monkeypatch):
    from tests.support.live_registry import deployed_tools

    assert NEW_TOOLS | {"create_jlens_watchlist"} <= deployed_tools(monkeypatch)


VERSION = {"id": "jwv_1", "number": 1, "lens_slug": "org--tiny", "lens_sha256": "a" * 64,
           "scoring_definition": "d", "window_aggregation": "mean", "concepts": [], "control_set": [], "layers": None,
           "concept_selection": {"kind": "typed_by_hand"}, "warnings": [], "calibration_id": None, "created_at": None,
           "stale": False, "stale_reason": None, "current_lens_sha256": "a" * 64}
WATCHLIST = {"id": "jwl_1", "name": "w", "created_at": None, "version_count": 1, "latest": VERSION,
             "versions": [VERSION], "calibrations": []}
DEMO = {"id": "jsd_1", "name": "d", "model_id": "m1", "lens_slug": "org--tiny", "lens_sha256": "a" * 64,
        "pair_source": {"kind": "inline", "n_rows": 8}, "layers": None, "bases": ["jacobian_pullback"],
        "positions": "all", "alpha": 1.0, "control_seed": 0, "created_at": None, "runs": []}


def test_the_live_tools_send_the_routes_payloads(monkeypatch):
    from tests.support import result_language_drive as drive

    src = {"kind": "inline", "rows": [{"row_id": "r1"}]}
    with drive.routed(monkeypatch) as router:
        router.on("GET", r"/api/v1/jlens/watchlists$", status=200, body={"watchlists": [], "total": 0})
        router.on("GET", r"/api/v1/jlens/watchlists/jwl_1$", status=200, body=WATCHLIST)
        router.on("POST", r"/api/v1/jlens/watchlists/jwl_1/versions$", status=201,
                  body={**WATCHLIST, "created_version_id": "jwv_2"})
        router.on("POST", r"/api/v1/jlens/watchlists/jwl_1/calibrate$", status=202,
                  body={"calibration_id": "jwc_1", "task_id": "t1", "watchlist_id": "jwl_1",
                        "from_version_id": "jwv_1", "scope": "all", "window_aggregation": "max",
                        "split_counts": {"threshold_fit": 1}, "gate": {"applies": False, "reason": "no_lens"},
                        "status": "queued"})
        router.on("POST", r"/api/v1/jlens/swap-demos$", status=201, body=DEMO)
        router.on("GET", r"/api/v1/jlens/swap-demos$", status=200, body={"demos": [DEMO], "total": 1})
        router.on("POST", r"/api/v1/jlens/swap-demos/jsd_1/runs$", status=202,
                  body={"run_id": "jsr_1", "demo_id": "jsd_1", "interventions": 2, "dispatches": [], "method": {},
                        "gate": {"applies": False, "reason": "no_lens"}, "status": "queued"})
        router.on("POST", r"/api/v1/jlens/annotations/import-labels$", status=200,
                  body={"dataset_version": "v1", "attached": 1, "unmatched": [], "unmatched_count": 0,
                        "warnings": [], "labels_written": 0})
        mcp = drive.build("read,jlens")
        results = [
            drive.call(mcp, "list_jlens_watchlists", {}),
            drive.call(mcp, "get_jlens_watchlist", {"watchlist_id": "jwl_1"}),
            drive.call(mcp, "new_jlens_watchlist_version", {"watchlist_id": "jwl_1", "window_aggregation": "max"}),
            drive.call(mcp, "calibrate_jlens_watchlist", {"watchlist_id": "jwl_1", "source": src, "target_fpr": 0.01,
                                                          "window_aggregation": "max"}),
            drive.call(mcp, "save_jlens_swap_demo", {"name": "d", "model_id": "m1", "artifact_id": "org--tiny",
                                                     "pair_source": src}),
            drive.call(mcp, "list_jlens_swap_demos", {"model_id": "m1"}),
            drive.call(mcp, "run_jlens_swap_demo", {"demo_id": "jsd_1"}),
            drive.call(mcp, "import_jlens_annotation_labels", {"source": src, "manifest": {"dataset_version": "v1"}}),
        ]
    assert not any(r.is_error for r in results), [r.content for r in results if r.is_error]
    posts = router.calls("POST", r"/jlens/")
    gets = router.calls("GET", r"/jlens/")
    assert len(posts) == 5 and len(gets) == 3
    by_path = {p.url.path: router.body(p) for p in posts}
    assert by_path["/api/v1/jlens/watchlists/jwl_1/versions"] == {"window_aggregation": "max"}
    assert by_path["/api/v1/jlens/watchlists/jwl_1/calibrate"] == {
        "source": src, "target_fpr": 0.01, "window_aggregation": "max", "scope": "all", "gpu": "auto"}
    assert by_path["/api/v1/jlens/swap-demos"] == {"name": "d", "model_id": "m1", "artifact_id": "org--tiny",
                                                   "pair_source": src, "alpha": 1.0, "control_seed": 0}
    assert by_path["/api/v1/jlens/swap-demos/jsd_1/runs"] == {"gpu": "auto"}
    assert by_path["/api/v1/jlens/annotations/import-labels"] == {"source": src, "manifest": {"dataset_version": "v1"}}
    assert [g.url.path for g in gets] == ["/api/v1/jlens/watchlists", "/api/v1/jlens/watchlists/jwl_1",
                                          "/api/v1/jlens/swap-demos"]
    assert dict(gets[2].url.params) == {"model_id": "m1"}


def test_create_watchlist_tool_persists_by_default(monkeypatch):
    from tests.support import result_language_drive as drive

    with drive.routed(monkeypatch) as router:
        router.on("POST", r"/api/v1/jlens/watchlists$", status=200,
                  body={"name": "w", "artifact_ref": "org--tiny", "scoring_definition": "d", "concept_count": 1,
                        "document": None, "document_unavailable_reason": "x", "watchlist": None})
        mcp = drive.build("read,jlens")
        result = drive.call(mcp, "create_jlens_watchlist", {"name": "w", "artifact_ref": "org--tiny",
                                                            "scoring_definition": "d",
                                                            "concepts": [{"token": "t", "threshold": 1.0}]})
    assert not result.is_error, result.content
    [call] = router.calls("POST", r"/jlens/")
    assert router.body(call) == {"name": "w", "artifact_ref": "org--tiny", "scoring_definition": "d",
                                 "concepts": [{"token": "t", "threshold": 1.0}], "validate_only": False,
                                 "window_aggregation": "mean"}
