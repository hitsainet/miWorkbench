"""Demo gaps 2026-12-19 (`0xcc/reviews/2026-12-19_cisco-juniper-demo.md`, `2026-12-19_live-checks.md` in the suite repo).

G1  a profile name chosen at export is kept beside the handoff and applied by the send with miServer's rename (one
    PATCH per named profile); the UI's rename route and its MCP twin `rename_sent_jlens_profile`.
G2  a credited run's per-prompt results (ranks, top-1 tokens, hit flags): route, MCP tool, the worker's rows.
G3  the prompts are kept with the run (beside the lens, NEVER in the published `interventions.json`, never logged) and a
    run can start from them (`prompts_from_record_key` + appended prompts); refused before any approval when unknown.
G-C a swap demo whose answer is not one token is refused (`jlens_swap_multi_token_answer`) unless acknowledged, at save
    and at run (before the approval).
Swap figures are kept on the run row (the worker writes them; a read keeps the backend's) so they outlive Celery's
    result expiry.
G-G `miserver_get_jlens_profile` passes miServer's profile through whole (its intervention counters included).

Wiring controls (2026-12-19, each RED, restored by cp + cmp): see the commit message of the commit adding this file.
"""
from __future__ import annotations

import json
import logging
from types import SimpleNamespace

import httpx
import pytest
from fastapi import HTTPException

from src.services import jlens_handoff_builder as hb
from src.services import miserver_jlens_send as send
from src.services import miserver_read
from src.services.jlens_row_sources import SourceRefused
from tests.unit.test_jlens_swap_demo import dispatched  # noqa: F401 (fixture)

KEY = "ir_0123456789abcdef"
PROMPTS = ["Cisco routers run", "Cisco switches use"]


# ── G1: names at export, the rename on send, the UI route and both tools ─────────────────────────────────────────


class FakeMiServer:
    def __init__(self, refuse_rename: bool = False):
        self.calls: list[tuple[str, str, dict]] = []
        self.refuse_rename = refuse_rename

    def handler(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content or b"null")
        self.calls.append((request.method, request.url.path, body))
        if request.url.path == send.LENS_IMPORT_ROUTE:
            return httpx.Response(200, json={"success": True, "data": {"id": "jl_1", "import_status": "ready"}})
        if request.url.path == send.PROFILE_IMPORT_ROUTE:
            return httpx.Response(200, json={"success": True, "data": {"id": "jp_000000000001", "name": "pr_x",
                                                                       "scope": "all"}})
        if request.method == "PATCH" and request.url.path.startswith("/api/jlens/profiles/"):
            if self.refuse_rename:
                return httpx.Response(422, json={"success": False, "error": {"code": "VALIDATION_ERROR",
                                                                            "message": "bad name", "details": {}}})
            return httpx.Response(200, json={"success": True, "data": {
                "id": request.url.path.rsplit("/", 1)[1], "name": body["name"], "scope": "all", "active": False,
                "primitive": "coordinate_swap"}})
        return httpx.Response(404, json={"detail": "no route"})


def _fake(monkeypatch, **kw):
    from src.core.config import settings

    server = FakeMiServer(**kw)
    monkeypatch.setattr(settings, "miserver_api_url", "http://miserver.test")
    monkeypatch.setattr(miserver_read, "_transport_factory", lambda: httpx.MockTransport(server.handler))
    return server


DOC = {"handoff_id": "ho_0123456789abcdef", "lens": {"slug": "org--m"}, "watchlists": [],
       "profiles": [{"evidence": {"record_key": KEY}}, {"evidence": {"record_key": "ir_ffffffffffffffff"}}]}


def test_the_send_renames_each_named_profile_once(monkeypatch):
    server = _fake(monkeypatch)
    report = send.send_handoff(DOC, include_profiles=True, profile_names={KEY: "cisco-juniper"})
    patches = [c for c in server.calls if c[0] == "PATCH"]
    assert patches == [("PATCH", "/api/jlens/profiles/jp_000000000001", {"name": "cisco-juniper"})]
    assert report["profiles"][0]["name"] == "cisco-juniper"
    assert report["profiles"][0]["rename"] == {"status": "renamed", "name": "cisco-juniper", "error": None}
    assert report["profiles"][1]["rename"] is None and report["profiles"][1]["name"] == "pr_x"


def test_a_refused_rename_is_reported_and_the_import_stands(monkeypatch):
    _fake(monkeypatch, refuse_rename=True)
    report = send.send_handoff(DOC, include_profiles=True, profile_names={KEY: "x"})
    entry = report["profiles"][0]
    assert entry["status"] == "imported" and entry["rename"]["status"] == "refused"
    assert entry["rename"]["error"]["http_status"] == 422


def test_no_names_no_patch(monkeypatch):
    server = _fake(monkeypatch)
    send.send_handoff(DOC, include_profiles=True)
    assert not [c for c in server.calls if c[0] == "PATCH"]


def test_names_are_kept_beside_the_handoff_not_in_it(tmp_path):
    hb.write_profile_names(tmp_path, "ho_0123456789abcdef", hb.clean_profile_names({KEY: "  n  "}))
    assert hb.read_profile_names(tmp_path, "ho_0123456789abcdef") == {KEY: "n"}
    assert hb.write_profile_names(tmp_path, "ho_0123456789abcdef", {}) is None
    with pytest.raises(ValueError):
        hb.clean_profile_names({KEY: "   "})


def test_the_export_request_refuses_a_name_for_an_unchosen_record():
    from pydantic import ValidationError

    from src.schemas.jlens import HandoffExportRequest

    with pytest.raises(ValidationError):
        HandoffExportRequest(model_id="m", profile_record_keys=[], profile_names={KEY: "n"})
    ok = HandoffExportRequest(model_id="m", profile_record_keys=[KEY], profile_names={KEY: " n "})
    assert ok.profile_names == {KEY: "n"}


def test_the_send_route_carries_the_stored_names(monkeypatch):
    from src.api.v1.endpoints import jlens as endpoints
    from src.schemas.jlens import HandoffSendRequest
    from src.services import jlens_identity

    seen = []
    monkeypatch.setattr(endpoints, "_service", lambda: SimpleNamespace(
        list_artifacts=lambda: [SimpleNamespace(directory="d", lens_path="p")]))
    monkeypatch.setattr(jlens_identity, "file_digest", lambda path: "1" * 64)
    monkeypatch.setattr(hb, "read_handoff", lambda directory, handoff_id, lens_sha256: {
        "document": DOC, "stale": False, "stale_reasons": [], "violations": [], "warning": None})
    monkeypatch.setattr(hb, "read_profile_names", lambda directory, handoff_id: {KEY: "named"})
    monkeypatch.setattr(send, "send_handoff", lambda document, **kw: seen.append(kw) or {
        "handoff_id": DOC["handoff_id"], "lens": {"status": "imported", "lens_id": "jl_1", "import_status": "ready",
                                                  "lens_sha256": None, "error": None},
        "watchlists": [], "profiles": [],
        "not_sent": {"watchlists": 0, "profiles": 0}, "imported": 1, "refused": 0})
    endpoints.send_handoff_route(DOC["handoff_id"], HandoffSendRequest(include_profiles=True))
    assert len(seen) == 1 and seen[0]["profile_names"] == {KEY: "named"}


def test_the_rename_route_is_live_and_relays_once(monkeypatch):
    from src.core.approval_gate import iter_routes
    from src.main import app

    assert any(p == "/api/v1/jlens/miserver-profiles/{profile_id}" and "PATCH" in (r.methods or ())
               for p, r in iter_routes(app))
    server = _fake(monkeypatch)
    from src.api.v1.endpoints.jlens import rename_miserver_profile_route
    from src.schemas.jlens import MiServerProfileRenameRequest

    answer = rename_miserver_profile_route("jp_000000000009", MiServerProfileRenameRequest(name=" late band "))
    assert server.calls == [("PATCH", "/api/jlens/profiles/jp_000000000009", {"name": "late band"})]
    assert answer.name == "late band" and answer.profile_id == "jp_000000000009"


def test_the_rename_route_passes_miservers_refusal(monkeypatch):
    from src.api.v1.endpoints.jlens import rename_miserver_profile_route
    from src.schemas.jlens import MiServerProfileRenameRequest

    _fake(monkeypatch, refuse_rename=True)
    with pytest.raises(HTTPException) as caught:
        rename_miserver_profile_route("jp_000000000009", MiServerProfileRenameRequest(name="x"))
    assert caught.value.status_code == 422 and caught.value.detail["code"] == "miserver_refused"


def test_the_ui_rename_tool_patches_the_route_once(monkeypatch):
    from tests.support import result_language_drive as drive
    from tests.support.live_registry import deployed_tools

    assert "rename_sent_jlens_profile" in deployed_tools(monkeypatch)
    with drive.routed(monkeypatch) as router:
        router.on("PATCH", r"/api/v1/jlens/miserver-profiles/jp_000000000009$", status=200, body={
            "profile_id": "jp_000000000009", "name": "late band", "scope": "all", "active": False,
            "primitive": "coordinate_swap"})
        mcp = drive.build("read,jlens")
        result = drive.call(mcp, "rename_sent_jlens_profile", {"profile_id": "jp_000000000009", "name": "late band"})
    assert not result.is_error, result.content
    [patch] = router.calls("PATCH", r"/jlens/")
    assert router.body(patch) == {"name": "late band"}
    assert len(router.calls("PATCH", r".")) == 1


def test_the_export_tool_sends_profile_names(monkeypatch):
    from tests.support import result_language_drive as drive

    with drive.routed(monkeypatch) as router:
        router.on("POST", r"/api/v1/jlens/handoffs$", status=202, body={
            "task_id": "t", "model_id": "m", "slug": "org--m", "queue": "extraction"})
        mcp = drive.build("read,jlens")
        drive.call(mcp, "export_jlens_handoff", {"model_id": "m", "profile_record_keys": [KEY],
                                                 "profile_names": {KEY: "cisco-juniper"}})
    [post] = router.calls("POST", r"/jlens/handoffs$")
    assert router.body(post)["profile_names"] == {KEY: "cisco-juniper"}


# ── G2/G3: the kept prompts ──────────────────────────────────────────────────────────────────────────────────────


@pytest.fixture
def lens(tmp_path, monkeypatch):
    from src.api.v1.endpoints import jlens as endpoint
    from src.services.jlens_artifact_service import JLensArtifactService
    from tests.support.jlens_gate_fixtures import make_artifact

    ref = make_artifact(tmp_path, "org/m")
    monkeypatch.setattr(endpoint, "_service", lambda: JLensArtifactService(tmp_path))
    return SimpleNamespace(ref=ref, service=JLensArtifactService(tmp_path))


def _rows():
    from src.workers.jlens_intervention_tasks import per_prompt_row

    return [per_prompt_row(0, 3, 0, [None, 4], [7, 8], " IOS", " Juniper", [" IOS", " a"]),
            per_prompt_row(1, 9, 2, [12, 1], [7, 8], " NX", " a", [" NX", None])]


def test_the_per_prompt_row_counts_as_the_aggregate():
    first, second = _rows()
    assert first["intervened_hit_top1"] and not first["baseline_hit_top1"] and first["baseline_hit_top5"]
    assert first["control_rank"] is None and first["control_ranks"] == [{"seed": 7, "rank": None},
                                                                       {"seed": 8, "rank": 4}]
    assert second["intervened_hit_top5"] and not second["intervened_hit_top1"] and not second["control_hit_top5"]


def test_kept_beside_the_lens_never_published_never_logged(lens, caplog):
    from src.services.jlens_acquire_service import PUBLISHED_FILES
    from src.services.jlens_artifact_service import INTERVENTION_PROMPTS_DIR

    with caplog.at_level(logging.DEBUG):
        lens.service.record_intervention_prompts("org/m", KEY, PROMPTS, _rows())
    assert (lens.ref.directory / INTERVENTION_PROMPTS_DIR / f"{KEY}.json").is_file()
    assert INTERVENTION_PROMPTS_DIR not in PUBLISHED_FILES
    assert not any(p in r.getMessage() for r in caplog.records for p in PROMPTS)
    kept = lens.service.intervention_prompts(KEY)
    assert kept["prompts"] == PROMPTS and kept["stale"] is False and kept["slug"] == lens.ref.slug
    lens.ref.lens_path.write_bytes(b"refit")
    assert lens.service.intervention_prompts(KEY)["stale"] is True


def test_the_prompts_route_pages_rows_with_their_text(lens):
    from src.api.v1.endpoints.jlens import intervention_prompts_route

    lens.service.record_intervention_prompts("org/m", KEY, PROMPTS, _rows())
    page = intervention_prompts_route(KEY, offset=1, limit=5)
    assert page.n_prompts == 2 and [r.index for r in page.rows] == [1]
    assert page.rows[0].prompt == PROMPTS[1] and page.rows[0].intervened_rank == 2


def test_unknown_or_deleted_prompts_are_404(lens):
    from src.api.v1.endpoints.jlens import (
        delete_intervention_prompts_route,
        intervention_prompts_route,
    )

    with pytest.raises(HTTPException) as caught:
        intervention_prompts_route(KEY, offset=0, limit=10)
    assert caught.value.status_code == 404
    assert caught.value.detail["code"] == "jlens_intervention_prompts_unknown"
    lens.service.record_intervention_prompts("org/m", KEY, PROMPTS, _rows())
    assert delete_intervention_prompts_route(KEY).deleted is True
    with pytest.raises(HTTPException):
        delete_intervention_prompts_route(KEY)


def test_routes_are_live():
    from src.core.approval_gate import iter_routes
    from src.main import app

    live = {(p, m) for p, r in iter_routes(app) for m in (r.methods or ())}
    assert ("/api/v1/jlens/interventions/{record_key}/prompts", "GET") in live
    assert ("/api/v1/jlens/interventions/{record_key}/prompts", "DELETE") in live


def test_a_run_from_kept_prompts_appends_and_caps(lens):
    from src.api.v1.endpoints.jlens import InterventionRequest, _intervention_prompts_of

    lens.service.record_intervention_prompts("org/m", KEY, PROMPTS, _rows())
    base = dict(model_id="m", prompt="p", primitive="coordinate_swap", direction_token=" Cisco",
                target_token=" Juniper", control_seed=1, layers=[16])
    assert _intervention_prompts_of(InterventionRequest(**base, prompts_from_record_key=KEY,
                                                        prompts=["extra"])) == [*PROMPTS, "extra"]
    with pytest.raises(HTTPException) as caught:
        _intervention_prompts_of(InterventionRequest(**base, prompts_from_record_key=KEY, prompts=["x"] * 511))
    assert caught.value.status_code == 422 and caught.value.detail["code"] == "jlens_too_many_prompts"
    with pytest.raises(HTTPException) as caught:
        _intervention_prompts_of(InterventionRequest(**base, prompts_from_record_key="ir_ffffffffffffffff"))
    assert caught.value.status_code == 404


def test_unknown_kept_prompts_are_refused_before_the_approval():
    """The pre-approval dependency is on the live route, ahead of the approval gate."""
    from src.api.v1.endpoints import jlens as endpoint
    from src.core.approval_gate import iter_routes
    from src.main import app

    [route] = [r for p, r in iter_routes(app) if p == "/api/v1/jlens/interventions" and "POST" in (r.methods or ())]
    calls = [d.call for d in route.dependant.dependencies]
    assert endpoint._refuse_unknown_kept_prompts_before_approval in calls
    gate_at = next(i for i, c in enumerate(calls) if getattr(c, "__qualname__", "").startswith("require_consumed_approval"))
    assert calls.index(endpoint._refuse_unknown_kept_prompts_before_approval) < gate_at


def test_the_prompt_tools_call_their_routes_once(monkeypatch):
    from tests.support import result_language_drive as drive

    page = {"record_key": KEY, "slug": "org--m", "lens_sha256": "1" * 64, "stale": False, "n_prompts": 0,
            "offset": 0, "limit": 10, "rows": []}
    with drive.routed(monkeypatch) as router:
        router.on("GET", rf"/api/v1/jlens/interventions/{KEY}/prompts$", status=200, body=page)
        router.on("DELETE", rf"/api/v1/jlens/interventions/{KEY}/prompts$", status=200,
                  body={"record_key": KEY, "deleted": True})
        router.on("POST", r"/api/v1/jlens/interventions$", status=202, body={"task_id": "t", "model_id": "m"})
        mcp = drive.build("read,jlens")
        drive.call(mcp, "get_jlens_intervention_prompts", {"record_key": KEY, "offset": 0, "limit": 10})
        refused = drive.call(mcp, "delete_jlens_intervention_prompts", {"record_key": KEY})
        assert router.calls("DELETE", r".") == []
        drive.call(mcp, "delete_jlens_intervention_prompts", {"record_key": KEY, "acknowledge_permanent": True})
        ran = drive.call(mcp, "run_jlens_intervention", {
            "model_id": "m", "prompt": "p", "primitive": "coordinate_swap", "direction_token": " Cisco",
            "target_token": " Juniper", "layers": [16], "control_seed": 1, "prompts_from_record_key": KEY})
    assert "delete_not_acknowledged" in str(refused.content)
    [get] = router.calls("GET", r"/prompts$")
    assert dict(get.url.params) == {"offset": "0", "limit": "10"}
    assert len(router.calls("DELETE", r"/prompts$")) == 1
    posts = router.calls("POST", r"/interventions$")
    assert len(posts) == 1, ran.content
    post = posts[0]
    assert router.body(post)["prompts_from_record_key"] == KEY


def test_the_rerun_recipe_restates_the_record():
    record = {"steering_recipe": {"primitive": "coordinate_swap", "direction_token": " Cisco",
                                  "target_token": " Juniper", "layers": [16, 23], "positions": "all",
                                  "strength": None, "direction_basis": "jacobian_pullback"},
              "control": {"seed": 3, "k": 1}}
    assert hb.rerun_recipe(record)["layers"] == [16, 23] and hb.rerun_recipe(record)["control_seed"] == 3
    record["steering_recipe"]["clamp"] = {"tokens": ["x"]}
    assert hb.rerun_recipe(record) is None


# ── G-C: multi-token answers ─────────────────────────────────────────────────────────────────────────────────────


class _Tok:
    def encode(self, text, add_special_tokens=False):
        return [1, 2] if "Juniper" in text else [5]


def _pairs(n=4, a=" Cisco", b=" Juniper"):
    rows = []
    for i in range(n):
        rows.append({"pair_id": f"p{i}", "pair_role": "a", "concept": "vendor", "answer": a, "prompt": f"a{i}"})
        rows.append({"pair_id": f"p{i}", "pair_role": "b", "concept": "vendor", "answer": b, "prompt": f"b{i}"})
    return rows


def test_a_split_answer_is_refused_unless_acknowledged():
    from src.services.jlens_swap_demo import answer_token_check

    with pytest.raises(SourceRefused) as caught:
        answer_token_check(_pairs(), "m", acknowledged=False, tokenizer_loader=lambda m: _Tok())
    assert caught.value.code == "jlens_swap_multi_token_answer" and caught.value.status == 409
    assert caught.value.facts["multi_token_answers"] == [{"answer": " Juniper", "n_tokens": 2, "ids": [1, 2]}]
    ok = answer_token_check(_pairs(), "m", acknowledged=True, tokenizer_loader=lambda m: _Tok())
    assert ok == {"token_check": "checked", "multi_token_answers": [{"answer": " Juniper", "n_tokens": 2,
                                                                     "ids": [1, 2]}]}
    single = answer_token_check(_pairs(b=" Arista"), "m", acknowledged=False, tokenizer_loader=lambda m: _Tok())
    assert single["multi_token_answers"] == []


def test_an_unreadable_vocabulary_is_said_not_refused():
    from src.services.jlens_swap_demo import answer_token_check

    def broken(model_id):
        raise LookupError("no model")

    out = answer_token_check(_pairs(), "m", acknowledged=False, tokenizer_loader=broken)
    assert out["token_check"] == "unavailable" and out["multi_token_answers"] == []


@pytest.mark.asyncio
async def test_save_refuses_a_split_answer_and_saves_it_acknowledged(async_session, monkeypatch):
    from src.api.v1.endpoints import jlens_records as R
    from src.services import jlens_swap_demo
    from src.services import jlens_watchlist_store as store

    monkeypatch.setattr(store, "current_lens", lambda service, artifact_id: (SimpleNamespace(slug="org--m"), "a" * 64))
    monkeypatch.setattr(R, "_service", lambda: None)
    monkeypatch.setattr(jlens_swap_demo, "tokenizer_of_model", lambda model_id: _Tok())
    body = dict(name="cj", model_id="m", artifact_id="org--m", pair_source={"kind": "inline", "rows": _pairs()},
                control_seed=1)
    with pytest.raises(HTTPException) as caught:
        await R.save_swap_demo(R.SwapDemoRequest(**body))
    assert caught.value.status_code == 409 and caught.value.detail["code"] == "jlens_swap_multi_token_answer"
    saved = await R.save_swap_demo(R.SwapDemoRequest(**body, acknowledge_multi_token=True))
    assert saved["multi_token_answers"][0]["answer"] == " Juniper" and saved["token_check"] == "checked"


def test_the_run_refuses_a_split_answer_before_the_approval():
    from src.api.v1.endpoints import jlens_records as R
    from src.core.approval_gate import iter_routes
    from src.main import app

    [route] = [r for p, r in iter_routes(app)
               if p == "/api/v1/jlens/swap-demos/{demo_id}/runs" and "POST" in (r.methods or ())]
    calls = [d.call for d in route.dependant.dependencies]
    assert R._refuse_multi_token_before_approval in calls
    gate_at = next(i for i, c in enumerate(calls)
                   if getattr(c, "__qualname__", "").startswith("require_consumed_approval"))
    assert calls.index(R._refuse_multi_token_before_approval) < gate_at


def test_the_swap_tools_send_the_acknowledgement(monkeypatch):
    from tests.support import result_language_drive as drive

    with drive.routed(monkeypatch) as router:
        router.on("POST", r"/api/v1/jlens/swap-demos$", status=201, body={})
        router.on("POST", r"/api/v1/jlens/swap-demos/jsd_1/runs$", status=202, body={})
        mcp = drive.build("read,jlens")
        drive.call(mcp, "save_jlens_swap_demo", {"name": "n", "model_id": "m", "artifact_id": "a",
                                                 "pair_source": {"kind": "inline", "rows": []},
                                                 "acknowledge_multi_token": True})
        drive.call(mcp, "run_jlens_swap_demo", {"demo_id": "jsd_1", "acknowledge_multi_token": True})
    [save] = router.calls("POST", r"/swap-demos$")
    [run] = router.calls("POST", r"/runs$")
    assert router.body(save)["acknowledge_multi_token"] is True
    assert router.body(run) == {"gpu": "auto", "acknowledge_multi_token": True}


# ── swap figures kept on the run row ─────────────────────────────────────────────────────────────────────────────


FIGURES = {"intervened_top1": {"rate": 0.8}, "control_top1": {"rate": 0.0}, "baseline_top1": {"rate": 0.0},
           "separated_from_control": True, "separation_attainable": True, "n_trials": 24,
           "excess_top1_over_control": 0.8}


@pytest.mark.asyncio
async def test_figures_outlive_the_result_backend(async_session, monkeypatch):
    from src.core.database import get_sync_db
    from src.models.jlens_records import JLensSwapDemo, JLensSwapDemoRun
    from src.services import jlens_swap_demo as S

    with get_sync_db() as s:
        demo = JLensSwapDemo(name="n", model_id="m", lens_slug="l", lens_sha256="a" * 64, pair_source={},
                             layers=None, bases=["unembedding"], positions="all", alpha=1.0, control_seed=1)
        s.add(demo)
        s.flush()
        run = JLensSwapDemoRun(demo_id=demo.id, lens_slug="l", lens_sha256="a" * 64, method={},
                               dispatches=[{"task_id": "t1"}, {"task_id": "t2"}])
        s.add(run)
        s.commit()
        run_id = run.id

    # The worker's write (t1), then the backend still holding t2 (kept on the read), then the backend expired.
    assert S.persist_dispatch_result(run_id, "t1", S.figures_of(FIGURES)) is True
    assert S.persist_dispatch_result(run_id, "nope", S.figures_of(FIGURES)) is False
    monkeypatch.setattr(S, "result_of", lambda task_id: S.figures_of(FIGURES) if task_id == "t2" else {"state": "X"})
    assert S.dispatch_result(run_id, {"task_id": "t2"})["n_trials"] == 24
    monkeypatch.setattr(S, "result_of", lambda task_id: {"state": "PENDING"})  # expired: Celery says PENDING
    with get_sync_db() as s:
        kept = s.query(JLensSwapDemoRun).filter(JLensSwapDemoRun.id == run_id).one().dispatches
    for d in kept:
        assert S.dispatch_result(run_id, d)["separated_from_control"] is True


def test_the_run_passes_its_id_to_each_dispatch():
    """The worker writes into the run row only when told which: the route passes `swap_demo_run_id`."""
    import inspect

    from src.workers.jlens_intervention_tasks import run_intervention_task

    assert "swap_demo_run_id" in inspect.signature(run_intervention_task.run).parameters


# ── G-G: the profile read passes miServer's counters through ─────────────────────────────────────────────────────


def test_the_profile_read_passes_everything_through(monkeypatch):
    from tests.support import result_language_drive as drive

    with drive.routed(monkeypatch, off_contract="counters not yet in the vendored contract") as router:
        router.on("GET", r"/api/jlens/profiles/jp_000000000001$", status=200, body={"success": True, "data": {
            "id": "jp_000000000001", "name": "cj", "counters": {"requests_steered": 12, "positions_changed": 340}}})
        mcp = drive.build("read,miserver_jlens", miserver_api_url="http://miserver.test")
        result = drive.call(mcp, "miserver_get_jlens_profile", {"profile_id": "jp_000000000001"})
    assert "requests_steered" in str(result.content) and "340" in str(result.content)
    assert len(router.calls("GET", r"/api/jlens/profiles/jp_000000000001$")) == 1


# ── the worker's wiring: the kept prompts and the swap figures (driven through the real task on a CPU stub model) ──


def test_the_worker_keeps_the_prompts_once_and_writes_the_swap_figures_once():
    import types
    from unittest.mock import MagicMock, patch

    from src.services import jlens_swap_demo, math_fix_stamps
    from src.services.jlens_artifact_service import JLensArtifactService
    from tests.unit.test_jlens_intervention_task import _run

    kept = []

    class _Svc:
        _recipe_key = staticmethod(JLensArtifactService._recipe_key)

        def __init__(self, _root):
            pass

        def record_intervention_result(self, repo_id, record):
            pass

        def record_intervention_prompts(self, repo_id, record_key, prompts, rows):
            kept.append((repo_id, record_key, list(prompts), list(rows)))

        def find(self, key):
            return types.SimpleNamespace(slug="org--model")

    persisted = MagicMock(return_value=True)
    transport = types.SimpleNamespace(lens_type="JACOBIAN_LENS", covers=lambda ls: list(ls),
                                      pullback=lambda v, layer: v)
    with patch("src.services.jlens_artifact_service.JLensArtifactService", _Svc), \
            patch("src.api.v1.endpoints.jlens._jacobian_transport", return_value=transport), \
            patch.object(math_fix_stamps, "stamp_artifact_sync", MagicMock(return_value=True)), \
            patch.object(jlens_swap_demo, "persist_dispatch_result", persisted):
        result, _model = _run(artifact_id="model", prompts=["abcd", "efgh"], swap_demo_run_id="jsr_000000000001")
    assert len(kept) == 1
    _repo, key, prompts, rows = kept[0]
    assert key.startswith("ir_") and prompts == ["abcd", "efgh"]
    assert [r["index"] for r in rows] == [0, 1] and all("intervened_rank" in r for r in rows)
    assert "abcd" not in json.dumps(result)  # the task result carries no prompt text
    assert persisted.call_count == 1
    run_id, _task_id, figures = persisted.call_args.args
    assert run_id == "jsr_000000000001" and figures["state"] == "SUCCESS" and figures["n_trials"] == 2


@pytest.mark.asyncio
async def test_the_demo_run_route_tells_each_dispatch_its_run(async_session, dispatched):
    """`swap_demo_run_id` reaches every dispatch: the run row exists first and each task is told its id."""
    from src.api.v1.endpoints.jlens_records import SwapDemoRunRequest, run_swap_demo
    from src.core.database import get_sync_db
    from src.models.jlens_records import JLensSwapDemoRun
    from src.services.jlens_gate import NO_LENS
    from tests.unit.test_jlens_swap_demo import _request, _saved_demo, pairs

    demo_id = await _saved_demo(pairs(4), bases=("unembedding",))
    answer = await run_swap_demo(demo_id, SwapDemoRunRequest(), _request(NO_LENS))
    assert len(dispatched) == 2 and {c["swap_demo_run_id"] for c in dispatched} == {answer["run_id"]}
    with get_sync_db() as s:
        run = s.query(JLensSwapDemoRun).filter(JLensSwapDemoRun.id == answer["run_id"]).one()
        assert [d["task_id"] for d in run.dispatches] == [d["task_id"] for d in answer["dispatches"]]
        assert run.method["token_check"] in ("checked", "unavailable")


@pytest.mark.asyncio
async def test_the_run_route_dispatches_the_kept_prompts_then_the_added_ones(client, async_session, monkeypatch,
                                                                            tmp_path):
    """Through the real app: the dispatch carries the run's kept prompts and the appended one, once."""
    from pathlib import Path
    from unittest.mock import MagicMock, patch

    from src.api.v1.endpoints import jlens as endpoint
    from src.core.config import Settings
    from src.services.jlens_artifact_service import JLensArtifactService
    from src.services.jlens_identity import clear_digest_cache
    from tests.support.jlens_gate_fixtures import loaded_weights, record_gate
    from tests.unit.test_jlens_intervention_route_band import _go_lens

    clear_digest_cache()
    monkeypatch.setattr(endpoint, "_service", lambda: JLensArtifactService(tmp_path))
    monkeypatch.setattr(Settings, "jlens_artifacts_dir", property(lambda self: Path(tmp_path)))
    loaded_weights(monkeypatch)
    ref, model_id = await _go_lens(tmp_path, async_session)
    record_gate(ref, "go")
    JLensArtifactService(tmp_path).record_intervention_prompts(ref.slug, KEY, PROMPTS, _rows())
    queued = MagicMock(return_value=MagicMock(id="t1"))
    body = {"model_id": model_id, "prompt": "p", "primitive": "coordinate_swap", "direction_token": " Cisco",
            "target_token": " Juniper", "layers": [0], "artifact_id": ref.slug, "control_seed": 1,
            "prompts_from_record_key": KEY, "prompts": ["Cisco firewalls run"]}
    with patch("src.api.v1.endpoints.jlens.gpu_delay", return_value=queued), \
            patch("src.api.v1.endpoints.jlens.resolve_gpu_request", return_value="auto"), \
            patch("src.workers.jlens_progress.open_row"):
        response = await client.post("/api/v1/jlens/interventions", json=body)
        unknown = await client.post("/api/v1/jlens/interventions",
                                    json=body | {"prompts_from_record_key": "ir_ffffffffffffffff"})
    clear_digest_cache()
    assert response.status_code == 202, response.text
    assert queued.call_count == 1
    assert queued.call_args.kwargs["prompts"] == [*PROMPTS, "Cisco firewalls run"]
    assert unknown.status_code == 404 and unknown.json()["detail"]["code"] == "jlens_intervention_prompts_unknown"


def test_the_export_task_keeps_the_names_beside_the_handoff(tmp_path, monkeypatch):
    """The export task stores `profile_names` beside the written handoff, once, cleaned."""
    from pathlib import Path
    from types import SimpleNamespace
    from unittest.mock import MagicMock, patch

    from src.core.config import Settings
    from src.services import math_fix_stamps
    from src.services.jlens_identity import clear_digest_cache
    from src.workers import jlens_handoff_tasks as T
    from src.workers import jlens_progress
    from tests.support.jlens_gate_fixtures import loaded_weights
    from tests.unit.test_jlens_gate_workers import _db
    from tests.unit.test_jlens_handoff_routes import _published_go, _ticket

    clear_digest_cache()
    monkeypatch.setattr(Settings, "jlens_artifacts_dir", property(lambda self: Path(tmp_path)))
    loaded_weights(monkeypatch)
    ref = _published_go(tmp_path, "org/task")
    row = SimpleNamespace(id="m_1", repo_id="org/task", name="org/task")
    names = MagicMock()
    doc = {"handoff_id": "ho_" + "1" * 16, "watchlists": [], "profiles": [], "lens_gate": "go"}
    with patch("src.core.database.get_sync_db", _db(row)), \
            patch.object(jlens_progress, "place_on_card", MagicMock(return_value=None)), \
            patch.object(jlens_progress, "update_row", MagicMock()), \
            patch.object(jlens_progress, "mark_running", MagicMock()), \
            patch.object(jlens_progress, "release_card", MagicMock()), \
            patch.object(jlens_progress, "complete_as", MagicMock()), \
            patch("src.services.jspace_documents.artifact_document", MagicMock()), \
            patch("src.services.jspace_documents.dump_document", MagicMock(return_value={})), \
            patch("src.services.jlens_model_registry.load_for_readout", MagicMock()), \
            patch("src.api.v1.endpoints.jlens._jacobian_transport", MagicMock()), \
            patch("src.services.jlens_readout_service.ReadoutService", MagicMock()), \
            patch.object(math_fix_stamps, "stamp_artifact_sync", MagicMock(return_value=True)), \
            patch.object(hb, "build", MagicMock(return_value=doc)), \
            patch.object(hb, "write", MagicMock(return_value=tmp_path / "h.json")), \
            patch.object(hb, "write_profile_names", names):
        try:
            T.build_jlens_handoff_task.run(model_id="m_1", gate_ticket=_ticket(ref),
                                           profile_names={KEY: "  cisco-juniper "})
        except Exception:  # noqa: BLE001 - what follows the write is not this test's subject
            pass
    clear_digest_cache()
    assert names.call_count == 1
    directory, handoff_id, kept = names.call_args.args
    assert handoff_id == doc["handoff_id"] and kept == {KEY: "cisco-juniper"}


@pytest.mark.asyncio
async def test_the_list_answers_the_kept_figures_after_the_backend_forgot(async_session, monkeypatch):
    from src.api.v1.endpoints.jlens_records import list_swap_demos
    from src.core.database import get_sync_db
    from src.models.jlens_records import JLensSwapDemo, JLensSwapDemoRun
    from src.services import jlens_swap_demo as S

    with get_sync_db() as s:
        demo = JLensSwapDemo(name="kept", model_id="m_kept", lens_slug="l", lens_sha256="a" * 64, pair_source={},
                             layers=None, bases=["unembedding"], positions="all", alpha=1.0, control_seed=1)
        s.add(demo)
        s.flush()
        s.add(JLensSwapDemoRun(demo_id=demo.id, lens_slug="l", lens_sha256="a" * 64, method={},
                               dispatches=[{"task_id": "t1", "result": S.figures_of(FIGURES)}]))
        s.commit()
    monkeypatch.setattr(S, "result_of", lambda task_id: {"state": "PENDING"})
    answer = await list_swap_demos(model_id="m_kept")
    [d] = answer["demos"][0]["runs"][0]["dispatches"]
    assert d["result"]["separated_from_control"] is True and d["result"]["n_trials"] == 24
