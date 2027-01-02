"""045 FR-13 – FR-16 (FTASKS 20.1 – 20.3, 21.3, 21.4): the REST gate on the LIVE app's routes.

* `test_the_list_matches_the_design` — the live set of routes carrying `require_consumed_approval` (read from the app's
  own dependants, through included routers) equals FTDD §16.2's rows and §16.2b's publishes, less the rows `DEFERRED`
  records with their reason.
* `test_agent_call_files_one_approval_and_queues_nothing` — per gated route, an `X-MiStudio-Agent: miassist` call with
  a body the route's own parsing accepts answers 202 the approval-state header `pending`, files exactly ONE pending row whose
  payload equals the route's published vector, and reaches no dispatch primitive (each patched to raise).
* the published payload vectors (`docs/schemas/miworkbench-approval-payload-vectors-v1.json`, one per gated route,
  R3A-7) reproduce from the generator, carry the table's action, and cover every gated route.

Controls (record `0xcc/reviews/045_implementation_controls_2026-11-16.md`):
  drop the dependency from `POST /probe-monitors/runs`    → test_the_list_matches_the_design and the row's case red
  drop the dependency from `POST /jlens/publish`          → red (P4)
  make the dependency file but not refuse (yield)         → test_agent_call_files_..._queues_nothing red
  remove the PendingApproval handler registration          → test_agent_call_files_... red
  rename row 28's action to `build_definition`             → test_vector_actions_match_the_table red
  drop row 47's vector (48's, until row 48 was retired)    → test_every_gated_route_has_a_vector red
  nest the body under "body" in canonical_payload          → test_vectors_reproduce red
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import httpx
import pytest
import pytest_asyncio

from tests.support.gate_fixtures import DEFERRED, DESIGN, PARITY_DESIGN, POD_GATED, method_of, sample_request

VECTORS = Path(__file__).resolve().parents[3] / "docs" / "schemas" / "miworkbench-approval-payload-vectors-v1.json"


@pytest_asyncio.fixture(scope="function")
async def async_engine():
    """Overrides tests/conftest.py's for this module (review W-2, 2026-11-28, the CI shard budget): the models' tables
    built once per process and EMPTIED between tests (`schema_reset.built_once_then_emptied`, the covered-route
    cases' fixture), not dropped and recreated. Some 280 of this file's tests are a row each and only add and read
    rows; the per-test rebuild was most of the file's ~7 minutes on CI's 2 vCPU (W-1's shard 3 hit its 30-minute
    limit). Each test still starts on an empty, current schema, so every control here bites as before."""
    from sqlalchemy.ext.asyncio import create_async_engine
    from sqlalchemy.pool import NullPool

    from src.core.config import settings
    from tests.support import schema_reset

    url = str(settings.database_url)
    if "postgresql" in url and "test" not in url:
        url = url.rsplit("/", 1)[0] + "/mistudio_test"  # as tests/conftest.py's `async_engine`
    engine = create_async_engine(url, poolclass=NullPool)
    async with engine.begin() as conn:
        await schema_reset.built_once_then_emptied(conn)
    yield engine
    await engine.dispose()
GATED_ROWS = [row for row in DESIGN if row not in DEFERRED]


def _app():
    from src.main import app

    return app


def test_the_list_matches_the_design():
    from src.core.approval_gate import gated_routes

    live = gated_routes(_app())
    expected = {(method_of(row), path): action for row, (path, action) in DESIGN.items() if row not in DEFERRED}
    expected |= {(method, path): action for method, path, action in PARITY_DESIGN.values()}  # ENH-014 PW3
    assert live == expected, {"not gated": sorted(set(expected) - set(live)),
                              "gated, not designed": sorted(set(live) - set(expected)),
                              "wrong action": sorted(k for k in set(live) & set(expected) if live[k] != expected[k])}
    # 51 rows (row 48 retired by the ENH-015 train) + 044's capture (row 53) + P1 – P4 + 044's imports (W1, W2) +
    # PW3a's deletes (D1 – D9) + ENH-014 PW3b's three + D11 (the steering experiment delete, re-applied at integration)
    # + D10 (the extraction delete, train W-ENH014b, under ENH014-D10-ROW3) + PW3a's WSP evaluation (PW3a-W3, train
    # W-ENH014c) + 050's agent gate record (J1, task 4.5) + 050's replication run (row 54, task 5.5) + ENH-016 B3's
    # pass@k run (row 55) + 051-B's handoff export (row 56) + 053's consumer checks (row 57) + 054's calibrate (58) and swap-demo run (59) + 055's steering comparison (60) + Hub profiles' publish (P5)
    # + gap G-M's identity record (J2, 2026-12-19) + 056's J-Lens WSP build (61), held-out capture (62) and candidate import (63)
    # + 056's refit baseline (64, the fit's class) + the experiment re-score (PW3a-W4, 2026-12-26)
    # + ENH-019 070's steering acceptance (65, 2026-12-28)
    assert len(live) == 89 and ("POST", "/api/v1/labeling/panel") in live
    assert ("POST", "/api/v1/extractions/{extraction_id}/label") not in live  # retired (Q-E3 (a))


def test_deferred_rows_are_named_and_not_gated():
    from src.core.approval_gate import gated_routes

    live = gated_routes(_app())
    for row, reason in DEFERRED.items():
        assert reason.strip() and "FTASKS" in reason
        assert (method_of(row), DESIGN[row][0]) not in live, f"row {row} is gated: remove it from DEFERRED"
        # OR2-044a-H1: a deferred row is held by a refusal of every agent before its handler, which the backstop's
        # sweep checks (a listed route that the agent's fixture reaches is a red there).
        assert (method_of(row), DESIGN[row][0]) in BACKSTOP_UNREACHED, f"row {row} is deferred but agents reach its handler"


def build_vectors(app) -> dict:
    from src.core.approval_gate import body_param_name, iter_routes
    from src.core.approval_payload import canonical_payload

    from tests.support.gate_fixtures import design_row

    routes = {(m, path): route for path, route in iter_routes(app) for m in route.methods}
    vectors = []
    for row in [*GATED_ROWS, *PARITY_DESIGN]:  # ENH-014 PW3: the parity rows carry their own method
        method, path, action = design_row(row)
        req = sample_request(app, row)
        payload = canonical_payload(method, path, req["path_params"], req["query"], req["body"],
                                    body_param=body_param_name(routes[(method, path)]))
        vectors.append({"row": str(row), "action": action, "method": method, "route": path,
                        "request": {"path": req["path"], "query": req["query"], "body": req["body"]},
                        "payload": payload})
    return {"kind": "miworkbench.approval-payload-vectors/v1",
            "note": "One vector per gated route (045 FR-13; A29, A38): the request an agent sends and the flat "
                    "canonical payload the operator approves. Generated by backend/tests/unit/test_rest_gpu_gate.py "
                    "(WRITE_APPROVAL_VECTORS=1); do not edit by hand.",
            "vectors": vectors}


def test_vectors_reproduce():
    built = json.dumps(build_vectors(_app()), indent=2, sort_keys=True) + "\n"
    if os.environ.get("WRITE_APPROVAL_VECTORS") == "1":
        VECTORS.write_text(built)
    assert VECTORS.is_file(), f"{VECTORS} is missing; generate it with WRITE_APPROVAL_VECTORS=1"
    assert VECTORS.read_text() == built, "the published vectors differ from what the generator builds"


def test_vector_actions_match_the_table():
    data = json.loads(VECTORS.read_text())
    by_route = {v["route"]: v["action"] for v in data["vectors"]}
    for row in GATED_ROWS:
        path, action = DESIGN[row]
        assert by_route[path] == action, (row, by_route[path], action)
    assert by_route["/api/v1/probe-monitors/probes/{probe_id}/definition"] == "build_probe_definition"


def test_every_gated_route_has_a_vector():
    from src.core.approval_gate import gated_routes

    data = json.loads(VECTORS.read_text())
    vectors = {(v["method"], v["route"]) for v in data["vectors"]}
    assert vectors == set(gated_routes(_app()))


def test_no_route_has_colliding_names():
    """`_method` and `_route` are reserved, and a gated route's path, query and body names never collide. R1 review
    fix (OR1-045a0-10), 2026-11-16: the body names are the route's DECLARED fields (the model's fields and aliases;
    an embedded route's parameter names), not the sample request's keys, so an optional field the sample leaves out
    is checked too."""
    from src.core.approval_gate import _declared_keys, _embed, _flat, iter_routes
    from src.core.approval_payload import RESERVED_KEYS

    routes = {(m, path): route for path, route in iter_routes(_app()) for m in route.methods}
    for row in GATED_ROWS:
        path, _ = DESIGN[row]
        route = routes[(method_of(row), path)]
        flat = _flat(route)
        outside = [p.alias for p in flat.query_params] + [p.name for p in route.dependant.path_params]
        body: set[str] = set()
        if _embed(route):
            body = {p.alias for p in flat.body_params} | {p.name for p in flat.body_params}
        elif flat.body_params:
            body = set(_declared_keys(flat.body_params[0].field_info.annotation) or {})
        assert not (set(outside) | body) & RESERVED_KEYS, (row, outside, sorted(body))
        assert len(outside) == len(set(outside)), (row, outside)
        assert not set(outside) & body, (row, sorted(set(outside) & body))


def test_a_body_key_never_overwrites_the_binding():
    """OR1-045a0-10: `canonical_payload` refuses a body key naming `_method`, `_route`, a path parameter or a query
    value (letting either side win would show the operator one value while the handler reads the other).
    Control: `out.update(body)` without the check → red."""
    from src.core.approval_payload import CollidingPayloadKey, canonical_payload

    for body in ({"_route": "/api/v1/elsewhere"}, {"_method": "GET"}, {"run_id": "other"}, {"sample": 2}):
        with pytest.raises(CollidingPayloadKey):
            canonical_payload("POST", "/api/v1/x/{run_id}", {"run_id": "r1"}, {"sample": 1}, body)
    assert canonical_payload("POST", "/api/v1/x/{run_id}", {"run_id": "r1"}, {"sample": 1},
                             {"rows": 3, "approval_request_id": "apr_1"}) == {
        "_method": "POST", "_route": "/api/v1/x/{run_id}", "run_id": "r1", "sample": 1, "rows": 3}


@pytest.fixture
def no_dispatch(monkeypatch):
    """Every dispatch primitive raises: a gated agent call must reach none of them."""
    from celery.app.task import Task
    from fastapi import BackgroundTasks

    from src.services import gpu_dispatch

    reached: list[str] = []

    def refuse(name):
        def _raise(*args, **kwargs):
            reached.append(name)
            raise AssertionError(f"{name} reached on a gated agent call")
        return _raise

    monkeypatch.setattr(Task, "apply_async", refuse("Task.apply_async"))
    monkeypatch.setattr(Task, "delay", refuse("Task.delay"))
    monkeypatch.setattr(BackgroundTasks, "add_task", refuse("BackgroundTasks.add_task"))
    for name in ("gpu_delay", "dispatch_gpu_task"):
        if hasattr(gpu_dispatch, name):
            monkeypatch.setattr(gpu_dispatch, name, refuse(name))
    from tests.support.gate_fixtures import stub_pre_gate_reads

    stub_pre_gate_reads(monkeypatch)  # row 60's neutral read precedes its gate (055 debt)
    return reached


@pytest.mark.parametrize("row", GATED_ROWS, ids=str)
async def test_agent_call_files_one_approval_and_queues_nothing(row, no_dispatch, async_session):
    from sqlalchemy import select

    from src.core.database import AsyncSessionLocal
    from src.models.agent_approval import AgentApprovalRequest

    app = _app()
    path, action = DESIGN[row]
    req = sample_request(app, row)
    vector = next(v for v in json.loads(VECTORS.read_text())["vectors"]
                  if v["route"] == path and v["method"] == method_of(row))
    transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
    async with httpx.AsyncClient(transport=transport, base_url="http://t") as c:
        response = await c.request(req["method"], req["path"], json=req["body"], params=req["query"],
                                   headers={"X-MiStudio-Agent": "miassist"})
    assert response.status_code == 202, (row, response.status_code, response.text[:400])
    assert response.headers.get("X-MiStudio-Approval") == "pending"
    body = response.json()
    assert body["action"] == action and body["status"] == "pending_approval"
    async with AsyncSessionLocal() as fresh:
        rows = (await fresh.execute(select(AgentApprovalRequest).where(
            AgentApprovalRequest.id == body["approval_request_id"]))).scalars().all()
    assert len(rows) == 1 and rows[0].status == "pending" and rows[0].tool_name == action
    assert rows[0].payload == vector["payload"], "the filed payload is the published vector's"
    assert no_dispatch == []


def test_every_action_is_approvable_as_caller():
    """The operator can approve each filed action (`/approve` marks a CALLER row approved) and the route can consume
    it (`/consume` refuses a non-CALLER row)."""
    from src.api.v1.endpoints.mcp_approvals import APPROVABLE_TOOLS, Execution

    for row in GATED_ROWS:
        action = DESIGN[row][1]
        assert APPROVABLE_TOOLS.get(action, (None,))[0] is Execution.CALLER, action


# ---------------------------------------------------------------------------------------------------------------------
# FTASKS 21.3 / 21.4: per-route re-call, mismatch, outside calls and Hub publishes.
# ---------------------------------------------------------------------------------------------------------------------

AGENT = {"X-MiStudio-Agent": "agent:miassist"}


async def _post(req, headers, *, path=None, body="same", method=None):
    # Integration (train W-ENH014): PW3a's rows name their method in the sample (`req["method"]`), PW3b's re-call passes
    # it; POST when neither does.
    method = method or req.get("method") or "POST"
    transport = httpx.ASGITransport(app=_app(), raise_app_exceptions=False)
    async with httpx.AsyncClient(transport=transport, base_url="http://t") as c:
        return await c.request(method, path or req["path"], json=req["body"] if body == "same" else body,
                               params=req["query"], headers=headers)


async def _approve(rid):
    transport = httpx.ASGITransport(app=_app(), raise_app_exceptions=False)
    async with httpx.AsyncClient(transport=transport, base_url="http://t") as c:
        response = await c.post(f"/api/v1/mcp/approvals/{rid}/approve")
    assert response.status_code == 200, response.text


async def _status(rid):
    from sqlalchemy import select

    from src.core.database import AsyncSessionLocal
    from src.models.agent_approval import AgentApprovalRequest

    async with AsyncSessionLocal() as fresh:
        return (await fresh.execute(select(AgentApprovalRequest.status).where(
            AgentApprovalRequest.id == rid))).scalar_one()


async def _pending_count():
    from sqlalchemy import func, select

    from src.core.database import AsyncSessionLocal
    from src.models.agent_approval import AgentApprovalRequest

    async with AsyncSessionLocal() as fresh:
        return (await fresh.execute(select(func.count()).select_from(AgentApprovalRequest))).scalar_one()


async def _filed_and_approved(row):
    req = sample_request(_app(), row)
    filed = await _post(req, AGENT)
    assert filed.status_code == 202, (row, filed.text[:300])
    rid = filed.json()["approval_request_id"]
    await _approve(rid)
    return req, rid


@pytest.mark.parametrize("row", GATED_ROWS, ids=str)
async def test_approved_recall_runs_once(row, async_session, no_dispatch):
    """Per live gated route: the approved re-call passes the gate exactly once — the id is spent (the handler then runs
    on the fixture body and may refuse it, which marks the spent approval `failed`; a dispatch it reaches raises, at
    most once), and a second use is 409. That the
    handler's dispatch then happens once with today's arguments is proven on the fixture router
    (`test_approval_gate_commit_points.py`); 22.1's backstop proves it per route with real fixtures."""
    req, rid = await _filed_and_approved(row)
    first = await _post(req, {**AGENT, "X-MiStudio-Approval-Request": rid})
    # Past the gate (not its pending answer); every dispatch primitive raises, so nothing is queued for real.
    assert first.headers.get("X-MiStudio-Approval") != "pending", (row, first.text[:300])
    assert len(no_dispatch) <= 1, (row, no_dispatch)
    assert await _status(rid) in ("consumed", "failed"), row
    second = await _post(req, {**AGENT, "X-MiStudio-Approval-Request": rid})
    assert second.status_code == 409, (row, second.status_code, second.text[:300])


@pytest.mark.parametrize("row", [38, 21], ids=str)
async def test_an_approval_past_its_ttl_is_not_spent_by_the_route(row, async_session, no_dispatch):
    """R3 review fix (OR3-045a0-1), 2026-11-16 (the reviewer's candidate). The REST gate spends through `consume`, whose
    lazy `expire_stale` is the ONLY expiry on the route path (`/mcp/approvals/{id}/consume` runs its own, which masked
    it). An approval approved longer than `mcp_approval_ttl_hours` ago and never listed since answers `409 expired`,
    the row is `expired`, and nothing is dispatched. Control: drop `await expire_stale(db)` from `consume` → red."""
    from datetime import datetime, timedelta, timezone

    from sqlalchemy import update

    from src.core.database import AsyncSessionLocal
    from src.core.runtime_settings import effective
    from src.models.agent_approval import AgentApprovalRequest

    req, rid = await _filed_and_approved(row)
    async with AsyncSessionLocal() as fresh:
        await fresh.execute(update(AgentApprovalRequest).where(AgentApprovalRequest.id == rid).values(
            resolved_at=datetime.now(timezone.utc) - timedelta(hours=effective().mcp_approval_ttl_hours + 1)))
        await fresh.commit()
    response = await _post(req, {**AGENT, "X-MiStudio-Approval-Request": rid})
    assert response.status_code == 409, (row, response.status_code, response.text[:300])
    assert response.json()["detail"]["status"] == "expired"
    assert await _status(rid) == "expired"
    assert no_dispatch == []


def _other_call(req):
    """The same route called with ONE different value: a path parameter when the route has one, else a top-level
    string of the body. `None` when the body has neither (recorded per row)."""
    if req["path_params"]:
        name, value = next(iter(req["path_params"].items()))
        return {"path": req["path"].replace(value, value + "_other"), "body": req["body"]}
    if isinstance(req["body"], dict):
        for key, value in req["body"].items():
            if isinstance(value, str):
                return {"path": req["path"], "body": {**req["body"], key: value + "_other"}}
    return None


@pytest.mark.parametrize("row", GATED_ROWS, ids=str)
async def test_mismatched_payload_is_refused(row, async_session, no_dispatch):
    req, rid = await _filed_and_approved(row)
    other = _other_call(req)
    if other is None:
        pytest.skip(f"row {row}: no path parameter and no top-level string to change; the mismatch is proven on "
                    "the fixture router")
    response = await _post(req, {**AGENT, "X-MiStudio-Approval-Request": rid}, path=other["path"], body=other["body"])
    assert response.status_code == 422, (row, response.status_code, response.text[:300])
    assert response.json()["detail"]["code"] == "mismatch"
    assert await _status(rid) == "approved", "a refused re-call spends nothing"
    assert no_dispatch == []


#: A public IP literal (no DNS needed), naming an outside endpoint that is not miServer.
OUTSIDE = "http://93.184.216.34/v1"


@pytest.mark.parametrize("row", [44, 45, 50, 51, 52], ids=str)
async def test_outside_endpoint_is_gated(row, async_session, no_dispatch, monkeypatch):
    """A39 (R3A-2): for a REST agent the judge run, spot-check, judge-prompt try and both enhanced-labelling routes are
    gated whatever the endpoint — here one naming an outside host — and no generation is reached."""
    from src.services import probe_monitor_judge

    reached = []
    monkeypatch.setattr(probe_monitor_judge, "ask_judge", lambda *a, **k: reached.append("ask_judge"))
    monkeypatch.setattr(probe_monitor_judge, "_client_for", lambda *a, **k: reached.append("_client_for"))
    req = sample_request(_app(), row)
    if isinstance(req["body"], dict) and "endpoint" in req["body"]:
        req["body"] = {**req["body"], "endpoint": OUTSIDE}
    response = await _post(req, AGENT)
    assert response.status_code == 202, (row, response.text[:300])
    assert no_dispatch == [] and reached == []


@pytest.fixture
def hub_spy(monkeypatch):
    """Every outbound HTTP request (httpx sync/async transports and requests' adapter) is recorded and refused, so a
    Hub push or read cannot happen; the ASGI test transport is a different class and is untouched."""
    import requests.adapters

    seen: list[str] = []

    def _sync(self, request):
        seen.append(str(request.url))
        raise httpx.ConnectError("hub spy: no outbound request", request=request)

    async def _async(self, request):
        seen.append(str(request.url))
        raise httpx.ConnectError("hub spy: no outbound request", request=request)

    def _requests(self, request, *a, **k):
        seen.append(str(request.url))
        raise requests.exceptions.ConnectionError("hub spy: no outbound request")

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", _sync)
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", _async)
    monkeypatch.setattr(requests.adapters.HTTPAdapter, "send", _requests)
    return seen


PUBLISHES = ["P1", "P2", "P3", "P4", "P5"]


@pytest.mark.parametrize("row", PUBLISHES)
async def test_agent_publish_is_gated(row, async_session, hub_spy):
    """A39 (R3A-9): an agent's Hub publish is filed (202), the Hub sees no request; `mcp` and a header-less caller
    pass through the gate unchanged (no row filed; the handler answers as before)."""
    req = sample_request(_app(), row)
    filed = await _post(req, AGENT)
    assert filed.status_code == 202, (row, filed.text[:300])
    assert hub_spy == []
    before = await _pending_count()
    # ENH-014 PW3a (Q-C1 (a)): a row in POD_GATED gates the MCP pod too (its family tool relays the 202); only the
    # header-less caller passes there.
    for headers in ([{}] if row in POD_GATED else [{"X-MiStudio-Agent": "mcp"}, {}]):
        passed = await _post(req, headers)
        assert passed.status_code != 202, (row, headers, passed.text[:300])
    assert await _pending_count() == before, "no approval is filed for mcp or a header-less caller"


@pytest.mark.parametrize("row", PUBLISHES)
async def test_agent_publish_token_is_refused_first(row, async_session, hub_spy):
    """V-9: an agent's own token is 422 `agent_token_not_accepted` before anything is filed or consumed."""
    req = sample_request(_app(), row)
    token_key = next(k for k in ("token", "access_token") if _declares(row, k))
    before = await _pending_count()
    refused = await _post(req, AGENT, body={**req["body"], token_key: "hf_agents_own"})
    assert refused.status_code == 422, (row, refused.text[:300])
    assert refused.json()["detail"]["code"] == "agent_token_not_accepted"
    assert await _pending_count() == before, "no approval row on a refused token"

    _, rid = await _filed_and_approved(row)
    again = await _post(req, {**AGENT, "X-MiStudio-Approval-Request": rid},
                        body={**req["body"], token_key: "hf_agents_own"})
    assert again.status_code == 422 and again.json()["detail"]["code"] == "agent_token_not_accepted"
    assert await _status(rid) == "approved", "the approved row is not spent on a refused token"
    assert hub_spy == []


def _declares(row, key) -> bool:
    from src.core.approval_gate import _flat, iter_routes

    path, _ = DESIGN[row]
    route = {p: r for p, r in iter_routes(_app()) if "POST" in r.methods}[path]
    from pydantic import BaseModel

    for param in _flat(route).body_params:
        ann = param.field_info.annotation
        if isinstance(ann, type) and issubclass(ann, BaseModel) and key in ann.model_fields:
            return True
    return False


# ---------------------------------------------------------------------------------------------------------------------
# FTASKS 21.0a remainder (A43; V-1): the queue filing is validated like a route filing.
# ---------------------------------------------------------------------------------------------------------------------

async def _file(body, headers):
    transport = httpx.ASGITransport(app=_app(), raise_app_exceptions=False)
    async with httpx.AsyncClient(transport=transport, base_url="http://t") as c:
        return await c.post("/api/v1/mcp/approvals", json=body, headers=headers)


def _vector(row):
    return next(v for v in json.loads(VECTORS.read_text())["vectors"] if v["row"] == str(row))


async def test_a_queue_filing_is_validated_like_a_route_filing(async_session):
    labeling = _vector(38)["payload"]
    before = await _pending_count()
    ignored = await _file({"tool_name": "start_labeling", "payload": {**labeling, "feature_ids": ["f1"]}}, AGENT)
    assert ignored.status_code == 422 and ignored.json()["detail"]["code"] == "unknown_body_field", ignored.text
    wrong = await _file({"tool_name": "start_probe_training_run", "payload": labeling}, AGENT)
    assert wrong.status_code == 422 and wrong.json()["detail"]["code"] == "mismatch", wrong.text
    unnamed = await _file({"tool_name": "start_probe_training_run", "payload": {"model_id": "m"}}, AGENT)
    assert unnamed.status_code == 422 and unnamed.json()["detail"]["code"] == "mismatch", unnamed.text
    token = await _file({"tool_name": "publish_probe_definition",
                         "payload": {**_vector("P1")["payload"], "token": "hf_agents_own"}}, AGENT)
    assert token.status_code == 422 and token.json()["detail"]["code"] == "agent_token_not_accepted", token.text
    assert await _pending_count() == before, "a refused filing writes no row"
    for row in (23, 24, 25, 38, 47):  # an object body, a list body, a query arm, two routes of one action
        ok = await _file({"tool_name": DESIGN[row][1], "payload": _vector(row)["payload"]}, AGENT)
        assert ok.status_code == 201, (row, ok.text[:300])
    assert await _pending_count() == before + 5


_ALL_VECTORS = [v["row"] for v in json.loads(VECTORS.read_text())["vectors"]]


@pytest.mark.parametrize("row", _ALL_VECTORS)
async def test_every_vector_files_through_the_queue_and_is_consumed(row, async_session, no_dispatch, hub_spy,
                                                                    monkeypatch):
    """R1 review fix (OR1-045a0-1), 2026-11-16. miAssist's A32 path, end to end, for EVERY published vector: file the
    vector's payload through `POST /api/v1/mcp/approvals` as an agent (201, one pending row holding that payload),
    approve it, then send the vector's own request with the id. The route's gate must CONSUME it (the re-call is past
    the gate, never `mismatch`, and the row is spent: `consumed`, or `failed` when the handler then refuses the
    fixture ids). So the queue's validation accepts exactly the payload the route itself builds.

    Control: restore `body = rest or None` in `validate_queue_filing` → rows 3, 4, 6, 7, 22, 28, 36, 43, 49, 51 red."""
    vector = _vector(row)
    from tests.support.gate_fixtures import arm_world

    arm_world(row, monkeypatch)  # train W-ENH014c: an armed row's world (PW3a-W3), else nothing
    before = await _pending_count()
    filed = await _file({"tool_name": vector["action"], "payload": vector["payload"]}, AGENT)
    assert filed.status_code == 201, (row, filed.status_code, filed.text[:300])
    rid = filed.json()["id"]
    assert await _pending_count() == before + 1
    await _approve(rid)
    request = vector["request"]
    req = {"path": request["path"], "query": request["query"], "body": request["body"]}
    again = await _post(req, {**AGENT, "X-MiStudio-Approval-Request": rid}, method=vector["method"])  # ENH-014 PW3
    assert again.headers.get("X-MiStudio-Approval") != "pending", (row, again.text[:300])
    detail = again.json().get("detail") if again.headers.get("content-type", "").startswith("application/json") else None
    assert not (isinstance(detail, dict) and detail.get("code") == "mismatch"), (row, again.text[:300])
    assert await _status(rid) in ("consumed", "failed"), (row, again.status_code, again.text[:300])
    assert len(no_dispatch) <= 1 and hub_spy == [], (row, no_dispatch, hub_spy)


async def test_mcp_queue_filings_are_unchanged(async_session):
    """The MCP pod and the operator file as before: no route named, nothing checked."""
    for headers in ({"X-MiStudio-Agent": "mcp"}, {}):
        ok = await _file({"tool_name": "start_probe_training_run", "payload": {"model_id": "m_1"}}, headers)
        assert ok.status_code == 201, ok.text


def test_the_202_approval_is_valid_against_the_contract_shape():
    """The 202's `approval` object carries the result language's required keys and no `call_again_with` of another
    shape (A6; `call_again` is {tool, args}, which a REST re-call cannot use: the header is given beside it)."""
    from src.core.approval_gate import PendingApproval, pending_approval_body

    body = pending_approval_body(PendingApproval("apr_1", "start_labeling",
                                                 {"_method": "POST", "_route": "/api/v1/labeling/panel"}))
    approval = body["approval"]
    assert set(approval) <= {"id", "status", "decide_in", "then", "summary", "call_again_with", "action",
                             "expires_at", "reason"}
    assert {"id", "status", "decide_in", "then", "summary"} <= set(approval)
    assert approval["then"] == "call_again_with" and "call_again_with" not in approval
    assert "POST /api/v1/labeling/panel" in approval["summary"] and len(approval["summary"]) <= 500
    assert body["retry_with_header"] == {"X-MiStudio-Approval-Request": "apr_1"}


# ════════════════════════════════════════════════════════════════════════════════════════════════════════════════
# 20.1 / 22.1 — the DERIVED route list (FTDD §16.4; A27, A35, A40). `tests/support/route_walk.py` walks every live
# route's endpoint to a fixpoint (same module, src.api/services/workers/utils, task bodies, helpers bound per call
# site) and records which primitive categories it reaches: GPU starts and outside paid calls.
# ════════════════════════════════════════════════════════════════════════════════════════════════════════════════

from tests.support import route_walk  # noqa: E402

#: Routes whose walk reaches a primitive but which are reviewed as NOT gated, each with its reason. Empty on this
#: tree: FTDD §16.2's three (steering enter-mode, the logit-lens GET's CPU path, circuit discovery) reach no
#: primitive any more (the enter-mode loads nothing; the logit lens is local-only for agents, A42; discovery reads).
REVIEWED_NOT_GATED: dict[tuple[str, str], str] = {}
WRITE_METHODS = ("POST", "PUT", "PATCH", "DELETE")


@pytest.fixture(scope="module")
def derived():
    walker = route_walk.Walker()
    reached = route_walk.walk_routes(_app(), walker)
    return {k for k, v in reached.items() if v}, walker


def _design_set():
    """The rows the GPU walk derives: every row but the Hub publishes (`P`) and 044's non-GPU import (`W`)."""
    return {("POST", path) for row, (path, _a) in DESIGN.items() if not str(row).startswith(("P", "W", "D"))}


def test_the_derived_list_matches_the_design(derived):
    """The walk derives exactly FTDD §16.2's rows (52, less row 48, retired by the ENH-015 train) plus 044's capture,
    row 53 (A27: never trimmed to pass)."""
    found, _ = derived
    design = _design_set()
    assert found == design, {"designed, not derived": sorted(design - found),
                             "derived, not designed": sorted(found - design)}
    assert len(found) == 64  # + ENH-019 070's steering acceptance (65) + 056's refit baseline (64) + 056's J-Lens WSP build (61), held-out capture (62) and candidate import (63) + 050's replication run (row 54) + ENH-016 B3's pass@k run (row 55) + 051-B's handoff export (row 56) + 053's consumer checks (row 57) + 054's calibrate (58) and swap-demo run (59) + 055's steering comparison (60) + Hub profiles' publish (P5)
    assert ("POST", "/api/v1/labeling/panel") in found
    assert ("POST", "/api/v1/extractions/{extraction_id}/label") not in found  # retired (Q-E3 (a))


def test_every_gpu_route_is_gated(derived):
    """Every route whose walk reaches a GPU start or an outside paid call carries `require_consumed_approval`."""
    from src.core.approval_gate import gated_routes

    found, _ = derived
    live = set(gated_routes(_app()))
    # OR2-044a-H1: a DEFERRED row (named with its FTASKS task) is not gated yet, and is admitted here only because it
    # refuses every agent before its handler — `test_deferred_rows_are_named_and_not_gated` and the backstop's sweep
    # (`BACKSTOP_UNREACHED`) hold that half.
    deferred = {(method_of(row), DESIGN[row][0]) for row in DEFERRED}
    assert deferred <= set(BACKSTOP_UNREACHED), sorted(deferred - set(BACKSTOP_UNREACHED))
    ungated = sorted(k for k in found if k not in live and k not in REVIEWED_NOT_GATED and k not in deferred)
    assert ungated == [], f"a route that starts GPU work or calls an outside service is not gated: {ungated}"


def test_hub_publishes_are_gated():
    """FTDD §16.2b: the four Hub publishes reach no primitive, so the walk cannot see them; pinned by name."""
    from src.core.approval_gate import gated_routes

    live = gated_routes(_app())
    for row in ("P1", "P2", "P3", "P4", "P5"):
        path, action = DESIGN[row]
        assert live.get(("POST", path)) == action, row


@pytest.mark.parametrize("task", sorted(route_walk.GPU_TASKS_WITHOUT_MARKER))
def test_every_unmarked_row_is_needed(task):
    """Each `GPU_TASKS_WITHOUT_MARKER` row is NEEDED: without it at least one designed route drops out."""
    from src.services.gpu_dispatch import gpu_job_spec

    unmarked = dict(route_walk.GPU_TASKS_WITHOUT_MARKER)
    reason = unmarked.pop(task)
    assert reason.strip() and "external API" not in reason, "an external API is never a reason (A35)"
    full = {k for k, v in route_walk.walk_routes(_app()).items() if v}
    cut = {k for k, v in route_walk.walk_routes(_app(), unmarked=unmarked).items() if v}
    assert full - cut, f"{task}'s row derives no route: remove it"
    import importlib

    for mod in ("src.workers.labeling_tasks",):
        obj = getattr(importlib.import_module(mod), task, None)
        if obj is not None:
            assert gpu_job_spec(obj) is None, f"{task} carries a marker: it does not belong in the table"


# Enqueue sites of a MARKED task that no route reaches, each with its reason (beat tasks, worker-internal chains).
ENQUEUES_NOT_FROM_A_ROUTE: dict[tuple[str, str], str] = {}


#: R1 review fix (OR1-045a0-3), 2026-11-16. Enqueue sites whose task expression does not resolve to a task, each
#: reviewed with its reason, keyed `(module, function, expression)`. Anything else that does not resolve is a RED in
#: both the walk and the scan: a dispatch through a subscript, a local variable or a call's result can no longer pass
#: unseen. Pinned by size, and every row must still be present (it cannot go stale).
_BINDER = ("a task binder: `task` is its parameter, and the walk resolves it at every CALL SITE (TASK_BINDERS), where "
           "the task is checked")
UNRESOLVED_ENQUEUES_REVIEWED: dict[tuple[str, str, str], str] = {
    ("src.services.gpu_dispatch", "dispatch_gpu_task", "task"): _BINDER,
    ("src.services.gpu_dispatch", "gpu_delay", "task"): _BINDER,
    ("src.services.gpu_dispatch", "delay", "task"): _BINDER + " (the closure `gpu_delay` returns)",
    ("src.api.v1.endpoints.jlens", "_queue_without_leaking_token", "task"): _BINDER,
    ("src.workers.gpu_job", "requeue", "task"): (
        "worker-internal GPU hand-off: republishes the task that is ALREADY RUNNING (its own request id) to another "
        "card's queue; it starts no new job and no route reaches it"),
}
UNRESOLVED_ENQUEUES_REVIEWED_SIZE = 5


def test_the_walk_resolves_every_enqueue(derived):
    """The walk FAILS CLOSED (OR1-045a0-3): every enqueue in a function it walked resolves to a task, or is reviewed.

    Control (W1, the reviewer's probe): in `POST /jlens/annotation-sweeps` dispatch a `@gpu_job` task through a dict
    lookup (`{"gpu": run_probe_monitor}["gpu"].delay(…)`) → red here and in `test_every_enqueue_site_is_reached`."""
    _, walker = derived
    bad = sorted(u for u in walker.unresolved if (u[0], u[1].split(".")[-1], u[3]) not in UNRESOLVED_ENQUEUES_REVIEWED)
    assert bad == [], f"an enqueue the walk cannot resolve to a task (resolve it, or review it): {bad}"


def test_the_unresolved_table_is_pinned(derived):
    _, walker = derived
    assert len(UNRESOLVED_ENQUEUES_REVIEWED) == UNRESOLVED_ENQUEUES_REVIEWED_SIZE, "the table grew: review each row"
    seen = {(m, fn, expr) for m, fn, _line, expr, task in route_walk.enqueue_sites(walker) if task is None}
    assert set(UNRESOLVED_ENQUEUES_REVIEWED) <= seen, sorted(set(UNRESOLVED_ENQUEUES_REVIEWED) - seen)
    for key, reason in UNRESOLVED_ENQUEUES_REVIEWED.items():
        assert reason.strip() and "external API" not in reason, key


# R2 review fix (OR2-045a0-1), 2026-11-16 (the reviewer's candidate test, folded in). The walk and the scan read
# src/api, src/services and src/workers; a `.delay`/`.apply_async` anywhere else in src/ (src/core, src/ml …) would be
# invisible to both, and neither resolves a dispatch BY NAME (`send_task`, `signature`, `.s`, `.si`). So: no enqueue
# outside the scanned packages, and every by-name dispatch is reviewed here with its reason (pinned; no stale rows).
_SRC = Path(__file__).resolve().parents[2] / "src"
_SCANNED = ("api/", "services/", "workers/", "mcp_server/")
_BY_NAME = frozenset({"send_task", "signature", "s", "si"})
BY_NAME_DISPATCHES_REVIEWED: dict[tuple[str, str, str], str] = {
    ("core/celery_app.py", "create_task_signature", "signature"): (
        "a by-name signature builder with no caller in src/ (a caller would have to be added, and reviewed, here)"),
    ("services/gpu_worker_queues.py", "publish_with_celery", "send_task"): (
        "worker-internal republish of a PARKED GPU job that was already dispatched once (its approval spent); like "
        "`gpu_job.requeue`, no route reaches it"),
}


def _dispatch_calls():
    import ast

    for path in sorted(_SRC.rglob("*.py")):
        rel = path.relative_to(_SRC).as_posix()
        tree = ast.parse(path.read_text())
        for fn in ast.walk(tree):
            if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            for call in ast.walk(fn):
                if (isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute)
                        and call.func.attr in route_walk.ENQUEUE_METHODS | _BY_NAME
                        and not (isinstance(call.func.value, ast.Name)
                                 and call.func.value.id in ("inspect", "_inspect"))):
                    yield rel, fn.name, call.func.attr, call.lineno


def test_no_enqueue_outside_the_scanned_packages():
    """Control: a `run_probe_monitor.delay(…)` inside a helper in `src/core/` → red (it survived round 2)."""
    bad = sorted({s for s in _dispatch_calls() if s[2] in route_walk.ENQUEUE_METHODS and not s[0].startswith(_SCANNED)})
    assert bad == [], f"an enqueue the walk and the scan never read (move it, or widen the scan): {bad}"


def test_no_by_name_dispatch_unreviewed():
    """Control: `celery_app.send_task("src.workers.probe_monitor_tasks.run_probe_monitor", …)` in a route → red."""
    sites = list(_dispatch_calls())
    bad = sorted({s for s in sites if s[2] in _BY_NAME and (s[0], s[1], s[2]) not in BY_NAME_DISPATCHES_REVIEWED})
    assert bad == [], f"a dispatch by task name neither scan can resolve (review it here): {bad}"
    seen = {(s[0], s[1], s[2]) for s in sites}
    assert set(BY_NAME_DISPATCHES_REVIEWED) <= seen, sorted(set(BY_NAME_DISPATCHES_REVIEWED) - seen)


def test_every_enqueue_site_is_reached(derived):
    """Every enqueue of a GPU-marked task in src/api, src/services and src/workers sits in a function the route walk
    reached, or is listed with its reason — so a dispatch the walk cannot see is a red, not a silent gap. A site whose
    task expression does not resolve to a task is a red too, unless reviewed (OR1-045a0-3: it used to be skipped)."""
    from src.services.gpu_dispatch import gpu_job_spec

    _, walker = derived
    unreached, unresolved, checked = [], [], 0
    for module, fn, line, expr, task in route_walk.enqueue_sites(walker):
        if task is None:
            if (module, fn, expr) not in UNRESOLVED_ENQUEUES_REVIEWED:
                unresolved.append(f"{module}.{fn}:{line} → {expr}")
            continue
        name = expr.split(".")[-1]
        if gpu_job_spec(task) is None and name not in walker.marked and name not in walker.unmarked:
            continue
        checked += 1
        if not any(m == module and q.split(".")[-1] == fn for m, q in walker.visited) \
                and (module, fn) not in ENQUEUES_NOT_FROM_A_ROUTE:
            unreached.append(f"{module}.{fn}:{line} → {expr}")
    assert checked >= 40, f"only {checked} enqueue sites seen: the scan is not looking where the enqueues are"
    assert unresolved == [], f"an enqueue whose task does not resolve (resolve it, or review it): {unresolved}"
    assert unreached == [], unreached


# ════════════════════════════════════════════════════════════════════════════════════════════════════════════════
# 22.1 — the DYNAMIC backstop (FTDD §16.4; A27, A40). Every derived GPU row (and 044's routes once they are on this
# branch) is CALLED with a valid body naming rows that exist in the test database (`tests/support/backstop_world.py`),
# with every primitive of both categories patched to record and raise (`tests/support/backstop.py`). Only the
# gate's own answer passes; the same body without the header must reach a primitive (the per-route positive
# control), so a body that cannot reach one is caught, never counted as a pass. Every other POST, PUT and PATCH
# route is sent its fixture with the agent header and must reach no primitive. Nothing is queued for real: no
# message reaches Redis, no process starts, no socket leaves the machine.
# ════════════════════════════════════════════════════════════════════════════════════════════════════════════════
from tests.support import backstop as _bs  # noqa: E402
from tests.support import backstop_world as _bw  # noqa: E402
from tests.support import sweep_refuses_early as _sre  # noqa: E402

#: The agent of the backstop (FR-13: any agent other than the MCP pod).
BACKSTOP_AGENT = {"X-MiStudio-Agent": "miassist"}
#: 044's five gated routes join here when 044 lands on this branch (NEEDS N-4): DESIGN gains their rows. P1 – P4 are
#: out of the positive control (V-6: an upload in the request reaches no primitive, and without the header it
#: would publish for real); `test_agent_publish_is_gated` pins them with the Hub spy.
#: OR2-044a-H1: a DEFERRED row has no gate to answer 202 yet; its refusal of every agent is the sweep's (below).
#: 044's two rows (FTASKS 4.4, 14.2) are out of the world's positive control as well: a capture's handler reaches its
#: dispatch only for a probe with recorded held-out evaluations (rows and files), and an import's only for a verdicted
#: miForge candidate against a ready bundle, which the backstop world does not build. Both halves of this file's proof
#: (the agent's 202 with nothing reached; the same request without the header reaching the dispatch, once) are made
#: on real rows through the live app by `test_wsp_capture_gate.py` and `test_wsp_import_gate.py`.
BACKSTOP_PROVEN_ELSEWHERE: dict = {
    53: "test_wsp_capture_gate.py (real evaluated probe; agent 202 and nothing dispatched; operator dispatches once)",
    "W1": "test_wsp_import_gate.py (agent 202 and nothing queued; operator and approved re-call queue once)",
    # ENH-016 056 FR-3: the handler reaches its dispatch only for a verdicted miForge candidate against a ready
    # jlens_layers bundle cut from a lens on disk, which the backstop world does not build.
    63: ("test_jlens_wsp_import_wiring.py (the MCP pod without an id 403 and nothing checked or queued; the operator "
         "checks once and queues ONE import with the body; the tool files, and its approved re-call calls once)"),
    "W2": ("test_wsp_experiment_routes.py (a verdicted experiment and a fake miForge: agent 202 and nothing fetched "
           "or queued; the operator and the approved re-call queue once)"),
}
# ENH-014 PW3a: the `D` rows (deletes and prunes) start no GPU work, so this sweep's positive control (the operator's
# call reaches a dispatch primitive) cannot hold for them; their gate is proven per row in test_pw3a_route_gates.py and
# by the per-route cases above (202, one pending row, nothing dispatched).
BACKSTOP_ROWS = [row for row in DESIGN
                 if not str(row).startswith(("P", "D")) and row not in DEFERRED and row not in BACKSTOP_PROVEN_ELSEWHERE]

#: Tasks an UNGATED route may enqueue for an agent: none is GPU work. For each, `test_dispatches_without_gpu_are_
#: not_gpu_work` requires no `__gpu_job__` marker AND a walk of its body that reaches no primitive of either
#: category. "An external API" is never a reason (A35).
DISPATCHES_WITHOUT_GPU: dict[str, str] = {
    "src.workers.dataset_tasks.tokenize_dataset_task": (
        "`POST /datasets/{id}/tokenize`: CPU tokenization in the worker (no model is loaded); its Hub read is "
        "anonymous for an agent (FR-18, `hub_auth` in the message)"),
    "src.workers.prune_checkpoints.prune_checkpoints": (
        "`POST /trainings/checkpoints/prune-all`: deletes checkpoint files under the retention policy; no device"),
    "src.workers.prune_checkpoints.prune_single_training_checkpoints": (
        "`POST /trainings/{id}/checkpoints/prune`: the same pruning for one training; no device"),
    "src.workers.nlp_analysis_tasks.analyze_single_feature_nlp": (
        "`POST /features/{id}/analyze-nlp`: CPU statistics over one feature's stored examples (row 49, the "
        "extraction-wide pass, is gated: its task body dispatches a GPU job)"),
    "sae.download": (
        "`POST /saes/download`: files from the Hub, anonymous for an agent (FR-18; 21.7's wire case); no device"),
    "steering.cleanup": (
        "`POST /steering/cleanup`: frees the steering worker's cached model (a release, not a start)"),
    "src.workers.feature_grouping_tasks.compute_feature_groups": (
        "`POST /extractions/{id}/feature-groups/compute`: CPU grouping of stored token lists"),
    "src.workers.dataset_tasks.delete_dataset_files": "`DELETE /datasets/{id}`: removes the dataset's files",
    "src.workers.training_tasks.delete_training_files": "`DELETE /trainings/{id}`: removes the training's files",
}

#: A worker process an ungated route starts for an agent, reviewed as not gated (FTDD §16.2), with its reason. The
#: walk cannot see it (`_spawn_steering_worker` is not `ensure_steering_worker`); the backstop does.
WORKER_SPAWNS_REVIEWED_NOT_GATED: dict[tuple[str, str], str] = {
    ("POST", "/api/v1/steering/enter-mode"): (
        "FTDD §16.2 reviews enter-mode as not gated: it starts the IDLE steering worker and loads no model; the "
        "worker loads one only for a steering task, which reaches it through the gated rows 30 – 32. Recorded as "
        "an operator question (OPERATOR item 10: refuse agents on enter-mode and exit-mode)"),
}

#: Ungated write routes whose handler the agent's fixture request cannot reach, each with its reason. The size is
#: pinned (it cannot grow silently), and each is checked to be unreached (it cannot go stale).
_OPERATOR_ONLY = "an operator-only dependency refuses every agent 403 before the handler ({})"
BACKSTOP_UNREACHED: dict[tuple[str, str], str] = {
    ("POST", "/api/v1/probe-monitors/datasets/purge/plan"): _OPERATOR_ONLY.format("purge_operator_only"),
    ("POST", "/api/v1/probe-monitors/datasets/purge"): _OPERATOR_ONLY.format("purge_operator_only"),
    ("POST", "/api/v1/probe-monitors/blend-reports/{report_id}/prune-rows"): _OPERATOR_ONLY.format(
        "purge_operator_only"),
    ("POST", "/api/v1/mcp/approvals/{request_id}/approve"): _OPERATOR_ONLY.format("approval_operator_only"),
    ("POST", "/api/v1/mcp/approvals/approve-batch"): _OPERATOR_ONLY.format("approval_operator_only"),
    ("POST", "/api/v1/mcp/approvals/{request_id}/deny"): _OPERATOR_ONLY.format("approval_operator_only"),
    ("PUT", "/api/v1/environment/{key}"): _OPERATOR_ONLY.format("environment_operator_only"),
    ("POST", "/api/v1/code-rules/{code_sha256}/revoke"): _OPERATOR_ONLY.format("code_rule_operator_only"),
    ("POST", "/api/v1/code-rules/{code_sha256}/approve"): _OPERATOR_ONLY.format("code_rule_operator_only"),
    ("DELETE", "/api/v1/environment/{key}"): _OPERATOR_ONLY.format("environment_operator_only"),
    ("DELETE", "/api/v1/probe-monitors/datasets/{dataset_id}"): _OPERATOR_ONLY.format("purge_operator_only"),
    # ENH-010 044-A (R2 review fix OR2-044a-H1, 2026-11-17): the WSP routes that serve scores or record an operator's
    # decision refuse every agent (`refuse_agent_callers`, FTDD §8). The capture and the import left this table with
    # `require_consumed_approval` (FTASKS 4.4, 14.2; 2026-11-19).
    ("POST", "/api/v1/wsp/score"): _OPERATOR_ONLY.format("operator_or_service_only"),
    ("POST", "/api/v1/wsp/sensitivity-marks"): _OPERATOR_ONLY.format("operator_or_service_only"),
    # ENH-014 PW3a FR-3a.13 (D7, Q-E4 (a)): keeping a spot-check's text longer, or undoing it, is the operator's.
    ("POST", "/api/v1/probe-monitors/spot-checks/{check_id}/pin"): _OPERATOR_ONLY.format("spot_check_pin_operator_only"),
    # (ENH-014 train review F1's two retired delete aliases, B 85 and B 114, left with their routes: ENH-015 train.)
    # ENH-015 FR-15, FR-16, FR-17: revoking a connected client and issuing a per-client key are the operator's.
    ("POST", "/api/v1/mcp/clients/keys"): _OPERATOR_ONLY.format("mcp_clients_operator_only"),
    ("POST", "/api/v1/mcp/clients/{client_id}/revoke"): _OPERATOR_ONLY.format("mcp_clients_operator_only"),
}
BACKSTOP_UNREACHED_SIZE = 16


def _fresh_steering_limit(monkeypatch) -> None:
    """A limiter no earlier test has spent. The steering endpoints rate-limit 5 calls a minute per client through
    one module-wide object, ahead of every primitive; a test file making more steering calls than that inside a
    minute (CI's faster shards do) otherwise answers 429 and a positive control reaches nothing."""
    from src.api.v1.endpoints import steering

    monkeypatch.setattr(steering, "_rate_limiter",
                        steering.RateLimiter(steering.RATE_LIMIT_REQUESTS, steering.RATE_LIMIT_WINDOW))


@pytest.fixture
async def backstop_env(async_session, monkeypatch, tmp_path):
    """The live app over a fixture world in the test database (its files under `tmp_path`), the network blocked,
    miServer's reads answered as a running miServer would, and every primitive recording and raising."""
    from src.core.config import settings

    app = _app()
    monkeypatch.setattr(settings, "data_dir", tmp_path)
    _bs.blocked_network(monkeypatch)
    world = await _bw.build_world(async_session, tmp_path, app)
    _bw.stub_siblings(monkeypatch, world)
    rec = _bs.install_primitives(monkeypatch)
    _fresh_steering_limit(monkeypatch)
    return app, world, rec


@pytest.mark.parametrize("row", BACKSTOP_ROWS, ids=str)
async def test_no_write_route_dispatches_for_an_agent(row, backstop_env):
    """Per gated route: with the agent header, the gate's own 202 (the handler never runs, no primitive is
    reached); without it, the SAME body reaches a primitive (the positive control: the fixture is live). A 422, a
    404 or any other answer to the agent fails (A40)."""
    from src.core.approval_gate import iter_routes

    app, world, rec = backstop_env
    path, action = DESIGN[row]
    route = {p: r for p, r in iter_routes(app) if "POST" in r.methods}[path]
    req = _bw.world_request(app, "POST", path, world)
    with _bs.HandlerProbe([route]) as probe:
        agent = await _bs.call(app, "POST", req["path"], query=req["query"], body=req["body"], headers=BACKSTOP_AGENT)
        assert agent.status_code == 202, (row, agent.status_code, agent.text[:400])
        assert agent.headers.get("X-MiStudio-Approval") == "pending" and agent.json()["action"] == action
        assert not probe.entered_route(route), f"row {row}: the handler ran for an agent"
        assert rec.reached == [] and rec.spawned == [], (row, rec.reached, rec.spawned)
        await _bs.call(app, "POST", req["path"], query=req["query"], body=req["body"])
        assert probe.entered_route(route), f"row {row}: the fixture never reached the handler"
    assert rec.reached, (f"row {row}: the positive control reached no primitive, so the agent's 202 above proves "
                         "nothing about this route (fix the fixture, never the expectation)")


@pytest.fixture
def spent_steering_limit():
    """The steering endpoints' module-wide limiter (5 a minute per client) spent by earlier steering calls, as CI's
    faster shard left it on 2026-11-17: row 32's positive control then met a 429 before any primitive."""
    from src.api.v1.endpoints import steering

    for client in ("127.0.0.1", "testclient", "unknown"):
        for _ in range(steering.RATE_LIMIT_REQUESTS):
            steering._rate_limiter.is_allowed(client)


async def test_a_spent_steering_limit_does_not_blind_the_backstop(spent_steering_limit, backstop_env):
    """The backstop's positive control must reach its primitive however many steering calls the tests before it
    made inside the last minute (CI run 43983730350, row 32)."""
    await test_no_write_route_dispatches_for_an_agent(32, backstop_env)


def _ungated_writes(app):
    from src.core.approval_gate import gated_routes, iter_routes

    gated = gated_routes(app)
    return [(m, p, r) for p, r in iter_routes(app) for m in sorted(r.methods)
            if m in ("POST", "PUT", "PATCH", "DELETE") and (m, p) not in gated]


def _violations(outcomes) -> list[str]:
    bad = []
    for o in outcomes:
        key = (o.method, o.path)
        tasks = [r.split(":", 1)[1] for r in o.reached if r.startswith(("Task.delay:", "Task.apply_async:"))]
        others = [r for r in o.reached if not r.startswith(("Task.delay:", "Task.apply_async:", "subprocess.Popen:"))]
        spawns = [r for r in o.reached if r.startswith("subprocess.Popen:")]
        if others or [t for t in tasks if t not in DISPATCHES_WITHOUT_GPU]:
            bad.append(f"{o.method} {o.path} reached {o.reached} for an agent ({o.status})")
        if spawns and key not in WORKER_SPAWNS_REVIEWED_NOT_GATED:
            bad.append(f"{o.method} {o.path} started a worker for an agent: {spawns}")
    return bad


async def test_no_other_write_route_dispatches_for_an_agent(backstop_env):
    """Every POST, PUT, PATCH and DELETE route that is not gated (DELETE too: stricter than FTDD §16.4,
    OVN-mcp-workbench-35), sent its fixture with the agent header, reaches no
    primitive (a non-GPU task listed in `DISPATCHES_WITHOUT_GPU` excepted); its handler runs unless it is listed in
    `BACKSTOP_UNREACHED` with its reason, and every listed route is in fact unreached."""
    app, world, rec = backstop_env
    routes = _ungated_writes(app)
    outcomes = await _bs.sweep(app, routes, lambda m, p: [_bw.world_request(app, m, p, world)], rec,
                               headers=BACKSTOP_AGENT)
    # The floor says the walker found the write routes at all. Integration (train W-ENH014): 179 ungated writes at the
    # merged head, below the old 180 because PW3a's and PW3b's route gates and D11 took routes OUT of this set (each is
    # swept by the gated-route tests instead); the floor follows the gates, not a lost walk. ENH-015 train: 168, nine
    # ungated writes fewer (ENH-014's retired routes, PW3 Q-E3 (a); the tenth, A 69, was gated).
    assert len(outcomes) == len(routes) >= 165, len(outcomes)
    assert _violations(outcomes) == []
    unreached = {(o.method, o.path): f"{o.status} {o.text[:120]}" for o in outcomes if not o.entered}
    assert set(unreached) == set(BACKSTOP_UNREACHED), {
        "unreached, not listed (fix the fixture)": {k: v for k, v in unreached.items() if k not in BACKSTOP_UNREACHED},
        "listed, but reached (remove the row)": sorted(set(BACKSTOP_UNREACHED) - set(unreached))}
    # R3 review fix (OR3-044a-L4), 2026-11-17: "unreached" for the LISTED reason: the agent got the 403 with the code the
    # row names, not a 422 on the fixture body or any other refusal (DEFERRED row 53 rests on this table).
    refused = {(o.method, o.path): (o.status, o.text) for o in outcomes if (o.method, o.path) in BACKSTOP_UNREACHED}
    wrong = {key: f"{status} {text[:160]}" for key, (status, text) in refused.items()
             if status != 403 or f'"{_listed_code(BACKSTOP_UNREACHED[key])}"' not in text}
    assert wrong == {}, wrong
    spawned = {(o.method, o.path) for o in outcomes if any(r.startswith("subprocess.Popen:") for r in o.reached)}
    assert spawned == set(WORKER_SPAWNS_REVIEWED_NOT_GATED), spawned
    # R1 review fix (OR1-045a0-3), 2026-11-16: a route whose handler runs but answers non-2xx to the fixture proves
    # only its EARLY refusal here; that it dispatches nothing rests on the static walk (which fails closed). Those
    # routes are listed and the list is pinned both ways, so a new route cannot hide among them.
    early = sorted((o.method, o.path) for o in outcomes if o.entered and not 200 <= o.status < 300)
    if os.environ.get("WRITE_SWEEP_REFUSES_EARLY") == "1":
        _sre.write(early)
    assert set(early) == _sre.SWEEP_REFUSES_EARLY, {
        "refuses early, not listed (fix the fixture, or list it)": sorted(set(early) - _sre.SWEEP_REFUSES_EARLY),
        "listed, but now answers 2xx (remove the row)": sorted(_sre.SWEEP_REFUSES_EARLY - set(early))}


def _listed_code(reason: str) -> str:
    """The refusal code a `BACKSTOP_UNREACHED` reason names: `…before the handler (<code>[; note])`."""
    import re

    found = re.search(r"\(([a-z][a-z_]+)[;)]", reason)
    assert found, f"no refusal code in {reason!r}"
    return found.group(1)


async def test_the_unreached_routes_enter_their_handler_without_the_agent_header(backstop_env):
    """OR3-044a-L4: the positive control of `BACKSTOP_UNREACHED`. The SAME fixture request, without the agent header,
    enters each listed handler, so the agent's refusal above is the dependency's and not a fixture the handler could
    never accept. Control: break the captures route's fixture body (a 422 for every caller) → red here."""
    app, world, rec = backstop_env
    routes = [(m, p, r) for m, p, r in _ungated_writes(app) if (m, p) in BACKSTOP_UNREACHED]
    assert {(m, p) for m, p, _ in routes} == set(BACKSTOP_UNREACHED)
    outcomes = await _bs.sweep(app, routes, lambda m, p: [_bw.world_request(app, m, p, world)], rec, headers={})
    not_entered = {(o.method, o.path): f"{o.status} {o.text[:160]}" for o in outcomes if not o.entered}
    assert len(outcomes) == len(BACKSTOP_UNREACHED) and not_entered == {}, not_entered


def test_routes_the_sweep_only_refuses_are_walked(derived):
    """OR1-045a0-3: every route in `SWEEP_REFUSES_EARLY` is an ungated live route, its endpoint was WALKED, and the
    walk reached no primitive from it, so the static half covers what the dynamic half cannot drive."""
    import inspect as _inspect

    from src.core.approval_gate import gated_routes, iter_routes

    found, walker = derived
    gated = gated_routes(_app())
    live = {(m, p): r for p, r in iter_routes(_app()) for m in r.methods}
    assert len(_sre.SWEEP_REFUSES_EARLY) == _sre.SIZE, "the list grew or shrank: regenerate it and review the change"
    for key in sorted(_sre.SWEEP_REFUSES_EARLY):
        assert key in live and key not in gated, key
        endpoint = _inspect.unwrap(live[key].endpoint)
        assert (_inspect.getmodule(endpoint).__name__, endpoint.__qualname__) in walker.visited, f"{key} never walked"
        assert key not in found, f"{key}: the walk reaches a primitive from a route the sweep cannot drive"


def test_the_backstop_tables_are_pinned():
    assert len(BACKSTOP_UNREACHED) == BACKSTOP_UNREACHED_SIZE, "BACKSTOP_UNREACHED grew: each row needs review"
    for table in (BACKSTOP_UNREACHED, DISPATCHES_WITHOUT_GPU, WORKER_SPAWNS_REVIEWED_NOT_GATED):
        for key, reason in table.items():
            assert reason.strip() and "external API" not in reason, key


@pytest.mark.parametrize("name", sorted(DISPATCHES_WITHOUT_GPU))
def test_dispatches_without_gpu_are_not_gpu_work(name):
    """A listed task carries no `__gpu_job__` marker and the walk of its body reaches no primitive of either
    category (A35: a non-GPU task, never "an external API")."""
    import src.workers  # noqa: F401 - registers every task
    from src.core.celery_app import celery_app
    from src.services.gpu_dispatch import gpu_job_spec

    route_walk.marked_tasks()  # imports every worker module, so the registry is complete
    task = celery_app.tasks[name]
    assert gpu_job_spec(task) is None, f"{name} carries a GPU marker: gate its route instead"
    walker = route_walk.Walker()
    assert walker.walk(task.run) == frozenset(), f"{name}'s body reaches a primitive"


async def test_the_backstop_catches_an_ungated_dispatch(backstop_env):
    """The sweep's own positive control: a fixture route with no dependency that queues a GPU task, a
    `ensure_model_loaded` call, and a gated one, swept as above — the first two are violations."""
    from fastapi import FastAPI

    from src.core.approval_gate import iter_routes, require_consumed_approval
    from src.services import gpu_dispatch
    from src.utils import miserver_utils
    from src.workers.probe_monitor_tasks import run_probe_monitor

    _, _, rec = backstop_env
    fixture = FastAPI()

    @fixture.post("/fixture/ungated")
    async def ungated():
        gpu_dispatch.gpu_delay(run_probe_monitor, "auto")(run_id="r")

    @fixture.post("/fixture/loads")
    async def loads():
        miserver_utils.ensure_model_loaded("http://127.0.0.1:9", "m")

    @fixture.post("/fixture/gated", dependencies=[require_consumed_approval("start_probe_training_run")])
    async def gated():
        gpu_dispatch.gpu_delay(run_probe_monitor, "auto")(run_id="r")

    from src.core.approval_gate import pending_approval_handler, PendingApproval

    fixture.add_exception_handler(PendingApproval, pending_approval_handler)
    routes = [(m, p, r) for p, r in iter_routes(fixture) for m in r.methods]
    blank = {"path": None, "query": {}, "body": None}
    outcomes = await _bs.sweep(fixture, routes, lambda m, p: [{**blank, "path": p}], rec, headers=BACKSTOP_AGENT)
    flagged = {line.split(" reached")[0] for line in _violations(outcomes)}
    assert flagged == {"POST /fixture/ungated", "POST /fixture/loads"}, _violations(outcomes)
