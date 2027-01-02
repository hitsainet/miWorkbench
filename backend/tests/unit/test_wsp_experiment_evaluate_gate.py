"""The experiment evaluation's D14 gate, in the ROUTE, on the live app (ENH-014 PW3a FR-3a.19; train W-ENH014c;
047a-wsp TD-4, TD-5).

`POST /wsp/experiments/{id}/evaluate` spends a use of every held-out set (P24), so an agent's call waits for the
operator. With a real experiment row, a fake miForge in miForge's wire shapes (`tests/support/wsp_forge.py`) and the
evaluation's dispatch recorded:

- an agent's call AND the MCP pod's (Q-C1 (a): every agent) file ONE pending `evaluate_wsp_experiment` request whose
  payload is the route's canonical payload, and dispatch nothing; the row still awaits its evaluation;
- the approved re-call dispatches once, moves the row to `evaluating` and spends the approval; a second use is 409;
- `EVALUATE_ARM`: miForge not configured, an unknown experiment, one not awaiting evaluation, or one with no candidate
  answer the handler's own 503, 404 or 409 to an agent and file NOTHING;
- the operator's call (no agent header) is unchanged: dispatched once, nothing filed (FR-3a.19 AC);
- the live route carries the gate with `EVERY_AGENT` and the arm (read from the app's own dependants).

Controls: record `0xcc/reviews/train_w-enh014c_2026-11-30.md` §6.
"""
from __future__ import annotations

from types import SimpleNamespace

import httpx
import pytest

from tests.support.wsp_forge import FakeForge, ready_bundle
from tests.support.wsp_world import seed_probe, sync_db  # noqa: F401 (fixture)

ROUTE = "/api/v1/wsp/experiments/{experiment_id}/evaluate"
AGENT = {"X-MiStudio-Agent": "agent:miassist"}
POD = {"X-MiStudio-Agent": "mcp"}


def _asgi():
    from src.main import app

    return httpx.ASGITransport(app=app, raise_app_exceptions=False)


async def _post(path, headers=None):
    async with httpx.AsyncClient(transport=_asgi(), base_url="http://t") as client:
        return await client.post(path, headers=headers or {})


async def _approvals():
    from sqlalchemy import select

    from src.core.database import AsyncSessionLocal
    from src.models.agent_approval import AgentApprovalRequest

    async with AsyncSessionLocal() as fresh:
        return (await fresh.execute(select(AgentApprovalRequest))).scalars().all()


@pytest.fixture
def forge(monkeypatch):
    return FakeForge().install(monkeypatch)


@pytest.fixture
def sent(monkeypatch):
    from src.workers import wsp_tasks

    out = []
    monkeypatch.setattr(wsp_tasks.evaluate_wsp_experiment, "apply_async",
                        lambda kwargs=None, task_id=None, **_: out.append(kwargs) or SimpleNamespace(id=task_id))
    return out


@pytest.fixture
def waiting(sync_db):
    """An experiment started in miForge whose candidate has no verdict (`awaiting_evaluation`)."""
    from src.models.wsp import WspExperiment

    world = seed_probe(sync_db)
    bundle = ready_bundle(sync_db, world)
    row = WspExperiment(probe_id=world.probe_id, bundle_id=bundle.id, kind="repair", status="awaiting_evaluation",
                        origin="miforge", miforge_run_id="wsr_v", run={"candidate_id": "wspc_000000000001"})
    sync_db.add(row)
    sync_db.commit()
    return row


def _status(sync_db, row) -> str:
    sync_db.expire_all()
    return sync_db.get(type(row), row.id).status


@pytest.mark.asyncio
@pytest.mark.parametrize("headers", [AGENT, POD], ids=["agent", "mcp-pod"])
async def test_an_agents_evaluation_files_one_approval_and_dispatches_nothing(async_session, sync_db, forge, sent,
                                                                              waiting, headers):
    response = await _post(f"/api/v1/wsp/experiments/{waiting.id}/evaluate", headers)
    assert response.status_code == 202 and response.headers["X-MiStudio-Approval"] == "pending", response.text
    body = response.json()
    assert (body["status"], body["action"]) == ("pending_approval", "evaluate_wsp_experiment")
    (row,) = await _approvals()
    assert (row.tool_name, row.status) == ("evaluate_wsp_experiment", "pending")
    assert row.payload == {"_method": "POST", "_route": ROUTE, "experiment_id": waiting.id}
    assert sent == [] and _status(sync_db, waiting) == "awaiting_evaluation"
    assert forge.requests == []


@pytest.mark.asyncio
async def test_the_approved_recall_dispatches_once_and_spends_it(async_session, sync_db, forge, sent, waiting):
    from src.core.approval_payload import APPROVAL_REQUEST_HEADER

    path = f"/api/v1/wsp/experiments/{waiting.id}/evaluate"
    filed = await _post(path, POD)
    rid = filed.json()["approval_request_id"]
    async with httpx.AsyncClient(transport=_asgi(), base_url="http://t") as operator:
        assert (await operator.post(f"/api/v1/mcp/approvals/{rid}/approve")).status_code == 200
    first = await _post(path, {**POD, APPROVAL_REQUEST_HEADER: rid})
    assert first.status_code == 202 and first.json()["status"] == "evaluating", first.text
    assert sent == [{"experiment_id": waiting.id}]
    (row,) = await _approvals()
    assert row.status == "consumed"
    # The row now reads `evaluating`, so the arm is unarmed: an id on an unarmed call is refused before the handler
    # (`approval_not_applicable`), and nothing runs again.
    second = await _post(path, {**POD, APPROVAL_REQUEST_HEADER: rid})
    assert second.status_code == 422 and second.json()["detail"]["code"] == "approval_not_applicable", second.text
    assert second.json()["detail"]["approval_closed"] is False  # spent already: nothing to close (item 7)
    assert (await _approvals())[0].status == "consumed"
    assert len(sent) == 1


@pytest.mark.asyncio
async def test_miforge_not_configured_answers_unavailable_and_files_nothing(async_session, sync_db, sent, waiting,
                                                                            monkeypatch):
    from src.core.config import settings

    monkeypatch.setattr(settings, "miforge_api_url", "")
    response = await _post(f"/api/v1/wsp/experiments/{waiting.id}/evaluate", POD)
    assert response.status_code == 503 and response.json()["detail"]["unavailable"] == "miforge", response.text
    assert await _approvals() == [] and sent == []


@pytest.mark.asyncio
@pytest.mark.parametrize("change,status,code", [
    ({"id": "wsx_000000000000"}, 404, "experiment_not_found"),
    ({"status": "verdicted"}, 409, "experiment_not_awaiting_evaluation"),
    ({"run": {"candidate_id": None}}, 409, "experiment_not_awaiting_evaluation"),
])
async def test_a_call_that_cannot_run_is_refused_by_the_handler_and_files_nothing(async_session, sync_db, forge, sent,
                                                                                  waiting, change, status, code):
    target = change.get("id", waiting.id)
    for key, value in change.items():
        if key != "id":
            setattr(waiting, key, value)
    sync_db.commit()
    response = await _post(f"/api/v1/wsp/experiments/{target}/evaluate", AGENT)
    assert response.status_code == status and response.json()["detail"]["code"] == code, response.text
    assert await _approvals() == [] and sent == []


@pytest.mark.asyncio
async def test_the_operators_evaluation_is_unchanged(async_session, sync_db, forge, sent, waiting):
    response = await _post(f"/api/v1/wsp/experiments/{waiting.id}/evaluate")
    assert response.status_code == 202 and response.json()["status"] == "evaluating", response.text
    assert sent == [{"experiment_id": waiting.id}] and await _approvals() == []


def test_the_live_route_gates_every_agent_with_the_arm():
    from src.api.v1.endpoints.wsp_experiments import EVALUATE_ARM
    from src.core.approval_gate import EVERY_AGENT, _flat_dependencies, iter_routes
    from src.main import app

    found = [dep.call for path, route in iter_routes(app) if path == ROUTE and "POST" in route.methods
             for dep in _flat_dependencies(route.dependant) if getattr(dep.call, "is_require_consumed_approval", False)]
    assert len(found) == 1, found
    (gate,) = found
    assert (gate.approval_action, gate.exempt_agents, gate.arm) == ("evaluate_wsp_experiment", EVERY_AGENT,
                                                                    EVALUATE_ARM)


def test_the_action_is_route_filed_and_caller_executed():
    from src.api.v1.endpoints.mcp_approvals import APPROVABLE_TOOLS, REST_GATED_ACTIONS, WSP_ACTIONS, Execution

    assert "evaluate_wsp_experiment" in REST_GATED_ACTIONS and "evaluate_wsp_experiment" not in WSP_ACTIONS
    assert APPROVABLE_TOOLS["evaluate_wsp_experiment"][0] is Execution.CALLER


@pytest.mark.asyncio
@pytest.mark.parametrize("headers", [AGENT, POD], ids=["agent", "mcp-pod"])
async def test_a_row_that_becomes_evaluable_after_the_arm_is_not_evaluated_without_the_operator(
        async_session, sync_db, forge, sent, waiting, monkeypatch, headers):
    """Train W-ENH014c review, finding C1: `EVALUATE_ARM` reads the row BEFORE the handler locks it. A row that moves
    to `awaiting_evaluation` in between (a read refreshing a miForge run, an evaluation task failing) left the gate
    unarmed for a call the handler then ran: an agent's evaluation, spending a use of every held-out set, with no
    approval. The handler now refuses an agent's unarmed call that has become runnable; the next call files."""
    from src.models.wsp import WspExperiment
    from src.services import wsp_experiments as wx

    waiting.status = "evaluating"
    sync_db.commit()
    real = wx.request_evaluation

    def moved_in_between(db, experiment_id, **kwargs):
        db.query(WspExperiment).filter(WspExperiment.id == experiment_id).update({"status": "awaiting_evaluation"})
        db.commit()
        return real(db, experiment_id, **kwargs)

    monkeypatch.setattr(wx, "request_evaluation", moved_in_between)
    path = f"/api/v1/wsp/experiments/{waiting.id}/evaluate"
    response = await _post(path, headers)
    assert response.status_code == 409, response.text
    assert response.json()["detail"]["code"] == "experiment_not_awaiting_evaluation", response.text
    assert sent == [] and await _approvals() == [] and _status(sync_db, waiting) == "awaiting_evaluation"
    monkeypatch.setattr(wx, "request_evaluation", real)
    again = await _post(path, headers)
    assert again.status_code == 202 and again.json()["status"] == "pending_approval", again.text
    assert sent == [] and len(await _approvals()) == 1


@pytest.mark.asyncio
async def test_the_operators_call_is_not_refused_when_the_row_moved(async_session, sync_db, forge, sent, waiting,
                                                                      monkeypatch):
    """The re-check above is an agent's only: the operator's call (no agent header) passes no arm and runs."""
    from src.models.wsp import WspExperiment
    from src.services import wsp_experiments as wx

    waiting.status = "evaluating"
    sync_db.commit()
    real = wx.request_evaluation

    def moved_in_between(db, experiment_id, **kwargs):
        db.query(WspExperiment).filter(WspExperiment.id == experiment_id).update({"status": "awaiting_evaluation"})
        db.commit()
        return real(db, experiment_id, **kwargs)

    monkeypatch.setattr(wx, "request_evaluation", moved_in_between)
    response = await _post(f"/api/v1/wsp/experiments/{waiting.id}/evaluate")
    assert response.status_code == 202 and response.json()["status"] == "evaluating", response.text
    assert sent == [{"experiment_id": waiting.id}] and await _approvals() == []


# ── ENH-015 helper A, item 3: the arm's database read is off the event loop ────────────────────────────────────────


@pytest.mark.asyncio
async def test_the_arms_database_read_does_not_block_the_event_loop(async_session, sync_db, forge, sent, waiting,
                                                                    monkeypatch):
    """`EVALUATE_ARM` reads the experiment row with a SYNC session (train W-ENH014c review debt 1). The gate runs it in
    the thread pool (`approval_gate.decide`), so a slow read never stalls the loop: a heartbeat coroutine keeps ticking
    while the arm reads. With the arm called on the loop, the heartbeat stops for the whole read.

    Control (record): `decide` calls a sync arm directly on the loop → red (the heartbeat's longest gap is the read)."""
    import asyncio
    import threading
    import time

    from src.api.v1.endpoints import wsp_experiments as route

    real = route._session
    reads = []
    loop_thread = threading.get_ident()

    def slow_session():
        reads.append(threading.get_ident())
        time.sleep(0.6)  # the read, made slow
        return real()

    monkeypatch.setattr(route, "_session", slow_session)
    ticks: list[float] = []
    stop = asyncio.Event()

    async def heartbeat():
        while not stop.is_set():
            ticks.append(time.monotonic())
            await asyncio.sleep(0.01)

    beat = asyncio.create_task(heartbeat())
    await asyncio.sleep(0.03)
    response = await _post(f"/api/v1/wsp/experiments/{waiting.id}/evaluate", AGENT)
    stop.set()
    await beat
    assert response.status_code == 202 and response.json()["status"] == "pending_approval", response.text
    assert len(reads) == 1 and reads[0] != loop_thread, "the arm's read ran once, off the loop's thread"
    longest = max(b - a for a, b in zip(ticks, ticks[1:]))
    assert longest < 0.3, f"the event loop stalled {longest:.2f} s while the arm read the row"


# ── ENH-015 helper A, item 7: an approved id the arm no longer gates is closed, only when it is this call's ────────


async def _approved_for(path: str) -> str:
    """File (as the MCP pod) and approve (as the operator) the evaluation at `path`; the approval's id."""
    filed = await _post(path, POD)
    assert filed.status_code == 202, filed.text
    rid = filed.json()["approval_request_id"]
    async with httpx.AsyncClient(transport=_asgi(), base_url="http://t") as operator:
        assert (await operator.post(f"/api/v1/mcp/approvals/{rid}/approve")).status_code == 200
    return rid


async def _approval(rid: str):
    return next(row for row in await _approvals() if row.id == rid)


@pytest.mark.asyncio
async def test_an_approved_id_for_this_call_is_closed_when_the_arm_no_longer_gates_it(async_session, sync_db, forge,
                                                                                     sent, waiting):
    """Train W-ENH014c review debt 3: an approved evaluation re-sent after its experiment moved on was refused 422 and
    stayed `approved`, spendable when the experiment awaited an evaluation again, on an approval the operator gave for
    another moment. Now the refused call closes it (`failed`, reason `approval_not_applicable`), still answering 422;
    when the experiment awaits again, the old id is refused 409 and nothing runs.

    Control (record): drop the close (`_close_inapplicable` returns False at once) → red."""
    from src.core.approval_payload import APPROVAL_REQUEST_HEADER

    path = f"/api/v1/wsp/experiments/{waiting.id}/evaluate"
    rid = await _approved_for(path)
    waiting.status = "evaluating"  # moved on (another evaluation started) before the re-call
    sync_db.commit()
    refused = await _post(path, {**POD, APPROVAL_REQUEST_HEADER: rid})
    assert refused.status_code == 422, refused.text
    assert refused.json()["detail"] == {"code": "approval_not_applicable", "action": "evaluate_wsp_experiment",
                                        "approval_closed": True}
    row = await _approval(rid)
    assert row.status == "failed" and row.reason.startswith("approval_not_applicable") and row.consumed_at is not None
    waiting.status = "awaiting_evaluation"  # evaluable again: the old approval must not run it
    sync_db.commit()
    again = await _post(path, {**POD, APPROVAL_REQUEST_HEADER: rid})
    assert again.status_code == 409 and again.json()["detail"]["status"] == "failed", again.text
    assert sent == [] and _status(sync_db, waiting) == "awaiting_evaluation"


@pytest.mark.asyncio
@pytest.mark.parametrize("which", ["another_payload", "another_action", "not_approved", "unknown"])
async def test_an_id_that_is_not_this_calls_approval_is_left_as_it_was(async_session, sync_db, forge, sent, waiting,
                                                                       which):
    """No griefing: sending someone else's approval id on an unarmed call never closes it. An approval for another
    experiment (another payload), for another action with this payload, or one still pending stays as it was; an
    unknown id changes nothing. The call answers 422 `approval_not_applicable` with `approval_closed: false`.

    Controls (record): the payload, action or status condition of `_close_inapplicable` dropped → red."""
    from sqlalchemy import update

    from src.core.approval_payload import APPROVAL_REQUEST_HEADER
    from src.core.database import AsyncSessionLocal
    from src.models.agent_approval import AgentApprovalRequest
    from src.models.wsp import WspExperiment

    other = WspExperiment(probe_id=waiting.probe_id, bundle_id=waiting.bundle_id, kind="repair",
                          status="awaiting_evaluation", origin="miforge", miforge_run_id="wsr_w",
                          run={"candidate_id": "wspc_000000000002"})
    sync_db.add(other)
    sync_db.commit()
    path = f"/api/v1/wsp/experiments/{waiting.id}/evaluate"
    if which == "another_payload":
        rid = await _approved_for(f"/api/v1/wsp/experiments/{other.id}/evaluate")
        expected = "approved"
    elif which == "unknown":
        rid, expected = "00000000-0000-0000-0000-000000000000", None
    else:
        rid = await _approved_for(path)
        values = {"tool_name": "retry_task"} if which == "another_action" else {"status": "pending"}
        expected = "approved" if which == "another_action" else "pending"
        async with AsyncSessionLocal() as fresh:
            await fresh.execute(update(AgentApprovalRequest).where(AgentApprovalRequest.id == rid).values(**values))
            await fresh.commit()
    waiting.status = "evaluating"
    sync_db.commit()
    before = {row.id: (row.status, row.reason, row.consumed_at) for row in await _approvals()}
    refused = await _post(path, {**POD, APPROVAL_REQUEST_HEADER: rid})
    assert refused.status_code == 422, refused.text
    assert refused.json()["detail"] == {"code": "approval_not_applicable", "action": "evaluate_wsp_experiment",
                                        "approval_closed": False}
    after = {row.id: (row.status, row.reason, row.consumed_at) for row in await _approvals()}
    assert after == before
    if expected is not None:
        assert after[rid][0] == expected
    assert sent == []


# ── re-evaluation of a verdict that never reached the scorer (2026-12-22, wsx_338d9f92f780) ─────────────────────────
UNANSWERED = {"verdict_id": "wsv_1", "value": "unmeasured", "reasons": ["scorer_unreachable"],
              "scorer": {"call_id": ""}, "per_set": []}


def _verdicted(sync_db, row, verdict, status="verdicted"):
    row.status, row.verdict, row.verdict_id = status, verdict, verdict.get("verdict_id")
    sync_db.commit()


@pytest.mark.parametrize("status,verdict,expected", [
    ("awaiting_evaluation", None, True),
    ("verdicted", UNANSWERED, True),
    ("verdicted", {**UNANSWERED, "scorer": {}}, True),
    ("verdicted", {k: v for k, v in UNANSWERED.items() if k != "scorer"}, True),
    ("verdicted", {**UNANSWERED, "scorer": {"call_id": "call_1"}}, False),
    ("verdicted", {**UNANSWERED, "value": "fail"}, False),
    ("verdicted", None, False),
    ("imported", UNANSWERED, False),
    ("evaluating", UNANSWERED, False),
])
def test_the_evaluable_rule(status, verdict, expected):
    from src.services.wsp_experiments import evaluable

    assert evaluable(status, {"candidate_id": "wspc_1"}, verdict) is expected
    assert evaluable(status, {"candidate_id": None}, verdict) is False


@pytest.mark.parametrize("verdict,expected", [
    (UNANSWERED, True),
    ({**UNANSWERED, "scorer": {"call_id": "call_1"}}, False),
    ({**UNANSWERED, "value": "pass"}, False),
])
def test_the_arm_reads_the_verdict(sync_db, forge, waiting, verdict, expected):
    from src.api.v1.endpoints.wsp_experiments import EVALUATE_ARM

    _verdicted(sync_db, waiting, verdict)
    parsed = SimpleNamespace(path={"experiment_id": waiting.id}, query={}, body={})
    assert EVALUATE_ARM(parsed) is expected


def test_request_evaluation_accepts_an_unanswered_unmeasured_verdict(sync_db, forge, sent, waiting):
    from src.services import wsp_experiments as wx

    _verdicted(sync_db, waiting, UNANSWERED)
    row = wx.request_evaluation(sync_db, waiting.id)
    assert row.status == "evaluating" and sent == [{"experiment_id": waiting.id}]


@pytest.mark.parametrize("verdict,status", [
    ({**UNANSWERED, "scorer": {"call_id": "call_1"}}, "verdicted"),
    ({**UNANSWERED, "value": "fail"}, "verdicted"),
    (UNANSWERED, "imported"),
])
def test_request_evaluation_refuses_an_answered_or_measured_or_imported_row(sync_db, forge, sent, waiting, verdict,
                                                                            status):
    from src.services import wsp_experiments as wx

    _verdicted(sync_db, waiting, verdict, status)
    with pytest.raises(wx.ExperimentRefused) as refused:
        wx.request_evaluation(sync_db, waiting.id)
    assert refused.value.code == "experiment_not_awaiting_evaluation"
    assert "never re-scored" in str(refused.value.body())
    assert sent == []


@pytest.mark.asyncio
async def test_an_agents_re_evaluation_of_an_unanswered_verdict_files_one_approval(async_session, sync_db, forge, sent,
                                                                                   waiting):
    _verdicted(sync_db, waiting, UNANSWERED)
    response = await _post(f"/api/v1/wsp/experiments/{waiting.id}/evaluate", AGENT)
    assert response.status_code == 202 and response.json()["action"] == "evaluate_wsp_experiment", response.text
    (row,) = await _approvals()
    assert row.payload == {"_method": "POST", "_route": ROUTE, "experiment_id": waiting.id}
    assert sent == [] and _status(sync_db, waiting) == "verdicted"


@pytest.mark.asyncio
async def test_an_answered_verdict_is_refused_and_files_nothing(async_session, sync_db, forge, sent, waiting):
    _verdicted(sync_db, waiting, {**UNANSWERED, "scorer": {"call_id": "call_1"}})
    response = await _post(f"/api/v1/wsp/experiments/{waiting.id}/evaluate", AGENT)
    assert response.status_code == 409, response.text
    assert await _approvals() == [] and sent == []


@pytest.mark.asyncio
async def test_the_operators_re_evaluation_dispatches(async_session, sync_db, forge, sent, waiting):
    _verdicted(sync_db, waiting, UNANSWERED)
    response = await _post(f"/api/v1/wsp/experiments/{waiting.id}/evaluate")
    assert response.status_code == 202 and response.json()["status"] == "evaluating", response.text
    assert sent == [{"experiment_id": waiting.id}]


def test_the_re_evaluation_replaces_the_unanswered_verdict(sync_db, forge, sent, waiting):
    from src.services import wsp_experiments as wx
    from tests.support.wsp_forge import forge_client, verdict_doc

    _verdicted(sync_db, waiting, UNANSWERED)
    wx.request_evaluation(sync_db, waiting.id)
    forge.evaluate_verdict = verdict_doc("wsv_new", uses=1)
    with forge_client() as client:
        wx.evaluate(sync_db, client, waiting.id)
    sync_db.expire_all()
    row = sync_db.get(type(waiting), waiting.id)
    assert (row.status, row.verdict_id, row.verdict["verdict_id"]) == ("verdicted", "wsv_new", "wsv_new")
    assert wx.evaluable(row.status, row.run, row.verdict) is False
