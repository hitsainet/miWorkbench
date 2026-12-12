"""050 P4 task 4.5 (FR-050.7; ENH016-W-GATE-ROUTE, the operator's decision of 2026-12-09, option (c+)): an agent's
J-lens gate record waits for the operator.

* `POST /api/v1/jlens/gate` is the operator's: every agent, the MCP pod included, is refused 403
  `jlens_gate_record_needs_approval` with a `next` naming `record_jlens_gate`, and nothing is queued.
* `POST /api/v1/jlens/gate-requests` gates every agent (`record_jlens_gate`, `EVERY_AGENT`): the first call files ONE
  pending approval and queues nothing; a request the gate could not be bound to is refused BEFORE anything is filed;
  the approved re-call queues the record once, naming the agent and the approval it spent.
* `record_jlens_gate` (the live MCP registry) posts to `/jlens/gate-requests` and relays the pending answer.
* The answers contract accepts exactly ONE route leaving its typed section under v1 (`MOVED_UNDER_V1`): the operator's
  gate route. A planted contract one revision back, with that route still typed, is written as revision + 1; any other
  route making the same move is still refused.

Wiring controls (050 controls file, P4 4.5): the agent refusal removed; the gate dependency removed from the request
route; the classifier row removed.
"""
from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

import httpx
import pytest

from tests.unit.test_jlens_gate_record import _body, _model, registry  # noqa: F401 (fixture)
from tests.support.jlens_gate_fixtures import make_artifact

AGENT = {"X-MiStudio-Agent": "claude-desktop"}
POD = {"X-MiStudio-Agent": "mcp"}
REQUESTS = "/api/v1/jlens/gate-requests"


def _asgi():
    from src.main import app

    return httpx.ASGITransport(app=app, raise_app_exceptions=False)


async def _post(path, body, headers=None):
    from src.workers.jlens_band_tasks import record_gate_task

    with patch.object(record_gate_task, "delay", return_value=MagicMock(id="t1")) as delay:
        async with httpx.AsyncClient(transport=_asgi(), base_url="http://t") as client:
            response = await client.post(path, json=body, headers=headers or {})
    return response, delay


async def _approvals():
    from sqlalchemy import select

    from src.core.database import AsyncSessionLocal
    from src.models.agent_approval import AgentApprovalRequest

    async with AsyncSessionLocal() as fresh:
        return (await fresh.execute(select(AgentApprovalRequest))).scalars().all()


# ── the operator's route refuses every agent ─────────────────────────────────────────────────────────────────────


@pytest.mark.asyncio
@pytest.mark.parametrize("headers", [AGENT, POD], ids=["agent", "mcp-pod"])
async def test_the_operators_route_refuses_every_agent_and_queues_nothing(async_session, registry, headers):
    make_artifact(registry, "org/refuse")
    model_id = await _model(async_session, "org/refuse")
    response, delay = await _post("/api/v1/jlens/gate", _body(model_id), headers)
    assert response.status_code == 403, response.text
    detail = response.json()["detail"]
    assert detail["code"] == "jlens_gate_record_needs_approval"
    assert [n["tool"] for n in detail["next"]] == ["record_jlens_gate"]
    assert detail["next"][0]["arguments"]["model_id"] == model_id
    assert delay.call_count == 0
    assert await _approvals() == []


@pytest.mark.asyncio
async def test_the_operators_route_still_records_the_operator(async_session, registry):
    make_artifact(registry, "org/operator")
    model_id = await _model(async_session, "org/operator")
    response, delay = await _post("/api/v1/jlens/gate", _body(model_id))
    assert response.status_code == 202, response.text
    assert delay.call_count == 1
    assert (delay.call_args.kwargs["decided_by"], delay.call_args.kwargs["approval_id"]) == ("operator", None)


# ── the request route gates every agent ──────────────────────────────────────────────────────────────────────────


@pytest.mark.asyncio
@pytest.mark.parametrize("headers", [AGENT, POD], ids=["agent", "mcp-pod"])
async def test_an_agents_request_files_one_approval_and_queues_nothing(async_session, registry, headers):
    make_artifact(registry, "org/file")
    model_id = await _model(async_session, "org/file")
    response, delay = await _post(REQUESTS, _body(model_id), headers)
    assert response.status_code == 202 and response.headers["X-MiStudio-Approval"] == "pending", response.text
    body = response.json()
    assert (body["status"], body["action"]) == ("pending_approval", "record_jlens_gate")
    (row,) = await _approvals()
    assert (row.tool_name, row.status) == ("record_jlens_gate", "pending")
    assert row.payload["model_id"] == model_id and row.payload["rationale"] == "the finding"
    assert delay.call_count == 0


@pytest.mark.asyncio
async def test_an_unbindable_request_is_refused_before_anything_is_filed(async_session, registry):
    make_artifact(registry, "org/unbound", band_report=False)
    model_id = await _model(async_session, "org/unbound")  # a lens with no band report to weigh
    response, delay = await _post(REQUESTS, _body(model_id, claim=True), POD)
    assert response.status_code in (404, 409), response.text
    assert delay.call_count == 0
    assert await _approvals() == []


@pytest.mark.asyncio
async def test_the_approved_recall_queues_once_naming_the_agent_and_the_approval(async_session, registry):
    from src.core.approval_payload import APPROVAL_REQUEST_HEADER

    make_artifact(registry, "org/approved")
    model_id = await _model(async_session, "org/approved")
    filed, _ = await _post(REQUESTS, _body(model_id), POD)
    rid = filed.json()["approval_request_id"]
    async with httpx.AsyncClient(transport=_asgi(), base_url="http://t") as operator:
        assert (await operator.post(f"/api/v1/mcp/approvals/{rid}/approve")).status_code == 200
    response, delay = await _post(REQUESTS, _body(model_id), {**POD, APPROVAL_REQUEST_HEADER: rid})
    assert response.status_code == 202, response.text
    assert delay.call_count == 1
    kwargs = delay.call_args.kwargs
    assert (kwargs["decided_by"], kwargs["approval_id"], kwargs["model_id"]) == ("agent:mcp", rid, model_id)
    (row,) = await _approvals()
    assert row.status == "consumed"


def test_the_live_request_route_gates_every_agent():
    from src.core.approval_gate import EVERY_AGENT, _flat_dependencies, iter_routes
    from src.main import app

    found = [dep.call for path, route in iter_routes(app) if path == REQUESTS and "POST" in route.methods
             for dep in _flat_dependencies(route.dependant) if getattr(dep.call, "is_require_consumed_approval", False)]
    assert len(found) == 1, found
    assert (found[0].approval_action, found[0].exempt_agents) == ("record_jlens_gate", EVERY_AGENT)


def test_the_action_is_route_filed_and_caller_executed():
    from src.api.v1.endpoints.mcp_approvals import APPROVABLE_TOOLS, REST_GATED_ACTIONS, Execution

    assert "record_jlens_gate" in REST_GATED_ACTIONS
    assert APPROVABLE_TOOLS["record_jlens_gate"][0] is Execution.CALLER


# ── the tool ─────────────────────────────────────────────────────────────────────────────────────────────────────


def test_the_tool_is_on_the_deployed_server(monkeypatch):
    from tests.support.live_registry import deployed_tools

    assert "record_jlens_gate" in deployed_tools(monkeypatch)


def test_the_live_tool_posts_to_the_request_route_once_and_relays_the_pending(monkeypatch):
    from src.core.approval_payload import APPROVAL_REQUEST_HEADER
    from tests.support import result_language_drive as drive

    from src.core.approval_gate import PendingApproval, pending_approval_body

    pending = pending_approval_body(PendingApproval("ar_1", "record_jlens_gate",
                                                    {"_method": "POST", "_route": "/api/v1/jlens/gate-requests"}))
    args = {"model_id": "m1", "claim_set_replicated": False, "rationale": "why"}
    with drive.routed(monkeypatch) as router:
        router.on("POST", r"/api/v1/jlens/gate-requests$", status=202, body=pending)
        mcp = drive.build("read,jlens")
        first = drive.call(mcp, "record_jlens_gate", args)
        again = drive.call(mcp, "record_jlens_gate", {**args, "approval_request_id": "ar_1"})
    assert not first.is_error, first.content
    sent = router.calls("POST", r"/jlens/")
    assert [r.url.path for r in sent] == ["/api/v1/jlens/gate-requests"] * 2
    assert router.body(sent[0]) == {"model_id": "m1", "claim_set_replicated": False, "larger_scale_indicated": False,
                                    "rationale": "why", "replication_report_id": None}
    assert APPROVAL_REQUEST_HEADER.lower() not in {k.lower() for k in sent[0].headers}
    assert sent[1].headers[APPROVAL_REQUEST_HEADER] == "ar_1"
    assert first.structured_content["approval_request_id"] == "ar_1"
    assert first.structured_content["approval"]["decide_in"] == "miworkbench"
    assert not again.is_error, again.content


# ── the answers contract: exactly one accepted move ──────────────────────────────────────────────────────────────


def test_exactly_one_route_may_leave_the_typed_section_under_v1():
    from src.api import contract_tools

    assert contract_tools.MOVED_UNDER_V1 == {"not_covered.POST /api/v1/jlens/gate"}


def _planted(tmp_path, key: str) -> tuple:
    """A contract file one revision back: the committed body with `key` still in `responses` (a 202 task answer)."""
    from src.api import answers_contract as ac
    from src.api.contract_tools import render

    committed = ac.body_of(json.loads(ac.DEFAULT_PATH.read_text(encoding="utf-8")))
    old = json.loads(json.dumps(committed))
    old["not_covered"].pop(key, None)
    old["responses"][key] = {"202": {"$ref": "#/$defs/BandTaskAccepted"}}
    old["responses"] = dict(sorted(old["responses"].items()))
    path = tmp_path / ac.CONTRACT_FILENAME
    path.write_text(render(ac.finished(old, 9)), encoding="utf-8")
    return path, committed


def test_the_writer_takes_the_gate_route_move_as_one_revision(tmp_path):
    from src.api import answers_contract as ac

    assert "POST /api/v1/jlens/gate" in json.loads(ac.DEFAULT_PATH.read_text(encoding="utf-8"))["not_covered"]
    path, committed = _planted(tmp_path, "POST /api/v1/jlens/gate")
    assert ac.write_contract(path, body=committed)["revision"] == 10


def test_any_other_route_leaving_the_typed_section_is_still_breaking(tmp_path):
    from src.api import answers_contract as ac

    committed = ac.body_of(json.loads(ac.DEFAULT_PATH.read_text(encoding="utf-8")))
    other = sorted(k for k in committed["not_covered"] if k != "POST /api/v1/jlens/gate")[0]
    path, _ = _planted(tmp_path, other)
    before = path.read_bytes()
    with pytest.raises(ac.BreakingAnswerChange):
        ac.write_contract(path, body=committed)
    assert path.read_bytes() == before
