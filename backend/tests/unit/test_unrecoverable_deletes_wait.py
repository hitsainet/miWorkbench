"""`delete_extraction` and `delete_experiment` wait for the operator on every call (ENH-014 D11, D14 rule 2; train W-7).

They were the `admin` category, which no deployment enabled; D11 moved them into their domains and the approval is
now what protects them (`src/mcp_server/unrecoverable.py`). Through the REAL approval routes on the test database (the
filing, the operator's approve, `/consume`), with the DELETE itself answered by a recorder so nothing is deleted:

* the first call files ONE pending approval whose payload is the route's canonical payload, and sends no DELETE;
* a re-call before the operator decides answers `pending` and sends no DELETE;
* after the approve, the re-call consumes it and sends exactly ONE DELETE to the route, for that id;
* a second re-call answers `consumed` and sends nothing; another id's approval is a `mismatch` and sends nothing;
* no setting turns the gate off (`MCP_PROBE_GPU_APPROVAL` and `MCP_STEERING_APPROVAL` false: it still files);
* a large extraction's 202 plain-text note is answered `deletion_queued`, not "a misrouted ingress".

Controls (record `0xcc/reviews/train_w7_2026-11-30.md`, G1 – G3, G6): return `None` at the top of
`_wait_for_operator` → red; skip the `/consume` call → red; drop `DELETE_ACTIONS` from `APPROVABLE_TOOLS` → red (the
filing is refused 422); stop answering the 202 → red.
"""
from __future__ import annotations

import httpx
import pytest


class _Recorder(httpx.AsyncBaseTransport):
    """The real app for every request but a DELETE, which is recorded and answered with `status`."""

    def __init__(self, status: int = 200, text: str = ""):
        from src.main import app

        self.app = httpx.ASGITransport(app=app, raise_app_exceptions=False)
        self.deletes: list[str] = []
        self.status, self.text = status, text

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        if request.method == "DELETE":
            self.deletes.append(request.url.path)
            if self.text:
                return httpx.Response(self.status, text=self.text)
            if self.status == 204:
                return httpx.Response(204)
            return httpx.Response(self.status, json={"message": "deleted"})
        return await self.app.handle_async_request(request)


async def _client(transport):
    from src.mcp_server.client import AGENT_HEADER, AGENT_NAME, MiWorkbenchClient

    client = MiWorkbenchClient("http://t")
    await client.close()
    client._http = httpx.AsyncClient(transport=transport, base_url="http://t/api/v1",  # noqa: SLF001
                                     headers={AGENT_HEADER: AGENT_NAME})
    return client


def _tool(client, name):
    from mcp.server.mcpserver import MCPServer

    from src.mcp_server.config import MCPSettings
    from src.mcp_server.tools import discovery, experiments

    mcp = MCPServer("t")
    settings = MCPSettings(auth_token="x" * 32, probe_gpu_approval=False, steering_approval=False)
    (discovery if name == "delete_extraction" else experiments).register(mcp, client, settings)
    return mcp._tool_manager._tools[name].fn  # noqa: SLF001


async def _approve(rid):
    from src.main import app

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as operator:
        response = await operator.post(f"/api/v1/mcp/approvals/{rid}/approve")
    assert response.status_code == 200, response.text


async def _rows(tool):
    from sqlalchemy import select

    from src.core.database import AsyncSessionLocal
    from src.models.agent_approval import AgentApprovalRequest

    async with AsyncSessionLocal() as fresh:
        return (await fresh.execute(select(AgentApprovalRequest).where(AgentApprovalRequest.tool_name == tool))
                ).scalars().all()


CASES = [
    ("delete_extraction", "extraction_id", "extr_w7", "/api/v1/extractions/{extraction_id}", 204,
     {"extraction_id": "extr_w7", "status": "deleted"}),
    ("delete_experiment", "experiment_id", "6f1c2d3e-0000-4000-8000-000000000007",
     "/api/v1/steering/experiments/{experiment_id}", 200, {"message": "deleted"}),
]


@pytest.mark.asyncio
@pytest.mark.parametrize(("name", "arg", "value", "route", "status", "answer"), CASES, ids=[c[0] for c in CASES])
async def test_the_delete_waits_for_the_operator_and_runs_once(async_session, name, arg, value, route, status, answer):
    recorder = _Recorder(status)
    client = await _client(recorder)
    fn = _tool(client, name)
    try:
        first = await fn(**{arg: value})
        assert first["status"] == "pending_approval" and recorder.deletes == [], first
        rid = first["approval_request_id"]
        (row,) = await _rows(name)
        assert row.id == rid and row.status == "pending" and row.requested_by == "mcp"
        assert row.payload == {"_method": "DELETE", "_route": route, arg: value}

        early = await fn(**{arg: value}, approval_request_id=rid)
        assert early["status"] == "pending" and recorder.deletes == [], early

        await _approve(rid)
        done = await fn(**{arg: value}, approval_request_id=rid)
        assert done == answer, done
        assert recorder.deletes == [route.replace("{" + arg + "}", value)]
        assert (await _rows(name))[0].status == "consumed"

        again = await fn(**{arg: value}, approval_request_id=rid)
        assert again["status"] == "consumed" and len(recorder.deletes) == 1, again
        other = await fn(**{arg: value + "0"}, approval_request_id=rid)
        assert other["status"] in ("mismatch", "consumed") and len(recorder.deletes) == 1, other
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_another_ids_approval_is_a_mismatch_and_deletes_nothing(async_session):
    recorder = _Recorder(204)
    client = await _client(recorder)
    fn = _tool(client, "delete_extraction")
    try:
        rid = (await fn(extraction_id="extr_a"))["approval_request_id"]
        await _approve(rid)
        wrong = await fn(extraction_id="extr_b", approval_request_id=rid)
        assert wrong["status"] == "mismatch" and recorder.deletes == [], wrong
        assert (await _rows("delete_extraction"))[0].status == "approved", "a refused re-call spends nothing"
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_a_large_extraction_is_queued_not_a_misrouted_ingress(async_session):
    recorder = _Recorder(202, text="Deletion queued for extraction with 16384 features")
    client = await _client(recorder)
    fn = _tool(client, "delete_extraction")
    try:
        rid = (await fn(extraction_id="extr_big"))["approval_request_id"]
        await _approve(rid)
        queued = await fn(extraction_id="extr_big", approval_request_id=rid)
        assert queued["status"] == "deletion_queued" and queued["extraction_id"] == "extr_big", queued
        # W-7 review: the route queues without its active-extraction check (the worker makes it later), so the note
        # says queued and names the refusal; it never says the features are being deleted.
        assert "queued" in queued["note"] and "running" in queued["note"] and "being deleted" not in queued["note"]
        assert recorder.deletes == ["/api/v1/extractions/extr_big"]
    finally:
        await client.close()


def test_both_actions_are_caller_executed():
    from src.api.v1.endpoints.mcp_approvals import APPROVABLE_TOOLS, DELETE_ACTIONS, Execution

    assert DELETE_ACTIONS == {"delete_extraction", "delete_experiment"}
    assert all(APPROVABLE_TOOLS[a][0] is Execution.CALLER for a in DELETE_ACTIONS)


@pytest.mark.asyncio
@pytest.mark.parametrize("refused", [409, 404], ids=["active-extraction", "gone"])
async def test_a_delete_refused_after_the_approval_is_spent_is_an_error_and_cannot_be_replayed(async_session, refused):
    """W-7 review (look-hardest 3): the approval is spent BEFORE the DELETE, so a route refusal after it (409 an active
    extraction, 404 already gone) reaches the agent as the route's error, never as `deleted` or `deletion_queued`, and
    the spent approval cannot be used again. It reads `consumed`, not `failed`, as the probe gate's does: the MCP pod
    has no route that marks a caller-executed approval failed, and the route-side gate (ENH-014 PW3a, `core.
    approval_gate.require_consumed_approval`, which calls `mark_failed`) is where that is fixed; recorded as debt."""
    from src.mcp_server.client import BackendError

    recorder = _Recorder(refused)
    client = await _client(recorder)
    fn = _tool(client, "delete_extraction")
    try:
        rid = (await fn(extraction_id="extr_busy"))["approval_request_id"]
        await _approve(rid)
        with pytest.raises(BackendError) as raised:
            await fn(extraction_id="extr_busy", approval_request_id=rid)
        assert raised.value.status_code == refused
        assert recorder.deletes == ["/api/v1/extractions/extr_busy"]
        assert (await _rows("delete_extraction"))[0].status in ("consumed", "failed")
        again = await fn(extraction_id="extr_busy", approval_request_id=rid)
        assert again["status"] in ("consumed", "failed") and len(recorder.deletes) == 1, again
    finally:
        await client.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("name,arg,value", [("delete_extraction", "extraction_id", "extr_x"),
                                            ("delete_experiment", "experiment_id", "6f1c2d3e-0000-4000-8000-00000000000a")])
async def test_an_unknown_approval_id_is_not_found_and_deletes_nothing(async_session, name, arg, value):
    """W-7 review (survivor G-j: the 404 mapping removed and nothing was red): an id no approval has answers
    `not_found` with the way to request one; the route is not called."""
    recorder = _Recorder(204)
    client = await _client(recorder)
    fn = _tool(client, name)
    try:
        answer = await fn(**{arg: value}, approval_request_id="apr_doesnotexist")
        assert answer["status"] == "not_found" and name in answer["hint"], answer
        assert recorder.deletes == [] and await _rows(name) == []
    finally:
        await client.close()
