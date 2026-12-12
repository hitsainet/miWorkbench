"""`DELETE /steering/experiments/{id}` waits for the operator IN THE ROUTE for every agent but the MCP pod (ENH-014 D14;
PW3a's backed-out D11, re-applied at integration, train W-ENH014, under decision ENH014-CLASSIFIER-GATING's "newly
gated" row). W-7 gated the pod's `delete_experiment` tool in the MCP layer (`mcp_server/unrecoverable.py`); this is the
route half, so an agent that calls the REST route directly cannot delete either.

Through the real app on the test database, with a real stored experiment:
* an agent's call without an approval answers the pending 202, files ONE request for `delete_experiment` whose payload
  is the route's, and the experiment is still there;
* after the operator approves, the agent's re-call with the id deletes it, once (the approval is consumed);
* the MCP pod's call and the UI's call (no agent header) are not gated by the route: they delete at once (the pod's
  own tool has already waited, W-7).

Controls (integration record): the route's `dependencies=[require_consumed_approval("delete_experiment")]` removed;
the default pod exemption replaced by every agent.
"""
from __future__ import annotations

import uuid

import httpx
import pytest

from src.core.approval_gate import AGENT_HEADER
from src.core.approval_payload import APPROVAL_REQUEST_HEADER

AGENT = {AGENT_HEADER: "some-agent"}


def _app():
    from src.main import app

    return app


async def _call(method: str, path: str, headers: dict) -> httpx.Response:
    transport = httpx.ASGITransport(app=_app(), raise_app_exceptions=False)
    async with httpx.AsyncClient(transport=transport, base_url="http://t") as c:
        return await c.request(method, path, headers=headers)


async def _experiment() -> uuid.UUID:
    from src.core.database import AsyncSessionLocal
    from src.models.steering_experiment import SteeringExperiment

    exp_id = uuid.uuid4()
    async with AsyncSessionLocal() as s:
        s.add(SteeringExperiment(id=exp_id, name="kept", sae_id="sae_x", model_id="m_x",
                                 comparison_id=f"cmp_{exp_id.hex}", prompt="p", results={}))
        await s.commit()
    return exp_id


async def _exists(exp_id: uuid.UUID) -> bool:
    from sqlalchemy import select

    from src.core.database import AsyncSessionLocal
    from src.models.steering_experiment import SteeringExperiment

    async with AsyncSessionLocal() as s:
        return (await s.execute(select(SteeringExperiment.id).where(SteeringExperiment.id == exp_id))
                ).scalar_one_or_none() is not None


async def _requests():
    from sqlalchemy import select

    from src.core.database import AsyncSessionLocal
    from src.models.agent_approval import AgentApprovalRequest

    async with AsyncSessionLocal() as s:
        return (await s.execute(select(AgentApprovalRequest).where(AgentApprovalRequest.tool_name == "delete_experiment"))
                ).scalars().all()


@pytest.mark.asyncio
async def test_an_agent_without_an_approval_gets_the_pending_202_and_nothing_is_deleted(async_session):
    exp_id = await _experiment()
    path = f"/api/v1/steering/experiments/{exp_id}"
    first = await _call("DELETE", path, AGENT)
    assert first.status_code == 202, first.text
    body = first.json()
    assert body["status"] == "pending_approval" and body["approval_request_id"], body
    assert await _exists(exp_id), "a gated agent call deleted the experiment"
    (row,) = await _requests()
    assert row.id == body["approval_request_id"] and row.status == "pending"
    assert row.payload == {"_method": "DELETE", "_route": "/api/v1/steering/experiments/{experiment_id}",
                           "experiment_id": str(exp_id)}

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=_app()), base_url="http://t") as operator:
        assert (await operator.post(f"/api/v1/mcp/approvals/{row.id}/approve")).status_code == 200
    done = await _call("DELETE", path, {**AGENT, APPROVAL_REQUEST_HEADER: row.id})
    assert done.status_code == 200, done.text
    assert not await _exists(exp_id)
    (spent,) = await _requests()
    assert spent.status == "consumed"


@pytest.mark.asyncio
@pytest.mark.parametrize("who", ["mcp_pod", "ui"])
async def test_the_mcp_pod_and_the_ui_are_not_gated_by_the_route(async_session, who):
    from src.mcp_server.client import AGENT_NAME

    exp_id = await _experiment()
    headers = {AGENT_HEADER: AGENT_NAME} if who == "mcp_pod" else {}
    response = await _call("DELETE", f"/api/v1/steering/experiments/{exp_id}", headers)
    assert response.status_code == 200, response.text
    assert not await _exists(exp_id)
    assert await _requests() == []
