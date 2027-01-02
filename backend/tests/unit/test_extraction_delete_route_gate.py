"""`DELETE /extractions/{id}` waits for the operator IN THE ROUTE for every agent but the MCP pod (ENH-014 D14; PW3a's
backed-out D10, re-applied in train W-ENH014b under decision ENH014-D10-ROW3, "newly covered with its gate"). W-7 gated
the pod's `delete_extraction` tool in the MCP layer (`mcp_server/unrecoverable.py`); this is the route half, so an agent
that calls the REST route directly cannot delete an extraction either.

Through the real app on the test database, with a real stored extraction (an SAE, its extraction job and features):
* an agent's call without an approval answers the pending 202 (JSON, not the route's text/plain note), files ONE request
  for `delete_extraction` whose payload is the route's, and the extraction and its features are still there;
* after the operator approves, the agent's re-call with the id deletes it, once (the approval is consumed);
* the MCP pod's call and the UI's call (no agent header) are not gated by the route: they delete at once with the 204
  (the pod's own tool has already waited, W-7);
* the committed answers contract carries the route in `responses` with its marker, the pending 202, the 204 with no
  body and the text/plain note (what row 3 rated additive).

Controls (record `0xcc/reviews/train_w-enh014b_2026-11-30.md`): the route's
`dependencies=[require_consumed_approval("delete_extraction")]` removed; the default pod exemption replaced by every
agent.
"""
from __future__ import annotations

import json
import uuid
from pathlib import Path

import httpx
import pytest

from src.core.approval_gate import AGENT_HEADER
from src.core.approval_payload import APPROVAL_REQUEST_HEADER

AGENT = {AGENT_HEADER: "some-agent"}
ROUTE = "/api/v1/extractions/{extraction_id}"
CONTRACT = Path(__file__).resolve().parents[3] / "docs" / "schemas" / "miworkbench-answers-v1.json"


def _app():
    from src.main import app

    return app


async def _call(method: str, path: str, headers: dict) -> httpx.Response:
    transport = httpx.ASGITransport(app=_app(), raise_app_exceptions=False)
    async with httpx.AsyncClient(transport=transport, base_url="http://t") as c:
        return await c.request(method, path, headers=headers)


async def _extraction(n_features: int = 3) -> str:
    """A completed extraction job with `n_features` features (a small one: the route deletes it at once, 204)."""
    from src.core.database import AsyncSessionLocal
    from src.models.external_sae import ExternalSAE, SAEStatus
    from src.models.extraction_job import ExtractionJob, ExtractionStatus
    from src.models.feature import Feature

    tag = uuid.uuid4().hex[:10]
    sae_id, job_id = f"sae_gate_{tag}", f"extr_gate_{tag}"
    async with AsyncSessionLocal() as s:
        s.add(ExternalSAE(id=sae_id, name="gate test", source="local", status=SAEStatus.READY.value))
        await s.flush()
        s.add(ExtractionJob(id=job_id, external_sae_id=sae_id, config={}, status=ExtractionStatus.COMPLETED))
        await s.flush()
        for i in range(n_features):
            s.add(Feature(id=f"feat_{tag}_{i}", external_sae_id=sae_id, extraction_job_id=job_id, neuron_index=i,
                          name=f"feature_{i}", activation_frequency=0.1, interpretability_score=0.5,
                          max_activation=1.0))
        await s.commit()
    return job_id


async def _counts(job_id: str) -> tuple[int, int]:
    from sqlalchemy import func, select

    from src.core.database import AsyncSessionLocal
    from src.models.extraction_job import ExtractionJob
    from src.models.feature import Feature

    async with AsyncSessionLocal() as s:
        jobs = (await s.execute(select(func.count(ExtractionJob.id)).where(ExtractionJob.id == job_id))).scalar()
        feats = (await s.execute(select(func.count(Feature.id)).where(Feature.extraction_job_id == job_id))).scalar()
    return jobs, feats


async def _requests():
    from sqlalchemy import select

    from src.core.database import AsyncSessionLocal
    from src.models.agent_approval import AgentApprovalRequest

    async with AsyncSessionLocal() as s:
        return (await s.execute(select(AgentApprovalRequest).where(AgentApprovalRequest.tool_name == "delete_extraction"))
                ).scalars().all()


@pytest.mark.asyncio
async def test_an_agent_without_an_approval_gets_the_pending_202_and_nothing_is_deleted(async_session):
    job_id = await _extraction()
    path = f"/api/v1/extractions/{job_id}"
    first = await _call("DELETE", path, AGENT)
    assert first.status_code == 202, first.text
    assert first.headers["content-type"].startswith("application/json"), first.headers
    body = first.json()
    assert body["status"] == "pending_approval" and body["approval_request_id"], body
    assert await _counts(job_id) == (1, 3), "a gated agent call deleted the extraction"
    (row,) = await _requests()
    assert row.id == body["approval_request_id"] and row.status == "pending"
    assert row.payload == {"_method": "DELETE", "_route": ROUTE, "extraction_id": job_id}

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=_app()), base_url="http://t") as operator:
        assert (await operator.post(f"/api/v1/mcp/approvals/{row.id}/approve")).status_code == 200
    done = await _call("DELETE", path, {**AGENT, APPROVAL_REQUEST_HEADER: row.id})
    assert done.status_code == 204, done.text
    assert await _counts(job_id) == (0, 0)
    (spent,) = await _requests()
    assert spent.status == "consumed"
    again = await _call("DELETE", path, {**AGENT, APPROVAL_REQUEST_HEADER: row.id})
    assert again.status_code != 204, "a consumed approval deleted twice"


@pytest.mark.asyncio
@pytest.mark.parametrize("who", ["mcp_pod", "ui"])
async def test_the_mcp_pod_and_the_ui_are_not_gated_by_the_route(async_session, who):
    from src.mcp_server.client import AGENT_NAME

    job_id = await _extraction()
    headers = {AGENT_HEADER: AGENT_NAME} if who == "mcp_pod" else {}
    response = await _call("DELETE", f"/api/v1/extractions/{job_id}", headers)
    assert response.status_code == 204, response.text
    assert await _counts(job_id) == (0, 0)
    assert await _requests() == []


def test_the_committed_contract_carries_the_route_with_its_gate():
    """What ENH014-D10-ROW3 rated additive: the route left `excluded` with its marker and pending 202, and its old
    answers (the 204 with no body, the text/plain note) are still declared."""
    doc = json.loads(CONTRACT.read_text(encoding="utf-8"))
    key = f"DELETE {ROUTE}"
    assert key not in doc["excluded"]
    entry = doc["responses"][key]
    assert entry["x-approval-action"] == "delete_extraction"
    assert entry["202"] == {"$ref": "#/$defs/PendingApprovalAnswer"}
    assert entry["x-no-body"] == ["204"] and "text/plain" in entry["x-variants"]
    assert {k for k in entry if k[:1].isdigit()} == {"202"}
