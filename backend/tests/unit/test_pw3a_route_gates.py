"""The D14 gates of PW3a's routes, in the ROUTE, on the live app (ENH-014 PW3 FR-3.0.3; decisions D14, Q-C1 (a)).

- **Exemptions.** Each gated route's live dependency carries the exemption the design says: the `POD_GATED` rows
  (a PW3a family tool reaches them and relays their 202) gate EVERY agent, the MCP pod included; every other row
  keeps the pod exempt (its tool gates in the MCP layer, or no tool reaches it). Read from the app's own dependants.
- **The MCP pod is gated** on each `POD_GATED` row: its call without an approval answers 202 pending, files ONE
  pending row whose payload is the published vector, and reaches no dispatch primitive; a header-less (operator) call
  of the same request is not filed.
- **Nothing is deleted:** the MCP pod's `DELETE` of a real circuit capture run without an approval answers 202 and
  the row is still there.

Controls (record `0xcc/reviews/train_pw3a_2026-11-30.md`): `exempt_agents=EVERY_AGENT` removed from one route → the
exemption test and that row's pod case red; the dependency removed from `DELETE /circuit-capture/{id}` → the
nothing-deleted case red.
"""
from __future__ import annotations

import json
import uuid
from pathlib import Path

import httpx
import pytest

from tests.support.gate_fixtures import DEFERRED, DESIGN, POD_GATED, method_of, sample_request

VECTORS = Path(__file__).resolve().parents[3] / "docs" / "schemas" / "miworkbench-approval-payload-vectors-v1.json"
MCP = {"X-MiStudio-Agent": "mcp"}
AGENT = {"X-MiStudio-Agent": "miassist"}


def _app():
    from src.main import app

    return app


def _exemptions() -> dict[tuple[str, str], frozenset]:
    from src.core.approval_gate import _flat_dependencies, iter_routes

    out = {}
    for path, route in iter_routes(_app()):
        for dep in _flat_dependencies(route.dependant):
            if getattr(dep.call, "is_require_consumed_approval", False):
                for method in route.methods:
                    out[(method, path)] = dep.call.exempt_agents
    return out


def test_each_gated_route_carries_the_designed_exemption():
    from src.core.approval_gate import EVERY_AGENT, MCP_POD_AGENTS

    live = _exemptions()
    wrong = {}
    for row, (path, _action) in DESIGN.items():
        if row in DEFERRED:
            continue
        want = EVERY_AGENT if row in POD_GATED else MCP_POD_AGENTS
        if str(row).startswith("W") or row in (53, 63):
            # 044's WSP routes and 056's J-Lens candidate import (row 63): `wsp.approval_gated` refuses the pod
            # without an id
            want = frozenset()
        got = live[(method_of(row), path)]
        if got != want:
            wrong[row] = (sorted(got), sorted(want))
    assert not wrong, wrong
    assert len([r for r in POD_GATED if r not in DEFERRED]) == 25


@pytest.fixture
def no_dispatch(monkeypatch):
    from celery.app.task import Task
    from fastapi import BackgroundTasks

    reached: list[str] = []

    def refuse(name):
        def _raise(*args, **kwargs):
            reached.append(name)
            raise AssertionError(f"{name} reached on a gated call")
        return _raise

    monkeypatch.setattr(Task, "apply_async", refuse("Task.apply_async"))
    monkeypatch.setattr(Task, "delay", refuse("Task.delay"))
    monkeypatch.setattr(BackgroundTasks, "add_task", refuse("BackgroundTasks.add_task"))
    return reached


async def _send(req, headers):
    transport = httpx.ASGITransport(app=_app(), raise_app_exceptions=False)
    async with httpx.AsyncClient(transport=transport, base_url="http://t") as c:
        return await c.request(req["method"], req["path"], json=req["body"], params=req["query"], headers=headers)


async def _filed(rid):
    from sqlalchemy import select

    from src.core.database import AsyncSessionLocal
    from src.models.agent_approval import AgentApprovalRequest

    async with AsyncSessionLocal() as fresh:
        return (await fresh.execute(select(AgentApprovalRequest).where(AgentApprovalRequest.id == rid))).scalars().all()


@pytest.mark.parametrize("row", sorted(POD_GATED, key=str), ids=str)
async def test_the_mcp_pod_is_gated_on_each_pod_gated_route(row, no_dispatch, async_session):
    path, action = DESIGN[row]
    req = sample_request(_app(), row)
    response = await _send(req, MCP)
    assert response.status_code == 202, (row, response.status_code, response.text[:300])
    body = response.json()
    assert body["status"] == "pending_approval" and body["action"] == action
    [filed] = await _filed(body["approval_request_id"])
    vector = next(v for v in json.loads(VECTORS.read_text())["vectors"]
                  if v["route"] == path and v["method"] == method_of(row))
    assert filed.status == "pending" and filed.tool_name == action and filed.payload == vector["payload"]
    assert no_dispatch == []


# ── nothing is deleted without the operator ──────────────────────────────────────────────────────────────────────


async def test_the_mcp_pod_cannot_delete_a_circuit_capture_without_an_approval(async_session):
    from sqlalchemy import select

    from src.core.database import AsyncSessionLocal
    from src.models.circuit_runs import CircuitCaptureRun

    run_id = f"cap_{uuid.uuid4().hex[:12]}"
    async_session.add(CircuitCaptureRun(id=run_id, status="estimated", manifest={}))
    await async_session.commit()
    req = {"method": "DELETE", "path": f"/api/v1/circuit-capture/{run_id}", "body": None, "query": {}}
    refused = await _send(req, MCP)
    assert refused.status_code == 202 and refused.json()["action"] == "delete_circuit_capture", refused.text[:300]
    async with AsyncSessionLocal() as fresh:
        still = (await fresh.execute(select(CircuitCaptureRun).where(CircuitCaptureRun.id == run_id))).scalar_one_or_none()
    assert still is not None, "the pod's call deleted the run without an approval"


async def test_the_spot_check_pin_route_refuses_every_agent(async_session):
    """FR-3a.13 (D7, Q-E4 (a)): either value, any agent header, 403 before the handler; the operator's call reaches it."""
    import httpx

    from src.main import app

    transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
    async with httpx.AsyncClient(transport=transport, base_url="http://t") as c:
        refused = []
        for headers in ({"X-MiStudio-Agent": "mcp"}, {"X-MiStudio-Agent": "miassist"}, {"X-MiStudio-Agent": ""}):
            for pinned in (True, False):
                r = await c.post("/api/v1/probe-monitors/spot-checks/sc_none/pin", json={"pinned": pinned},
                                 headers=headers)
                detail = r.json().get("detail")
                refused.append((r.status_code, detail.get("code") if isinstance(detail, dict) else detail))
        operator = await c.post("/api/v1/probe-monitors/spot-checks/sc_none/pin", json={"pinned": True})
    assert set(refused) == {(403, "spot_check_pin_operator_only")} and len(refused) == 6
    assert operator.status_code == 404, operator.text[:200]  # the operator reaches the handler: no such check
