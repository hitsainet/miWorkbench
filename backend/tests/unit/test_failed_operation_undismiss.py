"""B 121 (ENH014-PD1-B121, train W-ENH014b): a dismissed failure can be listed again, from the UI (the System Monitor's
Undo) and the MCP server (`manage_failed_tasks(action="undismiss")`), through
`DELETE /task-queue/failed/{task_type}/{source_id}/dismiss`.

On the real app and the test database, with a real failed extraction (a federated failure):
* `GET /task-queue/failed` lists it; the dismissal hides it; the restore lists it again;
* the restore removes only ITS dismissal: another dismissed failure stays hidden;
* restoring one that was never dismissed answers the same (idempotent).

Controls (record `0xcc/reviews/train_w-enh014b_2026-11-30.md`): the route's `sa_delete` scoped by task type only (the
source id condition dropped) → the scope test red; the tool's `undismiss` branch sending the POST → the family-tool
case red (`test_pw3a_family_tools.py`).
"""
from __future__ import annotations

import uuid

import httpx
import pytest


def _app():
    from src.main import app

    return app


async def _call(method: str, path: str) -> httpx.Response:
    transport = httpx.ASGITransport(app=_app(), raise_app_exceptions=False)
    async with httpx.AsyncClient(transport=transport, base_url="http://t") as c:
        return await c.request(method, path)


async def _failed_extraction() -> str:
    from src.core.database import AsyncSessionLocal
    from src.models.external_sae import ExternalSAE, SAEStatus
    from src.models.extraction_job import ExtractionJob, ExtractionStatus

    tag = uuid.uuid4().hex[:10]
    sae_id, job_id = f"sae_undis_{tag}", f"extr_undis_{tag}"
    async with AsyncSessionLocal() as s:
        s.add(ExternalSAE(id=sae_id, name="undismiss test", source="local", status=SAEStatus.READY.value))
        await s.flush()
        s.add(ExtractionJob(id=job_id, external_sae_id=sae_id, config={}, status=ExtractionStatus.FAILED,
                            error_message="boom"))
        await s.commit()
    return job_id


async def _listed() -> set[str]:
    r = await _call("GET", "/api/v1/task-queue/failed")
    assert r.status_code == 200, r.text[:300]
    return {row["id"] for row in r.json()["data"]}


@pytest.mark.asyncio
async def test_a_dismissed_failure_is_listed_again_and_only_it(async_session):
    a, b = await _failed_extraction(), await _failed_extraction()
    assert {a, b} <= await _listed()
    for job in (a, b):
        assert (await _call("POST", f"/api/v1/task-queue/failed/extraction/{job}/dismiss")).status_code == 200
    assert not {a, b} & await _listed()

    restored = await _call("DELETE", f"/api/v1/task-queue/failed/extraction/{a}/dismiss")
    assert restored.status_code == 200
    assert restored.json() == {"dismissed": False, "task_type": "extraction", "source_id": a}
    listed = await _listed()
    assert a in listed, "the restored failure is not listed again"
    assert b not in listed, "restoring one failure restored another"


@pytest.mark.asyncio
async def test_restoring_a_failure_never_dismissed_answers_the_same(async_session):
    a = await _failed_extraction()
    r = await _call("DELETE", f"/api/v1/task-queue/failed/extraction/{a}/dismiss")
    assert r.status_code == 200 and r.json()["dismissed"] is False
    assert a in await _listed()
