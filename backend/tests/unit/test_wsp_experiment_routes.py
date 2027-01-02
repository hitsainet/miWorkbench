"""ENH-010 044 FR-12 – FR-14 (FTASKS 13.4, 14.1, 14.2; train W-2): the experiment routes and the bundle list, through
the LIVE app on the test database, with a fake miForge in miForge's wire shapes (`tests/support/wsp_forge.py`).

* every new route is in `app.openapi()["paths"]` (control: drop `include_router(wsp_experiments.router)` → red);
* miForge absent: a READ still answers this app's rows with `miforge.reachable: false`; a start is 503
  `miforge_unavailable` (standalone first, P18);
* the editor-endpoint list never carries a base URL or a key;
* the experiment import (row W2 of the gate design, proven here): imports THE VERDICT THIS EXPERIMENT EVALUATED — the
  snapshot fetched with `?verdict_id=<stored>` even when a later verdict exists, its `run_sha256` the digest miForge
  states, which reproduces from the rebuilt document (P65); an agent's call without an approval files ONE pending
  approval and fetches and queues nothing; the operator's call queues once; an approved re-call is spent once.
* a bundle build has its own `wsp_bundle_build` task-queue row, and its task moves it through its stages.

Controls (record `0xcc/reviews/train_w2_wsp_ui_2026-11-28.md`): fetch the snapshot without `verdict_id` → red; drop
the route's `approval_gated(...)` → the agent test red; drop the bundle route's `open_task_row` → red; drop the bundle
task's `stage` reports → red.
"""
from __future__ import annotations

import base64
import hashlib
import json
from types import SimpleNamespace

import httpx
import pytest
import rfc8785

from tests.support.wsp_forge import FakeForge, ready_bundle, verdict_doc
from tests.support.wsp_world import seed_probe, sync_db  # noqa: F401 (fixture)

ROUTES = {
    ("get", "/api/v1/wsp/bundles"),
    ("post", "/api/v1/wsp/experiments"),
    ("get", "/api/v1/wsp/experiments"),
    ("get", "/api/v1/wsp/experiments/{experiment_id}"),
    ("post", "/api/v1/wsp/experiments/{experiment_id}/evaluate"),
    ("post", "/api/v1/wsp/experiments/{experiment_id}/import"),
    ("get", "/api/v1/wsp/editor-endpoints"),
}


def test_routes_in_openapi():
    from src.main import app

    served = {(m, p) for p, item in app.openapi()["paths"].items() for m in item if p.startswith("/api/v1/wsp")}
    assert ROUTES <= served, sorted(ROUTES - served)


def _asgi():
    from src.main import app

    return httpx.ASGITransport(app=app, raise_app_exceptions=False)


async def _call(method, path, body=None, headers=None):
    async with httpx.AsyncClient(transport=_asgi(), base_url="http://t") as client:
        return await client.request(method, path, json=body, headers=headers or {})


@pytest.fixture
def forge(monkeypatch):
    return FakeForge().install(monkeypatch)


@pytest.fixture
def no_forge(monkeypatch):
    from src.core.config import settings

    monkeypatch.setattr(settings, "miforge_api_url", "")


# ── miForge absent ────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_a_read_answers_our_rows_when_miforge_is_not_configured(async_session, sync_db, no_forge):
    from src.models.wsp import WspExperiment

    world = seed_probe(sync_db)
    bundle = ready_bundle(sync_db, world)
    sync_db.add(WspExperiment(probe_id=world.probe_id, bundle_id=bundle.id, kind="repair", status="verdicted",
                              origin="miforge", miforge_run_id="wsr_a"))
    sync_db.commit()
    response = await _call("GET", f"/api/v1/wsp/experiments?probe_id={world.probe_id}")
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["miforge"]["reachable"] is False and "MIFORGE_API_URL" in body["miforge"]["reason"]
    assert [x["status"] for x in body["experiments"]] == ["verdicted"]


@pytest.mark.asyncio
async def test_a_start_is_503_when_miforge_is_not_configured(async_session, sync_db, no_forge):
    world = seed_probe(sync_db)
    bundle = ready_bundle(sync_db, world)
    response = await _call("POST", "/api/v1/wsp/experiments", {
        "probe_id": world.probe_id, "bundle_id": bundle.id, "kind": "repair", "task": "t", "objective": "o", "endpoint_id": "ep",
        "primary_sets": ["eval-a"]})
    assert response.status_code == 503 and response.json()["detail"]["unavailable"] == "miforge", response.text


# ── through miForge ───────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_the_endpoint_list_carries_no_url_or_key(async_session, forge):
    response = await _call("GET", "/api/v1/wsp/editor-endpoints")
    assert response.status_code == 200, response.text
    rows = response.json()["endpoints"]
    assert [r["id"] for r in rows] == ["ep_local", "ep_external"]
    assert all(set(r) == {"id", "model", "kind", "locality", "runs_refused"} for r in rows)


@pytest.mark.asyncio
async def test_a_start_through_the_route_reaches_pending_approval(async_session, sync_db, forge, monkeypatch):
    from datetime import timedelta

    from src.services import wsp_experiments as wx

    monkeypatch.setattr(wx, "MIN_SYNC_INTERVAL", timedelta(0))   # the page's next poll, without the 3 s wait
    forge.import_reads_until_imported = 0
    world = seed_probe(sync_db)
    bundle = ready_bundle(sync_db, world)
    response = await _call("POST", "/api/v1/wsp/experiments", {
        "probe_id": world.probe_id, "bundle_id": bundle.id, "kind": "construct", "task": "build it", "objective": "o",
        "endpoint_id": "ep_local", "primary_sets": ["eval-a"]})
    assert response.status_code == 201, response.text
    body = response.json()
    assert body["status"] == "importing_bundle" and body["kind"] == "create" and body["origin"] == "miworkbench"
    listed = (await _call("GET", f"/api/v1/wsp/experiments?probe_id={world.probe_id}")).json()
    assert listed["miforge"] == {"reachable": True, "reason": None}
    (x,) = listed["experiments"]
    assert x["status"] == "pending_approval" and x["approval"]["decide_in"] == "miforge", x
    assert len(forge.calls("POST", r"/wsp/runs$")) == 1


@pytest.mark.asyncio
async def test_a_refusal_before_miforge_is_asked_names_its_code(async_session, sync_db, forge):
    world = seed_probe(sync_db)
    bundle = ready_bundle(sync_db, world)
    response = await _call("POST", "/api/v1/wsp/experiments", {
        "probe_id": world.probe_id, "bundle_id": bundle.id, "kind": "repair", "task": "t", "objective": "o",
        "endpoint_id": "ep_external", "primary_sets": ["eval-a"]})
    assert response.status_code == 409 and response.json()["detail"]["code"] == "external_endpoint_needs_not_sensitive"


@pytest.mark.asyncio
async def test_evaluate_is_refused_unless_a_candidate_waits(async_session, sync_db, forge, monkeypatch):
    from src.models.wsp import WspExperiment
    from src.workers import wsp_tasks

    sent = []
    monkeypatch.setattr(wsp_tasks.evaluate_wsp_experiment, "apply_async",
                        lambda kwargs=None, task_id=None, **_: sent.append(kwargs) or SimpleNamespace(id=task_id))
    world = seed_probe(sync_db)
    bundle = ready_bundle(sync_db, world)
    row = WspExperiment(probe_id=world.probe_id, bundle_id=bundle.id, kind="repair", status="verdicted",
                        origin="miforge", miforge_run_id="wsr_v", run={"candidate_id": "wspc_000000000001"})
    sync_db.add(row)
    sync_db.commit()
    refused = await _call("POST", f"/api/v1/wsp/experiments/{row.id}/evaluate")
    assert refused.status_code == 409 and refused.json()["detail"]["code"] == "experiment_not_awaiting_evaluation"
    row.status = "awaiting_evaluation"
    sync_db.commit()
    accepted = await _call("POST", f"/api/v1/wsp/experiments/{row.id}/evaluate")
    assert accepted.status_code == 202 and accepted.json()["status"] == "evaluating", accepted.text
    assert sent == [{"experiment_id": row.id}]


# ── the experiment import (FR-14; gate row W2) ────────────────────────────────


@pytest.fixture
def verdicted(sync_db, forge, monkeypatch):
    """A verdicted experiment (verdict `wsv_mine`), miForge holding a LATER verdict too, its snapshots stored the way
    miForge stores them, and `queue_import` replaced by a recorder (FR-8's checks are `test_wsp_import.py`'s)."""
    from src.api.v1.endpoints import wsp_experiments as route
    from src.models.wsp import WspExperiment

    world = seed_probe(sync_db)
    bundle = ready_bundle(sync_db, world)
    row = WspExperiment(probe_id=world.probe_id, bundle_id=bundle.id, kind="repair", status="verdicted",
                        origin="miworkbench", miforge_run_id="wsr_9", verdict_id="wsv_mine",
                        verdict=verdict_doc("wsv_mine", value="not_significant"), reruns=["wsr_10"],
                        run={"candidate_id": "wspc_000000000009"})
    sync_db.add(row)
    sync_db.commit()
    documents = {}
    for verdict_id in ("wsv_mine", "wsv_later"):
        document = {"run_id": "wsr_9", "candidate_id": "wspc_000000000009", "verdict": verdict_doc(verdict_id),
                    "request": {"bundle": {"bundle_id": bundle.id}}, "status": "completed"}
        forge.snapshots[verdict_id] = bytes(rfc8785.dumps(document))
        documents[verdict_id] = document
    forge.patch_json = json.dumps({"patch_sha256": "p" * 64}).encode()
    forge.edit_npz = b"EDIT-ARRAYS"
    queued = []

    async def queue_import(run_document, patch_manifest, edit_npz_b64, acknowledgement, *, experiment=None):
        queued.append(SimpleNamespace(run_document=run_document, patch_manifest=patch_manifest,
                                      edit_npz_b64=edit_npz_b64, acknowledgement=acknowledgement,
                                      experiment=experiment))
        return {"bundle_id": bundle.id, "parent_probe_id": world.probe_id, "miforge_run_id": "wsr_9",
                "score_call_id": "wsc_1", "task_id": "celery-1", "task_queue_id": "tq_1", "status": "importing"}

    monkeypatch.setattr(route, "queue_import", queue_import)
    return SimpleNamespace(row=row, world=world, bundle=bundle, queued=queued, documents=documents)


ACK = {"verdict": "not_significant", "reason": "a starting point for another repair"}


@pytest.mark.asyncio
async def test_import_passes_the_stored_verdict_id(async_session, sync_db, forge, verdicted):
    from src.services.wsp_import import run_sha256_of

    response = await _call("POST", f"/api/v1/wsp/experiments/{verdicted.row.id}/import", {"acknowledgement": ACK})
    assert response.status_code == 202, response.text
    assert response.json()["verdict_id"] == "wsv_mine" and response.json()["experiment_id"] == verdicted.row.id
    (snapshot_read,) = forge.calls("GET", r"/run-document$")
    assert snapshot_read.url.params["verdict_id"] == "wsv_mine"
    (sent,) = verdicted.queued
    document = sent.run_document
    assert document["verdict"]["verdict_id"] == "wsv_mine" and document["program_reruns"] == ["wsr_10"]
    # P65: the stated digest reproduces from the rebuilt document, as the import's own check recomputes it.
    stated = hashlib.sha256(bytes(rfc8785.dumps(verdicted.documents["wsv_mine"]))).hexdigest()
    assert document["run_sha256"] == stated == run_sha256_of(document)
    assert sent.patch_manifest == {"patch_sha256": "p" * 64}
    assert base64.b64decode(sent.edit_npz_b64) == b"EDIT-ARRAYS" and sent.acknowledgement == ACK
    assert sent.experiment.id == verdicted.row.id
    assert [r.url.path for r in forge.requests] == [
        "/api/v1/wsp/candidates/wspc_000000000009/run-document",
        "/api/v1/wsp/candidates/wspc_000000000009/patch/patch.json",
        "/api/v1/wsp/candidates/wspc_000000000009/patch/edit.npz"]
    sync_db.expire_all()
    from src.models.wsp import WspExperiment

    stored = sync_db.get(WspExperiment, verdicted.row.id).import_acknowledgement
    assert stored == {"acknowledgement": ACK, "task_id": "celery-1", "task_queue_id": "tq_1"}


@pytest.mark.asyncio
async def test_an_unverdicted_experiment_is_not_imported(async_session, sync_db, forge, verdicted):
    verdicted.row.status = "running"
    sync_db.commit()
    response = await _call("POST", f"/api/v1/wsp/experiments/{verdicted.row.id}/import", {})
    assert response.status_code == 409 and response.json()["detail"]["code"] == "experiment_not_verdicted"
    assert forge.requests == [] and verdicted.queued == []


async def _approvals():
    from sqlalchemy import select

    from src.core.database import AsyncSessionLocal
    from src.models.agent_approval import AgentApprovalRequest

    async with AsyncSessionLocal() as fresh:
        return (await fresh.execute(select(AgentApprovalRequest).where(
            AgentApprovalRequest.tool_name == "import_wsp_candidate"))).scalars().all()


@pytest.mark.asyncio
async def test_an_agent_files_one_approval_and_nothing_is_fetched_or_queued(async_session, sync_db, forge, verdicted):
    from src.core.approval_payload import APPROVAL_REQUEST_HEADER

    path = f"/api/v1/wsp/experiments/{verdicted.row.id}/import"
    mcp = await _call("POST", path, {"acknowledgement": ACK}, {"X-MiStudio-Agent": "mcp"})
    assert mcp.status_code == 403 and mcp.json()["detail"]["code"] == "approval_required", mcp.text
    agent = await _call("POST", path, {"acknowledgement": ACK}, {"X-MiStudio-Agent": "agent:miassist"})
    assert agent.status_code == 202 and agent.headers["X-MiStudio-Approval"] == "pending", agent.text
    (row,) = await _approvals()
    assert row.payload == {"_method": "POST", "_route": "/api/v1/wsp/experiments/{experiment_id}/import",
                           "experiment_id": verdicted.row.id, "acknowledgement": ACK}
    assert forge.requests == [] and verdicted.queued == []
    # The operator approves; the re-call with the id is spent once and queues once; a second use is refused.
    async with httpx.AsyncClient(transport=_asgi(), base_url="http://t") as operator:
        assert (await operator.post(f"/api/v1/mcp/approvals/{row.id}/approve")).status_code == 200
    again = {"X-MiStudio-Agent": "agent:miassist", APPROVAL_REQUEST_HEADER: row.id}
    first = await _call("POST", path, {"acknowledgement": ACK}, again)
    assert first.status_code == 202 and first.json()["status"] == "importing", first.text
    second = await _call("POST", path, {"acknowledgement": ACK}, again)
    assert second.status_code == 409, second.text
    assert len(verdicted.queued) == 1


@pytest.mark.asyncio
async def test_the_operator_imports_without_an_approval(async_session, sync_db, forge, verdicted):
    response = await _call("POST", f"/api/v1/wsp/experiments/{verdicted.row.id}/import", {"acknowledgement": ACK})
    assert response.status_code == 202 and len(verdicted.queued) == 1 and await _approvals() == []


# ── the bundle list and the bundle build's row ────────────────────────────────


@pytest.mark.asyncio
async def test_the_bundle_list_is_the_summary_view(async_session, sync_db):
    world = seed_probe(sync_db)
    bundle = ready_bundle(sync_db, world)
    other = seed_probe(sync_db)
    ready_bundle(sync_db, other)
    response = await _call("GET", f"/api/v1/wsp/bundles?probe_id={world.probe_id}")
    assert response.status_code == 200, response.text
    (listed,) = response.json()["bundles"]
    assert listed["bundle_id"] == bundle.id and listed["status"] == "ready" and "files" not in (listed["manifest"] or {})


def test_the_bundle_task_reports_its_stages_and_completes_its_row(async_session, sync_db, monkeypatch):
    from src.models.task_queue import TaskQueue
    from src.services import wsp_bundle
    from src.workers import jlens_progress, wsp_tasks

    world = seed_probe(sync_db)
    states = []

    def build(db, bundle_id, stage=None, **_):
        for name in wsp_bundle.BUILD_STAGES:
            stage(name)
            states.append(sync_db.query(TaskQueue.progress).filter(TaskQueue.task_id == "celery-b").scalar())
            sync_db.expire_all()
        return {"bundle_id": bundle_id, "status": "ready"}

    published = []
    monkeypatch.setattr(wsp_bundle, "build_bundle_row", build)
    monkeypatch.setattr(wsp_tasks.build_wsp_bundle, "update_state",
                        lambda task_id=None, state=None, meta=None: published.append(meta["progress_detail"]))
    assert jlens_progress.open_row(jlens_progress.WSP_BUNDLE_BUILD, world.probe_id, "celery-b", None, "probe_monitor")
    wsp_tasks.build_wsp_bundle.apply(kwargs={"bundle_id": "wsb_x"}, task_id="celery-b").get()
    assert [d["stage"] for d in published] == list(wsp_bundle.BUILD_STAGES)
    assert [d["stage_index"] for d in published] == [0, 1, 2, 3, 4] and {d["stage_count"] for d in published} == {5}
    assert states == [0.0, 20.0, 40.0, 60.0, 80.0]
    sync_db.expire_all()
    row = sync_db.query(TaskQueue).filter(TaskQueue.task_id == "celery-b").one()
    assert (row.status, row.progress, row.task_type) == ("completed", 100.0, "wsp_bundle_build")


def test_a_failed_build_fails_its_row_with_the_bundles_error(async_session, sync_db, monkeypatch):
    from src.models.task_queue import TaskQueue
    from src.models.wsp import WspBundle
    from src.services import wsp_bundle
    from src.workers import jlens_progress, wsp_tasks

    world = seed_probe(sync_db)
    bundle = WspBundle(probe_id=world.probe_id, status="failed", error="heldout_reused: scored 3 times")
    sync_db.add(bundle)
    sync_db.commit()
    monkeypatch.setattr(wsp_bundle, "build_bundle_row",
                        lambda db, bundle_id, **_: {"bundle_id": bundle_id, "status": "failed", "refused": {}})
    jlens_progress.open_row(jlens_progress.WSP_BUNDLE_BUILD, world.probe_id, "celery-f", None, "probe_monitor")
    wsp_tasks.build_wsp_bundle.apply(kwargs={"bundle_id": bundle.id}, task_id="celery-f").get()
    sync_db.expire_all()
    row = sync_db.query(TaskQueue).filter(TaskQueue.task_id == "celery-f").one()
    assert (row.status, row.error_message) == ("failed", "heldout_reused: scored 3 times")


@pytest.mark.asyncio
async def test_the_import_task_names_the_experiment(async_session, sync_db, forge, verdicted, monkeypatch):
    """The real `queue_import` behind the route: FR-8's checks (a recorder here), then ONE import task whose kwargs
    name the experiment, so the new probe records it; documents naming another bundle are refused, nothing queued.
    Control: drop `kwargs["experiment_id"]` in `queue_import` → red."""
    from src.api.v1.endpoints import wsp as wsp_route
    from src.api.v1.endpoints import wsp_experiments as route
    from src.services import wsp_import
    from src.workers import wsp_tasks

    monkeypatch.setattr(route, "queue_import", wsp_route.queue_import)
    checked_bundle = {"id": verdicted.bundle.id}
    monkeypatch.setattr(wsp_import, "check", lambda db, **kw: SimpleNamespace(
        bundle=SimpleNamespace(id=checked_bundle["id"]), parent=SimpleNamespace(id=verdicted.world.probe_id),
        run={"run_id": kw["run_document"]["run_id"]}, call=SimpleNamespace(id="wsc_1")))
    sent = []
    monkeypatch.setattr(wsp_tasks.import_wsp_candidate, "apply_async",
                        lambda kwargs=None, task_id=None, **_: sent.append(kwargs) or SimpleNamespace(id=task_id))
    path = f"/api/v1/wsp/experiments/{verdicted.row.id}/import"
    response = await _call("POST", path, {"acknowledgement": ACK})
    assert response.status_code == 202, response.text
    (kwargs,) = sent
    assert kwargs["experiment_id"] == verdicted.row.id and kwargs["acknowledgement"] == ACK
    assert set(kwargs) == {"run_document", "patch_manifest", "edit_npz_b64", "acknowledgement", "experiment_id"}
    checked_bundle["id"] = "wsb_someone_else"
    # The first import's row failed (else the second ask is `experiment_import_in_progress`, review W-2).
    from src.models.task_queue import TaskQueue

    sync_db.query(TaskQueue).filter(TaskQueue.task_id == response.json()["task_id"]).update({"status": "failed"})
    sync_db.commit()
    refused = await _call("POST", path, {"acknowledgement": ACK})
    assert refused.status_code == 409 and refused.json()["detail"]["code"] == "experiment_documents_mismatch"
    assert len(sent) == 1


def test_the_import_hands_the_experiment_to_the_new_probe(monkeypatch):
    """`import_candidate(..., experiment_id)` creates the probe with it (the experiment then reads `imported`)."""
    from src.services import wsp_import

    seen = []
    monkeypatch.setattr(wsp_import, "check", lambda db, **_: SimpleNamespace(bundle=None))
    monkeypatch.setattr(wsp_import, "bundle_captures", lambda db, bundle: [])

    class Stop(Exception):
        pass

    def create(db, checked, experiment_id=None):
        seen.append(experiment_id)
        raise Stop

    monkeypatch.setattr(wsp_import, "create_derived_probe", create)
    db = SimpleNamespace(rollback=lambda: None)
    with pytest.raises(Stop):
        wsp_import.import_candidate(db, run_document={}, patch_manifest={}, edit_npz=b"", experiment_id="wsx_1")
    assert seen == ["wsx_1"]


@pytest.mark.asyncio
async def test_a_derived_probe_serves_its_lineage(async_session, sync_db):
    """FR-9 / FTASKS 16.4: the probe report carries `derived_from` and `wsp_experiment_id`, which the page's lineage
    block reads; a trained probe's are null. Control: drop the fields from `ProbeMonitorSummary` → red."""
    from src.models.probe_monitor import ProbeMonitor
    from src.models.wsp import WspExperiment

    world = seed_probe(sync_db)
    parent = sync_db.get(ProbeMonitor, world.probe_id)
    experiment = WspExperiment(probe_id=parent.id, kind="repair", status="imported", origin="miworkbench")
    sync_db.add(experiment)
    sync_db.flush()
    lineage = {"parent_probe_id": parent.id, "parent_detector_digest": None, "patch_sha256": "b" * 64,
               "provider": "miwsp_engine", "provider_version": "0.1.0",
               "verdict": {"value": "improved", "run_sha256": "c" * 64}, "miforge_run_id": "wsr_7"}
    derived = ProbeMonitor(run_id=parent.run_id, layer=1, rule="mean", derived_from=lineage,
                           wsp_experiment_id=experiment.id)
    sync_db.add(derived)
    sync_db.commit()
    answer = (await _call("GET", f"/api/v1/probe-monitors/probes/{derived.id}")).json()
    assert answer["probe"]["derived_from"] == lineage and answer["probe"]["wsp_experiment_id"] == experiment.id
    trained = (await _call("GET", f"/api/v1/probe-monitors/probes/{parent.id}")).json()
    assert trained["probe"]["derived_from"] is None and trained["probe"]["wsp_experiment_id"] is None


@pytest.mark.asyncio
async def test_an_import_in_progress_is_not_queued_twice(async_session, sync_db, forge, verdicted):
    """Review W-2: the operator's second click while the first import is queued answers 409 and queues nothing; once
    that import failed, it may be asked again. Control: drop the in-progress check → red."""
    from src.models.task_queue import TaskQueue

    path = f"/api/v1/wsp/experiments/{verdicted.row.id}/import"
    first = await _call("POST", path, {"acknowledgement": ACK})
    assert first.status_code == 202 and len(verdicted.queued) == 1
    sync_db.add(TaskQueue(id="tq_1", task_id="celery-1", task_type="wsp_candidate_import",
                          entity_id=verdicted.world.probe_id, entity_type="probe_monitor", status="queued"))
    sync_db.commit()
    second = await _call("POST", path, {"acknowledgement": ACK})
    assert second.status_code == 409 and second.json()["detail"]["code"] == "experiment_import_in_progress"
    assert len(verdicted.queued) == 1
    # Review W-3 (I1b survived: `("queued", "running")` → `("queued",)` stayed green): a RUNNING import is in
    # progress too; the worker has taken it and a second click would still make a second probe.
    sync_db.query(TaskQueue).filter(TaskQueue.task_id == "celery-1").update({"status": "running"})
    sync_db.commit()
    running = await _call("POST", path, {"acknowledgement": ACK})
    assert running.status_code == 409 and running.json()["detail"]["code"] == "experiment_import_in_progress"
    assert running.json()["detail"]["task_id"] == "celery-1" and len(verdicted.queued) == 1
    sync_db.query(TaskQueue).filter(TaskQueue.task_id == "celery-1").update({"status": "failed"})
    sync_db.commit()
    third = await _call("POST", path, {"acknowledgement": ACK})
    assert third.status_code == 202 and len(verdicted.queued) == 2
