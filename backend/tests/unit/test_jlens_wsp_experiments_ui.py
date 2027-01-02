"""J-Lens WSP experiments in the UI (2026-12-23, UI and MCP parity): a J-Lens's experiments were reachable only by
miForge run or candidate id, and an experiment's candidate could be imported as a lens only from its three files.

* `GET /wsp/experiments/rows?lens_slug=` lists the experiments on a lens's J-Lens bundles (an experiment on a J-Lens
  bundle has no probe); `manage_wsp_experiment(action="list", lens_slug=…)` relays it.
* `POST /jlens/wsp/candidates/import` takes `experiment_id` instead of the documents: the route reads the verdict the
  experiment evaluated from miForge (`verdict_documents`), checks it as any lens import, and records the import's task
  on the experiment.

Fixtures differ by construction: two lenses with their own bundles and a probe bundle, each with experiments, so a
filter that ignores its argument or reads another column answers the wrong rows.
Controls: drop the `lens_slug` clause of `_filtered` → test_the_lens_filter_keeps_other_lenses_and_probes_out red;
drop the `lens_slug` relay line of the tool → test_the_tool_relays_lens_slug red; pass `run_document` through
unchanged in the route (ignore the experiment) → test_an_experiment_import_checks_the_verdict_snapshot red.
"""
from __future__ import annotations

import hashlib
from datetime import datetime, timedelta, timezone

import httpx
import pytest

from tests.support.wsp_forge import ready_bundle
from tests.support.wsp_world import seed_probe, sync_db  # noqa: F401 (fixture)

BASE = datetime(2026, 12, 1, tzinfo=timezone.utc)


async def _call(method: str, path: str, **kw):
    from src.main import app

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app, raise_app_exceptions=False),
                                 base_url="http://t") as client:
        return await client.request(method, path, **kw)


@pytest.fixture
def no_forge(monkeypatch):
    from src.core.config import settings

    monkeypatch.setattr(settings, "miforge_api_url", "")


def _lens_bundle(db, slug: str):
    from src.models.wsp import WspBundle

    sha = hashlib.sha256(f"lens-{slug}".encode()).hexdigest()
    bundle = WspBundle(lens_slug=slug, bundle_kind="jlens_layers", status="ready", bundle_sha256=sha,
                       sensitivity="unknown", capture_ids=[], manifest={"bundle_sha256": sha})
    db.add(bundle)
    db.commit()
    return bundle


def _experiment(db, bundle_id: str, tag: str, minute: int, *, probe_id=None, status="verdicted"):
    from src.models.wsp import WspExperiment

    row = WspExperiment(probe_id=probe_id, bundle_id=bundle_id, kind="repair", mode="session", status=status,
                        origin="miforge", miforge_run_id=f"wsp_{tag}", verdict_id=f"wsv_{tag}",
                        run={"status": "completed", "candidate_id": f"wspc_{tag}"},
                        verdict={"value": "improved"}, created_at=BASE + timedelta(minutes=minute))
    db.add(row)
    db.commit()
    return row.id


@pytest.fixture
def world(sync_db):
    lens_a = _lens_bundle(sync_db, "lens-a")
    lens_a2 = _lens_bundle(sync_db, "lens-a--second-cut")
    lens_b = _lens_bundle(sync_db, "lens-b")
    probe = seed_probe(sync_db)
    probe_bundle = ready_bundle(sync_db, probe)
    return {
        "a": [_experiment(sync_db, lens_a.id, "aaaaaaaa0001", 1), _experiment(sync_db, lens_a.id, "aaaaaaaa0002", 2)],
        "a2": [_experiment(sync_db, lens_a2.id, "aaaaaaaa0003", 3)],
        "b": [_experiment(sync_db, lens_b.id, "bbbbbbbb0001", 4)],
        "probe": [_experiment(sync_db, probe_bundle.id, "cccccccc0001", 5, probe_id=probe.probe_id)],
    }


# ── the list ──────────────────────────────────────────────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_the_lens_filter_keeps_other_lenses_and_probes_out(async_session, world, no_forge):
    body = (await _call("GET", "/api/v1/wsp/experiments/rows?lens_slug=lens-a")).json()
    assert [r["id"] for r in body["rows"]] == world["a"][::-1] and body["total"] == 2
    other = (await _call("GET", "/api/v1/wsp/experiments/rows?lens_slug=lens-b")).json()
    assert [r["id"] for r in other["rows"]] == world["b"]
    assert [r["probe_id"] for r in other["rows"]] == [None]


@pytest.mark.asyncio
async def test_a_lens_alone_satisfies_the_filter_rule(async_session, world, no_forge):
    response = await _call("GET", "/api/v1/wsp/experiments/rows?lens_slug=no-such-lens")
    assert response.status_code == 200 and response.json()["rows"] == []


@pytest.mark.asyncio
async def test_the_tool_relays_lens_slug(monkeypatch):
    from src.mcp_server.tools import wsp_experiments as tool_module

    calls = []

    class Client:
        async def get(self, path, params=None, **kw):
            calls.append((path, dict(params or kw)))
            return {"rows": [], "total": 0, "limit": 20, "offset": 0, "next_offset": None}

    tools = {}

    class Server:
        def tool(self, *a, **k):
            def deco(fn):
                tools[fn.__name__] = fn
                return fn
            return deco

    from tests.support.fake_clients import workbench_over

    tool_module.register(Server(), workbench_over(Client(), complete=True), None)
    await tools["manage_wsp_experiment"](action="list", lens_slug="lens-a")
    assert calls == [("/wsp/experiments/rows", {"lens_slug": "lens-a"})]
    refused = await tools["manage_wsp_experiment"](action="list", lens_slug="lens-a", full=True)
    assert refused["refused"] == "argument_not_for_action" and len(calls) == 1


# ── the import by experiment ──────────────────────────────────────────────────────────────────────────────────────


class _Stop(Exception):
    pass


@pytest.fixture
def import_seams(monkeypatch):
    """`verdict_documents` answers a snapshot that differs from anything the body could carry; `check_lens` records
    what it was given and refuses, so nothing reaches a card."""
    from src.api.v1.endpoints import jlens_wsp_import as route
    from src.services import jlens_wsp_import as service
    from src.services import wsp_import

    seen = {}

    async def fake_documents(experiment, *, with_arrays):
        seen["documents_for"] = (experiment.id, experiment.verdict_id, with_arrays)
        return ({"snapshot_of": experiment.verdict_id, "candidate_id": experiment.run["candidate_id"]},
                {"manifest_of": experiment.id}, None)

    def fake_arrays(candidate_id, run_document):
        seen["arrays_for"] = candidate_id
        return b"npz"

    def fake_check(session, svc, *, run_document, patch_manifest, edit_npz, acknowledgement):
        seen["check"] = (run_document, patch_manifest, edit_npz)
        raise wsp_import.ImportRefused("jlens_wsp_bundle_unknown", "the test stops before the card")

    monkeypatch.setattr(route, "verdict_documents", fake_documents)
    monkeypatch.setattr(service, "candidate_arrays", fake_arrays)
    monkeypatch.setattr(service, "check_lens", fake_check)
    return seen


@pytest.mark.asyncio
async def test_an_experiment_import_checks_the_verdict_snapshot(async_session, world, import_seams):
    experiment_id = world["a"][0]
    response = await _call("POST", "/api/v1/jlens/wsp/candidates/import",
                           json={"experiment_id": experiment_id, "band_prompts": ["a prompt"]})
    assert response.json()["detail"]["code"] == "jlens_wsp_bundle_unknown", response.text
    assert import_seams["documents_for"] == (experiment_id, "wsv_aaaaaaaa0001", False)
    assert import_seams["arrays_for"] == "wspc_aaaaaaaa0001"
    assert import_seams["check"] == ({"snapshot_of": "wsv_aaaaaaaa0001", "candidate_id": "wspc_aaaaaaaa0001"},
                                     {"manifest_of": experiment_id}, b"npz")


@pytest.mark.asyncio
async def test_a_probe_experiment_is_not_imported_as_a_lens(async_session, world, import_seams):
    response = await _call("POST", "/api/v1/jlens/wsp/candidates/import",
                           json={"experiment_id": world["probe"][0], "band_prompts": ["a prompt"]})
    assert response.status_code == 409 and response.json()["detail"]["code"] == "experiment_not_jlens"
    assert "documents_for" not in import_seams


@pytest.mark.asyncio
async def test_an_unverdicted_experiment_is_refused(async_session, sync_db, import_seams):
    bundle = _lens_bundle(sync_db, "lens-c")
    running = _experiment(sync_db, bundle.id, "dddddddd0001", 9, status="running")
    response = await _call("POST", "/api/v1/jlens/wsp/candidates/import",
                           json={"experiment_id": running, "band_prompts": ["a prompt"]})
    assert response.status_code == 409 and response.json()["detail"]["code"] == "experiment_not_verdicted"


@pytest.mark.asyncio
async def test_experiment_id_excludes_the_documents(async_session, world, import_seams):
    response = await _call("POST", "/api/v1/jlens/wsp/candidates/import",
                           json={"experiment_id": world["a"][0], "band_prompts": ["p"],
                                 "candidate_id": "wspc_aaaaaaaa0001"})
    assert response.status_code == 422
    neither = await _call("POST", "/api/v1/jlens/wsp/candidates/import", json={"band_prompts": ["p"]})
    assert neither.status_code == 422


# ── the experiment follows its lens import (2026-12-23 debt 1) ────────────────────────────────────────────────────


@pytest.fixture
def queue_seams(monkeypatch, import_seams):
    """The checks pass; the task is recorded, not sent."""
    from types import SimpleNamespace

    from src.api.v1.endpoints import jlens as jlens_endpoints
    from src.services import gpu_dispatch
    from src.services import jlens_wsp_import as service
    from src.workers import jlens_progress

    sent = []
    parent = SimpleNamespace(slug="lens-a", model_slug="lens-a")
    monkeypatch.setattr(service, "check_lens", lambda *a, **k: SimpleNamespace(
        parent=parent, derived_slug="lens-a--wsp-bbbbbbbb", path="partial", full_reasons=[], edited_layers=[1],
        candidate_facts=lambda: {"verdict": "improved", "acquisition": False, "out_of_scope": False,
                                 "relative_l2": 0.01, "tensor_class": "internal"}))

    def gpu_delay(task, gpu_request=None):
        def send(**kwargs):
            sent.append(kwargs)
            return SimpleNamespace(id="t_lens_import")
        return send

    async def model_for_lens(db, ref):
        return SimpleNamespace(id="m_tiny")

    monkeypatch.setattr(gpu_dispatch, "gpu_delay", gpu_delay)
    monkeypatch.setattr(jlens_endpoints, "_model_for_lens", model_for_lens)
    monkeypatch.setattr(jlens_progress, "open_row", lambda *a, **k: "tq_1")
    return sent


@pytest.mark.asyncio
async def test_an_experiment_import_hands_its_experiment_to_the_task(async_session, world, queue_seams):
    experiment_id = world["a"][1]
    response = await _call("POST", "/api/v1/jlens/wsp/candidates/import",
                           json={"experiment_id": experiment_id, "band_prompts": ["a prompt"]})
    assert response.status_code == 202, response.text
    assert len(queue_seams) == 1 and queue_seams[0]["experiment_id"] == experiment_id
    assert queue_seams[0]["candidate_id"] == "wspc_aaaaaaaa0002"


def test_mark_lens_imported_moves_the_experiment_and_names_the_lens(sync_db, world):
    from src.models.wsp import WspExperiment
    from src.services import wsp_experiments

    target, other = world["a"]
    sync_db.query(WspExperiment).filter(WspExperiment.id == target).update(
        {"import_acknowledgement": {"acknowledgement": None, "task_id": "t_lens_import"}})
    sync_db.commit()
    wsp_experiments.mark_lens_imported(sync_db, target, "lens-a--wsp-bbbbbbbb")
    sync_db.expire_all()
    row = sync_db.query(WspExperiment).filter(WspExperiment.id == target).one()
    assert row.status == "imported"
    answer = wsp_experiments.view(sync_db, row)
    assert answer["imported_lens_slug"] == "lens-a--wsp-bbbbbbbb"
    assert answer["import_acknowledgement"]["task_id"] == "t_lens_import"
    untouched = sync_db.query(WspExperiment).filter(WspExperiment.id == other).one()
    assert untouched.status == "verdicted" and wsp_experiments.view(sync_db, untouched)["imported_lens_slug"] is None


def _run_worker(monkeypatch, *, outcome, experiment_id="wsx_aaaaaaaa0001"):
    """The lens import task over a fake model and DB; `outcome` is the import's answer, or an exception to raise."""
    from contextlib import contextmanager
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    from src.core import database
    from src.services import jlens_model_registry, jlens_wsp_import, wsp_experiments
    from src.workers import jlens_progress
    from src.workers.jlens_wsp_import_tasks import import_jlens_wsp_candidate_task as task

    db = MagicMock()
    db.query.return_value.filter.return_value.first.return_value = SimpleNamespace(id="m_tiny")

    @contextmanager
    def fake_db():
        yield db

    marked, rows = [], []

    def do_import(db, service, **kw):
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome

    monkeypatch.setattr(database, "get_sync_db", fake_db)
    monkeypatch.setattr(jlens_model_registry, "estimate_weights_mb", lambda record: 1)
    monkeypatch.setattr(jlens_model_registry, "load_for_readout",
                        lambda record, placement=None: SimpleNamespace(d_model=4, n_vocab=50))
    monkeypatch.setattr(jlens_progress, "place_on_card", lambda *a, **k: None)
    monkeypatch.setattr(jlens_progress, "release_card", lambda placement: None)
    monkeypatch.setattr(jlens_progress, "update_row", lambda *a, **k: rows.append(k))
    monkeypatch.setattr(jlens_wsp_import, "candidate_arrays", lambda cid, run_document: b"DENSE")
    monkeypatch.setattr(jlens_wsp_import, "import_lens_candidate", do_import)
    monkeypatch.setattr(wsp_experiments, "mark_lens_imported", lambda db, eid, slug: marked.append((eid, slug)))
    monkeypatch.setattr(task, "update_state", MagicMock())
    try:
        result = task.run(model_id="m_tiny", run_document={}, patch_manifest={}, edit_npz_b64=None,
                          band_prompts=["p"], candidate_id="wspc_aaaaaaaa0001", experiment_id=experiment_id)
    except Exception as exc:  # noqa: BLE001
        result = exc
    return result, marked


def test_a_completed_lens_import_marks_its_experiment(monkeypatch):
    result, marked = _run_worker(monkeypatch, outcome={"slug": "lens-a--wsp-bbbbbbbb"})
    assert result == {"slug": "lens-a--wsp-bbbbbbbb"}
    assert marked == [("wsx_aaaaaaaa0001", "lens-a--wsp-bbbbbbbb")]


def test_an_import_without_an_experiment_marks_nothing(monkeypatch):
    _, marked = _run_worker(monkeypatch, outcome={"slug": "x"}, experiment_id=None)
    assert marked == []


def test_a_refused_or_failed_lens_import_does_not_mark_its_experiment(monkeypatch):
    from src.services import wsp_import

    result, marked = _run_worker(monkeypatch, outcome=wsp_import.ImportRefused("jlens_wsp_parent_changed", "no"))
    assert result["refused"] == "jlens_wsp_parent_changed" and marked == []
    result, marked = _run_worker(monkeypatch, outcome=RuntimeError("the card fell over"))
    assert isinstance(result, RuntimeError) and marked == []
