"""051-B tasks 3.2, 3.3, 3.5 (FR-051.11 to FR-051.13; FTDD §5): the export route, the reads, the task's refusals.

The route is driven through the real app (`src.main.app`): the gate dependency (`export_miserver`) runs first, the
approval gate second, and the dispatch is counted with its payload. Each refusal is asserted to queue nothing.

Controls (`0xcc/reviews/051_implementation_controls_2026-12-12.md`): M12 removes the gate dependency from the route
(`::test_the_gate_refuses_first_and_queues_nothing` red); M13 makes the task's recheck a non-export path class
(`::test_identity_unrecorded` red).
"""
from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

import httpx
import pytest

from src.services import jlens_handoff_builder as hb
from src.services.jlens_gate import JLensRefusal
from src.services.jlens_identity import file_digest
from src.workers import jlens_handoff_tasks as T
from tests.support.jlens_gate_fixtures import make_artifact, record_gate
from tests.unit.test_jlens_gate_record import _model, registry  # noqa: F401 (fixture)
from tests.unit.test_jlens_handoff_builder import record


def _asgi():
    from src.main import app

    return httpx.ASGITransport(app=app, raise_app_exceptions=False)


def _publish(ref, local=None):
    from src.services import jlens_publications

    jlens_publications.record(ref.directory, {"repo": "o/r", "revision": "a" * 40, "path_in_repo": ref.slug,
                                              "files": ["f"], "local_lens_sha256": local or file_digest(ref.lens_path),
                                              "shipped_lens_sha256": "2" * 64}, "operator")


def _records(ref, *records_):
    for r in records_:
        r["lens_sha256"] = file_digest(ref.lens_path)
    (ref.directory / "interventions.json").write_text(json.dumps(list(records_)))


async def _post(body):
    from src.workers import jlens_progress

    with patch.object(T.build_jlens_handoff_task, "delay", return_value=MagicMock(id="t-ho")) as delay, \
            patch.object(jlens_progress, "open_row") as open_row:
        async with httpx.AsyncClient(transport=_asgi(), base_url="http://t") as client:
            response = await client.post("/api/v1/jlens/handoffs", json=body)
    return response, delay, open_row


@pytest.mark.asyncio
async def test_the_operators_export_queues_once_with_the_ticket(async_session, registry):
    ref = make_artifact(registry, "org/ho")
    model_id = await _model(async_session, "org/ho")
    record_gate(ref, "go", model_id=model_id)
    _publish(ref)
    good = record()
    _records(ref, good)
    key = hb.record_key(good)
    response, delay, open_row = await _post({"model_id": model_id, "profile_record_keys": [key],
                                             "positions_scope": {key: "prompt"},
                                             "profile_names": {key: "  cisco-juniper-16-23 "}})
    assert response.status_code == 202, response.text
    assert response.json() == {"task_id": "t-ho", "model_id": model_id, "slug": ref.slug, "queue": "extraction"}
    assert delay.call_count == 1
    kwargs = delay.call_args.kwargs
    assert kwargs == {"model_id": model_id, "lens_id": ref.slug, "watchlist_ids": [], "profile_record_keys": [key],
                      "acknowledge_unvalidated": {}, "positions_scope": {key: "prompt"}, "test_vector_tolerance": None,
                      # Demo gap G1: the chosen name, trimmed, rides to the task (which keeps it beside the handoff).
                      "profile_names": {key: "cisco-juniper-16-23"},
                      "gpu_request": "auto", "requested_by": "operator",
                      "gate_ticket": {"applies": True, "slug": ref.slug, "lens_sha256": file_digest(ref.lens_path)}}
    assert open_row.call_count == 1 and open_row.call_args.args[:3] == ("jlens_handoff_export", model_id, "t-ho")


@pytest.mark.asyncio
async def test_the_gate_refuses_first_and_queues_nothing(async_session, registry):
    """M12: no gate recorded → `jlens_ungated` from the dependency; an unrecorded identity → refused too."""
    ref = make_artifact(registry, "org/nogate")
    model_id = await _model(async_session, "org/nogate")
    _publish(ref)
    response, delay, _ = await _post({"model_id": model_id})
    assert response.status_code == 409 and response.json()["detail"]["code"] == "jlens_ungated", response.text
    assert delay.call_count == 0
    make_artifact(registry, "org/noid", identity=None)
    noid = await _model(async_session, "org/noid")
    response, delay, _ = await _post({"model_id": noid})
    assert response.json()["detail"]["code"] == "jlens_identity_unrecorded" and delay.call_count == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("case, code, status", [
    ("unpublished", "jlens_not_published", 409),
    ("republished_other_file", "jlens_publication_stale", 409),
    ("weak_record", "jlens_profile_unvalidated", 409),
    ("unknown_record", "jlens_profile_unknown", 404),
])
async def test_what_is_knowable_is_refused_before_the_queue(async_session, registry, case, code, status):
    repo = f"org/{case.replace('_', '-')}"
    ref = make_artifact(registry, repo)
    model_id = await _model(async_session, repo)
    record_gate(ref, "go", model_id=model_id)
    if case != "unpublished":
        _publish(ref, local="9" * 64 if case == "republished_other_file" else None)
    weak = record(separated=False)
    _records(ref, weak)
    keys = {"weak_record": [hb.record_key(weak)], "unknown_record": ["ir_0000000000000000"]}.get(case, [])
    response, delay, _ = await _post({"model_id": model_id, "profile_record_keys": keys})
    assert response.status_code == status, response.text
    assert response.json()["detail"]["code"] == code
    assert delay.call_count == 0


@pytest.mark.asyncio
async def test_a_lens_id_of_no_lens_of_this_model_is_refused(async_session, registry):
    ref = make_artifact(registry, "org/lid")
    model_id = await _model(async_session, "org/lid")
    record_gate(ref, "go", model_id=model_id)
    _publish(ref)
    response, delay, _ = await _post({"model_id": model_id, "lens_id": "other--model"})
    assert response.status_code == 404 and delay.call_count == 0
    ok, delay, _ = await _post({"model_id": model_id, "lens_id": ref.slug})
    assert ok.status_code == 202 and delay.call_args.kwargs["lens_id"] == ref.slug


@pytest.mark.asyncio
async def test_list_and_read(async_session, registry):
    from tests.unit.test_jlens_handoff_builder import build, watchlist

    ref = make_artifact(registry, "org/lr")
    _publish(ref)
    weak = record(rung=1)
    _records(ref, weak)
    doc = build(watchlists=[watchlist()])
    hb.write(ref.directory, doc)
    async with httpx.AsyncClient(transport=_asgi(), base_url="http://t") as client:
        listed = await client.get(f"/api/v1/jlens/artifacts/{ref.slug}/handoffs")
        read = await client.get(f"/api/v1/jlens/handoffs/{doc['handoff_id']}")
        missing = await client.get("/api/v1/jlens/handoffs/ho_0000000000000000")
    body = listed.json()
    assert listed.status_code == 200, listed.text
    assert [h["handoff_id"] for h in body["handoffs"]] == [doc["handoff_id"]]
    # The fixture document names another lens file: it is served marked stale, never as current.
    assert body["handoffs"][0]["stale"] is True
    assert body["readiness"]["publication_current"] is True and body["readiness"]["refusal"] is None
    assert [p["record_key"] for p in body["readiness"]["profiles"]] == [hb.record_key(weak)]
    assert body["readiness"]["profiles"][0]["needs_acknowledgement"] is True
    assert read.status_code == 200 and read.json()["document"] == doc and read.json()["stale"] is True
    assert read.json()["warning"]
    assert missing.status_code == 404


# ── the task ───────────────────────────────────────────────────────────────────────────────────────────────────


@pytest.fixture
def worker_registry(tmp_path, monkeypatch):
    from pathlib import Path

    from src.core.config import Settings
    from src.services.jlens_identity import clear_digest_cache
    from tests.support.jlens_gate_fixtures import loaded_weights

    clear_digest_cache()
    monkeypatch.setattr(Settings, "jlens_artifacts_dir", property(lambda self: Path(tmp_path)))
    loaded_weights(monkeypatch)
    yield tmp_path
    clear_digest_cache()


class Claimed(Exception):
    pass


def _run_task(ref, ticket, **kwargs):
    from types import SimpleNamespace

    from src.workers import jlens_progress
    from tests.unit.test_jlens_gate_workers import _db

    row = SimpleNamespace(id="m_1", repo_id="org/task", name="org/task")
    claim = MagicMock(side_effect=Claimed())
    with patch("src.core.database.get_sync_db", _db(row)), patch.object(jlens_progress, "place_on_card", claim), \
            patch.object(jlens_progress, "update_row", MagicMock()), \
            patch.object(jlens_progress, "mark_running", MagicMock()):
        try:
            T.build_jlens_handoff_task.run(model_id="m_1", gate_ticket=ticket, **kwargs)
        except Claimed:
            return claim, None
        except JLensRefusal as refusal:
            return claim, refusal
    return claim, None


def _ticket(ref):
    return {"applies": True, "slug": ref.slug, "lens_sha256": file_digest(ref.lens_path)}


def test_identity_unrecorded(worker_registry):
    """M13: a lens that records no weights identity is refused by the task, before any card is claimed."""
    ref = make_artifact(worker_registry, "org/task", identity=None)
    claim, refused = _run_task(ref, _ticket(ref))
    assert refused is not None and refused.code == "jlens_identity_unrecorded"
    assert claim.call_count == 0


def test_the_task_rechecks_gate_and_publication_before_the_card(worker_registry):
    ref = make_artifact(worker_registry, "org/task")
    claim, refused = _run_task(ref, _ticket(ref))
    assert refused.code == "jlens_ungated" and claim.call_count == 0
    record_gate(ref, "go", model_id="m_1")
    claim, refused = _run_task(ref, _ticket(ref))
    assert refused.code == "jlens_not_published" and claim.call_count == 0
    _publish(ref)
    with patch("src.services.jspace_documents.artifact_document", MagicMock()), \
            patch("src.services.jspace_documents.dump_document", MagicMock(return_value={})):
        claim, refused = _run_task(ref, _ticket(ref))
    assert refused is None and claim.call_count == 1, "a good ticket and a current publication reach the card"


# ── review 051-B (2026-12-12) ──────────────────────────────────────────────────────────────────────────────────


def _published_go(worker_registry, slug):
    ref = make_artifact(worker_registry, slug)
    record_gate(ref, "go", model_id="m_1")
    _publish(ref)
    return ref


def test_the_task_refuses_an_unknown_profile_before_the_card(worker_registry):
    """Review O12: the task re-checks the named records BEFORE a card is claimed or the model loads."""
    ref = _published_go(worker_registry, "org/task")
    with patch("src.services.jspace_documents.artifact_document", MagicMock()), \
            patch("src.services.jspace_documents.dump_document", MagicMock(return_value={})):
        claim, refused = _run_task(ref, _ticket(ref), profile_record_keys=["ir_0000000000000000"])
    assert refused is not None and refused.code == "jlens_profile_unknown"
    assert claim.call_count == 0


def test_a_refit_while_building_is_refused_and_nothing_is_written(worker_registry):
    """Review O5: the lens file changing while the model loaded refuses `jlens_lens_changed_since_queued`; the
    document describing the old file is never written."""
    from types import SimpleNamespace

    from src.workers import jlens_progress
    from tests.unit.test_jlens_gate_workers import _db

    ref = _published_go(worker_registry, "org/task")

    def refit(*_a, **_k):
        ref.lens_path.write_bytes(ref.lens_path.read_bytes() + b"\0")
        from src.services.jlens_identity import clear_digest_cache
        clear_digest_cache()
        return {"handoff_id": "ho_" + "0" * 16, "watchlists": [], "profiles": [], "lens_gate": "go"}

    row = SimpleNamespace(id="m_1", repo_id="org/task", name="org/task")
    write = MagicMock()
    with patch("src.core.database.get_sync_db", _db(row)), \
            patch.object(jlens_progress, "place_on_card", MagicMock(return_value=None)), \
            patch.object(jlens_progress, "update_row", MagicMock()), \
            patch.object(jlens_progress, "mark_running", MagicMock()), \
            patch.object(jlens_progress, "release_card", MagicMock()), \
            patch.object(jlens_progress, "complete_as", MagicMock()), \
            patch("src.services.jspace_documents.artifact_document", MagicMock()), \
            patch("src.services.jspace_documents.dump_document", MagicMock(return_value={})), \
            patch("src.services.jlens_model_registry.load_for_readout", MagicMock()), \
            patch("src.api.v1.endpoints.jlens._jacobian_transport", MagicMock()), \
            patch("src.services.jlens_readout_service.ReadoutService", MagicMock()), \
            patch.object(hb, "build", MagicMock(side_effect=refit)) as build, patch.object(hb, "write", write):
        with pytest.raises(JLensRefusal) as exc:
            T.build_jlens_handoff_task.run(model_id="m_1", gate_ticket=_ticket(ref))
    assert build.call_count == 1
    assert exc.value.code == "jlens_lens_changed_since_queued"
    assert write.call_count == 0
