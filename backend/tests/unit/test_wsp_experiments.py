"""ENH-010 044 FR-12, FR-13 (FTASKS 13.2–13.4; train W-2): the experiment driver, `services/wsp_experiments.py`, on the
test database against a fake miForge in miForge's wire shapes (`tests/support/wsp_forge.py`).

Each FPRD acceptance test by name, with payload and call count:

* the start is ONE `POST /api/v1/wsp/runs` with EXACTLY miForge's eleven-key body (`construct` sent as `create`, the
  caller's reference the experiment id, no `probe_id`), only once miForge has imported the bundle; a start refused
  `wsp_bundle_not_imported` goes back to polling the import;
* miForge's pending approval is relayed with `decide_in: "miforge"`; the run id is read from the approval's `result`;
* a candidate is evaluated ONCE, by this app, on the `wsp` worker; the verdict id it returned is stored;
* refusals before anything is written: sensitivity changed since the build, an external endpoint for a bundle that is
  not `not_sensitive`;
* a program-mode run is its digest and re-runs, never its source; a use count of ours above miForge's is flagged;
* every request carries `X-Miforge-Agent: agent:miworkbench`;
* a run started in miForge on our bundle is found once (`origin: miforge`) and never evaluated on its own;
* the beat is wired (`advance-wsp-experiments` on `wsp`).

Controls (record `0xcc/reviews/train_w2_wsp_ui_2026-11-28.md`): drop `primary_sets` from `start_body` → red; skip the
evaluate dispatch → red; store no verdict id → red; start without the import → red; reuse the bundle's sensitivity
for the stale check → red; drop the beat entry → red.
"""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from tests.support.wsp_forge import FakeForge, forge_client, ready_bundle, start_request, verdict_doc
from tests.support.wsp_world import seed_probe, sync_db  # noqa: F401 (fixture)

START_KEYS = {"bundle", "kind", "mode", "task", "endpoint_id", "budgets", "change_limits", "observation_tools",
              "primary_sets", "sensitivity", "caller_ref", "objective"}


@pytest.fixture
def forge(monkeypatch):
    return FakeForge().install(monkeypatch)


@pytest.fixture
def dispatched(monkeypatch):
    """Every `evaluate_wsp_experiment` send, by kwargs and Celery id (the task itself is run by the tests that need
    it)."""
    from src.workers import wsp_tasks

    sent = []
    monkeypatch.setattr(wsp_tasks.evaluate_wsp_experiment, "apply_async",
                        lambda kwargs=None, task_id=None, **_: sent.append((kwargs, task_id))
                        or SimpleNamespace(id=task_id))
    return sent


def _advance(db, experiment_id, times=1):
    from src.services import wsp_experiments as wx

    with forge_client() as client:
        for _ in range(times):
            wx.advance(db, client, experiment_id, force=True)
    db.expire_all()


def _row(db, experiment_id):
    from src.models.wsp import WspExperiment

    db.expire_all()
    return db.query(WspExperiment).filter(WspExperiment.id == experiment_id).one()


def _start(db, world, bundle, **over):
    from src.services import wsp_experiments as wx

    with forge_client() as client:
        return wx.create(db, client, start_request(world, bundle, **over)).id


# ── the start ─────────────────────────────────────────────────────────────────


def test_one_miforge_post_with_the_exact_body(sync_db, forge, dispatched):
    world = seed_probe(sync_db)
    bundle = ready_bundle(sync_db, world)
    experiment_id = _start(sync_db, world, bundle)
    assert _row(sync_db, experiment_id).status == "importing_bundle"   # the import was asked; nothing started
    assert forge.calls("POST", r"/wsp/runs$") == []
    _advance(sync_db, experiment_id, times=3)
    (start,) = forge.calls("POST", r"/wsp/runs$")
    body = json.loads(start.content)
    assert set(body) == START_KEYS and "probe_id" not in body
    assert body == {"bundle": {"owner": "miworkbench", "bundle_id": bundle.id, "bundle_sha256": bundle.bundle_sha256},
                    "kind": "repair", "mode": "session", "task": "cut false alarms", "endpoint_id": "ep_local",
                    "budgets": {}, "change_limits": {}, "observation_tools": [], "primary_sets": ["eval-a"],
                    "sensitivity": "unknown", "caller_ref": experiment_id,
                    "objective": "fewer false alarms on everyday text"}
    assert len(forge.calls("POST", r"/wsp/bundles/import$")) == 1


def test_import_before_start(sync_db, forge, dispatched):
    """A start before miForge holds the bundle is never sent; a start refused `wsp_bundle_not_imported` goes back to
    polling the import and is sent again only after an imported read."""
    forge.not_imported_starts, forge.import_reads_until_imported = 1, 0
    world = seed_probe(sync_db)
    experiment_id = _start(sync_db, world, ready_bundle(sync_db, world))
    _advance(sync_db, experiment_id)           # importing → imported → start refused 409
    row = _row(sync_db, experiment_id)
    assert row.status == "importing_bundle" and row.error is None
    assert len(forge.calls("POST", r"/wsp/runs$")) == 1
    _advance(sync_db, experiment_id)
    assert _row(sync_db, experiment_id).status == "pending_approval"
    gets = [r.url.path for r in forge.requests if r.method == "GET" and "/wsp/bundles/" in r.url.path]
    assert len(gets) >= 3 and len(forge.calls("POST", r"/wsp/runs$")) == 2


def test_construct_is_sent_as_create(sync_db, forge, dispatched):
    world = seed_probe(sync_db)
    experiment_id = _start(sync_db, world, ready_bundle(sync_db, world), kind="construct")
    _advance(sync_db, experiment_id, times=2)
    assert json.loads(forge.calls("POST", r"/wsp/runs$")[0].content)["kind"] == "create"
    assert _row(sync_db, experiment_id).kind == "create"


def test_pending_answer_is_relayed_with_decide_in(sync_db, forge, dispatched):
    world = seed_probe(sync_db)
    experiment_id = _start(sync_db, world, ready_bundle(sync_db, world))
    _advance(sync_db, experiment_id, times=2)
    row = _row(sync_db, experiment_id)
    assert row.status == "pending_approval" and row.miforge_run_id is None
    relayed = {"approval_id": "ap_1", "status": "pending", "action": "wsp_session",
               "expires_at": "2026-11-29T00:00:00+00:00", "request_digest": "sha256:" + "e" * 64, "decide_in": "miforge"}
    assert {k: row.approval.get(k) for k in relayed} == relayed


def test_run_id_read_from_the_approval_result(sync_db, forge, dispatched):
    world = seed_probe(sync_db)
    experiment_id = _start(sync_db, world, ready_bundle(sync_db, world))
    _advance(sync_db, experiment_id, times=2)
    _advance(sync_db, experiment_id)
    assert _row(sync_db, experiment_id).status == "pending_approval"   # still pending in miForge
    forge.approval_status, forge.approval_result = "executed", {"run_id": "wsr_7", "request_sha256": "9" * 64}
    forge.add_run("wsr_7", caller_ref=experiment_id)
    _advance(sync_db, experiment_id)
    row = _row(sync_db, experiment_id)
    assert (row.status, row.miforge_run_id) == ("running", "wsr_7")
    assert row.run["status"] == "running" and row.run["progress"]["calls"] == 4


def test_a_rejected_approval_ends_the_experiment_refused(sync_db, forge, dispatched):
    world = seed_probe(sync_db)
    experiment_id = _start(sync_db, world, ready_bundle(sync_db, world))
    _advance(sync_db, experiment_id, times=2)
    forge.approval_status = "rejected"
    _advance(sync_db, experiment_id)
    row = _row(sync_db, experiment_id)
    assert row.status == "refused" and "rejected" in row.error


# ── the run, the evaluation, the verdict ──────────────────────────────────────


def _to_running(db, forge, world, **start):
    experiment_id = _start(db, world, ready_bundle(db, world), **start)
    _advance(db, experiment_id, times=2)
    assert _row(db, experiment_id).status == "pending_approval"
    # miForge runs the approved start: the run exists only from here (review W-2: a run carrying this caller_ref
    # BEFORE the start is a start whose answer was lost, and is adopted instead of starting again).
    forge.approval_status, forge.approval_result = "executed", {"run_id": "wsr_7", "request_sha256": "9" * 64}
    forge.add_run("wsr_7", caller_ref=experiment_id)
    _advance(db, experiment_id)
    assert _row(db, experiment_id).status == "running"
    return experiment_id


def test_evaluate_is_called_once_per_candidate(sync_db, forge, dispatched):
    from src.models.task_queue import TaskQueue
    from src.workers import wsp_tasks

    world = seed_probe(sync_db)
    experiment_id = _to_running(sync_db, forge, world)
    forge.finish("wsr_7")
    _advance(sync_db, experiment_id, times=3)
    row = _row(sync_db, experiment_id)
    assert row.status == "evaluating" and row.run["candidate_id"] == "wspc_000000000001"
    assert dispatched == [({"experiment_id": experiment_id}, row.evaluation_task_id)]
    task = sync_db.query(TaskQueue).filter(TaskQueue.task_id == row.evaluation_task_id).one()
    assert (task.task_type, task.entity_id, task.status) == ("wsp_experiment_evaluation", world.probe_id, "queued")
    # The task, run as the `wsp` worker runs it: ONE evaluate call, with the run's request digest.
    forge.evaluate_verdict = verdict_doc("wsv_mine")
    wsp_tasks.evaluate_wsp_experiment.apply(kwargs={"experiment_id": experiment_id},
                                            task_id=row.evaluation_task_id).get()
    (call,) = forge.calls("POST", r"/evaluate$")
    assert call.url.path == "/api/v1/wsp/candidates/wspc_000000000001/evaluate"
    assert json.loads(call.content) == {"request_sha256": "d" * 64}
    _advance(sync_db, experiment_id, times=3)
    assert len(forge.calls("POST", r"/evaluate$")) == 1 and len(dispatched) == 1
    sync_db.expire_all()
    assert sync_db.query(TaskQueue).filter(TaskQueue.task_id == row.evaluation_task_id).one().status == "completed"


def test_verdict_id_is_stored(sync_db, forge, dispatched):
    from src.services import wsp_experiments as wx

    world = seed_probe(sync_db)
    experiment_id = _to_running(sync_db, forge, world)
    forge.finish("wsr_7")
    _advance(sync_db, experiment_id)
    forge.evaluate_verdict = verdict_doc("wsv_mine", uses=1)
    with forge_client() as client:
        wx.evaluate(sync_db, client, experiment_id)
    row = _row(sync_db, experiment_id)
    assert (row.status, row.verdict_id, row.verdict["value"]) == ("verdicted", "wsv_mine", "improved")
    assert row.heldout_uses == {"eval-a": 1}
    # A later verdict on the same candidate in miForge changes nothing here: the import takes THIS one (P71).
    forge.runs["wsr_7"]["document"]["verdict"] = verdict_doc("wsv_later")
    _advance(sync_db, experiment_id)
    assert _row(sync_db, experiment_id).verdict_id == "wsv_mine"


def test_a_failed_evaluation_waits_for_the_operator(sync_db, forge, dispatched):
    from src.services import miforge_wsp_client as mc
    from src.services import wsp_experiments as wx

    world = seed_probe(sync_db)
    experiment_id = _to_running(sync_db, forge, world)
    forge.finish("wsr_7")
    _advance(sync_db, experiment_id)
    original = forge.handler

    def busy(request):
        if request.url.path.endswith("/evaluate"):
            forge.requests.append(request)
            from tests.support.wsp_forge import refusal

            return refusal(409, "heldout_set_head_budget_exhausted", "no rows left")
        return original(request)

    forge.handler = busy
    with forge_client() as client, pytest.raises(mc.Refused):
        wx.evaluate(sync_db, client, experiment_id)
    row = _row(sync_db, experiment_id)
    assert row.status == "awaiting_evaluation" and "heldout_set_head_budget_exhausted" in row.error
    assert len(forge.calls("POST", r"/evaluate$")) == 1   # never retried on its own
    wx.request_evaluation(sync_db, experiment_id)
    assert _row(sync_db, experiment_id).status == "evaluating" and len(dispatched) == 2


def test_a_run_with_no_candidate_ends_no_change(sync_db, forge, dispatched):
    world = seed_probe(sync_db)
    experiment_id = _to_running(sync_db, forge, world)
    forge.finish("wsr_7", outcome="no_change")
    _advance(sync_db, experiment_id)
    assert _row(sync_db, experiment_id).status == "no_change" and dispatched == []


def test_stale_bundle_sensitivity_refused_at_start(sync_db, forge, dispatched):
    """The bundle was built `unknown`; an operator's mark since then makes it `not_sensitive` now: refused before
    anything is written or sent (P41). Control: compare with the bundle's own value → red."""
    from src.models.wsp import WspExperiment, WspSensitivityMark
    from src.services import wsp_experiments as wx

    world = seed_probe(sync_db)
    bundle = ready_bundle(sync_db, world, sensitivity="unknown")
    sync_db.add(WspSensitivityMark(dataset_id=world.dataset_id, value="not_sensitive", reason="public text"))
    sync_db.commit()
    with forge_client() as client, pytest.raises(wx.ExperimentRefused) as refused:
        wx.create(sync_db, client, start_request(world, bundle))
    assert refused.value.code == "bundle_sensitivity_stale"
    assert refused.value.detail == {"built": "unknown", "now": "not_sensitive"}
    assert sync_db.query(WspExperiment).count() == 0 and forge.requests == []


def test_external_endpoint_refused_for_unknown_sensitivity(sync_db, forge, dispatched):
    from src.models.wsp import WspExperiment
    from src.services import wsp_experiments as wx

    world = seed_probe(sync_db)
    bundle = ready_bundle(sync_db, world, sensitivity="unknown")
    with forge_client() as client, pytest.raises(wx.ExperimentRefused) as refused:
        wx.create(sync_db, client, start_request(world, bundle, endpoint_id="ep_external"))
    assert refused.value.code == "external_endpoint_needs_not_sensitive"
    assert sync_db.query(WspExperiment).count() == 0
    assert [r.url.path for r in forge.requests] == ["/api/v1/wsp/endpoints"]


def test_a_primary_set_must_be_the_bundles(sync_db, forge, dispatched):
    from src.services import wsp_experiments as wx

    world = seed_probe(sync_db)
    bundle = ready_bundle(sync_db, world)
    with forge_client() as client, pytest.raises(wx.ExperimentRefused) as refused:
        wx.create(sync_db, client, start_request(world, bundle, primary_sets=["nope"]))
    assert refused.value.code == "primary_sets_unknown" and refused.value.detail["unknown"] == ["nope"]


# ── the view (FR-13) ──────────────────────────────────────────────────────────


def test_program_mode_shows_digest_not_source(sync_db, forge, dispatched):
    from src.services import wsp_experiments as wx

    world = seed_probe(sync_db)
    experiment_id = _to_running(sync_db, forge, world, mode="program")
    forge.runs["wsr_7"]["document"].update(program_sha256="a" * 64, program_reruns=["wsr_8", "wsr_9"])
    _advance(sync_db, experiment_id)
    answer = wx.view(sync_db, _row(sync_db, experiment_id))
    assert answer["program_sha256"] == "a" * 64 and answer["reruns"] == ["wsr_8", "wsr_9"]
    assert "NEVER shown" not in json.dumps(answer) and "program_source" not in json.dumps(answer)


def test_use_count_disagreement_is_flagged(sync_db, forge, dispatched):
    from src.models.wsp import WspScoreCall
    from src.services import wsp_experiments as wx

    world = seed_probe(sync_db)
    experiment_id = _to_running(sync_db, forge, world)
    forge.finish("wsr_7")
    _advance(sync_db, experiment_id)
    forge.evaluate_verdict = verdict_doc("wsv_mine", uses=1)
    with forge_client() as client:
        wx.evaluate(sync_db, client, experiment_id)
    row = _row(sync_db, experiment_id)
    (line,) = wx.view(sync_db, row)["heldout_uses"]
    assert line == {"name": "eval-a", "role": "eval", "primary": True, "miforge_uses": 1, "our_score_calls": 0,
                    "disagrees": False}
    for _ in range(2):
        sync_db.add(WspScoreCall(bundle_id=row.bundle_id, heldout_ref_sha256="0" * 64, labels=["candidate"],
                                 candidate_tensors_sha256="7" * 64, heads=[], status="scored"))
    sync_db.commit()
    (line,) = wx.view(sync_db, _row(sync_db, experiment_id))["heldout_uses"]
    assert (line["our_score_calls"], line["disagrees"]) == (2, True)


def test_a_later_use_of_the_set_does_not_flag_an_earlier_verdict(sync_db, forge, dispatched):
    """Live, 2027-01-01: a verdict read `disagrees` as soon as another candidate was scored on its set. The calls before
    its own last one still count, so scoring outside a counted verdict is still flagged."""
    from datetime import datetime, timedelta, timezone

    from sqlalchemy.orm.attributes import flag_modified

    from src.models.wsp import WspScoreCall
    from src.services import wsp_experiments as wx

    world = seed_probe(sync_db)
    experiment_id = _to_running(sync_db, forge, world)
    forge.finish("wsr_7")
    _advance(sync_db, experiment_id)
    forge.evaluate_verdict = verdict_doc("wsv_mine", uses=1)
    with forge_client() as client:
        wx.evaluate(sync_db, client, experiment_id)
    row = _row(sync_db, experiment_id)
    at = datetime(2027, 1, 1, 16, tzinfo=timezone.utc)

    def scored(call_id, minutes, candidate):
        sync_db.add(WspScoreCall(id=call_id, bundle_id=row.bundle_id, heldout_ref_sha256="0" * 64, labels=["x"], heads=[],
                                 candidate_tensors_sha256=candidate, status="scored",
                                 created_at=at + timedelta(minutes=minutes)))

    scored("wsc_mine_1", 0, "7" * 64)
    scored("wsc_mine_2", 1, None)
    scored("wsc_later", 60, "8" * 64)
    row.verdict["scorer"] = {"call_id": "wsc_mine_1", "call_ids": ["wsc_mine_1", "wsc_mine_2"]}
    flag_modified(row, "verdict")
    sync_db.commit()
    (line,) = wx.view(sync_db, _row(sync_db, experiment_id))["heldout_uses"]
    assert (line["our_score_calls"], line["disagrees"]) == (1, False)
    scored("wsc_uncounted", -5, "9" * 64)
    sync_db.commit()
    (line,) = wx.view(sync_db, _row(sync_db, experiment_id))["heldout_uses"]
    assert (line["our_score_calls"], line["disagrees"]) == (2, True)


def test_every_call_carries_the_agent_header(sync_db, forge, dispatched):
    """Over a whole experiment — endpoints, import, start, approval, run, evaluate — every request carries the exact
    value, and the count is the steps taken. Control: drop the header from `MiForgeWsp` → red."""
    from src.services import miforge_wsp_client as mc
    from src.services import wsp_experiments as wx

    world = seed_probe(sync_db)
    experiment_id = _to_running(sync_db, forge, world)
    forge.finish("wsr_7")
    _advance(sync_db, experiment_id)
    with forge_client() as client:
        wx.evaluate(sync_db, client, experiment_id)
    paths = [(r.method, r.url.path) for r in forge.requests]
    # Written out, not read from the module (review W-2): miForge reads exactly this header and value form
    # (`api/agent_origin.py`; test_wsp_experiments_cross_repo.py holds it to miForge's code where the sibling exists).
    assert {r.headers.get("X-Miforge-Agent") for r in forge.requests} == {"agent:miworkbench"} == {mc.AGENT_VALUE}
    assert ("POST", "/api/v1/wsp/runs") in paths and ("GET", "/api/v1/approvals/ap_1") in paths
    assert ("POST", "/api/v1/wsp/candidates/wspc_000000000001/evaluate") in paths
    assert paths.count(("POST", "/api/v1/wsp/runs")) == 1 and paths.count(("GET", "/api/v1/wsp/endpoints")) == 1


# ── runs started in miForge ───────────────────────────────────────────────────


def test_a_run_started_in_miforge_on_our_bundle_is_found_once(sync_db, forge, dispatched):
    from src.models.wsp import WspExperiment
    from src.services import wsp_experiments as wx

    world = seed_probe(sync_db)
    bundle = ready_bundle(sync_db, world)
    ours = {"owner": "miworkbench", "bundle_id": bundle.id, "bundle_sha256": bundle.bundle_sha256}
    forge.add_run("wsr_ours", bundle=ours)
    forge.add_run("wsr_theirs", bundle={"owner": "someone", "bundle_id": "x", "bundle_sha256": "3" * 64})
    with forge_client() as client:
        added = wx.discover(sync_db, client)
        assert len(added) == 1
        reads = len(forge.calls("GET", r"/wsp/runs/wsr_"))
        assert wx.discover(sync_db, client) == []
        assert len(forge.calls("GET", r"/wsp/runs/wsr_")) == reads   # nothing read twice
    row = sync_db.query(WspExperiment).one()
    assert (row.origin, row.miforge_run_id, row.probe_id, row.bundle_id) == ("miforge", "wsr_ours", world.probe_id,
                                                                           bundle.id)
    forge.finish("wsr_ours")
    _advance(sync_db, row.id)
    assert _row(sync_db, row.id).status == "awaiting_evaluation" and dispatched == []   # never evaluated on its own
    forge.runs["wsr_ours"]["document"]["verdict"] = verdict_doc("wsv_theirs")
    _advance(sync_db, row.id)
    assert (_row(sync_db, row.id).status, _row(sync_db, row.id).verdict_id) == ("verdicted", "wsv_theirs")


# ── the beat ──────────────────────────────────────────────────────────────────


def test_the_beat_entry_is_wired():
    from src.core.celery_app import celery_app
    from src.workers import wsp_tasks  # noqa: F401 (registers the tasks)

    entry = celery_app.conf.beat_schedule["advance-wsp-experiments"]
    assert entry["task"] == "src.workers.wsp_tasks.advance_wsp_experiments" and entry["schedule"] == 60.0
    assert entry["options"]["queue"] == "wsp" and entry["options"]["expires"] < 60
    assert entry["task"] in celery_app.tasks


def test_the_beat_moves_an_open_experiment(sync_db, forge, dispatched):
    from src.workers import wsp_tasks

    world = seed_probe(sync_db)
    experiment_id = _start(sync_db, world, ready_bundle(sync_db, world))
    assert _row(sync_db, experiment_id).status == "importing_bundle"
    from src.models.wsp import WspExperiment

    sync_db.query(WspExperiment).update({"last_synced_at": None})
    sync_db.commit()
    result = wsp_tasks.advance_wsp_experiments.apply().get()
    assert result == {"advanced": 1, "unavailable": None}
    assert _row(sync_db, experiment_id).status in ("importing_bundle", "pending_approval")
    assert len(forge.calls("GET", r"/wsp/bundles/[0-9a-f]{64}$")) >= 2


def test_a_verdicted_experiment_reads_imported_once_its_probe_lands(sync_db, forge, dispatched):
    from src.models.probe_monitor import ProbeMonitor
    from src.models.wsp import WspExperiment

    world = seed_probe(sync_db)
    bundle = ready_bundle(sync_db, world)
    row = WspExperiment(probe_id=world.probe_id, bundle_id=bundle.id, kind="repair", status="verdicted",
                        origin="miworkbench", miforge_run_id="wsr_i", verdict_id="wsv_i")
    sync_db.add(row)
    sync_db.commit()
    _advance(sync_db, row.id)
    assert _row(sync_db, row.id).status == "verdicted"
    parent = sync_db.get(ProbeMonitor, world.probe_id)
    derived = ProbeMonitor(run_id=parent.run_id, layer=1, rule="mean", wsp_experiment_id=row.id,
                           derived_from={"parent_probe_id": parent.id})
    sync_db.add(derived)
    sync_db.commit()
    _advance(sync_db, row.id)
    assert (_row(sync_db, row.id).status, _row(sync_db, row.id).imported_probe_id) == ("imported", derived.id)
    assert forge.requests == []   # a local read: miForge is not asked


def test_miforge_down_after_the_start_is_recorded_keeps_the_row_and_says_why(sync_db, forge, dispatched):
    """The experiment is written before miForge is asked to import; miForge going away then leaves the row with its
    reason, and the next read takes the step again."""
    import httpx

    world = seed_probe(sync_db)
    bundle = ready_bundle(sync_db, world)
    original = forge.handler

    def down(request):
        if "/wsp/bundles/" in request.url.path:
            raise httpx.ConnectError("Connection refused", request=request)
        return original(request)

    forge.handler = down
    experiment_id = _start(sync_db, world, bundle)
    row = _row(sync_db, experiment_id)
    assert row.status == "importing_bundle" and "miForge unavailable" in row.error and "Connection refused" in row.error
    forge.handler = original
    _advance(sync_db, experiment_id)
    assert _row(sync_db, experiment_id).error is None


# ── review W-2 (2026-11-28): the held-out use budget ──────────────────────────
#
# Each evaluation spends a use of every held-out set (P24), so a candidate is evaluated once, by an explicit step, and
# never again on a refresh, a beat, a second page or a redelivered task. Each test below names the mutation it was
# written against (record `0xcc/reviews/train_w2_review_2026-11-28.md`, R2–R13); each was red against its mutation.


def _second_session(db):
    from sqlalchemy.orm import sessionmaker

    return sessionmaker(bind=db.get_bind())()


def _verdict_pending(db, forge, world):
    """An experiment of ours whose run ended with a candidate, evaluation dispatched (`evaluating`)."""
    experiment_id = _to_running(db, forge, world)
    forge.finish("wsr_7")
    _advance(db, experiment_id)
    row = _row(db, experiment_id)
    assert row.status == "evaluating" and row.evaluation_task_id
    return experiment_id, row.evaluation_task_id


def test_a_failed_evaluation_is_not_repeated_by_a_refresh(sync_db, forge, dispatched):
    """R2: `awaiting_evaluation` of OUR origin is read for a verdict miForge holds, never dispatched again."""
    from src.services import miforge_wsp_client as mc
    from src.services import wsp_experiments as wx
    from tests.support.wsp_forge import refusal

    world = seed_probe(sync_db)
    experiment_id, _ = _verdict_pending(sync_db, forge, world)
    original = forge.handler
    forge.handler = lambda r: (forge.requests.append(r) or refusal(409, "wsp_scorer_busy", "busy")
                               if r.url.path.endswith("/evaluate") else original(r))
    with forge_client() as client, pytest.raises(mc.Refused):
        wx.evaluate(sync_db, client, experiment_id)
    forge.handler = original
    _advance(sync_db, experiment_id, times=4)
    assert _row(sync_db, experiment_id).status == "awaiting_evaluation"
    assert len(dispatched) == 1 and len(forge.calls("POST", r"/evaluate$")) == 1


def test_an_evaluation_task_that_failed_is_not_dispatched_again(sync_db, forge, dispatched):
    """R3: the evaluation's task row failed (a worker error before any answer) → `awaiting_evaluation`, one send."""
    from src.models.task_queue import TaskQueue

    world = seed_probe(sync_db)
    experiment_id, task_id = _verdict_pending(sync_db, forge, world)
    sync_db.query(TaskQueue).filter(TaskQueue.task_id == task_id).update({"status": "failed",
                                                                          "error_message": "boom"})
    sync_db.commit()
    _advance(sync_db, experiment_id, times=4)
    row = _row(sync_db, experiment_id)
    assert row.status == "awaiting_evaluation" and "boom" in row.error
    assert len(dispatched) == 1


def test_a_step_another_caller_holds_is_skipped(sync_db, forge, dispatched):
    """R5: two pages (or a page and the beat) never take the same step: the second skips a locked row and asks
    miForge nothing."""
    from src.models.wsp import WspExperiment
    from src.services import wsp_experiments as wx

    world = seed_probe(sync_db)
    experiment_id = _to_running(sync_db, forge, world)
    forge.finish("wsr_7")
    before = len(forge.requests)
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker

    other = _second_session(sync_db)
    # The stepping session waits at most 3 s for a lock: a step that does not skip fails here, never hangs.
    impatient = create_engine(sync_db.get_bind().url, connect_args={"options": "-c lock_timeout=3000"})
    stepper = sessionmaker(bind=impatient)()
    try:
        other.query(WspExperiment).filter(WspExperiment.id == experiment_id).with_for_update().one()
        with forge_client() as client:
            assert wx.advance(stepper, client, experiment_id, force=True) is False
        assert len(forge.requests) == before and dispatched == []
    finally:
        stepper.rollback()
        stepper.close()
        impatient.dispose()
        other.rollback()
        other.close()


def test_two_evaluation_requests_send_one(sync_db, forge, dispatched):
    """R6: the operator's request waits for the row's lock, so a double click (or a click racing the step that
    already dispatched) reads the state the first one wrote and is refused."""
    import threading

    from src.models.wsp import WspExperiment
    from src.services import wsp_experiments as wx

    world = seed_probe(sync_db)
    experiment_id, _ = _verdict_pending(sync_db, forge, world)
    sync_db.query(WspExperiment).filter(WspExperiment.id == experiment_id).update({"status": "awaiting_evaluation"})
    sync_db.commit()
    holder = _second_session(sync_db)
    caller = _second_session(sync_db)
    outcome = {}

    def click():
        try:
            outcome["row"] = wx.request_evaluation(caller, experiment_id)
        except wx.ExperimentRefused as refused:
            outcome["refused"] = refused.code

    try:
        held = holder.query(WspExperiment).filter(WspExperiment.id == experiment_id).with_for_update().one()
        thread = threading.Thread(target=click)
        thread.start()
        thread.join(1.0)
        assert thread.is_alive() and len(dispatched) == 1   # waiting for the lock, nothing sent
        held.status = "evaluating"                          # the first request's write
        holder.commit()
        thread.join(10)
        assert outcome == {"refused": "experiment_not_awaiting_evaluation"} and len(dispatched) == 1
    finally:
        holder.rollback()
        holder.close()
        caller.rollback()
        caller.close()


def test_a_redelivered_evaluation_asks_miforge_nothing(sync_db, forge, dispatched):
    """R8/R9: `acks_late` redelivers a task whose worker died; its row is already `running`, so the copy asks nothing,
    fails its row and leaves the candidate for the operator. A copy run after the verdict asks nothing either."""
    from src.models.task_queue import TaskQueue
    from src.workers import wsp_tasks

    world = seed_probe(sync_db)
    experiment_id, task_id = _verdict_pending(sync_db, forge, world)
    forge.evaluate_verdict = verdict_doc("wsv_once")
    wsp_tasks.evaluate_wsp_experiment.apply(kwargs={"experiment_id": experiment_id}, task_id=task_id).get()
    assert len(forge.calls("POST", r"/evaluate$")) == 1 and _row(sync_db, experiment_id).status == "verdicted"
    again = wsp_tasks.evaluate_wsp_experiment.apply(kwargs={"experiment_id": experiment_id}, task_id=task_id).get()
    assert again["skipped"] == "experiment_not_evaluating" and len(forge.calls("POST", r"/evaluate$")) == 1
    sync_db.expire_all()
    assert sync_db.query(TaskQueue).filter(TaskQueue.task_id == task_id).one().status == "completed"
    # A worker that died mid-call: the row says running, the experiment evaluating.
    from src.models.wsp import WspExperiment

    sync_db.query(WspExperiment).filter(WspExperiment.id == experiment_id).update({"status": "evaluating"})
    sync_db.query(TaskQueue).filter(TaskQueue.task_id == task_id).update({"status": "running"})
    sync_db.commit()
    copy = wsp_tasks.evaluate_wsp_experiment.apply(kwargs={"experiment_id": experiment_id}, task_id=task_id).get()
    assert copy["skipped"] == "evaluation_already_started" and len(forge.calls("POST", r"/evaluate$")) == 1
    row = _row(sync_db, experiment_id)
    assert row.status == "awaiting_evaluation" and "never repeated on its own" in row.error
    sync_db.expire_all()
    assert sync_db.query(TaskQueue).filter(TaskQueue.task_id == task_id).one().status == "failed"


def test_a_task_that_is_not_the_experiments_evaluation_asks_nothing(sync_db, forge, dispatched):
    """R10: a send whose dispatching step was rolled back (the experiment names another task, or none)."""
    from src.workers import jlens_progress, wsp_tasks

    world = seed_probe(sync_db)
    experiment_id, _ = _verdict_pending(sync_db, forge, world)
    stray = "00000000-0000-4000-8000-00000000beef"
    jlens_progress.open_row(jlens_progress.WSP_EXPERIMENT_EVALUATION, world.probe_id, stray, None, "probe_monitor")
    answer = wsp_tasks.evaluate_wsp_experiment.apply(kwargs={"experiment_id": experiment_id}, task_id=stray).get()
    assert answer["skipped"] == "not_this_evaluation" and forge.calls("POST", r"/evaluate$") == []
    assert _row(sync_db, experiment_id).status == "evaluating"


def test_the_task_reads_what_the_dispatching_step_wrote(sync_db, forge, dispatched):
    """R11: the step that dispatched still holds the row until it commits; the task waits for that commit, then
    evaluates once (without the wait it read the state before the step and refused a real evaluation)."""
    import threading

    from src.models.wsp import WspExperiment
    from src.workers import jlens_progress, wsp_tasks

    world = seed_probe(sync_db)
    experiment_id = _to_running(sync_db, forge, world)
    forge.finish("wsr_7")
    task_id = "00000000-0000-4000-8000-0000000000aa"
    jlens_progress.open_row(jlens_progress.WSP_EXPERIMENT_EVALUATION, world.probe_id, task_id, None, "probe_monitor")
    holder = _second_session(sync_db)
    result = {}
    try:
        row = holder.query(WspExperiment).filter(WspExperiment.id == experiment_id).with_for_update().one()
        row.status, row.evaluation_task_id = "evaluating", task_id
        row.run = {**(row.run or {}), "candidate_id": "wspc_000000000001"}
        holder.flush()
        thread = threading.Thread(target=lambda: result.update(wsp_tasks.evaluate_wsp_experiment.apply(
            kwargs={"experiment_id": experiment_id}, task_id=task_id).get()))
        thread.start()
        thread.join(1.0)
        assert thread.is_alive() and forge.calls("POST", r"/evaluate$") == []
        holder.commit()
        thread.join(15)
    finally:
        holder.rollback()
        holder.close()
    assert result.get("verdict_id") and len(forge.calls("POST", r"/evaluate$")) == 1


def test_a_start_whose_answer_was_lost_is_adopted_not_filed_again(sync_db, forge, dispatched):
    """R12 (the builder's open item): miForge accepted the start, this app lost the answer (the row reads as before the
    start). The next step finds miForge's approval by the experiment's caller_ref and files nothing."""
    from src.models.wsp import WspExperiment

    world = seed_probe(sync_db)
    experiment_id = _start(sync_db, world, ready_bundle(sync_db, world))
    _advance(sync_db, experiment_id, times=2)
    assert _row(sync_db, experiment_id).status == "pending_approval" and len(forge.calls("POST", r"/wsp/runs$")) == 1
    sync_db.query(WspExperiment).filter(WspExperiment.id == experiment_id).update({"status": "importing_bundle",
                                                                                   "approval": None})
    sync_db.commit()
    _advance(sync_db, experiment_id, times=2)
    row = _row(sync_db, experiment_id)
    assert row.status == "pending_approval" and row.approval["approval_id"] == "ap_1"
    assert len(forge.calls("POST", r"/wsp/runs$")) == 1
    # A start that needed no approval (201) and lost its answer: the run carrying the caller_ref is taken.
    forge.start_status = 201
    second = _start(sync_db, world, ready_bundle(sync_db, world, sets=("eval-a", "eval-b")))
    _advance(sync_db, second, times=2)
    assert _row(sync_db, second).miforge_run_id == "wsr_direct" and len(forge.calls("POST", r"/wsp/runs$")) == 2
    sync_db.query(WspExperiment).filter(WspExperiment.id == second).update({"status": "importing_bundle",
                                                                            "miforge_run_id": None})
    sync_db.commit()
    _advance(sync_db, second)
    assert (_row(sync_db, second).status, _row(sync_db, second).miforge_run_id) == ("running", "wsr_direct")
    assert len(forge.calls("POST", r"/wsp/runs$")) == 2


def test_a_start_is_committed_before_any_later_read(sync_db, forge, dispatched):
    """R13: the step after a start (the approval poll) failing must not roll the start back."""
    import httpx

    world = seed_probe(sync_db)
    experiment_id = _start(sync_db, world, ready_bundle(sync_db, world))
    original = forge.handler

    def approvals_down(request):
        if request.url.path.startswith("/api/v1/approvals/"):
            raise httpx.ConnectError("down", request=request)
        return original(request)

    forge.handler = approvals_down
    from src.services import wsp_experiments as wx

    with forge_client() as client:
        for _ in range(2):
            try:
                wx.advance(sync_db, client, experiment_id, force=True)
            except Exception:  # noqa: BLE001 - the approval read is down on purpose
                pass
    row = _row(sync_db, experiment_id)
    assert row.status == "pending_approval" and row.approval["approval_id"] == "ap_1"


def test_a_dispatch_is_committed_before_any_later_read(sync_db, forge, dispatched, monkeypatch):
    """R14: the step after a dispatch failing must not roll the dispatch back (a second send would follow)."""
    from src.services import wsp_experiments as wx

    world = seed_probe(sync_db)
    experiment_id = _to_running(sync_db, forge, world)
    forge.finish("wsr_7")

    def boom(db, row):
        raise RuntimeError("the read after the dispatch")

    monkeypatch.setattr(wx, "_step_evaluating", boom)
    _advance(sync_db, experiment_id)
    assert _row(sync_db, experiment_id).status == "evaluating" and len(dispatched) == 1


def test_a_waiting_candidate_stays_waiting_when_its_run_reads_live(sync_db, forge, dispatched):
    """R15: a candidate waiting for the operator never returns to `running` (from where it would be evaluated on its
    own once the run ended again)."""
    from src.models.wsp import WspExperiment

    world = seed_probe(sync_db)
    experiment_id, _ = _verdict_pending(sync_db, forge, world)
    sync_db.query(WspExperiment).filter(WspExperiment.id == experiment_id).update({"status": "awaiting_evaluation"})
    sync_db.commit()
    forge.runs["wsr_7"]["row"]["status"] = "running"
    _advance(sync_db, experiment_id)
    assert _row(sync_db, experiment_id).status == "awaiting_evaluation"
    forge.finish("wsr_7")
    _advance(sync_db, experiment_id, times=3)
    assert _row(sync_db, experiment_id).status == "awaiting_evaluation" and len(dispatched) == 1


# ── A2 (044 FTASKS 24.7; miForge FR-016.61, FR-016.53, FR-016.55, FR-018.28) ──


def test_a2_start_body_carries_objective_and_only_the_a2_keys_set(sync_db, forge, dispatched):
    """`objective` always (miForge refuses a start without it); `scope`, `guards`, `min_gain_pp`, `fitting` only when
    the caller set them, passed as given."""
    world = seed_probe(sync_db)
    bundle = ready_bundle(sync_db, world)
    scope = {"tensors": ["weight"], "metrics": ["auroc"]}
    guards = [{"metric": "recall_at_bar", "set": "eval-a", "tolerance": 0.02}]
    experiment_id = _start(sync_db, world, bundle, scope=scope, guards=guards, min_gain_pp=0.5,
                           fitting="closed_form_only")
    _advance(sync_db, experiment_id, times=3)
    (start,) = forge.calls("POST", r"/wsp/runs$")
    body = json.loads(start.content)
    assert set(body) == START_KEYS | {"scope", "guards", "min_gain_pp", "fitting"}
    assert (body["objective"], body["scope"], body["guards"], body["min_gain_pp"], body["fitting"]) == (
        "fewer false alarms on everyday text", scope, guards, 0.5, "closed_form_only")


def test_a2_a_start_without_objective_is_refused_before_miforge(sync_db, forge, dispatched):
    from src.services import wsp_experiments as wx

    world = seed_probe(sync_db)
    bundle = ready_bundle(sync_db, world)
    with pytest.raises(wx.ExperimentRefused) as refused:
        _start(sync_db, world, bundle, objective="  ")
    assert refused.value.code == "validation_failed" and "objective" in refused.value.message
    assert forge.calls("POST", r"/wsp/runs$") == []


# ── debt 2026-12-26: miForge taking the candidate over is a hand-off, not a failure ──────────────────────────────


def _evaluated_with(db, forge, world, response):
    """An experiment run to `evaluating`, then its evaluation task run against miForge answering `response`."""
    from src.models.task_queue import TaskQueue
    from src.workers import wsp_tasks

    experiment_id = _to_running(db, forge, world)
    forge.finish("wsr_7")
    _advance(db, experiment_id, times=3)
    task_id = _row(db, experiment_id).evaluation_task_id
    forge.evaluate_refusal = response
    answer = wsp_tasks.evaluate_wsp_experiment.apply(kwargs={"experiment_id": experiment_id}, task_id=task_id).get()
    db.expire_all()
    return experiment_id, answer, db.query(TaskQueue).filter(TaskQueue.task_id == task_id).one()


def test_a_reproduction_pending_answer_reads_as_handed_off_not_failed(sync_db, forge, dispatched):
    """miForge answers 409 `wsp_candidate_reproduction_pending` while it queues a replay and then evaluates the
    candidate itself. The task row is `completed` with the hand-off (replay id) in its detail, never `failed`; the
    experiment stays `awaiting_evaluation` saying so; the experiment's answer carries the hand-off.
    Control: drop the hand-off branch in `wsp_tasks.evaluate_wsp_experiment` → red."""
    from src.services import wsp_experiments as wx
    from tests.support.wsp_forge import refusal

    world = seed_probe(sync_db)
    experiment_id, answer, task = _evaluated_with(sync_db, forge, world, refusal(
        409, "wsp_candidate_reproduction_pending", "Replay wsr_9 is queued now; miForge evaluates the candidate itself",
        candidate_id="wspc_000000000001", replay_run_id="wsr_9", queued=True, evaluates_when_reproduced=True))
    handed = {"kind": "wsp_handed_off", "miforge_refusal": "wsp_candidate_reproduction_pending", "replay_run_id": "wsr_9",
              "replay_queued": True, "evaluates_when_reproduced": True,
              "message": "Replay wsr_9 is queued now; miForge evaluates the candidate itself"}
    assert answer == {"experiment_id": experiment_id, "handed_off": handed}
    assert (task.status, task.progress, task.error_message, task.progress_detail) == ("completed", 100.0, None, handed)
    row = _row(sync_db, experiment_id)
    assert row.status == "awaiting_evaluation" and row.error.startswith("handed to miForge: Replay wsr_9")
    assert len(forge.calls("POST", r"/evaluate$")) == 1
    assert wx.view(sync_db, row)["jobs"]["evaluation"]["handed_off"] == handed


def test_any_other_refusal_still_fails_the_task(sync_db, forge, dispatched):
    from tests.support.wsp_forge import refusal

    world = seed_probe(sync_db)
    experiment_id, answer, task = _evaluated_with(sync_db, forge, world,
                                                  refusal(409, "wsp_candidate_not_evaluable", "no"))
    assert task.status == "failed" and "wsp_candidate_not_evaluable" in task.error_message
    assert "failed" in answer and "handed_off" not in answer
    row = _row(sync_db, experiment_id)
    assert row.status == "awaiting_evaluation" and row.error.startswith("miForge's evaluate: wsp_candidate_not_evaluable")
    from src.services import wsp_experiments as wx
    assert wx.view(sync_db, row)["jobs"]["evaluation"]["handed_off"] is None
