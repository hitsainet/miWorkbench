# ruff: noqa: F811 - pytest fixtures imported from the W-2 test files are redefined as arguments
"""The lost-start lookup by `caller_ref`, and a duplicate evaluation while the first still runs (train W-5, debt 5).

D2. `_adopt_earlier_start` read miForge's newest 200 runs and 500 approvals: a start lost and retried after that many
newer ones was filed again. miForge train CL adds `?caller_ref=` to both lists; the lookup asks for it, so a start is
found however old, and against a miForge without the filter (the parameter ignored) it is today's newest-N scan; a
refused filter reads the unfiltered list.

D3. A redelivered evaluation (a broker visibility timeout) while its first execution was alive failed the task's row and
moved the candidate to `awaiting_evaluation` while the first still answered. The first now holds a liveness lock (a
session-level PostgreSQL advisory lock on a connection of its own) through miForge's call; a duplicate that finds it
held ends `{"skipped": "evaluation_running"}` with its reason and touches neither row. A dead first execution (its
connection gone, the lock with it) is handled as before (R8/R9).

Real paths: the driver's `advance` and the Celery task through the fake miForge, on the test database. Controls (record
`0xcc/reviews/train_w5_2026-11-29.md`): the lookup sent without `caller_ref` → the D2 test red; the liveness check
removed → the D3 test red; the lock not taken by the first execution → the D3 test red.
"""
from __future__ import annotations

import threading

from tests.support.approval_ids import miserver_approval_id  # miForge's ids have miServer's form
from tests.support.wsp_forge import ready_bundle, verdict_doc
from tests.support.wsp_world import seed_probe, sync_db  # noqa: F401 (fixture)
from tests.unit.test_wsp_experiments import (  # noqa: F401 (fixtures)
    _advance,
    _row,
    _second_session,
    _start,
    _verdict_pending,
    dispatched,
    forge,
)


def _lose_the_start(db, experiment_id, **fields):
    from src.models.wsp import WspExperiment

    db.query(WspExperiment).filter(WspExperiment.id == experiment_id).update({"status": "importing_bundle", **fields})
    db.commit()


def _bury(forge, runs=0, approvals=0):
    """Newer runs and approvals than the lost start's, of other experiments."""
    for i in range(runs):
        forge.add_run(f"wsr_newer_{i}", caller_ref=f"wsx_other_{i}")
    for i in range(approvals):
        forge.filed.append({"approval_id": miserver_approval_id(f"newer-{i}"), "action": "wsp_session",
                            "request_digest": "x",
                            "expires_at": None, "payload": {"body": {"caller_ref": f"wsx_other_{i}"}}})


def test_a_lost_approval_beyond_the_newest_500_is_found_by_caller_ref(sync_db, forge, dispatched):
    world = seed_probe(sync_db)
    experiment_id = _start(sync_db, world, ready_bundle(sync_db, world))
    _advance(sync_db, experiment_id, times=2)
    assert _row(sync_db, experiment_id).status == "pending_approval"
    _lose_the_start(sync_db, experiment_id, approval=None)
    _bury(forge, approvals=600)
    _advance(sync_db, experiment_id, times=2)
    row = _row(sync_db, experiment_id)
    assert row.status == "pending_approval" and row.approval["approval_id"] == "ap_1", row.approval
    assert len(forge.calls("POST", r"/wsp/runs$")) == 1, "the lost start was filed again"
    asked = [r.url.params.get("caller_ref") for r in forge.calls("GET", r"^/api/v1/approvals$")]
    assert asked and set(asked) == {experiment_id}, asked


def test_a_lost_run_beyond_the_newest_200_is_found_by_caller_ref(sync_db, forge, dispatched):
    forge.start_status = 201
    world = seed_probe(sync_db)
    experiment_id = _start(sync_db, world, ready_bundle(sync_db, world))
    _advance(sync_db, experiment_id, times=2)
    assert _row(sync_db, experiment_id).miforge_run_id == "wsr_direct"
    _lose_the_start(sync_db, experiment_id, miforge_run_id=None)
    _bury(forge, runs=250)
    _advance(sync_db, experiment_id)
    assert (_row(sync_db, experiment_id).status, _row(sync_db, experiment_id).miforge_run_id) == ("running",
                                                                                                "wsr_direct")
    assert len(forge.calls("POST", r"/wsp/runs$")) == 1
    asked = [r.url.params.get("caller_ref") for r in forge.calls("GET", r"^/api/v1/wsp/runs$")]
    assert experiment_id in asked, asked


def test_without_the_filter_the_lookup_is_todays_scan(sync_db, forge, dispatched):
    """A miForge without `?caller_ref=` (it ignores the parameter): a start among its newest 500 is still found; one
    beyond them is not (the documented limit of that miForge), and the start is filed again as before."""
    forge.filters_caller_ref = False
    world = seed_probe(sync_db)
    experiment_id = _start(sync_db, world, ready_bundle(sync_db, world))
    _advance(sync_db, experiment_id, times=2)
    _lose_the_start(sync_db, experiment_id, approval=None)
    _bury(forge, approvals=10)
    _advance(sync_db, experiment_id, times=2)
    assert _row(sync_db, experiment_id).approval["approval_id"] == "ap_1"
    assert len(forge.calls("POST", r"/wsp/runs$")) == 1
    _lose_the_start(sync_db, experiment_id, approval=None)
    _bury(forge, approvals=600)
    _advance(sync_db, experiment_id, times=2)
    assert len(forge.calls("POST", r"/wsp/runs$")) == 2


def test_a_refused_filter_falls_back_to_the_scan(sync_db, forge, dispatched):
    import httpx

    world = seed_probe(sync_db)
    experiment_id = _start(sync_db, world, ready_bundle(sync_db, world))
    _advance(sync_db, experiment_id, times=2)
    _lose_the_start(sync_db, experiment_id, approval=None)
    original = forge.handler

    def strict(request):
        if "caller_ref" in request.url.params:
            return httpx.Response(422, json={"detail": {"code": "validation_failed", "message": "unknown query"}})
        return original(request)

    forge.handler = strict
    _advance(sync_db, experiment_id, times=2)
    assert _row(sync_db, experiment_id).approval["approval_id"] == "ap_1"
    assert len(forge.calls("POST", r"/wsp/runs$")) == 1


# ── D3 ────────────────────────────────────────────────────────────────────────


def test_a_duplicate_while_the_first_evaluation_runs_is_skipped_not_failed(sync_db, forge, dispatched):
    from src.models.task_queue import TaskQueue
    from src.workers import wsp_tasks

    world = seed_probe(sync_db)
    experiment_id, task_id = _verdict_pending(sync_db, forge, world)
    forge.evaluate_verdict = verdict_doc("wsv_first")
    entered, release = threading.Event(), threading.Event()
    original = forge.handler

    def held(request):
        if request.url.path.endswith("/evaluate"):
            entered.set()
            assert release.wait(60), "the test never released the first evaluation"
        return original(request)

    forge.handler = held
    results = {}
    first = threading.Thread(target=lambda: results.setdefault("first", wsp_tasks.evaluate_wsp_experiment.apply(
        kwargs={"experiment_id": experiment_id}, task_id=task_id).get()))
    first.start()
    try:
        assert entered.wait(60), "the first evaluation never reached miForge"
        duplicate = wsp_tasks.evaluate_wsp_experiment.apply(kwargs={"experiment_id": experiment_id},
                                                            task_id=task_id).get()
        assert duplicate["skipped"] == "evaluation_running" and "still runs" in duplicate["reason"], duplicate
        assert _row(sync_db, experiment_id).status == "evaluating"
        sync_db.expire_all()
        assert sync_db.query(TaskQueue).filter(TaskQueue.task_id == task_id).one().status == "running"
    finally:
        release.set()
        first.join(60)
    assert results["first"]["verdict_id"] and _row(sync_db, experiment_id).status == "verdicted", results
    assert len(forge.calls("POST", r"/evaluate$")) == 1
    sync_db.expire_all()
    assert sync_db.query(TaskQueue).filter(TaskQueue.task_id == task_id).one().status == "completed"


def test_the_liveness_lock_is_given_back_when_the_evaluation_ends(sync_db, forge, dispatched):
    from src.services import wsp_experiments as wx
    from src.workers import wsp_tasks

    world = seed_probe(sync_db)
    experiment_id, task_id = _verdict_pending(sync_db, forge, world)
    wsp_tasks.evaluate_wsp_experiment.apply(kwargs={"experiment_id": experiment_id}, task_id=task_id).get()
    other = _second_session(sync_db)
    try:
        assert wx._evaluation_alive(other, experiment_id) is False
    finally:
        other.close()


def test_a_protocol_tests_approval_carrying_the_experiments_id_is_not_adopted(sync_db, forge, dispatched):
    """CLR-4 (the combined round's review). miForge's protocol test stores its run as `protocol_test:<ep>[:<ref>]`, so
    `/wsp/runs?caller_ref=X` never answers it, but its approval is filed as `wsp_session` with the route's body
    `{caller_ref: X}`, so `/approvals?caller_ref=X` does. A protocol test run with this experiment's id is not this
    experiment's start: the start is filed, and the protocol test's approval is not taken for it."""
    world = seed_probe(sync_db)
    experiment_id = _start(sync_db, world, ready_bundle(sync_db, world))
    protocol = miserver_approval_id("protocol-test")
    forge.filed.append({"approval_id": protocol, "action": "wsp_session", "request_digest": "sha256:" + "f" * 64,
                        "expires_at": None,
                        "payload": {"endpoint_id": "ep_local", "body": {"caller_ref": experiment_id}}})
    _advance(sync_db, experiment_id, times=2)
    row = _row(sync_db, experiment_id)
    assert row.status == "pending_approval" and row.approval["approval_id"] == "ap_1", row.approval
    assert not row.approval.get("adopted"), row.approval
    assert len(forge.calls("POST", r"/wsp/runs$")) == 1, "the start was never filed: a protocol test was adopted"


def test_another_experiments_approval_on_the_same_bundle_is_not_adopted(sync_db, forge, dispatched):
    """The bundle check (CLR-4) does not replace the `caller_ref` match: two experiments on one bundle file start
    bodies that differ only in `caller_ref`, and a miForge without the filter answers both. The other experiment's
    approval is not this one's start (the combined round's review: with the bundle check in, dropping the match left
    every earlier test green, because their buried approvals carry no bundle)."""
    forge.filters_caller_ref = False
    world = seed_probe(sync_db)
    experiment_id = _start(sync_db, world, ready_bundle(sync_db, world))
    other_body = {**dict(_row(sync_db, experiment_id).start_body), "caller_ref": "wsx_another_experiment"}
    forge.filed.append({"approval_id": miserver_approval_id("another"), "action": "wsp_session",
                        "request_digest": "sha256:" + "a" * 64, "expires_at": None, "payload": {"body": other_body}})
    _advance(sync_db, experiment_id, times=2)
    row = _row(sync_db, experiment_id)
    assert row.status == "pending_approval" and row.approval["approval_id"] == "ap_1", row.approval
    assert len(forge.calls("POST", r"/wsp/runs$")) == 1, "another experiment's approval was adopted"
