"""WSP experiments: start and follow a miForge run on one of this app's bundles (ENH-010 044 FR-12, FR-13; FTASKS
13.2–13.4; FTDD §6 `wsp_experiments`). Train W-2, 2026-11-28.

An experiment is a row in `wsp_experiments` moved one step at a time by `advance`, which reads miForge and writes the
row; nothing here blocks on miForge's run. `advance` is called by the experiment reads (`GET /wsp/experiments…`, which
the page polls) and by the beat task `advance_wsp_experiments` (once a minute, on the `wsp` worker), so an experiment
moves whether or not anyone is looking. Each step holds the row's lock (`FOR UPDATE SKIP LOCKED`): two callers never
take the same step.

The steps (miWorkbench's own experiments, `origin = "miworkbench"`):

1. `importing_bundle` — miForge pulls the bundle (`POST /api/v1/wsp/bundles/import`, then `GET …/bundles/{sha}` until
   `imported`; `failed` fails the experiment with miForge's reason).
2. the start — exactly the stored `start_body` (`POST /api/v1/wsp/runs`). miForge answers 202 with its pending approval
   (`wsp_session`, or `wsp_session_external` for an external editor), relayed with `decide_in: "miforge"`; 201 when it
   needs none (a local inspect). A start refused `wsp_bundle_not_imported` goes back to step 1, never retried blind.
3. `pending_approval` — the approval is polled; once executed, its `result` names the run (`{run_id, request_sha256}`);
   rejected, expired or failed ends the experiment `refused`.
4. `running` — the run is followed (`GET …/runs/{id}/record`: its row with live progress, and its document). It ends
   `no_change` (P22: nothing to import), `failed`, `cancelled`, or with a candidate.
5. `evaluating` — miWorkbench calls miForge's `evaluate` itself (R1B-X8), on the `wsp` worker
   (`evaluate_wsp_experiment`, with its own task-queue row: it scores every head through this app's scorer and can take
   minutes), and stores the `verdict_id` it returns (P71, R4B-1): the import takes THAT verdict, never a later one.
6. `verdicted` — until the operator imports it (FR-14), then `imported` once the new probe names this experiment.

A run started IN MIFORGE on one of this app's bundles (the WSP runs of FU-7a were all started that way) is found by
`discover` and recorded with `origin = "miforge"`: followed and shown the same way, never started, approved or
evaluated here. If its run produced a candidate with no verdict it waits `awaiting_evaluation`, and only the operator's
explicit request evaluates it (an evaluation spends a held-out use, P24).

Program-mode runs are shown by their program's sha256 and re-runs, never their source (P19). Every cached figure is
miForge's answer, never this app's judgement.
"""
from __future__ import annotations

import logging
import threading
from dataclasses import dataclass
from datetime import timedelta
from typing import Any, Dict, Iterable, List, Optional, Union

from .miforge_wsp_client import OWNER, MiForgeWsp, Refused, Unavailable
from .wsp_standing import standing

logger = logging.getLogger(__name__)

#: The experiment statuses miWorkbench is still moving (the drain check, `scripts/rebrand/inflight.py`, reads the same
#: four as in flight).
OPEN_STATUSES = ("importing_bundle", "pending_approval", "running", "evaluating")
#: Ended for this app, but still read on refresh: a miForge-started candidate may be evaluated in miForge meanwhile,
#: and a verdicted experiment becomes `imported` when its probe lands.
REFRESHED_STATUSES = OPEN_STATUSES + ("awaiting_evaluation", "verdicted")
#: The ended statuses the beat also refreshes (oldest read first, at most `BEAT_STALE_LIMIT` a beat): a list refreshes
#: only the page it answers, so without the beat a `status` filter would read these stale.
BEAT_STALE_STATUSES = ("awaiting_evaluation", "verdicted")
BEAT_STALE_LIMIT = 25
ENDED_STATUSES = ("verdicted", "imported", "no_change", "refused", "failed", "cancelled", "awaiting_evaluation")
#: miForge's run statuses before it ends (miForge `wsp/models.py::RUN_STATUSES`).
RUN_LIVE = ("queued", "pushing", "running", "collecting")
#: The UI says "construct"; miForge's operation is `create` (R2B-18).
KINDS = {"inspect": "inspect", "repair": "repair", "construct": "create", "create": "create"}
MODES = ("session", "program")
#: The run-row fields kept on the experiment (miForge `api/v1/endpoints/wsp_runs.py::_row`): what the page shows.
RUN_FIELDS = ("status", "stop_reason", "outcome", "outcome_reason", "failure", "usage", "metered", "progress",
              "provider", "provider_version", "endpoint_id", "caller", "created_at", "started_at", "finished_at",
              "editor_wait_since")
#: A refresh from miForge at most this often per experiment, however many pages poll.
MIN_SYNC_INTERVAL = timedelta(seconds=3)
#: Run ids found not to be on any of this app's bundles, so a listing does not fetch their documents again.
_NOT_OURS: set = set()
_NOT_OURS_LOCK = threading.Lock()
_NOT_OURS_MAX = 5000
#: `pg_advisory_xact_lock(key, 0)`: one discovery at a time (two would both insert the same run).
DISCOVERY_LOCK = 0x57535844  # "WSXD"


class ExperimentRefused(Exception):
    """A start or an action refused before miForge is asked, `{code, message, **detail}`."""

    def __init__(self, code: str, message: str, status: int = 409, **detail: Any):
        super().__init__(f"{code}: {message}")
        self.code, self.message, self.status, self.detail = code, message, status, detail

    def body(self) -> Dict[str, Any]:
        return {"code": self.code, "message": self.message, **self.detail}


@dataclass
class StartRequest:
    probe_id: str
    bundle_id: str
    kind: str
    mode: str
    task: str
    endpoint_id: str
    primary_sets: List[str]
    budgets: Optional[Dict[str, Any]] = None
    change_limits: Optional[Dict[str, Any]] = None
    observation_tools: Optional[List[Dict[str, Any]]] = None
    objective: str = ""
    scope: Optional[Dict[str, Any]] = None
    guards: Optional[List[Dict[str, Any]]] = None
    min_gain_pp: Optional[float] = None
    fitting: Optional[str] = None

#: A2's optional start keys, sent only when the caller set them (an unset one is miForge's default).
OPTIONAL_A2_KEYS = ("scope", "guards", "min_gain_pp", "fitting")


# ── the start (FR-12) ─────────────────────────────────────────────────────────


def start_body(bundle: Any, request: StartRequest, sensitivity: str, experiment_id: str) -> Dict[str, Any]:
    """EXACTLY miForge's start body (FR-12; 016 §3.3): twelve keys (A2 added `objective`, required by miForge), plus
    each of `OPTIONAL_A2_KEYS` the caller set; `construct` sent as `create`, the caller's reference the experiment id,
    and never `probe_id` (miForge knows bundles, not probes)."""
    if not request.objective or not request.objective.strip():
        raise ExperimentRefused("validation_failed", "objective is required: say in words what this run is for "
                                                     "(miForge shows it to the operator who approves it)", status=422)
    body = {
        "bundle": {"owner": OWNER, "bundle_id": bundle.id, "bundle_sha256": bundle.bundle_sha256},
        "kind": KINDS[request.kind],
        "mode": request.mode,
        "task": request.task,
        "endpoint_id": request.endpoint_id,
        "budgets": dict(request.budgets or {}),
        "change_limits": dict(request.change_limits or {}),
        "observation_tools": list(request.observation_tools or []),
        "primary_sets": list(request.primary_sets),
        "sensitivity": sensitivity,
        "caller_ref": experiment_id,
        "objective": request.objective,
    }
    for key in OPTIONAL_A2_KEYS:
        value = getattr(request, key)
        if value is not None:
            body[key] = value
    return body


def create(db: Any, forge: MiForgeWsp, request: StartRequest) -> Any:
    """Check, record and take the first steps of a new experiment. Refuses (`ExperimentRefused`) before anything is
    written when the bundle is not this probe's or not ready, a primary set is not one of its held-out sets, the
    bundle's sensitivity changed since it was built (`bundle_sensitivity_stale`, P41), or the editor endpoint is
    external and the bundle is not `not_sensitive` (`external_endpoint_needs_not_sensitive`: a courtesy, P10 — miForge
    refuses it too)."""
    from ..models.wsp import WspBundle, WspExperiment, _wsx_id
    from ..api.v1.endpoints.wsp import bundle_sensitivity_now

    if request.kind not in KINDS:
        raise ExperimentRefused("validation_failed", f"kind is one of {sorted(KINDS)}", status=422)
    if request.mode not in MODES:
        raise ExperimentRefused("validation_failed", f"mode is one of {list(MODES)}", status=422)
    bundle = db.query(WspBundle).filter(WspBundle.id == request.bundle_id).first()
    if bundle is None:
        raise ExperimentRefused("bundle_not_found", request.bundle_id, status=404)
    if bundle.probe_id != request.probe_id:
        raise ExperimentRefused("bundle_not_of_probe", f"bundle {bundle.id} is probe {bundle.probe_id}'s, not "
                                                       f"{request.probe_id}'s", status=422)
    if bundle.status != "ready" or not bundle.bundle_sha256:
        raise ExperimentRefused("bundle_not_ready", f"bundle {bundle.id} is {bundle.status}; an experiment starts "
                                                    "from a ready bundle")
    names = [s.get("name") for s in ((bundle.manifest or {}).get("heldout_ref") or {}).get("sets") or []]
    unknown = [s for s in request.primary_sets if s not in names]
    if not request.primary_sets or unknown:
        raise ExperimentRefused("primary_sets_unknown", "name one or more of the bundle's held-out sets as primary",
                                status=422, unknown=unknown, heldout_sets=names)
    now = bundle_sensitivity_now(db, bundle)["value"]
    if now != bundle.sensitivity:
        raise ExperimentRefused(
            "bundle_sensitivity_stale",
            f"the bundle was built as {bundle.sensitivity!r} and its data reads {now!r} now; build the bundle again so "
            f"miForge is told the value that holds", built=bundle.sensitivity, now=now)
    endpoint = next((e for e in forge.list_endpoints() if e.get("id") == request.endpoint_id), None)
    if endpoint is None:
        raise ExperimentRefused("editor_endpoint_unknown", f"miForge has no editor endpoint {request.endpoint_id!r}",
                                status=422)
    if endpoint.get("locality") == "external" and now != "not_sensitive":
        raise ExperimentRefused(
            "external_endpoint_needs_not_sensitive",
            f"endpoint {request.endpoint_id} is external and the bundle's data is {now!r}; only a not_sensitive bundle "
            f"may reach an external editor (mark the data not sensitive if it is, or use a local endpoint)",
            sensitivity=now, endpoint_id=request.endpoint_id)
    experiment_id = _wsx_id()
    row = WspExperiment(id=experiment_id, probe_id=request.probe_id, bundle_id=bundle.id, kind=KINDS[request.kind],
                        mode=request.mode, status="importing_bundle", origin="miworkbench",
                        start_body=start_body(bundle, request, now, experiment_id))
    db.add(row)
    db.commit()
    try:
        advance(db, forge, row.id, force=True)
    except (Unavailable, Refused):
        # The experiment is recorded; its `error` says why miForge could not be asked, and the next read or the beat
        # takes the step again.
        pass
    db.refresh(row)
    return row


# ── following (one step at a time) ────────────────────────────────────────────


def advance(db: Any, forge: MiForgeWsp, experiment_id: str, *, force: bool = False,
            dispatch_evaluation: Any = None) -> bool:
    """Take every step that can be taken now for one experiment, under its row lock. False when another caller holds
    the lock, or the row was refreshed less than `MIN_SYNC_INTERVAL` ago (unless `force`). miForge unreachable leaves
    the row as it was (its `error` says why) and raises `Unavailable` to the caller."""
    from ..core.clock import utc_now
    from ..models.wsp import WspExperiment

    row = (db.query(WspExperiment).filter(WspExperiment.id == experiment_id)
           .with_for_update(skip_locked=True).one_or_none())
    if row is None:
        db.rollback()
        return False
    if not force and row.last_synced_at is not None and utc_now() - row.last_synced_at < MIN_SYNC_INTERVAL:
        db.rollback()
        return False
    try:
        for _ in range(6):   # importing → start → approval → run → evaluate: each at most once per call
            before = row.status
            _step(db, forge, row, dispatch_evaluation or dispatch_evaluate)
            if row.status == before:
                break
            if before == "importing_bundle" or row.status == "evaluating":
                # Review W-2 (2026-11-28): a step that SENT something (a start to miForge, an evaluation to the
                # worker) is committed at once, before any further read can raise and roll it back: a rolled-back
                # start filed a second approval on the next step, a rolled-back dispatch a second evaluation.
                break
        row.last_synced_at = utc_now()
        db.commit()
    except Unavailable as down:
        db.rollback()
        _note_error(db, experiment_id, f"miForge unavailable: {down.reason}")
        raise
    except Refused as refused:
        # A refusal of a READ (a run or approval miForge no longer knows): the row keeps its state and says why.
        db.rollback()
        _note_error(db, experiment_id, f"miForge refused {refused.code}: {refused.message}")
        raise
    except BaseException:
        db.rollback()
        raise
    return True


def _note_error(db: Any, experiment_id: str, message: str) -> None:
    from ..models.wsp import WspExperiment

    row = db.query(WspExperiment).filter(WspExperiment.id == experiment_id).one_or_none()
    if row is not None:
        row.error = message[:4000]
        db.commit()


def _step(db: Any, forge: MiForgeWsp, row: Any, dispatch: Any) -> None:
    if row.status == "importing_bundle":
        _step_import(forge, row)
    elif row.status == "pending_approval":
        _step_approval(forge, row)
    elif row.status in ("running", "awaiting_evaluation") and row.miforge_run_id:
        _step_run(forge, row, dispatch)
    elif row.status == "evaluating":
        _step_evaluating(db, row)
    elif row.status == "verdicted":
        _step_imported(db, row)


def _end(row: Any, status: str, error: Optional[str]) -> None:
    row.status, row.error = status, (error or None) and str(error)[:4000]


def _step_import(forge: MiForgeWsp, row: Any) -> None:
    ref = (row.start_body or {}).get("bundle") or {}
    try:
        state = forge.get_bundle(ref["bundle_sha256"])
    except Refused as refused:
        if refused.code != "wsp_bundle_not_found":
            _end(row, "refused", f"{refused.code}: {refused.message}")
            return
        forge.import_bundle(ref["bundle_id"], ref["bundle_sha256"])
        row.error = None
        return
    status = state.get("import_status")
    if status == "failed":
        _end(row, "failed", f"miForge could not import the bundle: {state.get('import_failure')}")
    elif status == "imported":
        _start(forge, row)


#: miForge's approval actions for a start (`wsp_session`, or `wsp_session_external` for an external editor).
START_ACTIONS = ("wsp_session", "wsp_session_external")
#: Where miForge's gate stores a start's body inside an approval's `payload`: under the route's own parameter name
#: (miForge `api/agent_origin.py`; held to miForge's executor by test_wsp_experiments_cross_repo.py).
APPROVAL_BODY_KEY = "body"


def _listed(read: Any, limit: int, caller_ref: str) -> List[Dict[str, Any]]:
    """`read(limit, caller_ref=...)`, miForge's list filtered by `caller_ref` (D2); refused, the unfiltered list."""
    try:
        return read(limit, caller_ref=caller_ref)
    except Refused:
        return read(limit)


def _adopt_earlier_start(forge: MiForgeWsp, row: Any) -> bool:
    """Review W-2 (2026-11-28; the builder's open item): a start miForge accepted whose answer this app never stored
    (the commit failed, or a read after it raised and rolled the step back). Its run row carries `caller_ref` and its
    approval stores the start body (`payload.body.caller_ref`), so before a start is sent the newest of either for this
    experiment is taken instead. True when one was.

    W-5 debt 5, D2 (2026-11-29): the lists are asked for this `caller_ref` (miForge train CL's filter), so a start is
    found however many newer runs and approvals there are; a miForge without the filter answers its newest 200 runs
    and 500 approvals, today's scan, and a refusal of the filter reads those. Either way the match is checked here."""
    run = next((r for r in _listed(forge.list_runs, 200, row.id) if r.get("caller_ref") == row.id), None)
    if run is not None:
        row.approval = {**(row.approval or {}), "decide_in": "miforge", "adopted": True}
        row.miforge_run_id, row.status, row.error = str(run["run_id"]), "running", None
        return True
    for approval in _listed(forge.list_approvals, 500, row.id):
        payload = approval.get("payload")
        body = payload.get(APPROVAL_BODY_KEY) if isinstance(payload, dict) else None
        # The combined round's review (CLR-4): miForge's `?caller_ref=` keeps any approval whose stored body carries
        # this id, and a protocol test's approval is `wsp_session` too, with the route's body `{caller_ref}` alone
        # (its run is stored as `protocol_test:<ep>:<ref>`). Only this experiment's own start body names its bundle.
        if (approval.get("action") in START_ACTIONS and isinstance(body, dict) and body.get("caller_ref") == row.id
                and body.get("bundle") == (row.start_body or {}).get("bundle")):
            row.approval = {"approval_id": approval.get("approval_id"), "status": approval.get("status"),
                            "action": approval.get("action"), "expires_at": approval.get("expires_at"),
                            "request_digest": approval.get("request_digest"), "decide_in": "miforge",
                            "adopted": True}
            row.status, row.error = "pending_approval", None
            return True
    return False


def _start(forge: MiForgeWsp, row: Any) -> None:
    if _adopt_earlier_start(forge, row):
        return
    try:
        answer = forge.start_run(dict(row.start_body))
    except Refused as refused:
        if refused.code == "wsp_bundle_not_imported":
            return   # back to polling the import (FR-12): never retried blind
        _end(row, "refused", f"{refused.code}: {refused.message}")
        return
    if answer.get("_status") == 202:
        row.approval = {"approval_id": answer.get("approval_id"), "status": answer.get("status"),
                        "action": answer.get("action"), "expires_at": answer.get("expires_at"),
                        "request_digest": answer.get("request_digest"), "decide_in": "miforge"}
        row.status, row.error = "pending_approval", None
        return
    row.approval = {"needed": False, "decide_in": "miforge"}
    row.miforge_run_id, row.request_sha256 = answer.get("run_id"), answer.get("request_sha256")
    row.status, row.error = "running", None


def _step_approval(forge: MiForgeWsp, row: Any) -> None:
    approval_id = (row.approval or {}).get("approval_id")
    answer = forge.get_approval(approval_id)
    status = answer.get("status")
    row.approval = {**(row.approval or {}), "status": status, "decided_by": answer.get("decided_by"),
                    "decided_at": answer.get("decided_at")}
    result = answer.get("result") if isinstance(answer.get("result"), dict) else {}
    if status == "executed" and result.get("run_id"):
        row.miforge_run_id, row.request_sha256 = str(result["run_id"]), result.get("request_sha256")
        row.status, row.error = "running", None
    elif status in ("rejected", "expired", "failed"):
        _end(row, "refused", f"miForge's approval {approval_id} was {status}"
                             + (f": {answer.get('reason') or answer.get('error')}"
                                if answer.get("reason") or answer.get("error") else ""))


def _run_cache(record: Dict[str, Any]) -> Dict[str, Any]:
    run_row = record.get("row") if isinstance(record.get("row"), dict) else {}
    document = record.get("document") if isinstance(record.get("document"), dict) else {}
    out = {k: run_row.get(k) for k in RUN_FIELDS}
    out["candidate_id"] = document.get("candidate_id")
    out["patch_sha256"] = document.get("patch_sha256")
    return out


def _cache_verdict(row: Any, verdict: Dict[str, Any]) -> None:
    row.verdict = verdict
    row.verdict_id = row.verdict_id or verdict.get("verdict_id")
    row.heldout_uses = {s.get("name"): s.get("heldout_uses") for s in verdict.get("per_set") or []}


def _step_run(forge: MiForgeWsp, row: Any, dispatch: Any) -> None:
    record = forge.get_run_record(row.miforge_run_id)
    document = record.get("document") if isinstance(record.get("document"), dict) else {}
    row.run = _run_cache(record)
    row.request_sha256 = document.get("request_sha256") or row.request_sha256
    row.program_sha256 = document.get("program_sha256")
    row.reruns = list(document.get("program_reruns") or [])
    status, outcome = row.run.get("status"), row.run.get("outcome")
    if status in RUN_LIVE:
        # A candidate waiting for the operator stays waiting (review W-2): back to `running` it would be evaluated on
        # its own once the run read ended again.
        if row.status != "awaiting_evaluation":
            row.status = "running"
        return
    if status == "cancelled":
        _end(row, "cancelled", row.run.get("stop_reason"))
    elif status == "failed" or outcome == "failed":
        _end(row, "failed", _failure_words(row.run))
    elif outcome != "candidate" or not row.run.get("candidate_id"):
        _end(row, "no_change", row.run.get("outcome_reason") or f"the run ended with outcome {outcome!r}: no "
                                                                "candidate to import (P22)")
    elif row.origin == "miforge" or row.status == "awaiting_evaluation":
        # Never evaluated from here on its own: a verdict miForge holds is taken (evaluated in miForge, or by an
        # earlier evaluation of ours whose task ended before it stored the answer; miForge's evaluate is idempotent,
        # so that stored verdict IS the one ours returned), else the candidate waits for the operator.
        verdict = document.get("verdict")
        if isinstance(verdict, dict) and verdict.get("verdict_id"):
            row.verdict_id = None
            _cache_verdict(row, verdict)
            _end(row, "verdicted", None)
        else:
            row.status = "awaiting_evaluation"
    else:
        row.status, row.error = "evaluating", None
        dispatch(row)


def _failure_words(run: Dict[str, Any]) -> str:
    failure = run.get("failure")
    if isinstance(failure, dict):
        return f"{failure.get('code')}: {failure.get('message')}"
    return str(failure or run.get("stop_reason") or "the run failed in miForge")


def _step_evaluating(db: Any, row: Any) -> None:
    """The evaluation task moves the row itself; a task that failed or vanished leaves it `awaiting_evaluation` with
    the reason, so the operator can ask again (an evaluation is never retried on its own: each spends a use)."""
    from ..models.task_queue import TaskQueue

    task = (db.query(TaskQueue).filter(TaskQueue.task_id == row.evaluation_task_id).one_or_none()
            if row.evaluation_task_id else None)
    if task is None or task.status in ("failed", "cancelled", "orphaned"):
        _end(row, "awaiting_evaluation",
             f"the evaluation did not finish: {task.error_message if task is not None else 'no task row'}")


def _step_imported(db: Any, row: Any) -> None:
    from ..models.probe_monitor import ProbeMonitor

    probe = (db.query(ProbeMonitor.id).filter(ProbeMonitor.wsp_experiment_id == row.id)
             .order_by(ProbeMonitor.created_at.desc()).first())
    if probe is not None:
        row.imported_probe_id, row.status, row.error = probe[0], "imported", None


def mark_lens_imported(db: Any, experiment_id: str, lens_slug: str) -> None:
    """A J-Lens experiment's import completed (`import_jlens_wsp_candidate_task`, called only after the lens is
    committed): the experiment reads `imported` and names the new lens (`import_acknowledgement.lens_slug`; a lens has
    no row to point a column at, as `imported_probe_id` does). Committed here."""
    from ..models.wsp import WspExperiment

    row = db.query(WspExperiment).filter(WspExperiment.id == experiment_id).one_or_none()
    if row is None:
        return
    row.import_acknowledgement = {**(row.import_acknowledgement or {}), "lens_slug": lens_slug}
    row.status, row.error = "imported", None
    db.commit()


# ── the evaluation (step 5) ───────────────────────────────────────────────────

def dispatch_evaluate(row: Any) -> None:
    """Open the evaluation's task-queue row (the ENH-006 G17 order: the row first, under the Celery id the task is
    sent with) and send `evaluate_wsp_experiment` to the `wsp` worker. A row that cannot be written leaves the
    experiment `awaiting_evaluation` with the reason; nothing is sent."""
    import uuid

    from ..workers import jlens_progress
    from ..workers.wsp_tasks import evaluate_wsp_experiment

    celery_id = str(uuid.uuid4())
    if jlens_progress.open_row(jlens_progress.WSP_EXPERIMENT_EVALUATION, row.probe_id or "", celery_id, None,
                               "probe_monitor") is None:
        _end(row, "awaiting_evaluation", "could not record the evaluation in the task queue; nothing was sent")
        return
    row.evaluation_task_id = celery_id
    try:
        evaluate_wsp_experiment.apply_async(kwargs={"experiment_id": row.id}, task_id=celery_id)
    except Exception as exc:  # noqa: BLE001
        jlens_progress.update_row(celery_id, "failed", None, f"not dispatched: {type(exc).__name__}: {exc}"[:2000])
        _end(row, "awaiting_evaluation", f"the evaluation was not sent: {type(exc).__name__}: {exc}")


def verdict_answered(verdict: Any) -> bool:
    """miForge's own rule (`wsp/evaluate.py::answered`): a verdict is answered when the scorer took a call
    (`scorer.call_id`). An unanswered one (the scorer was unreachable or refused: nothing scored, no held-out use
    counted) is replaced by miForge's next `evaluate`."""
    scorer = (verdict or {}).get("scorer") if isinstance(verdict, dict) else None
    return bool((scorer or {}).get("call_id")) if isinstance(scorer, dict) else False


def evaluable(status: Optional[str], run: Any, verdict: Any) -> bool:
    """Whether an experiment may be evaluated (one rule for the route's gate arm and `request_evaluation`): a candidate
    with no verdict (`awaiting_evaluation`), or a `verdicted` one whose verdict is `unmeasured` and was never answered
    by the scorer. An answered verdict is never re-scored; an imported experiment never."""
    if not (run or {}).get("candidate_id"):
        return False
    if status == "awaiting_evaluation":
        return True
    return (status == "verdicted" and isinstance(verdict, dict) and verdict.get("value") == "unmeasured"
            and not verdict_answered(verdict))


NOT_EVALUABLE = ("only a candidate with no verdict, or one whose `unmeasured` verdict never reached the scorer, is "
                 "evaluated; an answered verdict is never re-scored")


def request_evaluation(db: Any, experiment_id: str, *, unarmed_agent: bool = False) -> Any:
    """The operator's explicit evaluation of a candidate that has none (`awaiting_evaluation`): a miForge-started run's
    candidate, or one whose evaluation failed; or of a `verdicted` candidate whose `unmeasured` verdict never reached
    the scorer (miForge replaces it). Refused otherwise (`evaluable`).

    `unarmed_agent` (train W-ENH014c review C1): an agent's call the route's gate let through UNARMED because the row it
    read could not be evaluated. A row that became evaluable since is refused here, under the row lock, so an agent's
    evaluation never runs without the operator's approval; its next call is armed and files one."""
    from ..models.wsp import WspExperiment

    row = (db.query(WspExperiment).filter(WspExperiment.id == experiment_id).with_for_update().one_or_none())
    if row is None:
        raise ExperimentRefused("experiment_not_found", experiment_id, status=404)
    if not evaluable(row.status, row.run, row.verdict):
        db.rollback()
        raise ExperimentRefused("experiment_not_awaiting_evaluation", f"experiment {row.id} is {row.status}; {NOT_EVALUABLE}")
    if unarmed_agent:
        db.rollback()
        raise ExperimentRefused("experiment_not_awaiting_evaluation",
                                f"experiment {row.id} became evaluable while this call was checked; call "
                                "again: an agent's evaluation waits for the operator's approval")
    row.status, row.error = "evaluating", None
    dispatch_evaluate(row)
    db.commit()
    return row


#: Why the evaluation task did not ask miForge (`evaluate` answers `{"skipped": code}`; nothing was spent).
INTERRUPTED = ("the evaluation's worker stopped before miForge answered, and an evaluation is never repeated on its own "
               "(each spends a use of every held-out set): miForge may still store its verdict, which the next refresh "
               "reads; else evaluate again")


def _claim(db: Any, row: Any, task_id: Optional[str]) -> Optional[str]:
    """None when THIS task may ask miForge now, else why not (review W-2, 2026-11-28). The experiment must be
    `evaluating` under this task's id (a send whose dispatching step was rolled back, an operator's later request, a
    verdict already stored: never evaluated), and its task-queue row must move `queued` → `running` here, atomically
    (a redelivered copy of a task whose worker died — `acks_late` — finds it `running` and asks nothing)."""
    from sqlalchemy import update

    from ..core.clock import utc_now
    from ..models.task_queue import TaskQueue

    if row.status != "evaluating":
        return "experiment_not_evaluating"
    if task_id is None:
        return None   # a direct call (tests, a shell): the status is the guard
    if row.evaluation_task_id != task_id:
        return "not_this_evaluation"
    claimed = db.execute(update(TaskQueue).where(TaskQueue.task_id == task_id, TaskQueue.status == "queued")
                         .values(status="running", started_at=utc_now())
                         .execution_options(synchronize_session=False)).rowcount
    return None if claimed == 1 else "evaluation_already_started"


#: miForge's answer to an evaluate of a candidate its replay must rebuild first: it queues (or names) the replay and
#: evaluates the candidate itself when the replay completes (miForge `wsp/reproduce.py`). A hand-off, not a failure.
REPRODUCTION_PENDING = "wsp_candidate_reproduction_pending"


def handed_off(exc: Union[Refused, Unavailable]) -> Optional[Dict[str, Any]]:
    """The task row's `progress_detail` when `exc` is miForge taking the candidate over (`REPRODUCTION_PENDING`), else
    None. `replay_run_id` is miForge's replay (None when miForge queued none: the message then says how to queue one)."""
    if not isinstance(exc, Refused) or getattr(exc, "code", None) != REPRODUCTION_PENDING:
        return None
    detail = exc.detail or {}
    return {"kind": "wsp_handed_off", "miforge_refusal": REPRODUCTION_PENDING, "replay_run_id": detail.get("replay_run_id"),
            "replay_queued": bool(detail.get("queued")),
            "evaluates_when_reproduced": bool(detail.get("evaluates_when_reproduced")),
            "message": str(exc.message)[:2000]}


def evaluate(db: Any, forge: MiForgeWsp, experiment_id: str, *, task_id: Optional[str] = None,
             on_claimed: Any = None) -> Dict[str, Any]:
    """The task body: miForge's `evaluate` for the candidate (idempotent there), then the verdict and its id stored.
    Raises `Refused` / `Unavailable`, after leaving the row `awaiting_evaluation` with why.

    First the claim (`_claim`), under the row's lock taken WAITING (not skipped): the step that dispatched this task
    still holds it until it commits, so the task reads what that step wrote, never the state before it. Not claimed:
    `{"skipped": code}` and miForge is not asked."""
    from ..models.wsp import WspExperiment

    row = db.query(WspExperiment).filter(WspExperiment.id == experiment_id).with_for_update().one()
    refused = _claim(db, row, task_id)
    if refused == "evaluation_already_started" and row.status == "evaluating" and _evaluation_alive(db, experiment_id):
        # W-5 debt 5, D3 (2026-11-29): a duplicate delivery (a broker visibility timeout) while the first execution
        # still runs. It was failed and moved the candidate to `awaiting_evaluation` while the first still answered;
        # now it ends here, touching neither the row nor the task's row, which the first completes.
        db.commit()
        logger.warning("WSP experiment %s: evaluation %s delivered again while it runs (%s)", experiment_id, task_id,
                       EVALUATION_RUNNING)
        return {"experiment_id": experiment_id, "skipped": "evaluation_running", "reason": EVALUATION_RUNNING}
    if refused is not None:
        if refused == "evaluation_already_started" and row.status == "evaluating":
            _end(row, "awaiting_evaluation", INTERRUPTED)
        if task_id is not None:
            # This task's own row, failed with why, only from the state this copy found it in: a completed row (a
            # copy delivered after the verdict) stays completed.
            from sqlalchemy import update

            from ..core.clock import utc_now
            from ..models.task_queue import TaskQueue

            started = refused == "evaluation_already_started"
            db.execute(update(TaskQueue).where(TaskQueue.task_id == task_id,
                                               TaskQueue.status == ("running" if started else "queued"))
                       .values(status="failed", completed_at=utc_now(),
                               error_message=(INTERRUPTED if started
                                              else f"not run: {refused} (miForge was not asked)")[:2000])
                       .execution_options(synchronize_session=False))
        db.commit()
        logger.warning("WSP experiment %s: evaluation %s not run (%s)", experiment_id, task_id, refused)
        return {"experiment_id": experiment_id, "skipped": refused}
    # D3: this execution's liveness, taken while the row lock is still held (a duplicate waits on that lock, so it
    # always finds this one), held on its own connection through miForge's call and given back at the end. A worker
    # that dies drops the connection, and PostgreSQL releases the lock with it.
    alive = _hold_evaluation_alive(db, experiment_id)
    try:
        db.commit()   # the claim; the row lock is not held through miForge's minutes
        if on_claimed is not None:
            on_claimed()
        row = db.query(WspExperiment).filter(WspExperiment.id == experiment_id).one()
        candidate_id = (row.run or {}).get("candidate_id")
        try:
            verdict = forge.evaluate(candidate_id, row.request_sha256)
        except (Refused, Unavailable) as exc:
            db.rollback()
            row = db.query(WspExperiment).filter(WspExperiment.id == experiment_id).one()
            handed = handed_off(exc)
            _end(row, "awaiting_evaluation", f"handed to miForge: {handed['message']}" if handed is not None
                 else f"miForge's evaluate: {exc}")
            db.commit()
            raise
        verdict.pop("_status", None)
        row.verdict_id = None   # THIS evaluation's verdict (P71), whatever was cached before
        _cache_verdict(row, verdict)
        _end(row, "verdicted", None)
        db.commit()
        return {"experiment_id": row.id, "verdict_id": row.verdict_id, "verdict": verdict.get("value")}
    finally:
        alive.close()



# ── re-scores and submitted programs (2026-12-26; miForge run contract revision 10) ────────────────────────────────

#: The evaluation settings a re-score may change (miForge `wsp/evaluate.py:rescore`); a key left out keeps the run's.
RESCORE_KEYS = ("primary_sets", "min_gain_pp", "guards", "B")
NOT_RESCORABLE = ("only a candidate with an answered verdict is re-scored (evaluate it first); a re-score is a NEW "
                  "verdict beside the run's, which is never replaced")


def rescorable(run: Any, verdict: Any) -> bool:
    """A candidate whose verdict reached the scorer (miForge re-scores from the stored patch and the run's settings)."""
    return bool((run or {}).get("candidate_id")) and verdict_answered(verdict)


def rescore_settings(given: Dict[str, Any]) -> Dict[str, Any]:
    """The settings sent to miForge: only `RESCORE_KEYS`, only those given; at least one (miForge's own rule)."""
    settings = {k: given[k] for k in RESCORE_KEYS if given.get(k) is not None}
    if not settings:
        raise ExperimentRefused("rescore_settings_missing", "a re-score changes at least one of "
                                + ", ".join(RESCORE_KEYS), status=422)
    return settings


def request_rescore(db: Any, experiment_id: str, settings: Dict[str, Any]) -> Dict[str, Any]:
    """Send the experiment's candidate to the `wsp` worker for a re-score with `settings`; its task-queue row
    (`wsp_experiment_rescore`) names the probe. Each re-score spends a use of the held-out sets it scores."""
    import uuid

    from ..models.wsp import WspExperiment
    from ..workers import jlens_progress
    from ..workers.wsp_tasks import rescore_wsp_experiment

    row = db.query(WspExperiment).filter(WspExperiment.id == experiment_id).one_or_none()
    if row is None:
        raise ExperimentRefused("experiment_not_found", experiment_id, status=404)
    if not rescorable(row.run, row.verdict):
        raise ExperimentRefused("experiment_not_rescorable", NOT_RESCORABLE, status=409)
    settings = rescore_settings(settings)
    candidate_id = row.run["candidate_id"]
    celery_id = str(uuid.uuid4())
    if jlens_progress.open_row(jlens_progress.WSP_EXPERIMENT_RESCORE, row.probe_id or "", celery_id,
                               {"experiment_id": row.id, "settings": settings}, "probe_monitor") is None:
        raise ExperimentRefused("rescore_not_sent", "could not record the re-score in the task queue; nothing "
                                "was sent", status=503)
    try:
        rescore_wsp_experiment.apply_async(kwargs={"experiment_id": row.id, "candidate_id": candidate_id,
                                                   "settings": settings}, task_id=celery_id)
    except Exception as exc:  # noqa: BLE001
        jlens_progress.update_row(celery_id, "failed", None, f"not dispatched: {type(exc).__name__}: {exc}"[:2000])
        raise ExperimentRefused("rescore_not_sent", f"the re-score was not sent: {type(exc).__name__}: {exc}",
                                status=503)
    return {"experiment_id": row.id, "candidate_id": candidate_id, "settings": settings, "task_id": celery_id,
            "status": "queued"}


def list_rescores(db: Any, forge: MiForgeWsp, experiment_id: str) -> Dict[str, Any]:
    """The experiment's candidate's re-scores from miForge, newest first (each a verdict document with its
    `rescore` settings and, per set, its `groups` when the scorer declared one)."""
    from ..models.wsp import WspExperiment

    row = db.query(WspExperiment).filter(WspExperiment.id == experiment_id).one_or_none()
    if row is None:
        raise ExperimentRefused("experiment_not_found", experiment_id, status=404)
    candidate_id = (row.run or {}).get("candidate_id")
    if not candidate_id:
        return {"experiment_id": row.id, "candidate_id": None, "items": [], "count": 0}
    items = forge.list_rescores(candidate_id)
    return {"experiment_id": row.id, "candidate_id": candidate_id, "items": items, "count": len(items)}


SUPPORT_KINDS = ("practice", "practice_train")


def submit_program(db: Any, forge: MiForgeWsp, experiment_id: str, program: str,
                   support_kind: str = "practice_train") -> Dict[str, Any]:
    """A hand-written program sent to miForge for a verdict like an editor's, copying this experiment's run's frozen
    request (`like_run_id`). This app's call is an agent's, so miForge's OPERATOR decides it (`wsp_session`,
    `decide_in: miforge`); the run it starts is on this app's bundle, so it appears here as an experiment started in
    miForge."""
    from ..models.wsp import WspExperiment

    row = db.query(WspExperiment).filter(WspExperiment.id == experiment_id).one_or_none()
    if row is None:
        raise ExperimentRefused("experiment_not_found", experiment_id, status=404)
    if not row.miforge_run_id:
        raise ExperimentRefused("experiment_has_no_run", "a program is submitted like a run miForge started; this "
                                "experiment has none yet", status=409)
    if support_kind not in SUPPORT_KINDS:
        raise ExperimentRefused("support_kind_invalid", f"support_kind is one of {', '.join(SUPPORT_KINDS)}",
                                status=422)
    answer = forge.submit_program(row.miforge_run_id, program, support_kind)
    status_code = answer.pop("_status", None)
    # Every key of `WspSubmission` in both answers (null where it does not apply), as its contract states.
    out: Dict[str, Any] = {"experiment_id": row.id, "like_run_id": row.miforge_run_id, "support_kind": support_kind,
                           "approval": None, "run_id": None, "request_sha256": None, "program_sha256": None,
                           "author": None}
    if status_code == 202:
        out["approval"] = {"approval_id": answer.get("approval_id"), "status": answer.get("status"),
                           "action": answer.get("action") or "wsp_session", "expires_at": answer.get("expires_at"),
                           "decide_in": "miforge"}
        out["status"] = "pending_approval"
        return out
    out.update({k: answer.get(k) for k in ("run_id", "request_sha256", "program_sha256", "author")})
    out["status"] = str(answer.get("status") or "queued")
    return out

#: `pg_try_advisory_lock(key, hashtext(experiment_id))`, session level: held by a live evaluation (W-5 D3).
EVALUATION_LOCK = 0x57535845  # "WSXE"
#: Why a duplicate delivery of a running evaluation did nothing.
EVALUATION_RUNNING = ("this evaluation was delivered again while its first execution still runs; that execution "
                      "stores the verdict, so this copy asked miForge nothing")


def _hold_evaluation_alive(db: Any, experiment_id: str) -> Any:
    """A connection of its own holding this experiment's liveness lock; `close()` gives it back."""
    from sqlalchemy import text

    connection = db.get_bind().connect()
    connection.execute(text("SELECT pg_advisory_lock(:key, hashtext(:id))"), {"key": EVALUATION_LOCK, "id": experiment_id})
    connection.commit()

    class _Held:
        def close(self) -> None:
            try:
                connection.execute(text("SELECT pg_advisory_unlock(:key, hashtext(:id))"),
                                   {"key": EVALUATION_LOCK, "id": experiment_id})
                connection.commit()
            finally:
                connection.close()

    return _Held()


def _evaluation_alive(db: Any, experiment_id: str) -> bool:
    """Whether another execution holds this experiment's liveness lock (the lock is tried, and given straight back)."""
    from sqlalchemy import text

    with db.get_bind().connect() as connection:
        free = connection.execute(text("SELECT pg_try_advisory_lock(:key, hashtext(:id))"),
                                  {"key": EVALUATION_LOCK, "id": experiment_id}).scalar()
        if free:
            connection.execute(text("SELECT pg_advisory_unlock(:key, hashtext(:id))"),
                               {"key": EVALUATION_LOCK, "id": experiment_id})
        connection.commit()
    return not free


# ── discovery of runs started in miForge ──────────────────────────────────────


def discover(db: Any, forge: MiForgeWsp, *, limit: int = 200) -> List[str]:
    """Record every miForge run on one of this app's bundles that has no experiment row yet (`origin = "miforge"`),
    and return the new rows' ids. One run-list read, plus one document read per run not seen before; a run on no
    bundle of ours is remembered in this process and never read again."""
    from sqlalchemy import text

    from ..models.wsp import WspBundle, WspExperiment, _wsx_id

    runs = forge.list_runs(limit)
    db.execute(text("SELECT pg_advisory_xact_lock(:key, 0)"), {"key": DISCOVERY_LOCK})
    known = {r[0] for r in db.query(WspExperiment.miforge_run_id).filter(
        WspExperiment.miforge_run_id.isnot(None)).all()}
    by_ref = {r[0] for r in db.query(WspExperiment.id).all()}
    ours = {b.bundle_sha256: b for b in db.query(WspBundle).filter(WspBundle.bundle_sha256.isnot(None)).all()}
    added: List[str] = []
    for run in runs:
        run_id = run.get("run_id")
        if not run_id or run_id in known or run.get("caller_ref") in by_ref:
            continue
        with _NOT_OURS_LOCK:
            if run_id in _NOT_OURS:
                continue
        document = forge.get_run(run_id)
        ref = ((document.get("request") or {}).get("bundle") or {}) if isinstance(document.get("request"), dict) else {}
        bundle = ours.get(ref.get("bundle_sha256")) if ref.get("owner") == OWNER else None
        if bundle is None:
            with _NOT_OURS_LOCK:
                if len(_NOT_OURS) >= _NOT_OURS_MAX:
                    _NOT_OURS.clear()
                _NOT_OURS.add(run_id)
            continue
        request = document.get("request") or {}
        row = WspExperiment(id=_wsx_id(), probe_id=bundle.probe_id, bundle_id=bundle.id,
                            kind=str(request.get("kind") or document.get("kind") or "repair")[:16],
                            mode=str(request.get("mode") or "session")[:16], status="running", origin="miforge",
                            miforge_run_id=run_id, request_sha256=document.get("request_sha256"))
        db.add(row)
        added.append(row.id)
    db.commit()
    return added


# ── the view (FR-13) ──────────────────────────────────────────────────────────


def our_score_calls(db: Any, bundle: Any, until: Any = None) -> Dict[str, int]:
    """Per held-out set of `bundle` (by name): how many of this app's own score calls scored a candidate on that set,
    over every bundle whose held-out reference carries the same set (name and row-id digest). Compared with miForge's
    use count (FR-13): more here than there means the set was scored outside a verdict miForge counted. `until` leaves
    out the calls made after that moment: a verdict's own use count never grows, so later calls are no mismatch."""
    from sqlalchemy import func

    from ..models.wsp import WspBundle, WspScoreCall

    sets = {(s.get("name"), s.get("row_ids_sha256"))
            for s in ((bundle.manifest or {}).get("heldout_ref") or {}).get("sets") or []}
    if not sets:
        return {}
    carrying: Dict[str, List[str]] = {}
    for other in db.query(WspBundle).filter(WspBundle.probe_id == bundle.probe_id,
                                            WspBundle.manifest.isnot(None)).all():
        for s in ((other.manifest or {}).get("heldout_ref") or {}).get("sets") or []:
            key = (s.get("name"), s.get("row_ids_sha256"))
            if key in sets:
                carrying.setdefault(key[0], []).append(other.id)
    upto = [WspScoreCall.created_at <= until] if until is not None else []
    counts = dict(db.query(WspScoreCall.bundle_id, func.count(WspScoreCall.id))
                  .filter(WspScoreCall.bundle_id.in_([b for ids in carrying.values() for b in ids]),
                          WspScoreCall.status == "scored", WspScoreCall.candidate_tensors_sha256.isnot(None), *upto)
                  .group_by(WspScoreCall.bundle_id).all()) if carrying else {}
    return {name: sum(counts.get(b, 0) for b in set(ids)) for name, ids in carrying.items()}


def _scored_at(db: Any, verdict: Dict[str, Any]) -> Any:
    """When the last score call behind `verdict` was recorded; None when it names none this app holds."""
    from sqlalchemy import func

    from ..models.wsp import WspScoreCall

    scorer = verdict.get("scorer") if isinstance(verdict.get("scorer"), dict) else {}
    ids = [i for i in [scorer.get("call_id"), *(scorer.get("call_ids") or [])] if isinstance(i, str)]
    return db.query(func.max(WspScoreCall.created_at)).filter(WspScoreCall.id.in_(ids)).scalar() if ids else None


def heldout_use_lines(db: Any, row: Any, bundle: Any) -> List[Dict[str, Any]]:
    """FR-13: per held-out set, miForge's use count beside this app's own score-call count when the verdict was
    scored, flagged when ours is higher."""
    if not isinstance(row.verdict, dict):
        return []
    ours = our_score_calls(db, bundle, _scored_at(db, row.verdict)) if bundle is not None else {}
    lines = []
    for s in row.verdict.get("per_set") or []:
        name, miforge = s.get("name"), s.get("heldout_uses")
        mine = ours.get(name)
        lines.append({"name": name, "role": s.get("role"), "primary": s.get("primary"), "miforge_uses": miforge,
                      "our_score_calls": mine,
                      "disagrees": bool(mine is not None and isinstance(miforge, int) and mine > miforge)})
    return lines


def _task_state(db: Any, task_id: Optional[str]) -> Optional[Dict[str, Any]]:
    from ..models.task_queue import TaskQueue

    if not task_id:
        return None
    task = db.query(TaskQueue).filter(TaskQueue.task_id == task_id).one_or_none()
    if task is None:
        return None
    detail = task.progress_detail if isinstance(task.progress_detail, dict) else {}
    return {"task_id": task.task_id, "task_queue_id": task.id, "status": task.status, "progress": task.progress,
            "error_message": task.error_message, "entity_id": task.entity_id,
            # miForge took the candidate over (`handed_off`): its replay, and that miForge evaluates it itself.
            "handed_off": detail if detail.get("kind") == "wsp_handed_off" else None,
            # The import's refusal as it answered it (`wsp_tasks.import_wsp_candidate`; ENH-019 071 barrier half:
            # `coverage_regressed` names the lost row ids per set, composed and per sub-barrier).
            "refusal": detail if detail.get("kind") == "wsp_import_refused" else None}


def view(db: Any, row: Any) -> Dict[str, Any]:
    """The answer of `GET /wsp/experiments[/{id}]`: the row, the cached miForge state and FR-13's use lines. No program
    source: a program-mode run is its digest and its re-runs."""
    from ..models.wsp import WspBundle

    bundle = db.query(WspBundle).filter(WspBundle.id == row.bundle_id).first() if row.bundle_id else None
    body = row.start_body or {}
    return {
        "id": row.id, "probe_id": row.probe_id, "bundle_id": row.bundle_id, "origin": row.origin,
        "kind": row.kind, "mode": row.mode, "status": row.status, "open": row.status in OPEN_STATUSES,
        "task": body.get("task"), "objective": body.get("objective"), "endpoint_id": body.get("endpoint_id") or (row.run or {}).get("endpoint_id"),
        "primary_sets": body.get("primary_sets"), "sensitivity": body.get("sensitivity"),
        "miforge_run_id": row.miforge_run_id, "request_sha256": row.request_sha256, "approval": row.approval,
        "run": row.run, "verdict": row.verdict, "verdict_id": row.verdict_id,
        # FU-7b: an `improved` stands only when a fresh primary set confirms it (the import's own rule).
        "standing": standing(row.verdict) if isinstance(row.verdict, dict) else None,
        "heldout_uses": heldout_use_lines(db, row, bundle),
        "program_sha256": row.program_sha256, "reruns": list(row.reruns or []),
        "evaluation_task_id": row.evaluation_task_id,
        # Each job's own task-queue row (queued, running, completed, failed and why): what the page shows for the
        # evaluation and the import once they leave the active list.
        "jobs": {"evaluation": _task_state(db, row.evaluation_task_id),
                 "import": _task_state(db, (row.import_acknowledgement or {}).get("task_id"))},
        "imported_probe_id": row.imported_probe_id,
        "imported_lens_slug": (row.import_acknowledgement or {}).get("lens_slug"),
        "import_acknowledgement": row.import_acknowledgement, "error": row.error,
        "last_synced_at": row.last_synced_at.isoformat() if row.last_synced_at else None,
        "created_at": row.created_at.isoformat() if row.created_at else None,
    }


def refresh(db: Any, forge: Optional[MiForgeWsp], rows: Iterable[Any]) -> Optional[str]:
    """Advance each refreshed row; the reason miForge could not be asked, else None. Never raises for miForge."""
    if forge is None:
        return None
    for row in list(rows):
        if row.status not in REFRESHED_STATUSES:
            continue
        try:
            advance(db, forge, row.id)
        except Unavailable as down:
            return down.reason
        except Refused as refused:
            logger.warning("WSP experiment %s: miForge refused a read: %s", row.id, refused)
    return None
