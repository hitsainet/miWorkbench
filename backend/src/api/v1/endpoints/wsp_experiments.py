"""ENH-010 044 phase 3: WSP experiments through miForge (FR-12, FR-13, FR-14; FTASKS 13.2–13.4, 14.1), prefix `/wsp`.

Train W-2, 2026-11-28. The driver is `services/wsp_experiments.py`; these routes start an experiment, read one or a
probe's list (each read takes the steps that can be taken now, as the beat does), ask for the evaluation of a candidate
that has none, list miForge's editor endpoints for the start form, and import an experiment's verdicted candidate.

* **miForge absent** (`MIFORGE_API_URL` empty or not answering): a start, an evaluation request, the endpoint list and
  the import answer 503 `{code: miforge_unavailable, unavailable: "miforge", reason}`; a READ still answers the rows
  this app holds, with `miforge: {reachable: false, reason}` (miWorkbench works without miForge, P18).
* **The evaluation is gated for every agent** (ENH-014 PW3a FR-3a.19, train W-ENH014c; D14 class 1: it spends a use of
  every held-out set, P24): `evaluate_wsp_experiment`, filed and spent by the route for every agent, the MCP pod's
  included (Q-C1 (a)), so `manage_wsp_experiment` relays its 202. `EVALUATE_ARM` leaves unarmed a call that would be
  refused before anything is spent (miForge not configured, no such experiment, or one not awaiting evaluation): the
  handler's own 503, 404 or 409 answers it and nothing is filed. The operator's call (no agent header) is unchanged.
* **The import is gated** exactly as the file import: `import_wsp_candidate`, the route spending an agent's approval
  (`wsp.approval_gated`); the operator's call needs none. It imports THE VERDICT THIS EXPERIMENT EVALUATED (its stored
  `verdict_id`, P71, R4B-1): miForge's snapshot of the run document stored with that verdict, never the live one.
"""
from __future__ import annotations

import base64
import json
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Literal, Optional, Tuple

from sqlalchemy import select
from fastapi import APIRouter, HTTPException, Query, Request
from pydantic import BaseModel, ConfigDict, Field
from starlette.concurrency import run_in_threadpool

from ....core.approval_gate import EVERY_AGENT, ParsedParams, declares, gated_responses, require_consumed_approval
from ....core.clock import utc_now
from ....schemas import workbench_answers as WA
from .wsp import ImportAcknowledgement, _session, approval_gated, queue_import

router = APIRouter(prefix="/wsp", tags=["wsp"])


def _unavailable(reason: str) -> HTTPException:
    return HTTPException(status_code=503, detail={"code": "miforge_unavailable", "unavailable": "miforge",
                                                  "reason": reason, "message": reason})


def _forge():
    from ....services.miforge_wsp_client import MiForgeWsp, Unavailable

    try:
        return MiForgeWsp()
    except Unavailable as down:
        raise _unavailable(down.reason)


def _refused(exc: Any) -> HTTPException:
    """miForge's own refusal, relayed by its code (never re-worded into ours)."""
    return HTTPException(status_code=exc.status if 400 <= exc.status < 500 else 409,
                         detail={"code": exc.code, "message": exc.message, "decide_in": "miforge", **exc.detail})


class ExperimentRequest(BaseModel):
    """FR-12's start. `kind` `construct` is sent to miForge as `create`; `budgets`, `change_limits` and
    `observation_tools` are miForge's own shapes, passed as given (miForge validates and defaults them)."""

    model_config = ConfigDict(extra="forbid")

    probe_id: str = Field(min_length=1, max_length=64)
    bundle_id: str = Field(min_length=1, max_length=64)
    kind: Literal["inspect", "repair", "construct", "create"]
    mode: Literal["session", "program"] = "session"
    task: str = Field(min_length=1, max_length=4000)
    #: A2 (miForge FR-016.61, WR-61, D34): what the run is for, shown to miForge's operator; miForge refuses a start
    #: without it (`wsp_request_invalid`).
    objective: str = Field(min_length=1, max_length=4000)
    endpoint_id: str = Field(min_length=1, max_length=128)
    primary_sets: List[str] = Field(min_length=1, max_length=64)
    budgets: Optional[Dict[str, Any]] = None
    change_limits: Optional[Dict[str, Any]] = None
    observation_tools: Optional[List[Dict[str, Any]]] = Field(None, max_length=64)
    #: A2, miForge's own shapes passed as given (miForge validates and defaults them; omitted when not set):
    #: `scope` {tensors?, metrics?} (FR-016.61), `guards` [{metric, set, tolerance}] (FR-016.55), `min_gain_pp`
    #: (FR-016.53) and `fitting` `no_fitting` | `closed_form_only` (FR-018.28).
    scope: Optional[Dict[str, Any]] = None
    guards: Optional[List[Dict[str, Any]]] = Field(None, max_length=64)
    min_gain_pp: Optional[float] = Field(None, ge=0)
    fitting: Optional[Literal["no_fitting", "closed_form_only"]] = None


@router.post("/experiments", status_code=201,  # ENH-014 FR-3a.19: documentation only
             responses={201: {"model": WA.WspExperiment, "description": "The experiment, moved as far as it can go"}})
async def start_experiment(body: ExperimentRequest) -> Dict[str, Any]:
    """Start a repair, construct or inspect run in miForge on one of the probe's ready bundles (FR-12): checked here
    first (the bundle, the primary sets, sensitivity re-read live: `bundle_sensitivity_stale`; an external endpoint
    with a bundle that is not `not_sensitive`: `external_endpoint_needs_not_sensitive`), recorded, and moved as far
    as it can go now — usually to `pending_approval`, miForge's approval, decided in miForge."""
    from ....services import wsp_experiments as wx
    from ....services.miforge_wsp_client import Refused, Unavailable

    request = wx.StartRequest(**body.model_dump())

    def _work():
        db = _session()
        forge = _forge()
        try:
            return wx.view(db, wx.create(db, forge, request))
        finally:
            forge.close()
            db.close()

    try:
        return await run_in_threadpool(_work)
    except wx.ExperimentRefused as refused:
        raise HTTPException(status_code=refused.status, detail=refused.body())
    except Unavailable as down:
        raise _unavailable(down.reason)
    except Refused as refused:
        raise _refused(refused)


#: A list's page size when none is asked for, and the most one page may hold: 135 full experiments on one probe were
#: 795 KB, so a list is bounded by default (operator, 2026-12-18) and pages newest first.
LIST_DEFAULT_LIMIT = 20
LIST_MAX_LIMIT = 200


class ExperimentFilter(BaseModel):
    """A list's filters and page. Every filter narrows; none given lists every row the other filters allow."""

    probe_id: Optional[str] = None
    #: A J-Lens's experiments (2026-12-23, J-Lens WSP UI gap): those on a bundle of this lens (`wsp_bundles.lens_slug`);
    #: a J-Lens experiment has no probe.
    lens_slug: Optional[str] = None
    miforge_run_id: Optional[str] = None
    candidate_id: Optional[str] = None
    status: Optional[str] = None
    kind: Optional[str] = None
    mode: Optional[str] = None
    limit: int = LIST_DEFAULT_LIMIT
    offset: int = 0


def _filtered(query: Any, f: ExperimentFilter) -> Any:
    from ....models.wsp import WspExperiment

    if f.probe_id is not None:
        query = query.filter(WspExperiment.probe_id == f.probe_id)
    if f.lens_slug is not None:
        from ....models.wsp import WspBundle

        query = query.filter(WspExperiment.bundle_id.in_(
            select(WspBundle.id).where(WspBundle.lens_slug == f.lens_slug)))
    if f.miforge_run_id is not None:
        query = query.filter(WspExperiment.miforge_run_id == f.miforge_run_id)
    if f.candidate_id is not None:
        # The candidate is miForge's, cached on the run row (`run.candidate_id`).
        query = query.filter(WspExperiment.run["candidate_id"].astext == f.candidate_id)
    if f.status is not None:
        query = query.filter(WspExperiment.status == f.status)
    if f.kind is not None:
        # The UI's `construct` is stored as miForge's `create` (R2B-18).
        query = query.filter(WspExperiment.kind == ("create" if f.kind == "construct" else f.kind))
    if f.mode is not None:
        query = query.filter(WspExperiment.mode == f.mode)
    return query


def compact(view: Dict[str, Any]) -> Dict[str, Any]:
    """One list row: enough to find an experiment and read its outcome; the whole experiment stays on `get`."""
    run = view.get("run") if isinstance(view.get("run"), dict) else {}
    verdict = view.get("verdict") if isinstance(view.get("verdict"), dict) else {}
    construction = verdict.get("construction") if isinstance(verdict.get("construction"), dict) else {}
    return {"id": view["id"], "probe_id": view.get("probe_id"), "miforge_run_id": view.get("miforge_run_id"),
            "candidate_id": run.get("candidate_id"), "kind": view.get("kind"), "mode": view.get("mode"),
            "origin": view.get("origin"), "status": view.get("status"), "open": bool(view.get("open")),
            "verdict": verdict.get("value"), "standing": view.get("standing"),
            "construction": construction.get("value"), "created_at": view.get("created_at")}


def _read(probe_id: Optional[str], experiment_id: Optional[str],
          f: Optional[ExperimentFilter] = None) -> Dict[str, Any]:
    """Discover, take the steps that can be taken, and answer the rows; miForge's absence is part of the answer.
    A list answers one page (`f.limit` rows from `f.offset`, newest first) and refreshes only that page."""
    from ....models.wsp import WspExperiment
    from ....services import wsp_experiments as wx
    from ....services.miforge_wsp_client import MiForgeWsp, Unavailable

    if experiment_id is None and f is None:
        f = ExperimentFilter(probe_id=probe_id)
    db = _session()
    forge, reason = None, None
    try:
        try:
            forge = MiForgeWsp()
        except Unavailable as down:
            reason = down.reason
        query = db.query(WspExperiment)
        query = (query.filter(WspExperiment.id == experiment_id) if experiment_id is not None
                 else _filtered(query, f))
        if forge is not None and experiment_id is None:
            try:
                wx.discover(db, forge)
            except Unavailable as down:
                reason = down.reason
            except Exception:  # noqa: BLE001 - a listing never fails for discovery
                db.rollback()
                wx.logger.warning("WSP experiment discovery failed", exc_info=True)
        ordered = query.order_by(WspExperiment.created_at.desc(), WspExperiment.id.desc())
        total = None
        if experiment_id is None:
            total = query.count()
            ordered = ordered.offset(f.offset).limit(f.limit)
        rows = ordered.all()
        if experiment_id is not None and not rows:
            raise HTTPException(status_code=404, detail={"code": "experiment_not_found", "message": experiment_id})
        if forge is not None and reason is None:
            reason = wx.refresh(db, forge, rows)
        db.expire_all()
        ids = [r.id for r in rows]
        by_id = {r.id: r for r in db.query(WspExperiment).filter(WspExperiment.id.in_(ids)).all()} if ids else {}
        rows = [by_id[i] for i in ids if i in by_id]
        answer: Dict[str, Any] = {"experiments": [wx.view(db, r) for r in rows],
                                  "miforge": {"reachable": reason is None, "reason": reason}}
        if experiment_id is None:
            following = f.offset + len(rows)
            answer.update(total=total, limit=f.limit, offset=f.offset,
                          next_offset=following if following < total else None)
        return answer
    finally:
        if forge is not None:
            forge.close()
        db.close()


_RUN_ID = Query(None, min_length=1, max_length=64, description="miForge's run id (wsp_…)")
_CANDIDATE_ID = Query(None, min_length=1, max_length=64, description="miForge's candidate id (wspc_…)")
_STATUS = Query(None, min_length=1, max_length=24, description="the experiment's status")
_KIND = Query(None, description="inspect, repair, construct or create (construct is miForge's create)")
_MODE = Query(None, description="session or program")
_LIMIT = Query(LIST_DEFAULT_LIMIT, ge=1, le=LIST_MAX_LIMIT, description="the page size, newest first")
_OFFSET = Query(0, ge=0, description="how many rows to skip (the previous page's next_offset)")

KindFilter = Optional[Literal["inspect", "repair", "construct", "create"]]
ModeFilter = Optional[Literal["session", "program"]]


@router.get("/experiments",
            responses={200: {"model": WA.WspExperimentList, "description": "A probe's experiments, newest first"}})
async def list_experiments(probe_id: str = Query(..., min_length=1, max_length=64),
                           miforge_run_id: Optional[str] = _RUN_ID, candidate_id: Optional[str] = _CANDIDATE_ID,
                           status: Optional[str] = _STATUS, kind: KindFilter = _KIND, mode: ModeFilter = _MODE,
                           limit: int = _LIMIT, offset: int = _OFFSET) -> Dict[str, Any]:
    """A probe's experiments, one page newest first, each refreshed from miForge (FR-12, FR-13): the ones started here,
    and the runs started in miForge on this probe's bundles (`origin: miforge`). Filters narrow by miForge's run id,
    candidate id, status, kind and mode; `next_offset` names the next page (null on the last). Answers the rows held
    here when miForge is not reachable. The compact form is `GET /wsp/experiments/rows`."""
    f = ExperimentFilter(probe_id=probe_id, miforge_run_id=miforge_run_id, candidate_id=candidate_id, status=status,
                         kind=kind, mode=mode, limit=limit, offset=offset)
    return {"probe_id": probe_id, **await run_in_threadpool(_read, probe_id, None, f)}


@router.get("/experiments/rows",
            responses={200: {"model": WA.WspExperimentRows,
                             "description": "Compact experiment rows, newest first, filtered and paged"}})
async def list_experiment_rows(probe_id: Optional[str] = Query(None, min_length=1, max_length=64),
                               lens_slug: Optional[str] = Query(None, min_length=1, max_length=256, description=(
                                   "a J-Lens's slug: the experiments on its J-Lens WSP bundles")),
                               miforge_run_id: Optional[str] = _RUN_ID, candidate_id: Optional[str] = _CANDIDATE_ID,
                               status: Optional[str] = _STATUS, kind: KindFilter = _KIND, mode: ModeFilter = _MODE,
                               limit: int = _LIMIT, offset: int = _OFFSET) -> Dict[str, Any]:
    """Find experiments without reading them whole: one compact row each (id, miForge's run and candidate ids, kind,
    mode, status, verdict, standing, construction value, created_at), newest first, one page. Name a probe, a J-Lens
    (`lens_slug`: the experiments on its J-Lens WSP bundles), a run id (`wsp_…`) or a candidate id (`wspc_…`); status,
    kind and mode narrow further. The whole experiment is `GET /wsp/experiments/{id}`."""
    if probe_id is None and lens_slug is None and miforge_run_id is None and candidate_id is None:
        raise HTTPException(status_code=422, detail={
            "code": "experiment_filter_required",
            "message": "name probe_id, lens_slug, miforge_run_id or candidate_id"})
    f = ExperimentFilter(probe_id=probe_id, lens_slug=lens_slug, miforge_run_id=miforge_run_id,
                         candidate_id=candidate_id, status=status,
                         kind=kind, mode=mode, limit=limit, offset=offset)
    answer = await run_in_threadpool(_read, None, None, f)
    return {"rows": [compact(v) for v in answer.pop("experiments")], **answer}


@router.get("/experiments/{experiment_id}",
            responses={200: {"model": WA.WspExperimentRead, "description": "One experiment, refreshed from miForge"}})
async def get_experiment(experiment_id: str) -> Dict[str, Any]:
    """One experiment, refreshed from miForge: status, the relayed approval, the run's progress and usage, the verdict
    beside every baseline, each held-out set's use count, the program's digest and re-runs (never its source)."""
    answer = await run_in_threadpool(_read, None, experiment_id)
    return {**answer["experiments"][0], "miforge": answer["miforge"]}


@declares("state:experiment_awaiting_evaluation")
def EVALUATE_ARM(parsed: ParsedParams) -> bool:  # noqa: N802 — a named constant, as `approval_gate`'s arms
    """ENH-014 FR-3a.19 (047a-wsp TD-5): the evaluation is gated only for a call that can run. Unarmed — so the handler's
    own answer stands and NOTHING is filed — when miForge is not configured here (503 `miforge_unavailable`), the
    experiment does not exist (404) or it is not evaluable (409, `services.wsp_experiments.evaluable`). An arm that raises
    gates (fail closed). A sync database read: the gate runs it in the thread pool (`approval_gate.decide`, ENH-015
    helper A item 3), never on the event loop."""
    from ....models.wsp import WspExperiment
    from ....services import miforge_wsp_client
    from ....services.wsp_experiments import evaluable

    if not miforge_wsp_client.base_url():
        return False
    db = _session()
    try:
        row = (db.query(WspExperiment.status, WspExperiment.run, WspExperiment.verdict)
               .filter(WspExperiment.id == str(parsed.path.get("experiment_id"))).one_or_none())
    finally:
        db.close()
    if row is None:
        return False
    return evaluable(row.status, row.run, row.verdict)


@router.post("/experiments/{experiment_id}/evaluate", status_code=202,
             dependencies=[require_consumed_approval("evaluate_wsp_experiment", exempt_agents=EVERY_AGENT,
                                                     arm=EVALUATE_ARM)],
             responses=gated_responses(WA.WspExperiment, status_code=202))
async def evaluate_experiment(experiment_id: str, request: Request) -> Dict[str, Any]:
    """Ask miForge to evaluate a candidate that has no verdict (`awaiting_evaluation`): a run started in miForge, or
    one whose evaluation failed; or one whose `unmeasured` verdict never reached the scorer (miForge replaces it; an
    answered verdict is never re-scored). Each evaluation spends a use of every held-out set (P24), so it is never automatic for
    such a run. On the `wsp` worker, with its task-queue row. An agent's call waits for the operator (ENH-014
    FR-3a.19): the route files `evaluate_wsp_experiment` and spends it on the approved re-call."""
    from ....services import wsp_experiments as wx
    from ....services.miforge_wsp_client import base_url

    if not base_url():
        raise _unavailable("MIFORGE_API_URL is not set on this backend, so miForge cannot be asked")
    # Train W-ENH014c review C1: the gate left this AGENT's call unarmed on the row it read (not evaluable then); if
    # the row became evaluable since, the call is refused under the row's lock instead of running without the operator.
    unarmed_agent = getattr(request.state, "approval_unarmed", None) == "evaluate_wsp_experiment"

    def _work():
        db = _session()
        try:
            return wx.view(db, wx.request_evaluation(db, experiment_id, unarmed_agent=unarmed_agent))
        finally:
            db.close()

    try:
        return await run_in_threadpool(_work)
    except wx.ExperimentRefused as refused:
        raise HTTPException(status_code=refused.status, detail=refused.body())


# ── 2026-12-26 (miForge run contract revision 10): re-scores and submitted programs ──────────────────────────────


class RescoreRequest(BaseModel):
    """miForge's re-score settings (`wsp/evaluate.py:rescore`): at least one; a key left out keeps the run's."""

    model_config = ConfigDict(extra="forbid")

    primary_sets: Optional[List[str]] = Field(None, min_length=1, max_length=64)
    min_gain_pp: Optional[float] = Field(None, ge=0, le=50)
    guards: Optional[List[Dict[str, Any]]] = Field(None, max_length=64)
    B: Optional[int] = Field(None, ge=100, le=100_000)


@declares("state:experiment_rescorable")
def RESCORE_ARM(parsed: ParsedParams) -> bool:  # noqa: N802 — a named constant, as EVALUATE_ARM
    """Gated only for a call that can run: unarmed (the handler's 503, 404 or 409 answers it and nothing is filed)
    when miForge is not configured, the experiment does not exist or its candidate has no answered verdict."""
    from ....models.wsp import WspExperiment
    from ....services import miforge_wsp_client
    from ....services.wsp_experiments import rescorable

    if not miforge_wsp_client.base_url():
        return False
    db = _session()
    try:
        row = (db.query(WspExperiment.run, WspExperiment.verdict)
               .filter(WspExperiment.id == str(parsed.path.get("experiment_id"))).one_or_none())
    finally:
        db.close()
    return row is not None and rescorable(row.run, row.verdict)


@router.post("/experiments/{experiment_id}/rescore", status_code=202,
             dependencies=[require_consumed_approval("rescore_wsp_experiment", exempt_agents=EVERY_AGENT,
                                                     arm=RESCORE_ARM)],
             responses=gated_responses(WA.WspRescoreQueued, status_code=202))
async def rescore_experiment(experiment_id: str, body: RescoreRequest) -> Dict[str, Any]:
    """Re-score the experiment's candidate and its controls with new evaluation settings, without re-running the
    editor (miForge `POST /wsp/candidates/{id}/rescore`): queued on the `wsp` worker with its task-queue row; the
    result is a NEW verdict, read with `GET /wsp/experiments/{id}/rescores` (the run's verdict is never replaced).
    Each re-score spends a use of the held-out sets it scores, so an agent's call waits for the operator
    (`rescore_wsp_experiment`, filed and spent here)."""
    from ....services import wsp_experiments as wx
    from ....services.miforge_wsp_client import base_url

    if not base_url():
        raise _unavailable("MIFORGE_API_URL is not set on this backend, so miForge cannot be asked")

    def _work():
        db = _session()
        try:
            return wx.request_rescore(db, experiment_id, body.model_dump(exclude_none=True))
        finally:
            db.close()

    try:
        return await run_in_threadpool(_work)
    except wx.ExperimentRefused as refused:
        raise HTTPException(status_code=refused.status, detail=refused.body())


@router.get("/experiments/{experiment_id}/rescores",
            responses={200: {"model": WA.WspRescoreList, "description": "The candidate's re-scores, newest first"}})
async def list_experiment_rescores(experiment_id: str) -> Dict[str, Any]:
    """The experiment's candidate's re-scores from miForge, newest first: each a verdict document naming the settings
    it changed (`rescore`) with, per held-out set, its results by prompt group (`groups`) when the scorer declared
    one."""
    from ....services import wsp_experiments as wx
    from ....services.miforge_wsp_client import Refused, Unavailable

    def _work():
        db = _session()
        forge = _forge()
        try:
            return wx.list_rescores(db, forge, experiment_id)
        finally:
            forge.close()
            db.close()

    try:
        return await run_in_threadpool(_work)
    except wx.ExperimentRefused as refused:
        raise HTTPException(status_code=refused.status, detail=refused.body())
    except Unavailable as down:
        raise _unavailable(down.reason)
    except Refused as refused:
        raise _refused(refused)


class SubmissionRequest(BaseModel):
    """A hand-written program (miForge `POST /wsp/submissions`), scored like the experiment's run's."""

    model_config = ConfigDict(extra="forbid")

    program: str = Field(min_length=1, max_length=1 << 20)
    support_kind: Literal["practice", "practice_train"] = "practice_train"


@router.post("/experiments/{experiment_id}/submissions", status_code=201,
             responses={201: {"model": WA.WspSubmission, "description": "miForge's approval, or the queued run"}})
async def submit_experiment_program(experiment_id: str, body: SubmissionRequest) -> Dict[str, Any]:
    """Submit a hand-written WSP program for a verdict, like this experiment's run (miForge copies that run's frozen
    request: bundle, kind, change limits, primary sets, guards). miForge's operator decides it (`wsp_session`,
    `decide_in: miforge`; IDL-54: miWorkbench adds no gate of its own); the run then appears here as an experiment
    started in miForge on the same bundle."""
    from ....services import wsp_experiments as wx
    from ....services.miforge_wsp_client import Refused, Unavailable

    def _work():
        db = _session()
        forge = _forge()
        try:
            return wx.submit_program(db, forge, experiment_id, body.program, body.support_kind)
        finally:
            forge.close()
            db.close()

    try:
        return await run_in_threadpool(_work)
    except wx.ExperimentRefused as refused:
        raise HTTPException(status_code=refused.status, detail=refused.body())
    except Unavailable as down:
        raise _unavailable(down.reason)
    except Refused as refused:
        raise _refused(refused)


@router.get("/editor-endpoints")
async def list_editor_endpoints() -> Dict[str, Any]:
    """miForge's editor endpoints, for the start form: id, model, kind, locality and what a start on it would be
    refused with today (never a key, a base URL or a price)."""
    from ....services.miforge_wsp_client import Refused, Unavailable

    def _work():
        forge = _forge()
        try:
            return forge.list_endpoints()
        finally:
            forge.close()

    try:
        rows = await run_in_threadpool(_work)
    except Unavailable as down:
        raise _unavailable(down.reason)
    except Refused as refused:
        raise _refused(refused)
    return {"endpoints": [{k: r.get(k) for k in ("id", "model", "kind", "locality", "runs_refused")} for r in rows]}


class ExperimentImportRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    acknowledgement: Optional[ImportAcknowledgement] = None


#: The run document's fields a verdict snapshot leaves out (miForge FR-016.33a): `run_sha256` is the snapshot's stated
#: digest, `program_reruns` the live run's list (neither is part of the hash).
SNAPSHOT_OMITS = ("run_sha256", "program_reruns")


# ENH-014 FR-3a.20 (train W-ENH014c): `import_wsp_candidate(experiment_id=…)` calls this route, so it is covered and
# declares the gate's pending 202 beside its own (046 FR-046.7).
@router.post("/experiments/{experiment_id}/import", status_code=202,
             dependencies=[approval_gated("import_wsp_candidate")],
             responses=gated_responses(WA.WspExperimentImporting, status_code=202))
async def import_experiment(experiment_id: str, body: ExperimentImportRequest) -> Dict[str, Any]:
    """Import the experiment's verdicted candidate as a NEW probe (FR-14), exactly as `POST /wsp/candidates/import`
    imports the same documents: rung 0, then calibrated and evaluated from the held-out captures, the parent unchanged.
    The verdict imported is the one this experiment evaluated (its `verdict_id`): miForge's stored snapshot of the run
    document for that verdict, its patch manifest and `edit.npz`, each checked against the digest miForge states. A
    verdict other than `improved` (or an `improved_unconfirmed`) needs the acknowledgement naming it. An agent needs an
    approved `import_wsp_candidate` request, which this route spends."""
    from ....models.wsp import WspExperiment

    token = uuid.uuid4().hex

    def _load():
        db = _session()
        try:
            # W-5 debt 5, D1 (2026-11-29): the check and the claim below under the row's lock, in one transaction. Two
            # POSTs inside the ~1 s before either recorded its task id both passed the task-row check and both queued.
            row = db.query(WspExperiment).filter(WspExperiment.id == experiment_id).with_for_update().one_or_none()
            if row is None:
                raise HTTPException(status_code=404, detail={"code": "experiment_not_found", "message": experiment_id})
            if row.status != "verdicted" or not row.verdict_id or not (row.run or {}).get("candidate_id"):
                raise HTTPException(status_code=409, detail={
                    "code": "experiment_not_verdicted",
                    "message": f"experiment {row.id} is {row.status}; only a verdicted candidate is imported"})
            # Review W-2 (2026-11-28): an import of this experiment already queued or running is not queued again (a
            # second click made a second probe). A failed one may be retried.
            from ....models.task_queue import TaskQueue

            earlier = (row.import_acknowledgement or {}).get("task_id")
            task = db.query(TaskQueue).filter(TaskQueue.task_id == earlier).one_or_none() if earlier else None
            if task is not None and task.status in ("queued", "running"):
                raise HTTPException(status_code=409, detail={
                    "code": "experiment_import_in_progress", "task_id": earlier,
                    "message": f"experiment {row.id}'s import {earlier} is {task.status}; wait for it"})
            ack = dict(row.import_acknowledgement or {})
            if _claim_is_live(ack.get(IMPORT_CLAIM)):
                raise HTTPException(status_code=409, detail={
                    "code": "experiment_import_in_progress", "task_id": None,
                    "message": f"experiment {row.id}'s import is being queued (since "
                               f"{ack[IMPORT_CLAIM].get('at')}); wait for it"})
            ack[IMPORT_CLAIM] = {"token": token, "at": utc_now().isoformat()}
            row.import_acknowledgement = ack
            db.commit()
            db.refresh(row)
            db.expunge(row)
            return row
        finally:
            db.close()

    def _release():
        """The claim given back when this request ends without recording a task (miForge down, a mismatch, a failed
        queue): the next POST may import. Only this request's own claim."""
        db = _session()
        try:
            row = db.query(WspExperiment).filter(WspExperiment.id == experiment_id).with_for_update().one_or_none()
            ack = dict((row.import_acknowledgement if row is not None else None) or {})
            if (ack.get(IMPORT_CLAIM) or {}).get("token") == token:
                ack.pop(IMPORT_CLAIM)
                row.import_acknowledgement = ack or None
            db.commit()
        finally:
            db.close()

    experiment = await run_in_threadpool(_load)
    try:
        return await _import_claimed(experiment, experiment_id, body)
    except BaseException:
        await run_in_threadpool(_release)
        raise


#: The key of `WspExperiment.import_acknowledgement` holding an import being queued (W-5 D1): `{token, at}`.
IMPORT_CLAIM = "claim"
#: A claim older than this is a request that died before recording its task (a crashed pod), not one in progress.
IMPORT_CLAIM_TTL_S = 300


def _claim_is_live(claim: Any) -> bool:
    if not isinstance(claim, dict):
        return False
    try:
        at = datetime.fromisoformat(str(claim.get("at")))
    except ValueError:
        return False
    if at.tzinfo is None:
        at = at.replace(tzinfo=timezone.utc)
    return (utc_now() - at).total_seconds() < IMPORT_CLAIM_TTL_S


async def verdict_documents(experiment: Any, *, with_arrays: bool) -> Tuple[Dict[str, Any], Dict[str, Any],
                                                                             Optional[bytes]]:
    """The documents of THE VERDICT THIS EXPERIMENT EVALUATED (its `verdict_id`, P71, R4B-1): miForge's stored snapshot
    of the run document (with its stated `run_sha256` and the run's re-runs put back), the patch manifest and, when
    asked, `edit.npz`. Shared by the probe import and the J-Lens import of an experiment (2026-12-23). Raises the
    route's HTTPException: 503 `miforge_unavailable`, miForge's own refusal, 409 `experiment_documents_mismatch`."""
    from ....services.miforge_wsp_client import Refused, Unavailable

    candidate_id = experiment.run["candidate_id"]

    def _fetch():
        forge = _forge()
        try:
            snapshot, run_sha256 = forge.get_run_document_snapshot(candidate_id, experiment.verdict_id)
            patch = forge.get_patch(candidate_id, "patch.json")
            arrays = forge.get_patch(candidate_id, "edit.npz") if with_arrays else None
        finally:
            forge.close()
        return snapshot, run_sha256, patch, arrays

    try:
        snapshot, run_sha256, patch, arrays = await run_in_threadpool(_fetch)
    except Unavailable as down:
        raise _unavailable(down.reason)
    except Refused as refused:
        raise _refused(refused)
    try:
        document, manifest = json.loads(snapshot), json.loads(patch)
    except ValueError:
        raise _unavailable("miForge's verdict snapshot or patch manifest is not JSON")
    if not isinstance(document, dict) or not isinstance(manifest, dict) or \
            any(k in document for k in SNAPSHOT_OMITS):
        raise _unavailable("miForge's verdict snapshot is not a run document without run_sha256 and program_reruns")
    document = {**document, "run_sha256": run_sha256, "program_reruns": list(experiment.reruns or [])}
    if (document.get("verdict") or {}).get("verdict_id") != experiment.verdict_id:
        raise HTTPException(status_code=409, detail={
            "code": "experiment_documents_mismatch",
            "message": f"miForge's snapshot carries verdict {(document.get('verdict') or {}).get('verdict_id')}, not "
                       f"the experiment's {experiment.verdict_id}; nothing was imported"})
    return document, manifest, arrays


async def _import_claimed(experiment: Any, experiment_id: str, body: "ExperimentImportRequest") -> Dict[str, Any]:
    """The import once this request holds the claim: miForge's documents, the queued task, the task id recorded."""
    from ....models.wsp import WspExperiment

    document, manifest, arrays = await verdict_documents(experiment, with_arrays=True)
    acknowledgement = body.acknowledgement.model_dump() if body.acknowledgement else None
    answer = await queue_import(document, manifest, base64.b64encode(arrays).decode("ascii"), acknowledgement,
                                experiment=experiment)

    def _record():
        db = _session()
        try:
            db.query(WspExperiment).filter(WspExperiment.id == experiment_id).update(
                {"import_acknowledgement": {"acknowledgement": acknowledgement, "task_id": answer["task_id"],
                                            "task_queue_id": answer["task_queue_id"]}},
                synchronize_session=False)
            db.commit()
        finally:
            db.close()

    await run_in_threadpool(_record)
    return {**answer, "experiment_id": experiment_id, "verdict_id": experiment.verdict_id}
