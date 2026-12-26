"""Feature 054 (ENH-016) routes: saved watchlists and their calibration, swap demonstrations, judge-label import.

Kept beside `jlens.py` (same `/jlens` prefix) so the lens-registry internals there stay untouched. Every route here
has an MCP tool (`mcp_server/tools/jlens_records.py`) and a UI card (`components/jlens/*`).
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Literal, Optional, Union

from fastapi import APIRouter, Depends, HTTPException, Request, status
from pydantic import BaseModel, Field
from sqlalchemy.ext.asyncio import AsyncSession
from starlette.concurrency import run_in_threadpool

from ....core.approval_gate import gated_responses, require_consumed_approval
from ....core.deps import get_db
from ....schemas.gpu import AUTO, GPU_REQUEST_DESCRIPTION, GpuRequestStr
from ....schemas.jlens import GateOverrideFields
from ....schemas import jlens_answers as JL
from ....services.jlens_gate import PathClass
from ....services.jlens_row_sources import SourceRefused
from ..gpu_request import resolve_gpu_request
from .jlens_gate_deps import gate_of, require_jlens_gate

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/jlens", tags=["jlens"])


def _service():
    from . import jlens as endpoint

    return endpoint._service()


#: The miDataworks split marks each 054 source reads (`jlens_row_sources.read_rows(set_kinds=...)`).
PAIR_KINDS = ("minimal_pairs",)
CALIBRATION_KINDS = ("watchlist_calibration",)
LABEL_KINDS = ("annotation_labels",)


def _refuse(exc: SourceRefused, code: int = status.HTTP_400_BAD_REQUEST) -> HTTPException:
    return HTTPException(status_code=exc.status or code, detail=exc.detail())


# ── gate resolvers: the lens is named by the saved record in the PATH ─────────────────────────────────────────────


async def _resolve_lens_slug(db: AsyncSession, slug: Optional[str]):
    from .jlens import _model_for_lens

    if not slug:
        return None
    ref = next((a for a in _service().list_artifacts() if a.slug == slug), None)
    if ref is None:
        return None
    row = await _model_for_lens(db, ref)
    return None if row is None else (row, ref)


async def resolve_demo(db: AsyncSession, raw: Dict[str, Any]):
    from ....core.database import get_sync_db
    from ....models.jlens_records import JLensSwapDemo

    demo_id = (raw.get("__path_params__") or {}).get("demo_id")

    def read():
        with get_sync_db() as s:
            demo = s.query(JLensSwapDemo).filter(JLensSwapDemo.id == demo_id).first()
            return None if demo is None else demo.lens_slug

    return await _resolve_lens_slug(db, await run_in_threadpool(read))


resolve_demo.reads_path = True  # type: ignore[attr-defined]


async def resolve_watchlist(db: AsyncSession, raw: Dict[str, Any]):
    from ....core.database import get_sync_db
    from ....services import jlens_watchlist_store as store

    watchlist_id = (raw.get("__path_params__") or {}).get("watchlist_id")

    def read():
        with get_sync_db() as s:
            versions = store.versions_of(s, watchlist_id)
            return versions[-1].lens_slug if versions else None

    return await _resolve_lens_slug(db, await run_in_threadpool(read))


resolve_watchlist.reads_path = True  # type: ignore[attr-defined]


# ── watchlists (FR-3) ─────────────────────────────────────────────────────────────────────────────────────────────


class WatchlistVersionRequest(BaseModel):
    """A new immutable version. Omitted fields are carried from the latest version."""

    artifact_ref: Optional[str] = None
    scoring_definition: Optional[str] = None
    concepts: Optional[List[Dict[str, Any]]] = None
    control_set: Optional[List[str]] = None
    layers: Optional[List[int]] = None
    window_aggregation: Optional[Literal["mean", "max"]] = None
    concept_selection: Optional[Dict[str, Any]] = None


@router.get("/watchlists", summary="Saved watchlists, each with its latest version and staleness",
            responses={200: {"model": JL.JLensWatchlistListAnswer, "description": "Saved watchlists"}})
async def list_watchlists() -> Dict[str, Any]:
    from ....core.database import get_sync_db
    from ....models.jlens_records import JLensWatchlist
    from ....services import jlens_watchlist_store as store

    def read():
        with get_sync_db() as s:
            rows = s.query(JLensWatchlist).order_by(JLensWatchlist.created_at.desc()).all()
            return [store.watchlist_answer(s, w, _service(), with_versions=False) for w in rows]

    items = await run_in_threadpool(read)
    return {"watchlists": items, "total": len(items)}


@router.get("/watchlists/{watchlist_id}", summary="One watchlist: every version (stale computed now) and calibrations",
            responses={200: {"model": JL.JLensWatchlistAnswer, "description": "The watchlist"}})
async def get_watchlist(watchlist_id: str) -> Dict[str, Any]:
    from ....core.database import get_sync_db
    from ....services import jlens_watchlist_store as store

    def read():
        with get_sync_db() as s:
            return store.watchlist_answer(s, store.get_or_refuse(s, watchlist_id), _service())

    try:
        return await run_in_threadpool(read)
    except SourceRefused as exc:
        raise _refuse(exc, status.HTTP_404_NOT_FOUND) from exc


@router.post("/watchlists/{watchlist_id}/versions", status_code=status.HTTP_201_CREATED,
             summary="Add an immutable version (bound to the lens's current digest)",
             responses={201: {"model": JL.JLensWatchlistAnswer, "description": "The watchlist with its new version"}})
async def new_watchlist_version(watchlist_id: str, request: WatchlistVersionRequest) -> Dict[str, Any]:
    from ....core.database import get_sync_db
    from ....services import jlens_watchlist_store as store

    def write():
        with get_sync_db() as s:
            watchlist = store.get_or_refuse(s, watchlist_id)
            latest = store.versions_of(s, watchlist_id)[-1]
            lens_ref = request.artifact_ref or latest.lens_slug
            ref, digest = store.current_lens(_service(), lens_ref)
            if ref is None:
                raise SourceRefused("jlens_artifact_unknown", f"no committed J-lens artifact {lens_ref!r}",
                                    artifact_ref=lens_ref)
            fields = dict(
                scoring_definition=request.scoring_definition or latest.scoring_definition,
                concepts=request.concepts if request.concepts is not None else latest.concepts,
                control_set=request.control_set if request.control_set is not None else latest.control_set,
                window_aggregation=request.window_aggregation or latest.window_aggregation,
            )
            concepts = store.validate_definition(name=watchlist.name, lens_ref=ref.slug, **fields)
            version = store.add_version(
                s, watchlist, lens_slug=ref.slug, lens_sha256=digest, scoring_definition=fields["scoring_definition"],
                concepts=concepts, control_set=fields["control_set"],
                layers=request.layers if request.layers is not None else latest.layers,
                window_aggregation=fields["window_aggregation"],
                concept_selection=request.concept_selection or latest.concept_selection,
                warnings=store.with_caveats(latest.warnings,
                                            store.caveats_for_lens(s, ref, [c["token"] for c in concepts])),
            )
            s.commit()
            return store.watchlist_answer(s, watchlist, _service()) | {"created_version_id": version.id}

    try:
        return await run_in_threadpool(write)
    except SourceRefused as exc:
        raise _refuse(exc) from exc
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc


class CalibrationRequest(GateOverrideFields):
    """Calibrate a watchlist's thresholds on a held-apart set (FR-4)."""

    source: Dict[str, Any] = Field(description="{kind: inline, rows} | {kind: dataset, dataset_id, split} | "
                                               "{kind: midataworks, version_id}")
    target_fpr: Optional[float] = Field(None, description="REQUIRED: the false-positive target, in (0, 1)")
    family_target_fpr: Optional[float] = Field(
        None, description="057 FR-057.30: a FAMILY false-alarm target in (0, 1); each of the m concepts is then cut at "
                          "the Šidák target 1 - (1 - family_target_fpr)^(1/m) instead of target_fpr")
    scope: str = Field("all", description="Only 'all' in v1")
    window_aggregation: Literal["mean", "max"] = "mean"
    warnings: List[Dict[str, Any]] = Field(default_factory=list,
                                           description="The set's judge-independence warnings, carried to the record")
    gpu: GpuRequestStr = Field(AUTO, description=GPU_REQUEST_DESCRIPTION)


async def _refuse_bad_calibration_rows_before_approval(watchlist_id: str, http_request: Request) -> None:
    """054 debt: the calibration rows' refusals (`jlens_calibration_split_overlap` and the other `check_rows` codes) run
    BEFORE the approval gate, so a refused body neither files an approval (an agent's first call) nor spends one (an
    approved re-call). The handler checks again. Anything this cannot read is left to the handler's own answers."""
    from ....core.approval_gate import read_json_body
    from ....core.database import get_sync_db
    from ....services import jlens_watchlist_calibration as cal
    from ....services import jlens_watchlist_store as store
    from ....services.jlens_row_sources import read_rows

    try:
        request = CalibrationRequest.model_validate(await read_json_body(http_request) or {})
        rows = await run_in_threadpool(lambda: read_rows(request.source, set_kinds=CALIBRATION_KINDS))

        def selection():
            with get_sync_db() as s:
                return store.versions_of(s, watchlist_id)[-1].concept_selection
        concept_selection = await run_in_threadpool(selection)
    except Exception:  # noqa: BLE001 - the handler refuses these in its own words
        return
    try:
        await run_in_threadpool(cal.check_rows, rows, concept_selection)
    except SourceRefused as exc:
        raise _refuse(exc) from exc


@router.post(
    "/watchlists/{watchlist_id}/calibrate",
    status_code=status.HTTP_202_ACCEPTED,
    summary="Calibrate a watchlist's thresholds on a held-apart set (GPU)",
    dependencies=[require_jlens_gate(PathClass.WATCHLIST, resolve=resolve_watchlist),
                  Depends(_refuse_bad_calibration_rows_before_approval),
                  require_consumed_approval("calibrate_jlens_watchlist")],
    responses=gated_responses(JL.JLensCalibrationAccepted, status_code=status.HTTP_202_ACCEPTED),
)
async def calibrate_watchlist(watchlist_id: str, request: CalibrationRequest, http_request: Request,
                              db: AsyncSession = Depends(get_db)) -> Dict[str, Any]:
    from ....core.database import get_sync_db
    from ....models.jlens_records import JLensWatchlistCalibration
    from ....services import jlens_watchlist_calibration as cal
    from ....services import jlens_watchlist_store as store
    from ....services.gpu_dispatch import gpu_delay
    from ....services.jlens_row_sources import read_rows
    from ....workers import jlens_progress
    from ....workers.jlens_watchlist_tasks import calibrate_watchlist_task
    from .jlens import _model_for_lens

    try:
        cal.check_request(target_fpr=request.target_fpr, scope=request.scope,
                          window_aggregation=request.window_aggregation, family_target_fpr=request.family_target_fpr)
        rows = await run_in_threadpool(lambda: read_rows(request.source, set_kinds=CALIBRATION_KINDS))

        def prepare():
            with get_sync_db() as s:
                store.get_or_refuse(s, watchlist_id)
                version = store.versions_of(s, watchlist_id)[-1]
                # A version bound to an older lens file would be measured through the CURRENT lens and recorded under
                # the old digest; its result would read stale and could never travel. Rebind first.
                fresh = store.staleness(version, _service())
                if fresh["stale"]:
                    raise SourceRefused("jlens_watchlist_stale",
                                        f"version {version.number} names lens file {version.lens_sha256[:12]}…, not "
                                        "the lens's current file; add a version, then calibrate",
                                        watchlist_id=watchlist_id, version_id=version.id,
                                        stale_reason=fresh["stale_reason"])
                checked = cal.check_rows(rows, version.concept_selection)
                return version.id, version.lens_slug, version.lens_sha256, checked

        version_id, lens_slug, lens_sha256, checked = await run_in_threadpool(prepare)
    except SourceRefused as exc:
        raise _refuse(exc, status.HTTP_409_CONFLICT if exc.code == "jlens_watchlist_stale"
                      else status.HTTP_400_BAD_REQUEST) from exc

    ref = next((a for a in _service().list_artifacts() if a.slug == lens_slug), None)
    model_row = await _model_for_lens(db, ref) if ref is not None else None
    model_id = None if model_row is None else model_row.id
    if model_id is None:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT,
                            detail=f"no model row names the lens {lens_slug!r}; the calibration runs that model")

    def record():
        with get_sync_db() as s:
            c = JLensWatchlistCalibration(
                watchlist_id=watchlist_id, from_version_id=version_id, lens_slug=lens_slug, lens_sha256=lens_sha256,
                status="queued", source={k: v for k, v in request.source.items() if k != "rows"} | {
                    "row_ids_sha256": checked["leakage_check"]["row_ids_sha256"], "n_rows": len(rows)},
                target_fpr=float(request.target_fpr), scope=request.scope,
                window_aggregation=request.window_aggregation, split_counts=checked["split_counts"],
                leakage_check=checked["leakage_check"], warnings=list(request.warnings),
            )
            s.add(c)
            s.commit()
            return c.id

    calibration_id = await run_in_threadpool(record)
    gpu_request = resolve_gpu_request(request.gpu, can_split=True)
    task = gpu_delay(calibrate_watchlist_task)(
        calibration_id=calibration_id, model_id=model_id,
        rows=[{k: r.get(k) for k in ("row_id", "text", "split_role", "label", "concept", "source_kind")} for r in rows],
        gpu_request=gpu_request,
        **({"family_target_fpr": float(request.family_target_fpr)} if request.family_target_fpr is not None else {}),
    )

    def stamp():
        with get_sync_db() as s:
            c = s.query(JLensWatchlistCalibration).filter(JLensWatchlistCalibration.id == calibration_id).one()
            c.task_id = task.id
            s.commit()

    await run_in_threadpool(stamp)
    jlens_progress.open_row(jlens_progress.WATCHLIST_CALIBRATION, model_id, task.id, retry_params={"gpu": gpu_request})
    return {"calibration_id": calibration_id, "task_id": task.id, "watchlist_id": watchlist_id,
            "from_version_id": version_id, "scope": request.scope, "window_aggregation": request.window_aggregation,
            "split_counts": checked["split_counts"], "gate": gate_of(http_request).to_dict(), "status": "queued"}


# ── swap demonstrations (FR-2) ────────────────────────────────────────────────────────────────────────────────────


class SwapDemoRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=255)
    model_id: str
    artifact_id: str = Field(description="The lens (artifact identifier) the swaps are credited to")
    pair_source: Dict[str, Any] = Field(description="{kind: inline, rows:[{pair_id, pair_role a|b, concept, answer, "
                                                    "prompt}]} | {kind: dataset, dataset_id, split} | "
                                                    "{kind: midataworks, version_id, split} (a published minimal_pairs version, downloaded)")
    layers: Optional[List[int]] = Field(None, description="Omit for the lens's workspace band")
    bases: List[Literal["jacobian_pullback", "unembedding"]] = Field(
        default_factory=lambda: ["jacobian_pullback", "unembedding"])
    positions: Union[Literal["all", "prompt", "last"], List[int]] = "all"
    alpha: float = 1.0
    control_seed: int = 0
    #: Demo gap G-C (2026-12-19): an answer that is not ONE token in the model's vocabulary is refused
    #: (`jlens_swap_multi_token_answer`, 409, naming each answer and its pieces) unless acknowledged here.
    acknowledge_multi_token: bool = Field(
        False, description="Save although an answer is not one token in the model's vocabulary (the swap then scores "
                           "only its first piece: weaker evidence)")


def _demo_answer(demo: Any, runs: List[Any]) -> Dict[str, Any]:
    from ....services.jlens_swap_demo import dispatch_result

    return {
        "id": demo.id, "name": demo.name, "model_id": demo.model_id, "lens_slug": demo.lens_slug,
        "lens_sha256": demo.lens_sha256,
        "pair_source": {k: v for k, v in demo.pair_source.items() if k != "rows"}
        | ({"n_rows": len(demo.pair_source.get("rows") or [])} if demo.pair_source.get("kind") == "inline" else {}),
        "layers": demo.layers, "bases": demo.bases, "positions": demo.positions, "alpha": demo.alpha,
        "control_seed": demo.control_seed,
        "created_at": demo.created_at.isoformat() if demo.created_at else None,
        "runs": [{
            "id": r.id, "lens_slug": r.lens_slug, "lens_sha256": r.lens_sha256, "method": r.method, "gate": r.gate,
            "created_at": r.created_at.isoformat() if r.created_at else None,
            # Kept figures first (they survive the result backend's expiry), else the backend's, kept on read.
            "dispatches": [d | {"result": dispatch_result(r.id, d, r.created_at)} for d in r.dispatches],
        } for r in runs],
        # G-C's two fields are answered on every read (the contract requires them): a save fills them from its token
        # check; a stored demo kept no check (rows saved before G-C, and every read since), so they read null,
        # "not checked here", never an invented empty list. A run's own check is on its method.
        "token_check": None, "multi_token_answers": None,
    }


@router.post("/swap-demos", status_code=status.HTTP_201_CREATED, summary="Save a swap-demonstration recipe",
             responses={201: {"model": JL.JLensSwapDemoAnswer, "description": "The saved demo"}})
async def save_swap_demo(request: SwapDemoRequest) -> Dict[str, Any]:
    from ....core.database import get_sync_db
    from ....models.jlens_records import JLensSwapDemo
    from ....services import jlens_watchlist_store as store
    from ....services.jlens_row_sources import read_rows
    from ....services.jlens_swap_demo import answer_token_check, plan_demo_run

    ref, digest = store.current_lens(_service(), request.artifact_id)
    if ref is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND,
                            detail={"code": "jlens_artifact_unknown",
                                    "message": f"no committed J-lens artifact {request.artifact_id!r}"})
    try:
        rows = await run_in_threadpool(lambda: read_rows(request.pair_source, set_kinds=PAIR_KINDS))
        plan_demo_run(rows, request.bases)  # refuse an unrunnable recipe at save, not at the first replay
        # G-C: a split answer is refused unless acknowledged; the answer names the split ones either way.
        tokens = await run_in_threadpool(lambda: answer_token_check(
            rows, request.model_id, acknowledged=request.acknowledge_multi_token))
    except SourceRefused as exc:
        raise _refuse(exc) from exc

    def write():
        with get_sync_db() as s:
            demo = JLensSwapDemo(
                name=request.name, model_id=request.model_id, lens_slug=ref.slug, lens_sha256=digest,
                pair_source=request.pair_source, layers=request.layers, bases=list(request.bases),
                positions=request.positions, alpha=request.alpha, control_seed=request.control_seed)
            s.add(demo)
            s.commit()
            return _demo_answer(demo, []) | tokens

    return await run_in_threadpool(write)


@router.get("/swap-demos", summary="Saved swap demonstrations, each with its runs (control beside intervened)",
            responses={200: {"model": JL.JLensSwapDemoListAnswer, "description": "Saved demos"}})
async def list_swap_demos(model_id: Optional[str] = None) -> Dict[str, Any]:
    from ....core.database import get_sync_db
    from ....models.jlens_records import JLensSwapDemo, JLensSwapDemoRun

    def read():
        with get_sync_db() as s:
            q = s.query(JLensSwapDemo)
            if model_id:
                q = q.filter(JLensSwapDemo.model_id == model_id)
            out = []
            for demo in q.order_by(JLensSwapDemo.created_at.desc()).all():
                runs = (s.query(JLensSwapDemoRun).filter(JLensSwapDemoRun.demo_id == demo.id)
                        .order_by(JLensSwapDemoRun.created_at.desc()).all())
                out.append(_demo_answer(demo, runs))
            return out

    items = await run_in_threadpool(read)
    return {"demos": items, "total": len(items)}


class SwapDemoRunRequest(GateOverrideFields):
    gpu: GpuRequestStr = Field(AUTO, description=GPU_REQUEST_DESCRIPTION)
    acknowledge_multi_token: bool = Field(
        False, description="Run although an answer is not one token in the model's vocabulary (G-C); recorded on the "
                           "run's method")


async def _refuse_multi_token_before_approval(demo_id: str, http_request: Request) -> None:
    """G-C: a demo whose answers split is refused (`jlens_swap_multi_token_answer`) BEFORE the approval gate, so the
    refusal neither files nor spends an approval. The handler checks again. Anything unreadable is left to it."""
    from ....core.approval_gate import read_json_body
    from ....core.database import get_sync_db
    from ....models.jlens_records import JLensSwapDemo
    from ....services.jlens_row_sources import read_rows
    from ....services.jlens_swap_demo import answer_token_check

    try:
        request = SwapDemoRunRequest.model_validate(await read_json_body(http_request) or {})

        def read():
            with get_sync_db() as s:
                demo = s.query(JLensSwapDemo).filter(JLensSwapDemo.id == demo_id).first()
                return None if demo is None else (demo.model_id, demo.pair_source)
        found = await run_in_threadpool(read)
        if found is None:
            return
        rows = await run_in_threadpool(lambda: read_rows(found[1], set_kinds=PAIR_KINDS))
    except Exception:  # noqa: BLE001 - the handler refuses these in its own words
        return
    try:
        await run_in_threadpool(lambda: answer_token_check(rows, found[0],
                                                           acknowledged=request.acknowledge_multi_token))
    except SourceRefused as exc:
        if exc.code == "jlens_swap_multi_token_answer":
            raise _refuse(exc) from exc


@router.post(
    "/swap-demos/{demo_id}/runs",
    status_code=status.HTTP_202_ACCEPTED,
    summary="Replay a swap demonstration: two interventions per answer group and basis, each with its control",
    dependencies=[require_jlens_gate(PathClass.INTERVENTION, resolve=resolve_demo),
                  Depends(_refuse_multi_token_before_approval),
                  require_consumed_approval("run_jlens_intervention")],
    responses=gated_responses(JL.JLensSwapDemoRunAccepted, status_code=status.HTTP_202_ACCEPTED),
)
async def run_swap_demo(demo_id: str, request: SwapDemoRunRequest, http_request: Request) -> Dict[str, Any]:
    from ....core.database import get_sync_db
    from ....models.jlens_records import JLensSwapDemo, JLensSwapDemoRun
    from ....services.gpu_dispatch import gpu_delay
    from ....services.jlens_row_sources import read_rows
    from ....services.jlens_swap_demo import answer_token_check, dispatch_payload, method_record, plan_demo_run
    from ....workers import jlens_progress
    from ....workers.jlens_intervention_tasks import run_intervention_task

    def read():
        with get_sync_db() as s:
            demo = s.query(JLensSwapDemo).filter(JLensSwapDemo.id == demo_id).first()
            if demo is not None:
                s.expunge(demo)
            return demo

    demo = await run_in_threadpool(read)
    if demo is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"No swap demo {demo_id!r}")
    try:
        rows = await run_in_threadpool(lambda: read_rows(demo.pair_source, set_kinds=PAIR_KINDS))
        plans = plan_demo_run(rows, demo.bases)
        tokens = await run_in_threadpool(lambda: answer_token_check(
            rows, demo.model_id, acknowledged=request.acknowledge_multi_token))
    except SourceRefused as exc:
        raise _refuse(exc) from exc

    gate = gate_of(http_request)
    ticket = gate.ticket()
    gpu_request = resolve_gpu_request(request.gpu, can_split=True)
    method = method_record(layers=demo.layers, positions=demo.positions, alpha=demo.alpha,
                           control_seed=demo.control_seed)
    method["multi_token_answers"] = tokens["multi_token_answers"]
    method["token_check"] = tokens["token_check"]

    # THE RUN ROW FIRST (2026-12-19): each task writes its figures into it when done, so they outlive the result
    # backend's expiry; the dispatches are filled in below.
    def create():
        with get_sync_db() as s:
            run = JLensSwapDemoRun(demo_id=demo.id, lens_slug=demo.lens_slug, lens_sha256=demo.lens_sha256,
                                   method=method, dispatches=[], gate=gate.to_dict())
            s.add(run)
            s.commit()
            return run.id

    run_id = await run_in_threadpool(create)
    dispatches = []
    for plan in plans:
        task = gpu_delay(run_intervention_task)(**dispatch_payload(demo, plan), gpu_request=gpu_request,
                                                gate_ticket=ticket, swap_demo_run_id=run_id)
        jlens_progress.open_row(jlens_progress.INTERVENTION, demo.model_id, task.id, retry_params={"gpu": gpu_request})
        dispatches.append({"group": plan.group, "basis": plan.basis, "direction": plan.direction,
                           "direction_token": plan.direction_token, "target_token": plan.target_token,
                           "n_trials": plan.n_trials, "task_id": task.id})

    def write():
        from sqlalchemy.orm.attributes import flag_modified

        with get_sync_db() as s:
            run = s.query(JLensSwapDemoRun).filter(JLensSwapDemoRun.id == run_id).with_for_update().one()
            # A task finishing before this commit finds no entry to fill (a GPU run outlasts a commit by far); its
            # figures are then kept by the first read (`dispatch_result`).
            run.dispatches = list(dispatches)
            flag_modified(run, "dispatches")
            s.commit()

    await run_in_threadpool(write)
    return {"run_id": run_id, "demo_id": demo.id, "interventions": len(dispatches), "dispatches": dispatches,
            "method": method, "gate": gate.to_dict(), "status": "queued"}


# ── judge-label import (FR-5) ─────────────────────────────────────────────────────────────────────────────────────


class ImportLabelsRequest(BaseModel):
    source: Dict[str, Any] = Field(description="{kind: midataworks, version_id} (an annotation_labels version) | "
                                               "{kind: inline, rows}")
    manifest: Dict[str, Any] = Field(default_factory=dict,
                                     description="dataset_version, run_id, rubric, judges, warnings of the version")


@router.post("/annotations/import-labels", summary="Import judge verdicts beside annotations (never writes a label)",
             responses={200: {"model": JL.JLensAnnotationImportReport, "description": "What was attached"}})
async def import_annotation_labels(request: ImportLabelsRequest) -> Dict[str, Any]:
    from ....core.database import get_sync_db
    from ....services.jlens_annotation_import import import_labels
    from ....services.jlens_row_sources import read_rows

    try:
        rows = await run_in_threadpool(lambda: read_rows(request.source, set_kinds=LABEL_KINDS))
        manifest = dict(request.manifest)
        manifest.setdefault("dataset_version", request.source.get("version_id"))

        def write():
            with get_sync_db() as s:
                report = import_labels(s, manifest, rows)
                s.commit()
                return report.as_dict()

        return await run_in_threadpool(write)
    except SourceRefused as exc:
        code = status.HTTP_503_SERVICE_UNAVAILABLE if exc.code == "midataworks_not_connected" else status.HTTP_400_BAD_REQUEST
        raise _refuse(exc, code) from exc


@router.delete("/annotations/verdicts",
               summary="Remove imported judge verdicts (one feature's, or a dataset version's on an SAE); never a label",
               responses={200: {"model": JL.JLensAnnotationVerdictRemoval, "description": "What was removed"}})
async def remove_annotation_verdicts(
    sae_id: str,
    dataset_version: str,
    feature_index: Optional[int] = None,
    surface: Optional[Literal["decoder", "encoder"]] = None,
    lens_type: Optional[str] = None,
) -> Dict[str, Any]:
    """Debt B item 1: the undo of `import-labels`. With `feature_index` (and optionally `surface`, `lens_type`) one
    annotation's verdict from that version is removed; without it, every verdict that version attached on the SAE. The
    annotation and the feature's label stay as they were (`labels_written: 0`)."""
    from ....core.database import get_sync_db
    from ....models.jlens_records import JLensAnnotationVerdict as V

    def remove() -> int:
        with get_sync_db() as s:
            query = s.query(V).filter(V.sae_id == sae_id, V.dataset_version == dataset_version)
            if feature_index is not None:
                query = query.filter(V.feature_index == feature_index)
            if surface is not None:
                query = query.filter(V.surface == surface)
            if lens_type is not None:
                query = query.filter(V.lens_type == lens_type)
            removed = query.delete(synchronize_session=False)
            s.commit()
            return int(removed)

    removed = await run_in_threadpool(remove)
    return {"sae_id": sae_id, "dataset_version": dataset_version, "feature_index": feature_index, "surface": surface,
            "lens_type": lens_type, "removed": removed, "labels_written": 0}
