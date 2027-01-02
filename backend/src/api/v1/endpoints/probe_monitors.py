"""REST surface for probe monitors (032 FR-1, FR-5, FR-9, FR-11–FR-14).

⚠ VALIDATION THAT NEEDS DATA LIVES IN THE SERVICE, NOT HERE. The schemas reject what a
request alone can settle (an unknown rule, a stride below 1); the 20-per-class floor, a
layer beyond the model's depth and a missing SAE all need the database or the model, and
they return 422 naming the offending value. A route that guessed at those would produce a
202 for a run that can only ever fail when the worker places it.

⚠ `GET /probes/{id}` ASSEMBLES THE REPORT SERVER-SIDE, including the rung's wording. A
detector's language is the thing most likely to drift above its evidence, and miServer
mirrors these strings verbatim — so the client is never handed a rung number and left to
phrase it.
"""
from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Tuple

from fastapi import APIRouter, Body, Depends, HTTPException, Query, Request
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import func, or_, select
from starlette.concurrency import run_in_threadpool
from sqlalchemy.ext.asyncio import AsyncSession

from ....core.approval_gate import RECUT_WINDOWS_ARM, gated_responses, require_consumed_approval  # 045 FR-13
from ....core.config import settings
from ....core.deps import get_db
from ....models.dataset import Dataset
from ....models.probe_monitor import (
    ProbeMonitor,
    ProbeMonitorDataset,
    ProbeMonitorEvaluation,
    ProbeMonitorJudgeRun,
    ProbeMonitorRun,
)
from ....schemas.evidence_ladder import probe_rung_language
from ....services.probe_monitor_rung import stored_next_step
from ....schemas.probe_monitor import (
    BarrierAcceptanceCreate,
    JudgeRunCreate,
    ProbeDatasetArchiveRequest,
    ProbeDatasetCreate,
    ProbeDatasetPage,
    ProbeDatasetPurgePlanRequest,
    ProbeDatasetPurgeRequest,
    ProbeDatasetResponse,
    ProbeDatasetSummary,
    ProbeDecisionResponse,
    ProbeEvaluationResponse,
    ProbeEvaluationRows,
    ProbeEvaluationScores,
    ProbeMonitorSummary,
    ProbeReport,
    ProbeRunCreate,
    ProbeRunPage,
    ProbeRunResponse,
    ProbeRunSummary,
    ProbeSteeringSummary,
    RecalibrateRequest,
    ScoreRequest,
)
from ....schemas.probe_definition import HEX64
from ....services import probe_dataset_lifecycle as lifecycle
from ....services import layer_meaning
from ....services.probe_decision import (
    backfill_identity,
    digest_match,
    identity_fields,
    needs_backfill,
)
from ....services.gpu_dispatch import dispatch_gpu_task, gpu_delay
from ..gpu_request import resolve_gpu_request
from ._probe_ids import refuse_blend_report_ids
from .mcp_approvals import requested_by_of
from ....schemas.probe_blend import ScoreBatch

logger = logging.getLogger(__name__)

from ....services.detector_next import DetectorRefused
from ....services.eval_sample_size import refusal_detail, too_large_to_score_whole
from ....schemas import probe_answers as PA  # 046 FTASKS 8.x: documented answers (decorators only)

# Feature 041 FR-18: a blend report id (`pbr_…`) is refused on EVERY `{probe_id}` route of this router
# (router-level, so a route added later is covered). Removing it fails test_not_a_probe.py.
router = APIRouter(prefix="/probe-monitors", tags=["probe-monitors"],
                   dependencies=[Depends(refuse_blend_report_ids)])


# ── probe datasets ────────────────────────────────────────────────────────────



def requested_dtype_refusal(requested: Optional[str], model: Any) -> Optional[str]:
    """Why a requested `config.dtype` is refused, or None when it is absent or agrees.

    A run loads at the precision the shared rule gives its model row (`ml/native_dtype.py`);
    `config.dtype` cannot change that. So a value that DISAGREES is refused, naming the dtype
    the run would really use, rather than accepted and ignored — which is what this field did
    for a month while the loader hardcoded float16.
    """
    if requested is None:
        return None
    from ....services.activation_service import resolve_model_snapshot
    from ....services.probe_monitor_run import resolve_weights_dir
    from ....ml.native_dtype import resolve_for_snapshot

    try:
        snapshot = resolve_model_snapshot(
            resolve_weights_dir(model.id, model.file_path, model.quantized_path)
        )
        loads_at = resolve_for_snapshot(model.quantization, snapshot).name
    except (ValueError, OSError) as exc:
        return (
            f"config.dtype={requested!r} cannot be checked against model {model.id} ({exc}); "
            "omit it — a run always loads at the precision its model row resolves to"
        )
    if requested != loads_at:
        return (
            f"config.dtype={requested!r}, but model {model.id} "
            f"({getattr(model.quantization, 'value', model.quantization)}) loads at {loads_at}: "
            "the checkpoint's own precision under the shared rule. Omit config.dtype, or change "
            "the model row's quantization."
        )
    return None


async def refuse_precision_mismatch(probe_id: str) -> None:
    """409 NOW, before a GPU task is queued, for work that would mix precisions into a probe.

    The task checks again (`probe_monitor_run.probe_precision`) — this only spares the operator a
    202 that fails minutes later in the worker.
    """
    def _check() -> Optional[str]:
        from ....core.database import SyncSessionLocal
        from ....models.probe_monitor import ProbeMonitorRun
        from ....services.probe_monitor_run import probe_precision

        session = SyncSessionLocal()
        try:
            probe = session.query(ProbeMonitor).filter(ProbeMonitor.id == probe_id).first()
            run = probe and session.query(ProbeMonitorRun).filter(ProbeMonitorRun.id == probe.run_id).first()
            return probe_precision(session, run)["refusal"] if run is not None else None
        finally:
            session.close()

    refusal = await run_in_threadpool(_check)
    if refusal is not None:
        raise HTTPException(status_code=409, detail={"code": "precision_mismatch", "message": refusal})


async def refuse_render_mismatch(probe_id: str) -> None:
    """409 NOW for work that would mix two renders into a probe (operator, 2026-10-08).

    A probe rendered without the generation prompt — every probe trained before 2026-10-08 —
    cannot be evaluated, GPU re-cut or exported under the served render. The task and the builder
    check again (`probe_monitor_run.probe_render`); this spares a 202 that fails in the worker.
    """
    def _check() -> Optional[str]:
        from ....core.database import SyncSessionLocal
        from ....models.probe_monitor import ProbeMonitorRun
        from ....services.probe_monitor_run import probe_render

        session = SyncSessionLocal()
        try:
            probe = session.query(ProbeMonitor).filter(ProbeMonitor.id == probe_id).first()
            if probe is None:
                return None
            run = session.query(ProbeMonitorRun).filter(ProbeMonitorRun.id == probe.run_id).first()
            return probe_render(run, probe)["refusal"]
        finally:
            session.close()

    refusal = await run_in_threadpool(_check)
    if refusal is not None:
        raise HTTPException(status_code=409, detail={"code": "render_mismatch", "message": refusal})

@router.post("/datasets", response_model=ProbeDatasetResponse, status_code=201,
             responses={201: {"model": PA.ProbeDatasetAnswer, "description": "The new view"}})
async def create_probe_dataset(
    request: ProbeDatasetCreate, http_request: Request, db: AsyncSession = Depends(get_db)
) -> Any:
    """Create a label-mapped view over a downloaded dataset.

    The counts are computed NOW and stored. A view that cannot be scored is refused
    here rather than at run submission, because a view nobody can score is not worth
    keeping — and the refusal names both class counts so it can be acted on.
    """
    import uuid as _uuid

    from ....services.probe_monitor_service import (
        ProbeDatasetRefused,
        ResolvedColumns,
        build_view,
        describe_counts,
        load_columns,
        resolve_dataset_path,
    )

    try:
        dataset_uuid = _uuid.UUID(str(request.dataset_id))
    except (ValueError, AttributeError, TypeError):
        raise HTTPException(status_code=422, detail=f"{request.dataset_id} is not a dataset id")

    dataset = (
        await db.execute(select(Dataset).where(Dataset.id == dataset_uuid))
    ).scalar_one_or_none()
    if dataset is None:
        raise HTTPException(status_code=404, detail=f"Dataset {request.dataset_id} not found")

    # Feature 034 (FR-26): an optional miDataworks dataset-version manifest is checked BEFORE
    # anything is read, except the row count, which needs the download.
    facts = None
    expected_rows = None
    if request.dataset_version_manifest is not None:
        from ....services import dataset_version_manifest as manifests

        if not request.split:
            raise HTTPException(
                status_code=422,
                detail="a dataset-version manifest is checked per split; name the split",
            )
        try:
            facts = manifests.validate(request.dataset_version_manifest)
        except manifests.ManifestInvalid as invalid:
            logger.info("probe dataset refused: manifest invalid at %s", invalid.path)
            raise HTTPException(status_code=422, detail=str(invalid))
        # A row count agrees by chance often enough for two versions of one recipe. The repository is the
        # cheap fact that does not: a manifest naming one repository cannot verify a download from another.
        # Only where both state one: a local dataset or an unpublished version has none to compare.
        named = facts.repository()
        if named and dataset.hf_repo_id and str(named).casefold() != str(dataset.hf_repo_id).casefold():
            raise HTTPException(
                status_code=409,
                detail=(
                    f"the manifest describes repository {named!r}, and dataset {dataset.id} was "
                    f"downloaded from {dataset.hf_repo_id!r}"
                ),
            )
        expected_rows = facts.row_count(request.split)
        if expected_rows is None:
            logger.info("probe dataset refused: split %r not in manifest", request.split)
            raise HTTPException(
                status_code=409,
                detail=(
                    f"split {request.split!r} is not described by the manifest; it describes "
                    f"{facts.split_names()}"
                ),
            )

    try:
        path = resolve_dataset_path(dataset.raw_path)
        columns = ResolvedColumns(
            input_column=request.input_column,
            label_column=request.label_column,
            pair_column=request.pair_column,
        )
        inputs, labels, pairs, total = load_columns(path, columns, split=request.split)
        # The manifest describes the SPLIT FILE; miWorkbench's keyword filter and label mapping are
        # its own narrowing (IDL-55 (2)), so the comparison uses the pre-filter total. Kept as its
        # own statement: it is the line a mutation must break.
        if facts is not None and total != expected_rows:
            logger.info("probe dataset refused: row count mismatch on %r", request.split)
            raise HTTPException(
                status_code=409,
                detail=(
                    f"split {request.split!r}: manifest states {expected_rows} rows, "
                    f"downloaded split has {total}"
                ),
            )
        built = build_view(
            inputs,
            labels,
            dict(request.label_mapping),
            keyword_filter=request.keyword_filter.model_dump()
            if request.keyword_filter
            else None,
            pair_values=pairs,
            role=request.role,
        )
    except ProbeDatasetRefused as refused:
        raise HTTPException(status_code=422, detail=str(refused))
    except FileNotFoundError as missing:
        raise HTTPException(status_code=422, detail=str(missing))
    except ValueError as bad:
        raise HTTPException(status_code=422, detail=str(bad))

    # ENH-006 G39 (operator, 2026-11-09): the evidence's offsets, read ONCE into a profile of numbers.
    evidence_spans = None
    if request.span_column is not None:
        from ....services import probe_rule_recommendation as rule_recommendation

        try:
            cells = rule_recommendation.read_split_column(path, request.split, request.span_column)
            evidence_spans = rule_recommendation.profile_spans(
                request.span_column, rule_recommendation.view_rows(built.examples, inputs, cells)
            )
        except rule_recommendation.SpanColumnInvalid as invalid:
            raise HTTPException(
                status_code=422, detail={"code": invalid.code, "message": str(invalid), **invalid.detail}
            ) from invalid

    # Feature 040 S2 (FR-4, FR-13): the sub-question is checked against the behaviour version the
    # registration CITES (or the current one), and that version is recorded on the view.
    try:
        cited_version = await _cited_behaviour_version(db, request)
        group_columns = None
        from ....services import view_columns

        limits = view_columns.ColumnLimits.from_settings()
        if request.group_columns:
            group_columns = view_columns.declare_on_registration(request.group_columns, limits)
        # Feature 040 S3 (040-T22, T23): the manifest's rule-set listing is recorded; producer rule columns
        # must name a listed set and exist in the split, as must a declared text column.
        rule_set_listing = view_columns.listing_from_manifest(request.dataset_version_manifest)
        rule_columns = request.rule_columns.model_dump() if request.rule_columns is not None else None
        if rule_columns is not None or request.text_column is not None:
            view_columns.check_rule_columns(rule_columns, rule_set_listing, _split_column_names(path, request.split),
                                            request.text_column)
    except DetectorRefused as refusal:
        raise refusal.to_http() from refusal

    view = ProbeMonitorDataset(
        name=request.name,
        dataset_id=dataset_uuid,
        config=request.config,
        split=request.split,
        input_column=request.input_column,
        label_column=request.label_column,
        label_mapping=dict(request.label_mapping),
        keyword_filter=request.keyword_filter.model_dump() if request.keyword_filter else None,
        pair_column=request.pair_column,
        role=request.role,
        distribution=request.distribution,
        counts=describe_counts(built),
        dataset_version=(
            facts.record(request.split, expected_rows, total) if facts is not None else None
        ),
        # Feature 037 (FR-15; D7, D37): what the positive class is, as the sender stated it.
        behaviour=request.behaviour,
        positive_meaning=request.positive_meaning,
        # D48 (TI13): a miDataworks send — it carries a verified dataset-version manifest — that names
        # the behaviour counts as the confirmation that these positives ARE that behaviour, because the send
        # carries the operator's hub_push approval. Anything else waits for the operator
        # (`POST /datasets/{id}/confirm-positive`). ENH-006 D116, operator's decision: an AGENT holding a
        # manifest has no such approval, and was recorded `by: midataworks` all the same, which passed the
        # one check a person makes before a probe can be primary. The MCP client stamps the header on every
        # call; miDataworks' send does not, so nothing on the wire has to change.
        positive_labels_confirmed=(
            _midataworks_confirmation(request.behaviour, request.role)
            if facts is not None and request.behaviour
            and http_request.headers.get(lifecycle.AGENT_HEADER) is None
            else None
        ),
        sub_question=request.sub_question,
        behaviour_version=cited_version,
        text_column=request.text_column,
        rule_columns=rule_columns,
        rule_set_listing=rule_set_listing,
        span_column=request.span_column,
        evidence_spans=evidence_spans,
    )
    db.add(view)
    snapshots = None
    # Producer verdict columns are snapshotted with the grouping columns (040-T11): position-indexed, never text.
    to_snapshot = list(group_columns or []) + [c for c in ((rule_columns or {}).get("rule_match"),
                                                           (rule_columns or {}).get("rule_veto"))
                                               if c and c not in (group_columns or [])]
    if to_snapshot:
        await db.flush()  # the view's id names its snapshot directory
        try:
            snapshots = await view_columns.snapshot_columns(db, view, to_snapshot, limits)
        except DetectorRefused as refusal:
            await db.rollback()
            raise refusal.to_http() from refusal
        view.group_columns = group_columns
        view.column_snapshots = snapshots
    try:
        await db.commit()
    except BaseException:
        if snapshots:
            from ....services import view_columns

            view_columns.discard(snapshots)
        raise
    await db.refresh(view)
    return view


class NonsenseTextCreate(BaseModel):
    """ENH-006 D84: generate a seeded nonsense-text dataset and (by default) its `nonsense_text` view."""

    model_config = ConfigDict(extra="forbid")

    rows: int = Field(2000, ge=100, le=50_000, description="Rows to generate")
    seed: int = Field(0, ge=0, le=2**31 - 1, description="The same seed gives the same rows")
    name: Optional[str] = Field(None, min_length=1, max_length=200,
                                description="Dataset (and view) name; default nonsense-text-seed<seed>-<rows>")
    prose_dataset_id: Optional[str] = Field(
        None, description="A downloaded miWorkbench dataset of real prose (e.g. OpenWebText) whose sentences are "
                          "shuffled into the `shuffled_prose` kind. Without it that kind is skipped, and the "
                          "response says so")
    prose_column: str = Field("text", min_length=1, max_length=255)
    prose_rows: int = Field(5000, ge=100, le=200_000, description="Documents read from the prose dataset")
    register_view: bool = Field(True, description="Also register the `nonsense_text` view over it (one call)")
    exclude_view_ids: List[str] = Field(
        default_factory=list, max_length=50,
        description="Probe dataset views (`pmd_…`) the new set may share NO row with: a candidate whose text key "
                    "(FU-7a C1's, `wsp_bundle.text_key`) matches any row of a listed view's split is drawn again. "
                    "Refused 422 `exclusion_shortfall`, naming the kind, when a kind cannot reach its quota")


@router.post("/nonsense-text", status_code=201,
             responses={201: {"model": PA.NonsenseTextCreated,
                              "description": "The dataset, its view and the manifest"}})
async def create_nonsense_text(request: NonsenseTextCreate, http_request: Request, db: AsyncSession = Depends(get_db)) -> Any:
    """Generate a NONSENSE-TEXT dataset without a GPU, and register its view (ENH-006 D84).

    Rung 2 needs few false alarms on a nonsense-text set at the shipped bar. This writes a miWorkbench dataset in
    the downloaded format (`save_to_disk`, columns `text` and `kind`) and, with `register_view`, the
    `nonsense_text` view over it (every row a negative, grouped by `kind`), so the next step is
    `evaluate_probe_monitor` on the view. Seeded: the same request gives the same rows. Never SSN-shaped
    (`services/nonsense_text.py`).

    `exclude_view_ids` (FU-7a, operator 2026-11-25): no row of the new set shares a text key with any row of the
    listed views' splits (a superset of a filtered view's rows), so it can be a fresh held-out set beside them. The
    manifest records the excluded views and the candidates dropped for them, and the prose corpus (gap G-2).
    """
    import uuid as _uuid

    from ....models.dataset import DatasetStatus
    from ....services import nonsense_text
    from ....services.probe_monitor_service import open_split, resolve_dataset_path

    prose: Optional[List[str]] = None
    prose_id: Optional[str] = None
    if request.prose_dataset_id is not None:
        try:
            prose_uuid = _uuid.UUID(str(request.prose_dataset_id))
        except (ValueError, AttributeError, TypeError):
            raise HTTPException(status_code=422, detail=f"{request.prose_dataset_id} is not a dataset id")
        source = (await db.execute(select(Dataset).where(Dataset.id == prose_uuid))).scalar_one_or_none()
        if source is None:
            raise HTTPException(status_code=404, detail=f"Dataset {request.prose_dataset_id} not found")
        prose_id = str(source.id)

        def _read_prose() -> List[str]:
            data = open_split(resolve_dataset_path(source.raw_path))
            if request.prose_column not in (data.column_names or []):
                raise ValueError(f"column {request.prose_column!r} is not in the prose dataset; available: "
                                 f"{list(data.column_names or [])}")
            n = min(len(data), int(request.prose_rows))
            return [str(v) for v in data.select(range(n))[request.prose_column]]

        try:
            prose = await run_in_threadpool(_read_prose)
        except (FileNotFoundError, ValueError) as bad:
            raise HTTPException(status_code=422, detail=str(bad))

    exclude_ids = list(dict.fromkeys(request.exclude_view_ids))
    excluded: set[str] = set()
    if exclude_ids:
        found = {v.id: v for v in (await db.execute(
            select(ProbeMonitorDataset).where(ProbeMonitorDataset.id.in_(exclude_ids)))).scalars().all()}
        missing = [v for v in exclude_ids if v not in found]
        if missing:
            raise HTTPException(status_code=404, detail={
                "code": "exclude_view_not_found", "message": f"probe dataset view(s) {missing} not found",
                "views": missing})
        sources = (await db.execute(select(Dataset).where(
            Dataset.id.in_([found[v].dataset_id for v in exclude_ids])))).scalars().all()
        paths = {d.id: d.raw_path for d in sources}

        def _read_excluded() -> set[str]:
            keys: set[str] = set()
            for view_id in exclude_ids:
                view = found[view_id]
                data = open_split(resolve_dataset_path(paths.get(view.dataset_id)), view.split)
                if view.input_column not in (data.column_names or []):
                    raise ValueError(f"column {view.input_column!r} of view {view_id} is not in its dataset")
                for batch in data.select_columns([view.input_column]).iter(batch_size=10_000):
                    keys |= nonsense_text.text_keys(batch[view.input_column])
            return keys

        try:
            excluded = await run_in_threadpool(_read_excluded)
        except (FileNotFoundError, ValueError) as bad:
            raise HTTPException(status_code=422,
                                detail={"code": "exclude_view_unreadable", "message": str(bad)}) from bad

    try:
        generated = await run_in_threadpool(
            nonsense_text.generate, int(request.rows), int(request.seed), prose=prose,
            exclude=excluded,
        )
    except nonsense_text.ExclusionShortfall as short:
        raise HTTPException(status_code=422, detail={
            "code": "exclusion_shortfall", "message": str(short), "kind": short.kind, "made": short.made,
            "quota": short.quota, "exclude_view_ids": exclude_ids}) from short
    manifest = generated.manifest(prose_dataset_id=prose_id, prose_column=request.prose_column,
                                  prose_rows=len(prose) if prose is not None else None,
                                  exclude_view_ids=exclude_ids)
    name = request.name or f"nonsense-text-seed{request.seed}-{request.rows}"
    directory = settings.datasets_dir / (
        f"nonsense_text__seed-{request.seed}__rows-{request.rows}__{_uuid.uuid4().hex[:8]}")
    directory.parent.mkdir(parents=True, exist_ok=True)
    size_bytes = await run_in_threadpool(nonsense_text.write_dataset, generated, directory)
    dataset = Dataset(id=_uuid.uuid4(), name=name, source="Local", status=DatasetStatus.READY, progress=100.0,
                      raw_path=str(directory), num_samples=len(generated.texts), size_bytes=size_bytes,
                      extra_metadata={"nonsense_text": manifest})
    db.add(dataset)
    await db.commit()
    await db.refresh(dataset)

    view_body: Optional[Dict[str, Any]] = None
    if request.register_view:
        view = await create_probe_dataset(
            ProbeDatasetCreate(name=name, dataset_id=str(dataset.id), input_column="text", label_column="kind",
                               label_mapping={"*": "negative"}, role="nonsense_text", group_columns=["kind"]),
            http_request,
            db,
        )
        view_body = ProbeDatasetResponse.model_validate(view).model_dump(mode="json")
    return {
        "dataset": {"id": str(dataset.id), "name": dataset.name, "raw_path": dataset.raw_path,
                    "num_samples": dataset.num_samples, "size_bytes": dataset.size_bytes},
        "view": view_body,
        "manifest": manifest,
        "next": ("evaluate_probe_monitor(probe_id, dataset_ids=[view.id]) — rung 2 needs few false alarms on it "
                 "at the shipped bar" if view_body else "register_probe_dataset with role nonsense_text"),
    }


def _split_column_names(path: Any, split: Optional[str]) -> List[str]:
    from ....services.probe_monitor_service import open_split

    return list(getattr(open_split(path, split), "column_names", []) or [])


async def _cited_behaviour_version(db: AsyncSession, request: ProbeDatasetCreate) -> Optional[int]:
    """FR-4: the version a new view cites (named, else current) and its sub-question, checked against THAT
    version's declared keys. An uncatalogued behaviour has no versions: a sub-question is then refused."""
    from ....models.probe_behaviour import ProbeBehaviour, ProbeBehaviourVersion

    if request.behaviour_version is not None and not request.behaviour:
        raise DetectorRefused(422, "invalid_field", "behaviour_version cites a version of `behaviour`; name it",
                              {"field": "behaviour_version", "rule": "requires_behaviour"})
    if request.sub_question is not None and not request.behaviour:
        raise DetectorRefused(422, "invalid_field", "a sub-question belongs to a behaviour; name it",
                              {"field": "sub_question", "rule": "requires_behaviour"})
    if not request.behaviour:
        return None
    head = (await db.execute(select(ProbeBehaviour).where(ProbeBehaviour.key == request.behaviour))).scalar_one_or_none()
    if head is None:
        if request.sub_question is not None or request.behaviour_version is not None:
            raise DetectorRefused(
                422, "sub_question_undeclared",
                f"{request.behaviour!r} is not catalogued, so it declares no sub-questions or versions",
                {"sub_question": request.sub_question, "declared_keys": [], "behaviour_version": None})
        return None
    number = request.behaviour_version or head.current_version
    version = (await db.execute(select(ProbeBehaviourVersion).where(
        ProbeBehaviourVersion.key == request.behaviour, ProbeBehaviourVersion.version == number))).scalar_one_or_none()
    if version is None:
        raise DetectorRefused(404, "version_not_found", f"{request.behaviour!r} has no version {number}",
                              {"behaviour_version": number, "current_version": head.current_version})
    if request.sub_question is not None:
        declared = [s.get("key") for s in (version.sub_questions or [])]
        if request.sub_question not in declared:
            raise DetectorRefused(
                422, "sub_question_undeclared",
                f"version {number} of {request.behaviour!r} declares no sub-question {request.sub_question!r}; "
                f"it declares {declared}",
                {"sub_question": request.sub_question, "declared_keys": declared, "behaviour_version": number})
    return number


def _midataworks_confirmation(behaviour: str, role: str) -> Optional[Dict[str, Any]]:
    """The D48 confirmation a miDataworks send carries; none for a calibration set (no positives)."""
    if role == "calibration":
        return None
    from ....services.behaviour_catalogue import confirmation_record

    return confirmation_record(behaviour, None, "midataworks", "midataworks")


@router.get("/datasets", response_model=List[ProbeDatasetResponse],
            responses={200: {"model": List[PA.ProbeDatasetAnswer], "description": "Every matching view, whole"}})
async def list_probe_datasets(
    role: Optional[str] = Query(None),
    include_archived: bool = Query(
        False, description="Also list archived views (hidden by default; archive is reversible)"
    ),
    db: AsyncSession = Depends(get_db),
) -> Any:
    """Every matching view, whole. The UI's list; an agent reads `/datasets-page` (G35)."""
    query = _view_filter(select(ProbeMonitorDataset), role, include_archived, None, None)
    return list((await db.execute(query.order_by(*_NEWEST_FIRST))).scalars().all())


#: Newest first, and the id breaks a tie, so a view never appears on two pages or on none.
_NEWEST_FIRST = (ProbeMonitorDataset.created_at.desc(), ProbeMonitorDataset.id.desc())


def _view_filter(query: Any, role: Optional[str], include_archived: bool, search: Optional[str],
                 behaviour: Optional[str]) -> Any:
    if role:
        query = query.where(ProbeMonitorDataset.role == role)
    if not include_archived:
        query = query.where(ProbeMonitorDataset.archived_at.is_(None))
    if behaviour:
        query = query.where(ProbeMonitorDataset.behaviour == behaviour)
    if search:
        needle = search.lower()
        query = query.where(or_(
            func.lower(ProbeMonitorDataset.name).contains(needle, autoescape=True),
            func.lower(ProbeMonitorDataset.id).contains(needle, autoescape=True),
        ))
    return query


@router.get("/datasets-page", response_model=ProbeDatasetPage,
            responses={200: {"model": PA.ProbeDatasetPageAnswer, "description": "A page of views"}})
async def page_probe_datasets(
    role: Optional[str] = Query(None),
    include_archived: bool = Query(False),
    search: Optional[str] = Query(
        None, max_length=200, description="Only views whose name or id contains this text (case-insensitive)"
    ),
    behaviour: Optional[str] = Query(None, max_length=64, description="Only views of this behaviour key"),
    offset: int = Query(0, ge=0),
    limit: int = Query(50, ge=1, le=200),
    detail: Literal["summary", "full"] = Query(
        "summary", description="summary: what picks a view; full: each view as `GET /datasets/{id}` gives it"
    ),
    db: AsyncSession = Depends(get_db),
) -> Any:
    """A page of views, filtered, with the total that matched (ENH-006 G35).

    The whole list answered 465,000 characters for 134 views, and an agent finding a stack's
    seven train views read every one. `total` says how many matched, so a page that is not the
    last says so.
    """
    filtered = _view_filter(select(ProbeMonitorDataset), role, include_archived, search, behaviour)
    total = (await db.execute(select(func.count()).select_from(filtered.subquery()))).scalar_one()
    views = (await db.execute(filtered.order_by(*_NEWEST_FIRST).offset(offset).limit(limit))).scalars().all()
    shape = ProbeDatasetSummary.of if detail == "summary" else ProbeDatasetResponse.model_validate
    return ProbeDatasetPage(total=total, offset=offset, limit=limit, detail=detail,
                            items=[shape(v) for v in views])


# ── archive / purge (operator decision 2026-10-21) ────────────────────────────
#
# Archive hides and is reversible (operator or agent). Purge is permanent, ARCHIVED views only,
# refused with every blocker named, and the operator's alone: every purge route depends on
# `refuse_agents`, and no MCP tool reaches one (`test_mcp_route_parity.R_PURGE`).


@router.post("/datasets/{dataset_id}/archive", response_model=ProbeDatasetResponse,
             responses={200: {"model": PA.ProbeDatasetAnswer, "description": "The view, archived"}})
async def archive_probe_dataset(
    dataset_id: str,
    http: Request,
    request: Optional[ProbeDatasetArchiveRequest] = Body(None),
    db: AsyncSession = Depends(get_db),
) -> Any:
    """Hide a view from the list and from new runs. Nothing is deleted; unarchive undoes it."""
    actor = lifecycle.actor_of(http)
    view, _ = await lifecycle.archive(
        db, dataset_id, actor, request.reason if request else None
    )
    return view


@router.post("/datasets/{dataset_id}/unarchive", response_model=ProbeDatasetResponse,
             responses={200: {"model": PA.ProbeDatasetAnswer, "description": "The view, unarchived"}})
async def unarchive_probe_dataset(dataset_id: str, db: AsyncSession = Depends(get_db)) -> Any:
    view, _ = await lifecycle.unarchive(db, dataset_id)
    return view


@router.post("/datasets/purge/plan", dependencies=[Depends(lifecycle.refuse_agents)])
async def plan_probe_dataset_purge(
    request: ProbeDatasetPurgePlanRequest, db: AsyncSession = Depends(get_db)
) -> Dict[str, Any]:
    """What purging each view would remove and keep, and everything that blocks it. Changes
    nothing. The UI reads this to decide which checkboxes are selectable."""
    return {"items": await lifecycle.plan(db, request.ids)}


@router.post("/datasets/purge", dependencies=[Depends(lifecycle.refuse_agents)])
async def purge_probe_datasets(
    request: ProbeDatasetPurgeRequest, db: AsyncSession = Depends(get_db)
) -> Dict[str, Any]:
    """Permanently delete exactly these ARCHIVED views, each on its own; one tombstone each."""
    reason = lifecycle.clean_reason(request.reason)
    return await lifecycle.purge_many(db, request.ids, lifecycle.OPERATOR, reason)


@router.get("/dataset-purges", dependencies=[Depends(lifecycle.refuse_agents)])
async def list_probe_dataset_purges(
    limit: int = Query(100, ge=1, le=500), db: AsyncSession = Depends(get_db)
) -> Dict[str, Any]:
    """The purge log: one append-only tombstone per permanently deleted view."""
    items = await lifecycle.purge_log(db, limit)
    return {"items": items, "total": len(items)}


@router.get("/datasets/{dataset_id}/rows",
            responses={200: {"model": PA.ProbeDatasetRowsPage, "description": "A page of the view's rows"}})
async def browse_probe_dataset_rows(
    dataset_id: str,
    offset: int = Query(0, ge=0),
    limit: int = Query(50, ge=1, le=200),
    columns: Optional[str] = Query(
        None,
        description="Comma-separated OTHER columns to return; the view's input, label and pair "
        "columns are always returned. Omit for every column; an empty value for none.",
    ),
    label: Optional[str] = Query(
        None, description="positive | negative | excluded | filtered_out | unparseable"
    ),
    search: Optional[str] = Query(None, max_length=500, description="Text the input contains"),
    db: AsyncSession = Depends(get_db),
) -> Dict[str, Any]:
    """A page of a view's rows with each row's MAPPED label, read-only.

    The label comes from the same per-row classifier that produced the view's stored counts, so
    the two cannot disagree; when a label filter forces a full pass the response also carries
    `recount` and `counts_agree`.
    """
    from ....services import probe_dataset_rows as rows
    from ....services.probe_monitor_service import resolve_dataset_path

    view = (
        await db.execute(select(ProbeMonitorDataset).where(ProbeMonitorDataset.id == dataset_id))
    ).scalar_one_or_none()
    if view is None:
        raise HTTPException(status_code=404, detail=f"Probe dataset {dataset_id} not found")
    dataset = (
        await db.execute(select(Dataset).where(Dataset.id == view.dataset_id))
    ).scalar_one_or_none()
    if dataset is None:
        raise HTTPException(
            status_code=409,
            detail="the downloaded dataset behind this view is gone, so its rows cannot be read",
        )
    projection = None
    if columns is not None:
        projection = [c.strip() for c in columns.split(",") if c.strip()]
    try:
        path = resolve_dataset_path(dataset.raw_path)
        page = await run_in_threadpool(
            rows.browse,
            rows.ViewSpec.of(view),
            path,
            offset=offset,
            limit=limit,
            columns=projection,
            label=label,
            search=search,
        )
    except FileNotFoundError as missing:
        raise HTTPException(status_code=409, detail=str(missing))
    except (rows.RowsRefused, ValueError) as refused:
        raise HTTPException(status_code=422, detail=str(refused))
    stored = {k: (view.counts or {}).get(k) for k in ("positive", "negative", "excluded", "filtered_out", "unparseable")}
    page["name"] = view.name
    page["role"] = view.role
    page["dataset_name"] = dataset.name
    page["counts"] = stored
    page["counts_agree"] = None if page["recount"] is None else page["recount"] == stored
    return page


@router.get("/datasets/{dataset_id}/rule-recommendation",
            responses={200: {"model": PA.RuleRecommendationAnswer,
                             "description": "The view's rule recommendation"}})
async def recommend_probe_rules(
    dataset_id: str,
    model_id: Optional[str] = Query(
        None, description="Measure the rolling window in this model's tokens (CPU, tokenizer only)"
    ),
    db: AsyncSession = Depends(get_db),
) -> Dict[str, Any]:
    """ENH-006 G39: which pooling rules fit this view, from where its evidence sits (its span column).

    `rules` is empty, and no run is refused, when the view records no evidence span or too few to read;
    `reason` says which. `evidence` carries the numbers, `thresholds` the cuts they were read against.
    """
    from ....models.model import Model
    from ....services.probe_rule_recommendation import recommendation_for

    view = (
        await db.execute(select(ProbeMonitorDataset).where(ProbeMonitorDataset.id == dataset_id))
    ).scalar_one_or_none()
    if view is None:
        raise HTTPException(status_code=404, detail=f"Probe dataset {dataset_id} not found")
    if model_id is not None:
        model = (await db.execute(select(Model).where(Model.id == model_id))).scalar_one_or_none()
        if model is None:
            raise HTTPException(status_code=404, detail=f"Model {model_id} not found")
    return await run_in_threadpool(recommendation_for, dataset_id, model_id)


@router.get("/datasets/{dataset_id}", response_model=ProbeDatasetResponse,
            responses={200: {"model": PA.ProbeDatasetAnswer, "description": "The view"}})
async def get_probe_dataset(dataset_id: str, db: AsyncSession = Depends(get_db)) -> Any:
    """One probe dataset view, with its counts and any miDataworks manifest it was checked against.

    Added 2026-10-19 for the MCP probe surface: the list was the only reader, so an agent that had
    registered a view could confirm it only by paging every view of every role.
    """
    view = (
        await db.execute(
            select(ProbeMonitorDataset).where(ProbeMonitorDataset.id == dataset_id)
        )
    ).scalar_one_or_none()
    if view is None:
        raise HTTPException(status_code=404, detail=f"Probe dataset {dataset_id} not found")
    return view


@router.delete("/datasets/{dataset_id}", dependencies=[Depends(lifecycle.refuse_agents)])
async def delete_probe_dataset(
    dataset_id: str,
    reason: Optional[str] = Query(None, max_length=2000),
    db: AsyncSession = Depends(get_db),
) -> Dict[str, Any]:
    """Permanently delete ONE archived view — the same purge as `POST /datasets/purge`.

    ⚠ TIGHTENED 2026-10-21. This route used to delete any view nothing TRAINED on, archived or
    not, with no record: a view an evaluation or a calibration had used went silently (the
    evaluation by CASCADE, the calibration provenance by SET NULL). It now refuses a view that is
    not archived (409 `not_archived`) or that anything uses (409 `purge_blocked`, every blocker
    named), writes a tombstone, and is operator-only.
    """
    return await lifecycle.purge_one(
        db, dataset_id, lifecycle.OPERATOR, lifecycle.clean_reason(reason)
    )


# ── architectures (ENH-019 069) ──────────────────────────────────────────────


@router.get("/architectures",
            responses={200: {"model": PA.ArchitectureList, "description": "Registered and reserved architectures"}})
async def list_probe_architectures() -> Dict[str, Any]:
    """069 FR-069.2: every architecture a run may name (from the LIVE registry) and every reserved name, refused."""
    from ....ml.probe_architectures import (
        PROBE_ARCHITECTURES, RESERVED_ARCHITECTURES, architecture_filter_values, capabilities_of, resolve,
    )

    entries: List[Dict[str, Any]] = []
    for type_, spec in sorted(PROBE_ARCHITECTURES.items()):
        _t, defaults = resolve({"type": type_})
        entries.append({
            "type": type_, "available": True, "description": spec.description,
            "capabilities": capabilities_of(type_, defaults).as_dict(),
            "allowed_rules": sorted(spec.allowed_rules), "allowed_bases": sorted(spec.allowed_bases),
            "params_schema": spec.params_model.model_json_schema(), "defaults": defaults.model_dump(),
        })
    for type_, reason in sorted(RESERVED_ARCHITECTURES.items()):
        entries.append({
            "type": type_, "available": False, "description": reason, "capabilities": None,
            "allowed_rules": [], "allowed_bases": [], "params_schema": None, "defaults": None,
        })
    return {"architectures": entries, "default": "linear", "filters": architecture_filter_values()}


def architecture_refusal(config: Any, model: Any) -> Optional[Dict[str, Any]]:
    """ENH-019 069 (FTID §4): the architecture refusals forecast and submit give BEFORE any approval, row or dispatch.
    Returns the ceiling check for a non-linear head (None for linear); raises `HTTPException(422)` with the code.

    Blocking (the ceiling reads the checkpoint's headers): call it in a thread."""
    from ....ml.probe_architectures import (
        PROBE_ARCHITECTURES, ArchitectureNotAvailable, _spec, definition_bytes_estimate, parameter_count,
    )
    from ....services import probe_size
    from ....services.probe_run_memory import _config_value

    arch = config.architecture
    try:
        spec = _spec(arch.type)
    except ArchitectureNotAvailable as exc:
        raise HTTPException(status_code=422, detail={
            "code": "architecture_not_available", "type": exc.type, "reason": exc.reason,
            "message": str(exc), "available": sorted(PROBE_ARCHITECTURES),
        }) from None
    refused_rules = [rule for rule in config.rules if rule not in spec.allowed_rules]
    if refused_rules:
        raise HTTPException(status_code=422, detail={
            "code": "architecture_rule_unsupported", "type": arch.type, "rules": refused_rules,
            "allowed_rules": sorted(spec.allowed_rules),
            "message": f"rules {refused_rules} are not available for {arch.type} heads",
        })
    if config.sae_variant and "sae_features" not in spec.allowed_bases:
        raise HTTPException(status_code=422, detail={
            "code": "architecture_basis_unsupported", "type": arch.type, "basis": "sae_features",
            "allowed_bases": sorted(spec.allowed_bases),
            "message": f"the SAE-feature variant (sae_variant) is not available for {arch.type} heads",
        })
    if arch.type == "linear":
        return None
    d_model = _config_value(getattr(model, "architecture_config", None) or {}, "hidden_size")
    if d_model is None:
        ceiling = probe_size.Ceiling(None, "unknown")
        raise HTTPException(status_code=422, detail=probe_size.HeadCeilingUnknown(0, ceiling, None, [
            {"action": "download_model", "why": "the model records no hidden_size, so the head's bytes are unknown"},
        ]).detail())
    estimate = definition_bytes_estimate(arch.type, arch.params, int(d_model))
    try:
        ceiling = probe_size.check_declared(estimate, model)
    except (probe_size.HeadTooLarge, probe_size.HeadCeilingUnknown) as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail()) from None
    return {
        "architecture": arch.type, "parameter_count": parameter_count(arch.type, arch.params, int(d_model)),
        "definition_bytes_estimate": estimate, "ceiling": ceiling.bytes, "basis": ceiling.basis,
    }


async def barrier_concept_refusal(db: Any, config: Any, view: Any, model: Any) -> Optional[Dict[str, Any]]:
    """070 FR-070.2: a barrier run's concept column, checked against the TRAINING VIEW'S column snapshot before any
    row or dispatch (`barrier_concept_column_unknown`, `barrier_concept_without_rows`, 422). A named column sets K and
    the concept names on `config` (so the run row stores them), and the head's size is then checked again at that K
    (069's `head_too_large`). Returns `{concept_column, census, head_ceiling}` or None (no barrier, no column)."""
    from ....services.barrier_concepts import BarrierConceptRefused, resolve_concepts

    try:
        entries = await resolve_concepts(db, config, view)
    except BarrierConceptRefused as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from None
    if entries is None:
        return None
    head_ceiling = await run_in_threadpool(architecture_refusal, config, model)
    return {"concept_column": config.architecture.params["concept_column"], "census": entries,
            "head_ceiling": head_ceiling}


# ── runs ──────────────────────────────────────────────────────────────────────


@router.post("/runs/forecast",
             responses={200: {"model": PA.ProbeRunForecast,
                              "description": "Memory and time forecasts and the rule recommendation"}})
async def forecast_probe_run(
    request: ProbeRunCreate, db: AsyncSession = Depends(get_db)
) -> Dict[str, Any]:
    """Will this run fit in host memory? ENH-006 D116 G10. Tokenises every row on the CPU, with the
    run's own render, split and scope. No GPU, no row, no task. The body is a run's.

    200 with `fits` true or false and the arithmetic; `checked: false` with a `reason` when the forecast
    could not be made, which never reads as fitting.
    """
    from ....models.model import Model
    from ....services.probe_run_memory import forecast_for_request
    from ....services.probe_run_time_forecast import time_forecast_for_request

    model = (await db.execute(select(Model).where(Model.id == request.model_id))).scalar_one_or_none()
    if model is None:
        raise HTTPException(status_code=404, detail=f"Model {request.model_id} not found")
    # ENH-019 069: the architecture refusals, before anything is tokenised (the MCP tool relays them before
    # `_approval_gate`, so no approval is spent on a run that would be refused).
    head_ceiling = await run_in_threadpool(architecture_refusal, request.config, model)
    view = (
        await db.execute(select(ProbeMonitorDataset).where(ProbeMonitorDataset.id == request.train_dataset_id))
    ).scalar_one_or_none()
    if view is None:
        raise HTTPException(status_code=404, detail=f"Probe dataset {request.train_dataset_id} not found")
    if view.role != "train":
        raise HTTPException(
            status_code=422,
            detail=f"probe dataset {view.id} has role '{view.role}'; a run must train on a 'train' view",
        )
    # 070 FR-070.2: a barrier's concept column (sets K), refused before anything is tokenised.
    barrier_concepts = await barrier_concept_refusal(db, request.config, view, model)
    if barrier_concepts is not None:
        head_ceiling = barrier_concepts["head_ceiling"]
    answer = await run_in_threadpool(
        forecast_for_request, request.model_id, request.train_dataset_id, request.config.model_dump(),
        request.gpu,
    )
    # ENH-006 G15: how long, from measured rates of comparable completed runs (`probe_run_time_forecast`).
    answer["time_forecast"] = await run_in_threadpool(time_forecast_for_request, request.model_dump(), answer)
    # ENH-006 G39: the training view's rule recommendation, measured in this model's tokens, and the
    # refusal `POST /runs` would give this config (null when it would not refuse).
    answer["rule_recommendation"] = await run_in_threadpool(
        _rule_recommendation_for_run, request.train_dataset_id, request.model_id, request.config
    )
    # 057 FR-057.33: the split audit `POST /runs` would run, said before an approval is spent (`passed: false` there
    # is the `group_leak` refusal).
    eval_views = list((await db.execute(select(ProbeMonitorDataset).where(
        ProbeMonitorDataset.id.in_(list(request.eval_dataset_ids))))).scalars().all())
    answer["split_audit"] = await split_audit_for(db, view, eval_views, request.calibration_dataset_id,
                                                  request.config.model_dump(), raise_on_leak=False)
    if head_ceiling is not None:
        answer["head_ceiling"] = head_ceiling
    if barrier_concepts is not None:
        answer["barrier_concepts"] = {k: barrier_concepts[k] for k in ("concept_column", "census")}
    return answer


def _rule_recommendation_for_run(view_id: str, model_id: Optional[str], config: Any) -> Dict[str, Any]:
    from ....services import probe_rule_recommendation as rule_recommendation

    answer = rule_recommendation.recommendation_for(view_id, model_id)
    answer["refusal"] = rule_recommendation.rule_choice_refusal(
        answer, config.rules, config.acknowledge_rule_choice
    )
    return answer


@router.post("/runs", status_code=202,
             dependencies=[require_consumed_approval("start_probe_training_run")],
             responses=gated_responses(PA.ProbeRunQueued, status_code=202))
async def submit_probe_run(
    request: ProbeRunCreate, db: AsyncSession = Depends(get_db)
) -> Dict[str, Any]:
    """Queue a probe run. 202 with the row's id and the Celery task id."""
    from ....models.model import Model
    from ....workers.probe_monitor_tasks import run_probe_monitor

    # BEFORE ANYTHING ELSE: an unknown card is a 400 naming the cards that exist, and
    # `can_split=False` because this job places on ONE card — a 202 for an "all" request
    # would queue work only the worker could refuse.
    gpu_request = resolve_gpu_request(request.gpu, can_split=False)

    model = (
        await db.execute(select(Model).where(Model.id == request.model_id))
    ).scalar_one_or_none()
    if model is None:
        raise HTTPException(status_code=404, detail=f"Model {request.model_id} not found")
    refusal = requested_dtype_refusal(request.config.dtype, model)
    if refusal is not None:
        raise HTTPException(status_code=422, detail=refusal)
    # ENH-019 069 (FTID §4): reserved/unknown type, a rule or basis it refuses, a head over the model's ceiling —
    # refused before any row or dispatch.
    await run_in_threadpool(architecture_refusal, request.config, model)

    train_view = (
        await db.execute(
            select(ProbeMonitorDataset).where(
                ProbeMonitorDataset.id == request.train_dataset_id
            )
        )
    ).scalar_one_or_none()
    if train_view is None:
        raise HTTPException(
            status_code=404, detail=f"Probe dataset {request.train_dataset_id} not found"
        )
    if train_view.role != "train":
        raise HTTPException(
            status_code=422,
            detail=(
                f"probe dataset {train_view.id} has role '{train_view.role}'; a run must "
                f"train on a 'train' view. The roles are not interchangeable — a "
                f"calibration view has no positives at all."
            ),
        )
    # 070 FR-070.2: the barrier concept column, before any row or dispatch (sets K on the stored config).
    await barrier_concept_refusal(db, request.config, train_view, model)
    eval_views = []
    for dataset_id in request.eval_dataset_ids:
        view = (
            await db.execute(
                select(ProbeMonitorDataset).where(ProbeMonitorDataset.id == dataset_id)
            )
        ).scalar_one_or_none()
        if view is None:
            raise HTTPException(status_code=404, detail=f"Probe dataset {dataset_id} not found")
        if view.role == "calibration":
            raise HTTPException(
                status_code=422,
                detail=(
                    f"probe dataset {dataset_id} is a calibration view and cannot be an "
                    f"evaluation set: it is not labelled for the concept, so an AUROC "
                    f"over it would measure nothing"
                ),
            )
        eval_views.append(view)
    # ENH-006 G39 (operator, 2026-11-08): a run omitting a rule its training view's evidence recommends is
    # refused with the recommendation, unless `config.acknowledge_rule_choice` says why. No span column, no
    # recommendation, no refusal. Kept as its own statement: it is the line a mutation must break.
    from ....services import probe_rule_recommendation as rule_recommendation

    recommended = rule_recommendation.recommend(train_view.evidence_spans)
    rule_refusal = rule_recommendation.rule_choice_refusal(
        recommended, request.config.rules, request.config.acknowledge_rule_choice
    )
    if rule_refusal is not None:
        raise HTTPException(status_code=422, detail=rule_refusal)
    # ENH-006 G15: a corpus-sized evaluation view is refused unless the run samples it.
    oversized = too_large_to_score_whole(eval_views, request.config.eval_max_rows)
    if oversized:
        raise HTTPException(status_code=422, detail=refusal_detail(oversized, "config.eval_max_rows"))
    # Feature 041 FR-1: a run answers ONE question — its training view's sub-question (or the main one).
    try:
        refuse_sub_question_mismatch(train_view, eval_views)
        await refuse_sub_question_not_declared(db, train_view, request.behaviour)
    except DetectorRefused as refusal:
        raise refusal.to_http() from refusal

    await lifecycle.refuse_archived_inputs(
        db,
        [request.train_dataset_id, *request.eval_dataset_ids, request.calibration_dataset_id],
    )

    # 057 FR-057.33 (X38): no evaluation or calibration view may share a group or an exact text with the training
    # split. Refused 409 `group_leak` naming the views and counts; the audit (counts only) is stored on the run.
    split_audit = await split_audit_for(db, train_view, eval_views, request.calibration_dataset_id,
                                        request.config.model_dump())

    # 409: one active run per (model, training view). Two concurrent runs would write
    # to different artifact directories but contend for the same card and produce two
    # probes nobody asked to compare.
    active = (
        await db.execute(
            select(ProbeMonitorRun.id).where(
                ProbeMonitorRun.model_id == request.model_id,
                ProbeMonitorRun.train_dataset_id == request.train_dataset_id,
                ProbeMonitorRun.status.in_(("pending", "running")),
            )
        )
    ).scalars().first()
    if active:
        raise HTTPException(
            status_code=409,
            detail=(
                f"run {active} is already {'' }active for this model and training view; "
                f"cancel it before starting another"
            ),
        )

    row = ProbeMonitorRun(
        model_id=request.model_id,
        train_dataset_id=request.train_dataset_id,
        eval_dataset_ids=list(request.eval_dataset_ids),
        calibration_dataset_id=request.calibration_dataset_id,
        split_audit=split_audit,
        config={
            **request.config.model_dump(),
            # ENH-006 G39: what the training view's evidence recommended at submit, and what was omitted.
            **({"rule_recommendation": rule_recommendation.run_record(
                recommended, request.config.rules, request.config.acknowledge_rule_choice
            )} if recommended["rules"] else {}),
        },
        behaviour=request.behaviour,
        behaviour_label=request.behaviour_label,
        # Feature 040 S2 (FR-13): from the TRAINING view, onto the run and then onto each probe.
        sub_question=train_view.sub_question,
        behaviour_version=train_view.behaviour_version,
        status="pending",
        gpu_request=gpu_request,
        environment={},
    )
    db.add(row)
    # ⚠ COMMITTED BEFORE DISPATCH, AND THE TASK REFUSES WITHOUT A ROW. That order is
    # what makes `missing_row="cancelled"` correct on the cancel scope. When a fix once
    # passed an id without creating the row, every UI extraction was silently refused
    # for a week.
    await db.commit()
    await db.refresh(row)

    try:
        task = gpu_delay(run_probe_monitor, gpu_request)(run_id=row.id)
    except Exception as exc:  # noqa: BLE001 - a broker outage must not leave a ghost row
        logger.exception("Could not dispatch probe run %s", row.id)
        row.status = "failed"
        row.error_message = f"Could not queue the run: {type(exc).__name__}: {exc}"[:2000]
        await db.commit()
        raise HTTPException(
            status_code=503,
            detail="Could not queue the run — the task broker is unavailable",
        )

    row.celery_task_id = task.id
    await db.commit()
    return {"id": row.id, "task_id": task.id, "status": "queued"}


async def split_audit_for(db: AsyncSession, train_view: Any, eval_views: List[Any],
                          calibration_dataset_id: Optional[str], config: Dict[str, Any], *,
                          raise_on_leak: bool = True) -> Dict[str, Any]:
    """057 FR-057.33: the run's group split audit, or `HTTPException(409, group_leak)` when a view overlaps
    training. Reads the downloads in a threadpool; no tokenizer, no GPU."""
    from ....models.dataset import Dataset
    from ....services.probe_split_audit import METHOD as AUDIT_METHOD
    from ....services.probe_split_audit import GroupLeak, audit_run_views, require_disjoint

    calibration_view = None
    if calibration_dataset_id:
        calibration_view = (await db.execute(
            select(ProbeMonitorDataset).where(ProbeMonitorDataset.id == calibration_dataset_id))).scalar_one_or_none()
    dataset_ids = {v.dataset_id for v in [train_view, *eval_views, calibration_view] if v is not None}
    raw_paths = dict((await db.execute(
        select(Dataset.id, Dataset.raw_path).where(Dataset.id.in_(dataset_ids)))).all())
    try:
        audit = await run_in_threadpool(audit_run_views, train_view, eval_views, calibration_view, config, raw_paths)
    except Exception as exc:  # noqa: BLE001 - recorded, never read as passed: the run's own load refuses the view
        logger.warning("split audit could not run: %s", type(exc).__name__)
        return {"method": AUDIT_METHOD, "checked": False, "passed": None,
                "reason": f"the views could not be read for the audit ({type(exc).__name__})"}
    if not raise_on_leak:
        return audit
    try:
        return require_disjoint(audit)
    except GroupLeak as leak:
        raise HTTPException(status_code=409, detail=leak.as_detail()) from leak


def refuse_sub_question_mismatch(train_view: Any, eval_views: List[Any]) -> None:
    """Feature 041 FR-1: an evaluation view carrying a DIFFERENT sub-question from the training view is
    refused — its labels answer another question, so its AUROC says nothing about this probe.

    OQ-1 (a): a view with NO sub-question (the behaviour's main question) beside a specialist training
    view is allowed; its evaluation is stored and labelled `main`, and does not count towards the rung
    (`probe_monitor_rung.rung_eligibility_of`)."""
    for view in eval_views:
        if view.sub_question is not None and view.sub_question != train_view.sub_question:
            raise DetectorRefused(
                422, "sub_question_mismatch",
                f"evaluation view {view.id} answers sub-question {view.sub_question!r} and the training "
                f"view {train_view.id} answers "
                + (f"sub-question {train_view.sub_question!r}" if train_view.sub_question is not None
                   else "the main question")
                + "; a run is evaluated only on views of its own question (or the main question)",
                {"train_view": train_view.id, "train_sub_question": train_view.sub_question,
                 "view": view.id, "view_sub_question": view.sub_question},
            )


async def refuse_sub_question_not_declared(db: AsyncSession, train_view: Any, behaviour: Optional[str]) -> None:
    """Feature 041 FR-1: the training view's sub-question must be declared by the behaviour version it
    cites — for the behaviour the RUN names (a key declared by one behaviour means nothing to another).
    The version is the view's recorded `behaviour_version` when the run names the view's own behaviour,
    else that behaviour's current version."""
    from ....models.probe_behaviour import ProbeBehaviour, ProbeBehaviourVersion

    key = train_view.sub_question
    if key is None:
        return
    behaviour = behaviour or train_view.behaviour
    declared: List[str] = []
    number: Optional[int] = None
    if behaviour:
        head = (await db.execute(select(ProbeBehaviour).where(ProbeBehaviour.key == behaviour))).scalar_one_or_none()
        if head is not None:
            number = (train_view.behaviour_version if behaviour == train_view.behaviour
                      and train_view.behaviour_version is not None else head.current_version)
            version = (await db.execute(select(ProbeBehaviourVersion).where(
                ProbeBehaviourVersion.key == behaviour, ProbeBehaviourVersion.version == number,
            ))).scalar_one_or_none()
            declared = [s.get("key") for s in ((version.sub_questions if version is not None else None) or [])]
    if key not in declared:
        raise DetectorRefused(
            422, "sub_question_not_declared",
            f"the training view {train_view.id} answers sub-question {key!r}, which "
            + (f"version {number} of {behaviour!r} does not declare; it declares {declared}"
               if number is not None else f"no catalogued version of {behaviour!r} declares"),
            {"train_view": train_view.id, "sub_question": key, "behaviour": behaviour, "version": number,
             "declared": declared},
        )


#: Operator request 2026-12-29: one `architecture` filter on every list mixing probe heads.
ARCHITECTURE_FILTER_DESCRIPTION = (
    "Only rows of this head: all (the default), linear, nonlinear (every registered type other than linear, read "
    "from the live registry), or one registered type (GET /probe-monitors/architectures). Any other value is refused "
    "422 architecture_filter_unknown with the accepted values"
)


def architecture_filter(value: Optional[str]) -> Optional[List[str]]:
    """The architecture names a list's `architecture` filter admits (None: no filter); 422 for an unknown value."""
    from ....ml.probe_architectures import ArchitectureFilterUnknown, architecture_filter_types

    try:
        return architecture_filter_types(value)
    except ArchitectureFilterUnknown as exc:
        raise HTTPException(status_code=422, detail={
            "code": "architecture_filter_unknown", "value": exc.value, "accepted": exc.accepted,
            "message": str(exc),
        }) from None


def run_architecture_column() -> Any:
    """SQL for a run's head (`config.architecture.type`, `linear` for a run stored before 069)."""
    return func.coalesce(ProbeMonitorRun.config["architecture"]["type"].astext, "linear")


@router.get("/runs", response_model=List[ProbeRunResponse])
async def list_probe_runs(
    status: Optional[str] = Query(None),
    limit: int = Query(50, ge=1, le=200),
    # 035 XR-4 (FR-9, D3, D17): runs TRAINED on this probe dataset — the training set only, ANDed
    # with `status`, newest first, still capped at 200. miDataworks scanned the newest 200 runs and
    # missed every older one. It probes for this parameter NAME in the served OpenAPI
    # (`runs_train_filter`); pinned by `test_dataworks_provenance_names.py`.
    train_dataset_id: Optional[str] = Query(
        None, description="Only runs whose TRAINING set is this probe dataset id"
    ),
    model_id: Optional[str] = Query(None, description="Only runs of this model (m_…)"),
    architecture: Optional[str] = Query(None, max_length=64, description=ARCHITECTURE_FILTER_DESCRIPTION),
    db: AsyncSession = Depends(get_db),
) -> Any:
    types = architecture_filter(architecture)
    query = select(ProbeMonitorRun).order_by(ProbeMonitorRun.created_at.desc()).limit(limit)
    if status:
        query = query.where(ProbeMonitorRun.status == status)
    if train_dataset_id:
        query = query.where(ProbeMonitorRun.train_dataset_id == train_dataset_id)
    if model_id:
        query = query.where(ProbeMonitorRun.model_id == model_id)
    if types is not None:
        query = query.where(run_architecture_column().in_(types))
    return list((await db.execute(query)).scalars().all())


@router.get("/runs-page", response_model=ProbeRunPage,
            responses={200: {"model": PA.ProbeRunPageAnswer, "description": "A page of runs"}})
async def page_probe_runs(
    status: Optional[str] = Query(None),
    train_dataset_id: Optional[str] = Query(None, description="Only runs whose TRAINING set is this view"),
    model_id: Optional[str] = Query(None),
    behaviour: Optional[str] = Query(None, max_length=64),
    search: Optional[str] = Query(
        None, max_length=200, description="Only runs whose id or behaviour label contains this text (case-insensitive)"
    ),
    architecture: Optional[str] = Query(None, max_length=64, description=ARCHITECTURE_FILTER_DESCRIPTION),
    offset: int = Query(0, ge=0),
    limit: int = Query(50, ge=1, le=200),
    detail: Literal["summary", "full"] = Query(
        "summary", description="summary: what finds and follows a run; full: each run as the list gives it"
    ),
    db: AsyncSession = Depends(get_db),
) -> Any:
    """A page of runs, filtered, with the total that matched (ENH-006 G36).

    The list answered 161,922 characters for 39 runs: every run's config, environment and layer
    grid. An agent queuing seven runs needed their ids and states.
    """
    types = architecture_filter(architecture)
    query = select(ProbeMonitorRun)
    if types is not None:
        query = query.where(run_architecture_column().in_(types))
    if status:
        query = query.where(ProbeMonitorRun.status == status)
    if train_dataset_id:
        query = query.where(ProbeMonitorRun.train_dataset_id == train_dataset_id)
    if model_id:
        query = query.where(ProbeMonitorRun.model_id == model_id)
    if behaviour:
        query = query.where(ProbeMonitorRun.behaviour == behaviour)
    if search:
        needle = search.lower()
        query = query.where(or_(
            func.lower(ProbeMonitorRun.id).contains(needle, autoescape=True),
            func.lower(func.coalesce(ProbeMonitorRun.behaviour_label, "")).contains(needle, autoescape=True),
        ))
    total = (await db.execute(select(func.count()).select_from(query.subquery()))).scalar_one()
    runs = (await db.execute(
        query.order_by(ProbeMonitorRun.created_at.desc(), ProbeMonitorRun.id.desc()).offset(offset).limit(limit)
    )).scalars().all()
    if detail == "full":
        items: List[Any] = [ProbeRunResponse.model_validate(r) for r in runs]
    else:
        selected = dict((await db.execute(
            select(ProbeMonitor.run_id, ProbeMonitor.id).where(
                ProbeMonitor.run_id.in_([r.id for r in runs]), ProbeMonitor.selected.is_(True)
            )
        )).all()) if runs else {}
        items = [ProbeRunSummary.of(r, selected.get(r.id)) for r in runs]
    return ProbeRunPage(total=total, offset=offset, limit=limit, detail=detail, items=items)


@router.get("/runs/{run_id}", response_model=ProbeRunResponse,
            responses={200: {"model": PA.ProbeRunAnswer, "description": "The run"}})
async def get_probe_run(run_id: str, db: AsyncSession = Depends(get_db)) -> Any:
    row = (
        await db.execute(select(ProbeMonitorRun).where(ProbeMonitorRun.id == run_id))
    ).scalar_one_or_none()
    if row is None:
        raise HTTPException(status_code=404, detail=f"Probe monitor run {run_id} not found")
    # Feature 040 S2 (FR-21): both rankings, from the run's record of its selection.
    # FR-19 (FTASKS 9.7): the calibration size of the probe the run selected, None before selection.
    selected = (
        await db.execute(
            select(ProbeMonitor).where(ProbeMonitor.run_id == run_id, ProbeMonitor.selected.is_(True))
        )
    ).scalars().first()
    return ProbeRunResponse.model_validate(row).model_copy(
        update={
            "selection": (row.environment or {}).get("selection"),
            "calibration_size": await _calibration_size(db, selected) if selected is not None else None,
        }
    )


@router.post("/runs/{run_id}/cancel", status_code=202,
             responses={202: {"model": PA.ProbeCancelling, "description": "The run, cancelling"}})
async def cancel_probe_run(
    run_id: str, http_request: Request, db: AsyncSession = Depends(get_db)
) -> Dict[str, Any]:
    """Request a COOPERATIVE stop. The worker notices at its next stage boundary.

    Not a `revoke(terminate=True)`: every worker here is `--pool=solo`, which has no
    pool child to signal and never reads the control queue while busy — so a
    terminating revoke returns cleanly and does nothing at all.
    """
    from ....core.cancellation import request_cancel

    # ENH-006 D116 G9: the row records who asked. First, so a malformed header cancels nothing.
    reason = lifecycle.cancel_reason_of(http_request)
    row = (
        await db.execute(select(ProbeMonitorRun).where(ProbeMonitorRun.id == run_id))
    ).scalar_one_or_none()
    if row is None:
        raise HTTPException(status_code=404, detail=f"Probe monitor run {run_id} not found")
    if row.status not in ("pending", "running"):
        raise HTTPException(
            status_code=409,
            detail=f"run {run_id} is already {row.status}; there is nothing to cancel",
        )
    request_cancel("probe_monitor_run", run_id, reason=reason, celery_task_id=row.celery_task_id)
    return {"id": run_id, "status": "cancelling"}


@router.delete("/runs/{run_id}", status_code=204)
async def delete_probe_run(run_id: str, db: AsyncSession = Depends(get_db)) -> None:
    """Delete a run, its probes, and its artifacts.

    A RUNNING run is STOPPED first. Deleting the row while the worker continues leaves
    it computing over an unlinked artifact directory — which happened here on 2026-09-12
    and held a card for twenty minutes with a model download queued behind it.

    ⚠ AN ENDED RUN'S MESSAGE IS REVOKED TOO (ENH-006 G41). Four queued D128 runs were cancelled,
    then deleted (2026-11-07); their `run_probe_monitor` messages stayed on `gpu.auto` and
    `list_active_jobs` showed them as queued work. A cancelled run is terminal, so the cancel
    branch below wrote nothing and sent nothing. The worker refuses the message either way (the
    row is gone: `missing_row="cancelled"`), and `list_active_jobs` now labels it `orphaned`.
    """
    import shutil

    from ....core.cancellation import request_cancel, revoke_queued
    from ....core.config import settings

    row = (
        await db.execute(select(ProbeMonitorRun).where(ProbeMonitorRun.id == run_id))
    ).scalar_one_or_none()
    if row is None:
        raise HTTPException(status_code=404, detail=f"Probe monitor run {run_id} not found")
    if row.status in ("pending", "running"):
        request_cancel("probe_monitor_run", run_id, celery_task_id=row.celery_task_id)
    else:
        revoke_queued(row.celery_task_id)

    artifact_dir = row.artifact_dir
    await db.delete(row)
    await db.commit()

    if artifact_dir:
        try:
            target = settings.resolve_deletable_path(artifact_dir)
            if target.exists():
                # Off the loop: a run's artifacts can be large.
                await asyncio.to_thread(shutil.rmtree, target)
        except ValueError as refused:
            # A stored path is not a trusted one; refusing to delete outside the
            # deletable roots must not fail the request that already removed the row.
            logger.error("Refusing to delete %s: %s", artifact_dir, refused)
        except OSError as exc:
            logger.warning("Could not remove %s: %s", artifact_dir, exc)


# ── probes ────────────────────────────────────────────────────────────────────


def stored_parameter_count(probe: Any) -> Optional[int]:
    """ENH-019 069: the head's learned parameters, from the stored file's HEADER only (its `mean` gives d_model; no
    tensor is read). None when the file is absent or unreadable — never a guessed figure."""
    from ....core.config import settings as _settings
    from ....ml.probe_architectures import parameter_count
    from ....ml.safetensors_stream import read_header

    path = getattr(probe, "weights_path", None)
    if not path:
        return None
    try:
        _length, header = read_header(_settings.resolve_data_path(path), bound=1 << 24)
        d_model = int(header["mean"]["shape"][0])
        return parameter_count(getattr(probe, "architecture", None) or "linear",
                               getattr(probe, "architecture_params", None), d_model)
    except (OSError, ValueError, KeyError, TypeError, IndexError):
        return None


def probe_summary(
    probe: Any, run_scope: Optional[str] = None, *, keep_curve: bool, file_missing: bool = False
) -> ProbeMonitorSummary:
    """THE ONE PLACE a probe row becomes a `ProbeMonitorSummary`, for the list AND the report.

    ⚠ TWO ROUTES, ONE SUMMARY (2026-10-08). The report used to build its summary with a bare
    `ProbeMonitorSummary.model_validate(probe)`, so every field this function DERIVES fell back to
    its schema default there: `length_band_count` read 0 on every probe (the list said 4),
    `window_thresholds` read `{}` — which the schema defines as "no per-window bar was placed" —
    `scope` read None and the rung's wording read "". Each was a confident wrong statement, not a
    blank. Both routes now call this, and the derived fields default to None ("not computed"), so a
    summary that skipped this function says so instead of saying zero.

    `keep_curve=False` is the list: `val_metrics["history"]` is one entry per epoch and the list is
    what the panel polls while a run is going, so it is stripped there. The report keeps it — it is
    the one place a reader who wants the curve is already looking.

    ⚠ IT ALSO FILLS THE RUNG'S WORDING, from the ladder module rather than from anything here.
    `RungChip` in the frontend deliberately holds no map from a rung number to a phrase, because
    miServer mirrors these strings verbatim and a second copy is a second vocabulary that drifts —
    with the drifted one being what a person reads.
    """
    summary = ProbeMonitorSummary.model_validate(probe)
    decisions = getattr(probe, "window_decisions", None) or {}
    update: Dict[str, Any] = {
        "rung_language": probe_rung_language(summary.rung),
        # ENH-006 D82: the ladder's stored step (e.g. "not yet checked on everyday text"), not the
        # generic one for the number.
        "rung_next_step": stored_next_step(probe),
        # WHICH TOKENS — see the fields' note on `ProbeMonitorSummary`.
        "scope": run_scope,
        "window_thresholds": {
            window: (entry or {}).get("threshold") for window, entry in decisions.items()
        },
        "length_band_count": len(getattr(probe, "length_bands", None) or []),
        "parameter_count": stored_parameter_count(probe),
    }
    # Feature 039 (FR-16): WHICH detector and decision the recorded definition states, and whether
    # that is the decision in force — from the one identity read, never assembled here.
    update.update(identity_fields(probe, file_missing=file_missing))
    metrics = summary.val_metrics or {}
    if not keep_curve and "history" in metrics:
        update["val_metrics"] = {k: v for k, v in metrics.items() if k != "history"}
    return summary.model_copy(update=update)


def summary_without_curve(
    probe: Any, run_scope: Optional[str] = None, *, file_missing: bool = False
) -> ProbeMonitorSummary:
    """The LIST's summary: `probe_summary` with the training curve stripped.

    A separate name so the list's choice can be asserted by walking the AST — and so the report,
    which must keep the curve, can be asserted NOT to call it.
    """
    return probe_summary(probe, run_scope, keep_curve=False, file_missing=file_missing)


async def run_scopes(db: AsyncSession, run_ids: Any) -> Dict[str, str]:
    """`{run_id: scope}` — the scope each run's probes were TRAINED under, for both routes.

    The same default `context_from_row` applies, so a summary states what the run used.
    """
    run_ids = set(run_ids)
    if not run_ids:
        return {}
    rows = (
        await db.execute(
            select(ProbeMonitorRun.id, ProbeMonitorRun.config).where(
                ProbeMonitorRun.id.in_(run_ids)
            )
        )
    ).all()
    return {run_id: str((config or {}).get("scope", "all")) for run_id, config in rows}


async def backfill_pending(db: AsyncSession, probes: List[Any]) -> Dict[str, str]:
    """Recompute the identity of definitions built before 039 among `probes`, once each (B4).

    The work runs in a threadpool with its own sync session (`backfill_identity`, a compare-and-set);
    the rows it wrote are then re-read here so the summaries state them. Returns the per-request
    `file_missing` flags (TI10).
    """
    pending = [probe for probe in probes if needs_backfill(probe)]
    if not pending:
        return {}
    flags = await run_in_threadpool(backfill_identity, [probe.id for probe in pending])
    for probe in pending:
        await db.refresh(probe)
    return flags


def digest_filter(*, detector: Optional[str], decision: Optional[str]) -> List[Any]:
    """The SQL for FR-18's filters: a digest matches the probe's current decision, any history entry
    (JSONB containment over a BOUND parameter), or the last built definition's identity (D-T8)."""
    from sqlalchemy import or_

    clauses = []
    build = ProbeMonitor.definition_build
    if detector:
        clauses.append(or_(
            ProbeMonitor.built_detector_digest == detector,
            build["resolved"]["detector_digest"].astext == detector,
            build["invalidated"]["was_identity"]["detector_digest"].astext == detector,
        ))
    if decision:
        clauses.append(or_(
            ProbeMonitor.decision_digest == decision,
            ProbeMonitor.calibration_history.contains([{"decision_digest": decision}]),
            build["resolved"]["decision_digest"].astext == decision,
            build["invalidated"]["was_identity"]["decision_digest"].astext == decision,
        ))
    return clauses


@router.get("/probes", response_model=List[ProbeMonitorSummary])
async def list_probes(
    run_id: Optional[str] = Query(None),
    selected_only: bool = Query(False),
    # ⚠ FEATURE 039 FR-18: THE JOIN FROM A HELD DIGEST BACK TO THE PROBE. A consumer holding an
    # event's digest — or a file's — finds the probe and the revisions that digest names. Validated
    # as 64 lowercase hex BEFORE any query (422 otherwise).
    detector_digest: Optional[str] = Query(None, pattern=HEX64),
    decision_digest: Optional[str] = Query(None, pattern=HEX64),
    # Operator request 2026-12-29: the probe list filters by head and by what each row already carries.
    architecture: Optional[str] = Query(None, max_length=64, description=ARCHITECTURE_FILTER_DESCRIPTION),
    variant: Optional[Literal["dense", "sae"]] = Query(
        None, description="Only probes over this basis: dense (the residual stream) or sae (SAE features)"),
    rule: Optional[str] = Query(None, max_length=32, description="Only probes pooled with this rule (e.g. max, mean)"),
    layer: Optional[int] = Query(None, ge=0, description="Only probes at this decoder layer (0-based)"),
    min_rung: Optional[int] = Query(None, ge=0, description="Only probes at this evidence rung or above"),
    db: AsyncSession = Depends(get_db),
) -> Any:
    types = architecture_filter(architecture)
    query = select(ProbeMonitor).order_by(ProbeMonitor.created_at.desc())
    if run_id:
        query = query.where(ProbeMonitor.run_id == run_id)
    if selected_only:
        query = query.where(ProbeMonitor.selected.is_(True))
    if types is not None:
        query = query.where(ProbeMonitor.architecture.in_(types))
    if variant:
        query = query.where(ProbeMonitor.variant == variant)
    if rule:
        query = query.where(ProbeMonitor.rule == rule)
    if layer is not None:
        query = query.where(ProbeMonitor.layer == layer)
    if min_rung is not None:
        query = query.where(ProbeMonitor.rung >= min_rung)
    clauses = digest_filter(detector=detector_digest, decision=decision_digest)
    if clauses:
        # ⚠ THE ONE-TIME RECOMPUTE RUNS BEFORE A DIGEST FILTER, NOT ONLY OVER WHAT IT RETURNS (review
        # R1). The filter reads digests from the database, and a pre-039 definition no unfiltered read
        # has touched has none there yet — so a lookup by its own digest answered "no probe".
        pending = query.where(ProbeMonitor.definition_path.is_not(None),
                              ProbeMonitor.built_detector_digest.is_(None))
        await backfill_pending(db, list((await db.execute(pending)).scalars().all()))
    for clause in clauses:
        query = query.where(clause)
    probes = list((await db.execute(query)).scalars().all())
    # Feature 039 (B4): a definition built before digests has its identity recomputed once, here.
    flags = await backfill_pending(db, probes)
    # ⚠ THE TRAINING CURVE IS STRIPPED FROM THE LIST, AND KEPT BY THE REPORT.
    #
    # `val_metrics["history"]` carries one entry per epoch — a few hundred for a normal
    # run — and this endpoint is what the panel polls while a run is going. Returning
    # every probe's full curve on every poll is hundreds of kilobytes for a payload whose
    # job is a table of one line per probe. `GET /probes/{id}` returns it in full, which
    # is where a reader who wants the curve is already looking.
    # The scope each probe was TRAINED under lives on its run; one query for the runs listed.
    scopes = await run_scopes(db, {probe.run_id for probe in probes})
    summaries = [
        summary_without_curve(
            probe, scopes.get(probe.run_id), file_missing=flags.get(probe.id) == "file_missing"
        )
        for probe in probes
    ]
    if detector_digest or decision_digest:
        summaries = [
            summary.model_copy(update={"matched": digest_match(
                probe, detector=detector_digest, decision=decision_digest)})
            for summary, probe in zip(summaries, probes)
        ]
    # 070 (debt): a barrier probe's steering, by the build's own selection, so the tile's chip needs no report.
    steering = await steering_summaries(db, probes)
    if steering:
        summaries = [
            summary.model_copy(update={"steering": ProbeSteeringSummary(**steering[probe.id])})
            if probe.id in steering else summary
            for summary, probe in zip(summaries, probes)
        ]
    return summaries


def evaluation_eligibility(probe: Any, view: Any) -> Any:
    """Feature 041 T22: the rung rule's verdict on one evaluation, through the SAME pure predicate
    `recompute_rung` calls (`rung_eligibility_of`), so the label beside an evaluation and the rung
    computed from it cannot disagree."""
    from ....services.probe_monitor_rung import rung_eligibility_of

    return rung_eligibility_of(
        view.role if view is not None else None,
        view.sub_question if view is not None else None,
        probe.sub_question if probe is not None else None,
    )


#: ENH-006 G37: what a SUMMARY report leaves out, by where it lives. Every other field — the rung and
#: its wording, the AUROCs and their intervals, the operating points, the catch rate and the
#: everyday/nonsense false alarms, the thresholds and their transfer — is the same as in `full`.
REPORT_SUMMARY_OMITS = (
    "evaluations[].metrics.roc and evaluations[].metrics.untruncated.roc (each replaced by roc_points, its length)",
    "judge_runs[].metrics.per_set.*.roc (replaced by roc_points)",
    "probe.val_metrics.history (the per-epoch training curve)",
)


def _without_roc(metrics: Any) -> Any:
    """`metrics` with its ROC curve replaced by the curve's length, and the same for the curve of its
    `untruncated` block (ENH-010 G5). Anything else is untouched.

    The nested block was missed when G5 added it: an imported WSP candidate's summary report read
    1,262,557 characters on 2026-11-24 (`pm_ae08dd79a26e`), 660,373 of them four `untruncated.roc`
    curves, because `_without_roc` looked only at the top level."""
    if not isinstance(metrics, dict):
        return metrics
    kept = {key: value for key, value in metrics.items() if key != "roc"}
    if "roc" in metrics:
        roc = metrics.get("roc")
        kept["roc_points"] = len(roc) if isinstance(roc, list) else None
    if isinstance(metrics.get("untruncated"), dict):
        kept["untruncated"] = _without_roc(metrics["untruncated"])
    return kept


def summarise_report(report: ProbeReport) -> ProbeReport:
    """The report without the ROC curves and the training curve (ENH-006 G37).

    `get_probe_monitor_report` answered 1,347,273 characters for `pm_8b2c68df722a` (2026-11-07),
    775,255 of them six evaluations' stored ROC curves (about 115K each, 2,985 points per set). The
    threshold transfer, the operating points and the catch rates are computed from those curves
    SERVER-SIDE and are kept; only the raw arrays go. `detail=full` is the report as it was.
    """
    probe = report.probe
    history_free = probe_summary_without_history(probe)
    judge_runs = []
    for run in report.judge_runs:
        metrics = run.get("metrics") if isinstance(run, dict) else None
        per_set = metrics.get("per_set") if isinstance(metrics, dict) else None
        if isinstance(per_set, dict):
            run = {**run, "metrics": {**metrics, "per_set": {
                key: _without_roc(value) for key, value in per_set.items()}}}
        judge_runs.append(run)
    return report.model_copy(update={
        "probe": history_free,
        "evaluations": [
            e.model_copy(update={"metrics": _without_roc(e.metrics)}) for e in report.evaluations
        ],
        "judge_runs": judge_runs,
        "detail": "summary",
        "omitted": list(REPORT_SUMMARY_OMITS),
    })


def probe_summary_without_history(probe: ProbeMonitorSummary) -> ProbeMonitorSummary:
    metrics = probe.val_metrics or {}
    if "history" not in metrics:
        return probe
    return probe.model_copy(update={
        "val_metrics": {k: v for k, v in metrics.items() if k != "history"}})


@router.get("/probes/{probe_id}", response_model=ProbeReport)
async def get_probe_report(
    probe_id: str,
    detail: Literal["full", "summary"] = Query(
        "full",
        description="full (default, what the Probes screen draws): every field, ROC curves and the "
        "training curve included; summary: the same report without those arrays (ENH-006 G37)",
    ),
    db: AsyncSession = Depends(get_db),
) -> Any:
    """The assembled report: evaluations, the rung WITH ITS WORDING, and the SAE pair."""
    from ....schemas.evidence_ladder import probe_rung_language
    from ....services.probe_monitor_rung import (
        stored_catch_rate,
        stored_everyday_text,
        stored_next_step,
        stored_nonsense_text,
    )

    probe = (
        await db.execute(select(ProbeMonitor).where(ProbeMonitor.id == probe_id))
    ).scalar_one_or_none()
    if probe is None:
        raise HTTPException(status_code=404, detail=f"Probe {probe_id} not found")
    # Feature 039 (B4): the same one-time recompute as the list.
    flags = await backfill_pending(db, [probe])

    evaluations = list(
        (
            await db.execute(
                select(ProbeMonitorEvaluation)
                .where(ProbeMonitorEvaluation.probe_id == probe_id)
                .order_by(ProbeMonitorEvaluation.created_at.asc())
            )
        ).scalars().all()
    )
    # The dense↔SAE pair: the same run, layer and rule, the other variant. Assembled
    # here so a reader can see what k-sparsity cost without doing the join themselves.
    paired = (
        await db.execute(
            select(ProbeMonitor.id).where(
                ProbeMonitor.run_id == probe.run_id,
                ProbeMonitor.layer == probe.layer,
                ProbeMonitor.rule == probe.rule,
                ProbeMonitor.variant != probe.variant,
            )
        )
    ).scalars().first()
    judge_runs = list(
        (
            await db.execute(
                select(ProbeMonitorJudgeRun).where(ProbeMonitorJudgeRun.probe_id == probe_id)
            )
        ).scalars().all()
    )

    # 033: the dictionary's HuggingFace home, so the export section can say WHY an SAE probe
    # cannot be exported rather than only disabling its button.
    sae_hf_repo = None
    if probe.variant == "sae" and probe.sae_id:
        from ....models.external_sae import ExternalSAE

        sae_row = (
            await db.execute(select(ExternalSAE).where(ExternalSAE.id == probe.sae_id))
        ).scalar_one_or_none()
        if sae_row is not None and sae_row.hf_repo_id and sae_row.hf_filepath:
            sae_hf_repo = sae_row.hf_repo_id

    from ....services.probe_monitor_metrics import threshold_transfer, validation_caveat

    view_ids = {e.dataset_id for e in evaluations}
    views = {
        v.id: v
        for v in (
            await db.execute(select(ProbeMonitorDataset).where(ProbeMonitorDataset.id.in_(view_ids)))
        ).scalars().all()
    } if view_ids else {}
    scopes = await run_scopes(db, {probe.run_id})
    report = ProbeReport(
        # THE SAME FUNCTION AS THE LIST, curve kept — see `probe_summary`.
        probe=probe_summary(
            probe, scopes.get(probe.run_id), keep_curve=True,
            file_missing=flags.get(probe.id) == "file_missing",
        ),
        sae_hf_repo=sae_hf_repo,
        # ⚠ Assembled server-side so a reader cannot miss it. A probe reports ONE threshold and
        # one AUROC; read together they suggest one detector with one operating point. The
        # per-set spread is the thing that shows otherwise, and nobody was going to reconstruct
        # it from five ROC curves by hand.
        # ⚠ Beside the evaluations, so `val_auroc` is not read as one of them. It is the max
        # over the epochs and layers the SAME split selected; an in-distribution evaluation view
        # is the held-out number and is scored like any other set.
        validation_caveat=validation_caveat(probe.val_metrics),
        threshold_transfer=threshold_transfer(
            probe.threshold,
            probe.threshold_source,
            [{"metrics": e.metrics} for e in evaluations],
        ),
        rung_language=probe_rung_language(probe.rung),
        rung_next_step=stored_next_step(probe),
        everyday_text=stored_everyday_text(probe),
        nonsense_text=stored_nonsense_text(probe),
        catch_rate=stored_catch_rate(probe),
        evaluations=[
            _evaluation_response(e, evaluation_eligibility(probe, views.get(e.dataset_id)))
            for e in evaluations
        ],
        paired_probe_id=paired,
        judge_runs=await judge_run_entries(db, judge_runs),
        calibration_size=await _calibration_size(db, probe),
        **(await _barrier_report_fields(db, probe)),
    )
    # 070 (debt): the report's probe states its steering as the list does (one selection rule, `steering_summaries`).
    steering = (await steering_summaries(db, [probe])).get(probe.id)
    if steering is not None:
        report.probe = report.probe.model_copy(update={"steering": ProbeSteeringSummary(**steering)})
    return summarise_report(report) if detail == "summary" else report


async def _barrier_report_fields(db: AsyncSession, probe: Any) -> Dict[str, Any]:
    """ENH-019 070 (FTASKS 11.3): `barrier` (the training sweep and figures) and `steering` (the newest acceptance,
    numbers only) for a barrier probe; both None for any other architecture."""
    if (getattr(probe, "architecture", None) or "linear") != "barrier_mlp":
        return {"barrier": None, "steering": None}
    from ....models.probe_barrier_acceptance import ProbeBarrierAcceptance

    metrics = dict(probe.val_metrics or {})
    latest = (await db.execute(
        select(ProbeBarrierAcceptance).where(ProbeBarrierAcceptance.probe_id == probe.id)
        .order_by(ProbeBarrierAcceptance.created_at.desc()).limit(1)
    )).scalar_one_or_none()
    steering = None
    if latest is not None:
        record = latest.to_dict()
        carried_id, why = await _carried_acceptance(db, probe)
        steering = {
            "acceptance": {k: record[k] for k in ("id", "status", "stage", "progress", "recommended_alpha",
                                                  "alpha_range", "rule", "created_at", "completed_at",
                                                  "error_message")},
            "per_alpha": (record.get("results") or {}).get("per_alpha"),
            "intervals": (record.get("results") or {}).get("intervals"),
            "refusal_basis": (record.get("results") or {}).get("refusal_basis"),
            # Review item 9: the SAME selection a definition build makes (`select_acceptance`), so the tile and the
            # built definition cannot disagree; the newest row shown above may be a different one.
            "can_steer": carried_id is not None,
            "carried_acceptance_id": carried_id,
            "why": why,
        }
    return {"barrier": {"sweep": metrics.get("barrier_sweep"), "figures": metrics.get("barrier")},
            "steering": steering}


async def _carried_acceptance(db: AsyncSession, probe: Any) -> Tuple[Optional[str], str]:
    """The acceptance a definition built now would carry (`select_acceptance` over the stored head), and why."""
    found = (await _carried_acceptances(db, [probe]))[probe.id]
    return (None if found[0] is None else found[0].id), found[1]


def _is_barrier(probe: Any) -> bool:
    return (getattr(probe, "architecture", None) or "linear") == "barrier_mlp"


async def _carried_acceptances(db: AsyncSession, probes: List[Any]) -> Dict[str, Tuple[Optional[Any], str]]:
    """`{probe_id: (row or None, why)}`: the acceptance a definition built now would carry, per probe.

    The heads are hashed in a worker thread, never on the event loop (a head is hundreds of megabytes; the digest
    is remembered while the file is unchanged, `services/file_digest`), then ONE session pass selects each."""
    from ....services.barrier_acceptance import head_sha256, select_acceptance

    def _hash_all() -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        for probe in probes:
            try:
                out[probe.id] = head_sha256(probe)
            except (OSError, ValueError) as exc:
                out[probe.id] = exc
        return out

    shas = await run_in_threadpool(_hash_all)

    def _select(session: Any) -> Dict[str, Tuple[Optional[Any], str]]:
        out: Dict[str, Tuple[Optional[Any], str]] = {}
        for probe in probes:
            sha = shas[probe.id]
            if isinstance(sha, BaseException):
                out[probe.id] = (None, f"the stored head cannot be read ({type(sha).__name__})")
                continue
            out[probe.id] = select_acceptance(session, probe, sha)
        return out

    return await db.run_sync(_select)


async def steering_summaries(db: AsyncSession, probes: List[Any]) -> Dict[str, Dict[str, Any]]:
    """070 (debt): `{probe_id: ProbeSteeringSummary fields}` for the barrier probes among `probes` (the list's
    `steering`, so a closed tile's chip is right). Other architectures are absent (their `steering` stays None)."""
    barriers = [probe for probe in probes if _is_barrier(probe)]
    if not barriers:
        return {}
    from ....models.probe_barrier_acceptance import LIVE_STATUSES, ProbeBarrierAcceptance

    carried = await _carried_acceptances(db, barriers)
    live: Dict[str, str] = {}
    for probe_id, acceptance_id in (await db.execute(
        select(ProbeBarrierAcceptance.probe_id, ProbeBarrierAcceptance.id)
        .where(ProbeBarrierAcceptance.probe_id.in_([probe.id for probe in barriers]),
               ProbeBarrierAcceptance.status.in_(LIVE_STATUSES))
        .order_by(ProbeBarrierAcceptance.created_at.asc())
    )).all():
        live[probe_id] = acceptance_id          # ascending, so the newest live one is kept
    out: Dict[str, Dict[str, Any]] = {}
    for probe in barriers:
        row, why = carried[probe.id]
        out[probe.id] = {
            "can_steer": row is not None,
            "carried_acceptance_id": None if row is None else row.id,
            "recommended_alpha": None if row is None else float(row.recommended_alpha),
            "why": why,
            "live_acceptance_id": live.get(probe.id),
        }
    return out


def _evaluation_response(evaluation: Any, eligibility: Any) -> ProbeEvaluationResponse:
    return ProbeEvaluationResponse.model_validate(evaluation).model_copy(update={
        "label_question": eligibility.label_question,
        "counts_towards_rung": eligibility.counts,
    })


async def _calibration_size(db: AsyncSession, probe: Any) -> Dict[str, Any]:
    """FR-19 on the probe report: the floor is the behaviour's own (the version the probe cites, else
    the current one) when its definition sets one, else the runtime setting."""
    from ....core.runtime_settings import effective
    from ....services.calibration_size import calibration_size
    from .behaviour_detectors import _floor_override

    return calibration_size(probe, await _floor_override(db, probe), effective().calibration_floor_negatives)


@router.get("/probes/{probe_id}/decision", response_model=ProbeDecisionResponse)
async def get_probe_decision(probe_id: str) -> Any:
    """The decision in force, in contract form, with its digest and revision (039 FR-15, E1).

    What `miserver_recalibrate_probe` reads before it pushes a bar to miServer: the agent's values must
    equal THIS (OQ-1 (a)), and the digest sent is this one. A probe cut before 039 has its snapshot
    formed here, once (compare-and-set) — so this read is also where a pre-039 probe first gains a
    `decision_digest`.
    """
    from ....services.probe_decision import decision_response

    def _work() -> Optional[Dict[str, Any]]:
        from ....core.database import SyncSessionLocal

        session = SyncSessionLocal()
        try:
            return decision_response(session, probe_id)
        finally:
            session.close()

    out = await run_in_threadpool(_work)
    if out is None:
        raise HTTPException(status_code=404, detail=f"Probe {probe_id} not found")
    return out


@router.post("/probes/{probe_id}/evaluate", status_code=202,
             dependencies=[require_consumed_approval("evaluate_probe_monitor")],
             responses=gated_responses(PA.ProbeEvaluationQueued, status_code=202))
async def evaluate_probe_endpoint(
    probe_id: str,
    dataset_ids: List[str],
    sample_rows: Optional[int] = Query(None, ge=100, le=200_000, description=(
        "Score a seeded sample of this many rows of each view; the seed is the view and the size, so every "
        "probe evaluated at this size scores the same rows. Required for a calibration view.")),
    db: AsyncSession = Depends(get_db),
) -> Dict[str, Any]:
    """Evaluate an existing probe on additional sets (this is how rung 2 is reached)."""
    from ....workers.probe_monitor_tasks import evaluate_probe_monitor

    probe = (
        await db.execute(select(ProbeMonitor).where(ProbeMonitor.id == probe_id))
    ).scalar_one_or_none()
    if probe is None:
        raise HTTPException(status_code=404, detail=f"Probe {probe_id} not found")
    if not dataset_ids:
        raise HTTPException(status_code=422, detail="name at least one evaluation set")
    # ⚠ FEATURE 041 PT-11: A CALIBRATION VIEW WITHOUT A SAMPLE IS REFUSED. It is unlabelled for the concept
    # and can hold a million rows: evaluating it whole is a full GPU pass for nothing a rung reads.
    if sample_rows is None:
        await refuse_unsampled_calibration(db, probe, list(dataset_ids))
        # ENH-006 G15: and so is any other view the size of a corpus (an everyday-text view, say).
        views = (await db.execute(
            select(ProbeMonitorDataset).where(ProbeMonitorDataset.id.in_(list(dataset_ids)))
        )).scalars().all()
        oversized = too_large_to_score_whole(views, sample_rows)
        if oversized:
            raise HTTPException(status_code=422, detail=refusal_detail(oversized, "sample_rows"))
    await refuse_precision_mismatch(probe_id)
    await refuse_render_mismatch(probe_id)
    await lifecycle.refuse_archived_inputs(db, list(dataset_ids))
    # 2026-11-27: with its task-queue row, so Active Operations and the Probes page show view k of n and rows x of
    # y while it runs (it ran for hours as a bare GPU-queue message with no progress) and `get_task_status` answers.
    from ._task_rows import fail_unsent_row, open_task_row
    from ....workers.jlens_progress import PROBE_EVALUATION

    celery_id, task_queue_id = await open_task_row(PROBE_EVALUATION, probe_id, what=f"evaluation of probe {probe_id}")
    try:
        task = dispatch_gpu_task(
            evaluate_probe_monitor, gpu_request="auto",
            kwargs={"probe_id": probe_id, "dataset_ids": list(dataset_ids), "sample_rows": sample_rows},
            task_id=celery_id,
        )
    except Exception as exc:
        await fail_unsent_row(celery_id, exc)
        raise
    return {"probe_id": probe_id, "task_id": task.id, "task_queue_id": task_queue_id, "status": "queued"}


async def refuse_unsampled_calibration(db: AsyncSession, probe: Any, dataset_ids: List[str]) -> None:
    from ....models.probe_behaviour import ProbeBehaviourVersion, ProbeBehaviour
    from ....schemas.probe_monitor import DEFAULT_CALIBRATION_MAX_ROWS
    from ....services.detector_next import next_evaluate_sampled

    views = (await db.execute(select(ProbeMonitorDataset).where(ProbeMonitorDataset.id.in_(dataset_ids)))).scalars().all()
    for view in views:
        if view.role != "calibration":
            continue
        rows = DEFAULT_CALIBRATION_MAX_ROWS
        key = view.behaviour or probe.behaviour
        if key:
            floor = (await db.execute(
                select(ProbeBehaviourVersion.calibration_floor)
                .join(ProbeBehaviour, ProbeBehaviour.key == ProbeBehaviourVersion.key)
                .where(ProbeBehaviourVersion.key == key,
                       ProbeBehaviourVersion.version == ProbeBehaviour.current_version))).scalar_one_or_none()
            rows = int(floor) if floor else rows
        raise DetectorRefused(
            422, "calibration_view_needs_sample",
            f"view {view.id} is a calibration view; evaluate it on a seeded sample (sample_rows), never whole",
            {"view": view.id, "default_sample_rows": rows},
            next=[next_evaluate_sampled(probe.id, list(dataset_ids), rows)],
        ).to_http()


def served_untruncated_auroc(metrics: Dict[str, Any], mask_recorded: bool) -> Tuple[Optional[float], Optional[str]]:
    """ENH-010 G5 (GR-8): `(reported_auroc_untruncated, untruncated_reason)` for the scores route.

    A number only when the evaluation recorded its mask AND the untruncated block scored; otherwise null with the
    reason — never an omitted field, never a number computed from too few rows."""
    if not mask_recorded or not isinstance(metrics.get("untruncated"), dict):
        return None, "truncation_not_recorded"
    block = metrics["untruncated"]
    if block.get("refused") == "too_few_untruncated":
        return None, "too_few_untruncated"
    if not block.get("scored") or block.get("auroc") is None:
        return None, str(block.get("reason") or "not_scored")
    return float(block["auroc"]), None


async def _served_evaluation_page(
    db: AsyncSession, probe_id: str, evaluation_id: str, offset: int, limit: int
) -> Tuple[Any, List[Dict[str, Any]], Optional[int], Any]:
    """One evaluation's row and one page of its stored per-row arrays, for the two routes that serve them (the 035
    scores route and the G-1 rows route): `(evaluation, rows, next_offset, loaded)`.

    Order of checks: unknown evaluation or another probe's → 404; recorded before 035 (no saved
    positions) → 409 `positions_not_recorded`, naming the re-evaluate call — nothing is ever served
    from REPLAYED positions (D15); a missing, unreadable, misplaced or misaligned array → 500 naming
    the check, never an empty page (FR-16).
    """
    from ....services.probe_evaluation_scores import (
        EvaluationArtifactError,
        load_evaluation_arrays,
        page,
    )

    evaluation = (
        await db.execute(
            select(ProbeMonitorEvaluation).where(ProbeMonitorEvaluation.id == evaluation_id)
        )
    ).scalar_one_or_none()
    if evaluation is None or evaluation.probe_id != probe_id:
        raise HTTPException(
            status_code=404,
            detail=f"Evaluation {evaluation_id} of probe {probe_id} not found",
        )
    if not evaluation.positions_path:
        raise HTTPException(
            status_code=409,
            detail={
                "code": "positions_not_recorded",
                "message": (
                    f"evaluation {evaluation_id} was recorded before miWorkbench saved row positions, "
                    "so its scores cannot be joined to rows; re-evaluate the probe on this set to "
                    "get an evaluation that can be served"
                ),
                "evaluate": f"POST /api/v1/probe-monitors/probes/{probe_id}/evaluate",
            },
        )

    root = Path(settings.data_dir) / "probe_monitors"
    try:
        loaded = await run_in_threadpool(load_evaluation_arrays, evaluation, root=root)
        rows, next_offset = await run_in_threadpool(page, loaded, offset, limit)
    except EvaluationArtifactError as exc:
        # The full text (paths, the numpy error) goes to the log only: a 5xx body must not carry
        # internals to an unauthenticated caller (`test_no_raw_exception_text_on_5xx`). The
        # response names the evaluation and the failed CHECK, which is what a caller acts on.
        logger.error("scores of evaluation %s cannot be served: %s", evaluation_id, exc.message)
        check = exc.check
        raise HTTPException(
            status_code=500,
            detail={
                "code": "evaluation_artifacts_broken",
                "check": check,
                "evaluation_id": evaluation_id,
                "message": (
                    f"evaluation {evaluation_id}'s stored score arrays failed the {check!r} check "
                    "and cannot be served; see the miWorkbench log"
                ),
            },
        )
    return evaluation, rows, next_offset, loaded


@router.get(
    "/probes/{probe_id}/evaluations/{evaluation_id}/scores",
    response_model=ProbeEvaluationScores,
)
async def get_evaluation_scores(
    probe_id: str,
    evaluation_id: str,
    offset: int = Query(0, ge=0),
    limit: int = Query(10_000, ge=1, le=50_000),
    db: AsyncSession = Depends(get_db),
) -> Any:
    """One evaluation's per-row scores, paged, in stored order (035 XR-2; FR-13 – FR-16).

    Order of checks: unknown evaluation or another probe's → 404; recorded before 035 (no saved
    positions) → 409 `positions_not_recorded`, naming the re-evaluate call — nothing is ever served
    from REPLAYED positions (D15); a missing, unreadable, misplaced or misaligned array → 500 naming
    the check, never an empty page (FR-16). A refused evaluation is served, with a null AUROC (D30).
    """
    evaluation, rows, next_offset, loaded = await _served_evaluation_page(
        db, probe_id, evaluation_id, offset, limit
    )
    view = (
        await db.execute(
            select(ProbeMonitorDataset).where(ProbeMonitorDataset.id == evaluation.dataset_id)
        )
    ).scalar_one_or_none()
    source = None
    if view is not None:
        source = (
            await db.execute(select(Dataset).where(Dataset.id == view.dataset_id))
        ).scalar_one_or_none()
    metrics = evaluation.metrics or {}
    reported = metrics.get("auroc") if evaluation.status != "refused" else None
    # ENH-010 G5 (GR-8, P44): BESIDE `reported_auroc`, never instead of it.
    untruncated_auroc, untruncated_reason = served_untruncated_auroc(metrics, loaded.truncation_recorded)
    probe_row = (
        await db.execute(select(ProbeMonitor).where(ProbeMonitor.id == probe_id))
    ).scalar_one_or_none()
    eligibility = evaluation_eligibility(probe_row, view)
    return ProbeEvaluationScores(
        label_question=eligibility.label_question,
        counts_towards_rung=eligibility.counts,
        evaluation_id=evaluation.id,
        probe_id=probe_id,
        dataset_id=evaluation.dataset_id,
        source_dataset_id=str(view.dataset_id) if view is not None else "",
        revision=source.revision if source is not None else None,
        status=evaluation.status,
        reported_auroc=float(reported) if reported is not None else None,
        reported_auroc_untruncated=untruncated_auroc,
        untruncated_reason=untruncated_reason,
        total=loaded.total,
        offset=offset,
        next_offset=next_offset,
        rows=rows,
    )


@router.get(
    "/probes/{probe_id}/evaluations/{evaluation_id}/rows",
    response_model=ProbeEvaluationRows,
    responses={200: {"model": PA.ProbeEvaluationRowsAnswer,
                     "description": "A page of scored rows with their text"}},
)
async def get_evaluation_rows(
    probe_id: str,
    evaluation_id: str,
    offset: int = Query(0, ge=0),
    limit: int = Query(100, ge=1, le=200),
    db: AsyncSession = Depends(get_db),
) -> Any:
    """One evaluation's scored rows WITH their text, paged in stored order (ENH-010 FU-7a gap G-1). Read-only.

    Each row is the scores route's row (same slice of the same arrays) plus `text`, the view's `input_column` at that
    position in the download. The evaluation checks are the scores route's (404, 409 `positions_not_recorded`, 500
    `evaluation_artifacts_broken`); then 409 `view_gone` / `download_gone` when the rows cannot be read, and 409
    `rows_moved` when the download no longer holds the scored rows at those positions (a position past its end, or a
    row the view now maps to another label than the one stored) — never a text paired with another row's score.
    """
    from ....services import probe_dataset_rows as dataset_rows
    from ....services.probe_monitor_service import resolve_dataset_path

    evaluation, scored, next_offset, loaded = await _served_evaluation_page(
        db, probe_id, evaluation_id, offset, limit
    )
    view = (
        await db.execute(
            select(ProbeMonitorDataset).where(ProbeMonitorDataset.id == evaluation.dataset_id)
        )
    ).scalar_one_or_none()
    if view is None:
        raise HTTPException(
            status_code=409,
            detail={"code": "view_gone", "message": (
                f"the probe dataset view {evaluation.dataset_id} evaluation {evaluation_id} ran on is gone, so its "
                "rows cannot be read; get_probe_evaluation_scores still serves the scores")},
        )
    source = (
        await db.execute(select(Dataset).where(Dataset.id == view.dataset_id))
    ).scalar_one_or_none()
    if source is None:
        raise HTTPException(
            status_code=409,
            detail={"code": "download_gone", "message": (
                f"the downloaded dataset behind view {view.id} is gone, so evaluation {evaluation_id}'s rows cannot "
                "be read; get_probe_evaluation_scores still serves the scores")},
        )
    try:
        texts = await run_in_threadpool(
            dataset_rows.inputs_at,
            dataset_rows.ViewSpec.of(view),
            resolve_dataset_path(source.raw_path),
            [row["position"] for row in scored],
            [row["label"] for row in scored],
        )
    except FileNotFoundError as missing:
        raise HTTPException(
            status_code=409, detail={"code": "download_gone", "message": str(missing)}
        ) from missing
    except dataset_rows.RowsMoved as moved:
        raise HTTPException(
            status_code=409,
            detail={"code": "rows_moved", "message": str(moved),
                    "out_of_range": moved.out_of_range[:20], "disagree": moved.disagree[:20],
                    "evaluate": f"POST /api/v1/probe-monitors/probes/{probe_id}/evaluate"},
        ) from moved
    except (dataset_rows.RowsRefused, ValueError) as refused:
        raise HTTPException(status_code=422, detail=str(refused)) from refused
    return ProbeEvaluationRows(
        evaluation_id=evaluation.id,
        probe_id=probe_id,
        dataset_id=evaluation.dataset_id,
        source_dataset_id=str(view.dataset_id),
        revision=source.revision,
        status=evaluation.status,
        input_column=view.input_column,
        total=loaded.total,
        offset=offset,
        limit=limit,
        next_offset=next_offset,
        rows=[{**row, **text} for row, text in zip(scored, texts, strict=True)],
    )


@router.post("/probes/{probe_id}/evaluations/{evaluation_id}/backfill-truncation",
             responses={200: {"model": PA.TruncationBackfillAnswer,
                              "description": "The mask, already recorded or backfilled"}})
async def backfill_evaluation_truncation(probe_id: str, evaluation_id: str) -> Dict[str, Any]:
    """ENH-010 G5 (GR-5): prove a pre-G5 evaluation's truncation mask on CPU, write it and recompute the rung.

    CPU only (the tokenizer and the dataset, no model), so ungated. Writes the mask ONLY when every stored row
    re-renders with the same scored-token count; otherwise 409 `truncation_backfill_mismatch` with the counts and
    nothing written. An evaluation that already has a mask answers `already_recorded`.
    """
    from ....services.probe_monitor_run import TruncationBackfillRefused, backfill_truncation

    def _work() -> Dict[str, Any]:
        from ....core.database import SyncSessionLocal
        from ....models.probe_monitor import ProbeMonitorEvaluation

        session = SyncSessionLocal()
        try:
            row = session.query(ProbeMonitorEvaluation).filter(ProbeMonitorEvaluation.id == evaluation_id).first()
            if row is None or row.probe_id != probe_id:
                raise TruncationBackfillRefused(
                    "evaluation_not_found", f"Evaluation {evaluation_id} of probe {probe_id} not found", status=404
                )
            return backfill_truncation(session, evaluation_id)
        finally:
            session.close()

    try:
        return await run_in_threadpool(_work)
    except TruncationBackfillRefused as refusal:
        raise HTTPException(
            status_code=refusal.status,
            detail={**refusal.extra, "code": refusal.code, "message": refusal.detail},
        ) from refusal


@router.post("/probes/{probe_id}/recalibrate",
             dependencies=[require_consumed_approval("recalibrate_probe_monitor", arm=RECUT_WINDOWS_ARM)],
             responses={200: {"model": PA.RecalibrateAnswer,
                              "description": "The re-cut (preview, unchanged or committed), or the GPU re-cut queued"},
                        **gated_responses(None)})
async def recalibrate_probe_endpoint(
    probe_id: str,
    request: RecalibrateRequest,
    recut_windows: bool = Query(
        False,
        description=(
            "Re-score the per-window negatives on the GPU. Only needed for a probe whose "
            "per-window arrays were never persisted; returns 202 and a task id."
        ),
    ),
) -> Dict[str, Any]:
    """Move the operating point without a GPU, or preview the move. 200 — it is arithmetic.

    ⚠ NOT 202, AND NO `gpu_delay`. A threshold is the `(1 - target_fpr)` quantile of an array
    already on disk, so this is microseconds of work on a few thousand floats. Dispatching it
    as a GPU job would make the one part of the pipeline genuinely free to move cost a queue
    position behind an hour-long capture.

    ⚠ EVERY GATE LIVES IN THE SERVICE, NOT HERE. The MCP tool and the GPU task reach the same
    `propose`, and a refusal written at this layer is one the other two bypass — the reasoning
    `build_definition` already states about the evidence gate.
    """
    from ....services.probe_recalibration import RecalibrationRefused, recalibrate_probe

    if request.require_positions and not recut_windows:
        raise HTTPException(status_code=422, detail={
            "code": "invalid_field", "field": "require_positions", "rule": "requires_recut_windows",
            "message": "require_positions asks the GPU re-cut for calibration positions; pass recut_windows=true"})
    if recut_windows:
        from ....workers.probe_monitor_tasks import recut_probe_windows

        await refuse_precision_mismatch(probe_id)
        await refuse_render_mismatch(probe_id)
        task = gpu_delay(recut_probe_windows, "auto")(
            probe_id=probe_id,
            target_fpr=request.target_fpr,
            reason=request.reason,
            # ⚠ X6: C3 holds on the GPU arm too. Without this the window re-cut committed over
            # whatever decision was in force when the job finally ran, minutes later.
            expect_decision_digest=request.expect_decision_digest,
            # Feature 040 S3 (review R1-5): the re-cut asked FOR positions refuses before the GPU when it
            # cannot write them. Removing this line fails test_recut_positions.py::test_the_route_forwards_require_positions.
            require_positions=request.require_positions,
        )
        return {"probe_id": probe_id, "task_id": task.id, "status": "queued"}

    def _work() -> Dict[str, Any]:
        from ....core.database import SyncSessionLocal

        session = SyncSessionLocal()
        try:
            return recalibrate_probe(
                session,
                probe_id,
                target_fpr=request.target_fpr,
                commit=not request.preview,
                allow_fire_on_nothing=request.allow_fire_on_nothing,
                reason=request.reason,
                expect_decision_digest=request.expect_decision_digest,
            )
        finally:
            session.close()

    try:
        return await run_in_threadpool(_work)
    except RecalibrationRefused as refusal:
        raise HTTPException(
            status_code=refusal.status,
            # 039 TI4: `extra` carries `decision_changed`'s `expected`, `current` and `next`.
            detail={**refusal.extra, "code": refusal.code, "message": refusal.detail},
        ) from refusal


@router.post("/probes/{probe_id}/score", status_code=202,
             dependencies=[require_consumed_approval("score_probe_monitor")],
             responses=gated_responses(PA.ProbeTaskQueued, status_code=202))
async def score_probe(
    probe_id: str, request: ScoreRequest, db: AsyncSession = Depends(get_db)
) -> Dict[str, Any]:
    """Score one input offline (FR-12). 202 — there is no synchronous model load here."""
    from ....workers.probe_monitor_tasks import score_probe_monitor

    probe = (
        await db.execute(select(ProbeMonitor).where(ProbeMonitor.id == probe_id))
    ).scalar_one_or_none()
    if probe is None:
        raise HTTPException(status_code=404, detail=f"Probe {probe_id} not found")
    task = gpu_delay(score_probe_monitor, "auto")(
        probe_id=probe_id, text=request.text, messages=request.messages
    )
    return {"probe_id": probe_id, "task_id": task.id, "status": "queued"}


@router.post("/probes/{probe_id}/score-batch", status_code=202,
             dependencies=[require_consumed_approval("score_probe_monitor_batch")],
             responses=gated_responses(PA.ProbeScoreBatchQueued, status_code=202))
async def score_probe_batch(probe_id: str, body: ScoreBatch, db: AsyncSession = Depends(get_db)) -> Dict[str, Any]:
    """Score several inputs offline (Feature 041 TI14, T19): one queued forward pass PER INPUT, the same task as
    `POST …/score`. ⚠ THE CAP IS ENFORCED HERE, from the runtime setting `probe_score_batch_cap` — it lived only
    in the MCP pod as a literal, so a REST caller was unbounded."""
    from ....core.runtime_settings import effective
    from ....workers.probe_monitor_tasks import score_probe_monitor

    cap = int(effective().probe_score_batch_cap)
    if len(body.inputs) > cap:
        raise HTTPException(status_code=422, detail={
            "code": "cap_exceeded", "message": f"{len(body.inputs)} inputs; probe_score_batch_cap allows {cap}",
            "setting": "probe_score_batch_cap", "value": cap, "inputs": len(body.inputs), "next": []})
    probe = (await db.execute(select(ProbeMonitor).where(ProbeMonitor.id == probe_id))).scalar_one_or_none()
    if probe is None:
        raise HTTPException(status_code=404, detail=f"Probe {probe_id} not found")
    tasks = []
    for index, item in enumerate(body.inputs):
        task = gpu_delay(score_probe_monitor, "auto")(probe_id=probe_id, text=item.text, messages=item.messages)
        tasks.append({"index": index, "task_id": task.id})
    return {"probe_id": probe_id, "tasks": tasks, "submitted": len(tasks)}


@router.get("/probes/{probe_id}/score/{task_id}",
            responses={200: {"model": PA.ProbeScoreResult, "description": "The score task's state and result"}})
async def get_score_result(
    probe_id: str, task_id: str, db: AsyncSession = Depends(get_db)
) -> Dict[str, Any]:
    """Collect an offline score (FR-12). The second half of `POST …/score`'s contract.

    ⚠ WITHOUT THIS, SCORING WAS WRITE-ONLY. The POST returned a 202 and a task id and
    there was nothing to read it back with, so the whole feature could be exercised and
    never observed — the shape this repo keeps finding: implemented, tested by importing
    the piece directly, and unreachable for any caller.

    A FAILED task reports its REASON rather than an empty trace. An empty trace reads as
    "the probe scored nothing"; a failure reads as "the probe did not run", and those are
    different facts.

    PENDING is reported as-is and never as an error. Celery returns PENDING both for a
    task it has not started and for a task id it has never heard of, so this endpoint
    cannot tell "queued" from "unknown" — and claiming either would be a guess.
    """
    import asyncio

    from ....core.celery_app import celery_app

    probe = (
        await db.execute(select(ProbeMonitor).where(ProbeMonitor.id == probe_id))
    ).scalar_one_or_none()
    if probe is None:
        raise HTTPException(status_code=404, detail=f"Probe {probe_id} not found")

    def _read():
        result = celery_app.AsyncResult(task_id)
        return result.state, result.info

    # `AsyncResult` touches the broker, which blocks — off the event loop.
    state, info = await asyncio.to_thread(_read)

    if state == "SUCCESS":
        # ⚠ FEATURE 041 PT-8 (pre-existing): this answered ANY task's result under ANY probe id, so a task id
        # read another probe's (or a family's) score. A finished result names its probe; another's is 404.
        if not isinstance(info, dict) or info.get("probe_id") != probe_id:
            raise HTTPException(status_code=404, detail={
                "code": "not_this_probes_task", "next": [],
                "message": f"task {task_id} is not a score of probe {probe_id}"})
        return {"task_id": task_id, "probe_id": probe_id, "status": state, "result": info}
    if state == "FAILURE":
        return {
            "task_id": task_id,
            "probe_id": probe_id,
            "status": state,
            "error": str(info),
            "result": None,
        }
    return {
        "task_id": task_id,
        "probe_id": probe_id,
        "status": state,
        "result": None,
    }


# ── judge runs ────────────────────────────────────────────────────────────────


@router.post("/judge-runs", status_code=202,
             dependencies=[require_consumed_approval("start_probe_judge_run")],
             responses=gated_responses(PA.JudgeRunQueued, status_code=202))
async def submit_judge_run(
    request: JudgeRunCreate, db: AsyncSession = Depends(get_db)
) -> Dict[str, Any]:
    """Queue the LLM-monitor baseline. CPU — it is HTTP calls to a served model.

    The prompt is a LIBRARY VERSION (PADR IDL-57): `prompt_id`, or ``stakes-rating/v1`` when
    omitted. It is locked in the same commit that creates the run, and the run records its id, key
    and hash as columns. When a probe is named, the answer says whether this run can count toward
    its rung 3 — a judge of a different behaviour is allowed, and never raises the rung.
    """
    from ....services import judge_prompt_library as library
    from ....utils.url_validation import validate_llm_endpoint_url
    from ....workers.probe_monitor_tasks import run_probe_monitor_judge

    try:
        endpoint = validate_llm_endpoint_url(request.endpoint)
    except ValueError as bad:
        raise HTTPException(status_code=422, detail=str(bad))

    if request.probe_id:
        probe = (
            await db.execute(select(ProbeMonitor).where(ProbeMonitor.id == request.probe_id))
        ).scalar_one_or_none()
        if probe is None:
            raise HTTPException(status_code=404, detail=f"Probe {request.probe_id} not found")

    await lifecycle.refuse_archived_inputs(db, list(request.dataset_ids))

    try:
        prompt = await library.resolve_for_run(db, request.prompt_id)
    except library.PromptRefused as refusal:
        raise HTTPException(status_code=refusal.status, detail=refusal.as_detail()) from refusal
    library.lock(prompt)

    row = ProbeMonitorJudgeRun(
        endpoint=endpoint,
        model=request.model,
        prompt_version=f"{prompt.name}/v{prompt.version}",
        prompt_id=prompt.id,
        prompt_hash=prompt.content_hash,
        dataset_ids=list(request.dataset_ids),
        probe_id=request.probe_id,
        status="pending",
        metrics={},
        # ⚠ PERSISTED, BECAUSE THEY WERE BEING DROPPED HERE. Both are declared and validated on
        # `JudgeRunCreate` and neither reached the row, the task or the service: a run submitted
        # with `max_rows_per_set: 200` judged all 5,737 rows of its five sets, 5.7x the work, and a
        # tightened parse-failure limit was silently the module default.
        max_rows_per_set=request.max_rows_per_set,
        parse_failure_limit=request.parse_failure_limit,
    )
    db.add(row)
    await db.commit()
    await db.refresh(row)

    task = run_probe_monitor_judge.delay(judge_run_id=row.id)
    row.celery_task_id = task.id
    await db.commit()
    view = (await library.run_rung_view(db, [row]))[row.id]
    return {
        "id": row.id,
        "task_id": task.id,
        "status": "queued",
        "prompt_id": prompt.id,
        "prompt_version": row.prompt_version,
        "prompt_hash": row.prompt_hash,
        "counts_toward_rung": view["counts_toward_rung"],
        "rung_note": view["rung_note"],
    }


@router.post("/judge-runs/{judge_run_id}/cancel", status_code=202,
             responses={202: {"model": PA.ProbeCancelling, "description": "The judge run, cancelling"}})
async def cancel_judge_run(
    judge_run_id: str, http_request: Request, db: AsyncSession = Depends(get_db)
) -> Dict[str, Any]:
    """Stop a judge baseline.

    ⚠ THIS ROUTE WAS MISSING AND THE SCOPE WAS ALREADY REGISTERED — a lifecycle that
    could be started and never stopped, which for the judge means thousands of paid
    calls against a served model for a result nobody is waiting for.
    `test_cancel_registry_completeness` names exactly that: every registered scope needs
    an operator-facing route, or a recorded reason why it has none.
    """
    from ....core.cancellation import request_cancel

    reason = lifecycle.cancel_reason_of(http_request)
    row = (
        await db.execute(
            select(ProbeMonitorJudgeRun).where(ProbeMonitorJudgeRun.id == judge_run_id)
        )
    ).scalar_one_or_none()
    if row is None:
        raise HTTPException(status_code=404, detail=f"Judge run {judge_run_id} not found")
    if row.status not in ("pending", "running"):
        raise HTTPException(
            status_code=409,
            detail=f"judge run {judge_run_id} is already {row.status}",
        )
    request_cancel("probe_monitor_judge", judge_run_id, reason=reason, celery_task_id=row.celery_task_id)
    return {"id": judge_run_id, "status": "cancelling"}


@router.get("/judge-runs", response_model=List[Dict[str, Any]],
            responses={200: {"model": PA.JudgeRunListAnswer, "description": "Judge runs, newest first"}})
async def list_judge_runs(
    probe_id: Optional[str] = Query(None), db: AsyncSession = Depends(get_db)
) -> Any:
    query = select(ProbeMonitorJudgeRun).order_by(ProbeMonitorJudgeRun.created_at.desc())
    if probe_id:
        query = query.where(ProbeMonitorJudgeRun.probe_id == probe_id)
    rows = list((await db.execute(query)).scalars().all())
    return await judge_run_entries(db, rows)


async def judge_run_entries(db: AsyncSession, rows: List[Any]) -> List[Dict[str, Any]]:
    """ONE serialiser for a judge run, for the list and the probe report alike: the run, the
    library prompt it used, and whether it counts toward its probe's rung 3 (PADR IDL-57)."""
    from ....services.judge_prompt_library import run_rung_view

    views = await run_rung_view(db, rows)
    return [
        {
            "id": row.id,
            "endpoint": row.endpoint,
            "model": row.model,
            "prompt_version": row.prompt_version,
            "dataset_ids": row.dataset_ids,
            "probe_id": row.probe_id,
            "status": row.status,
            "progress": row.progress,
            # Rows judged / planned, the current set, rate, ETA, parse failures so far. None until
            # the run reports (`services/live_progress.JudgeProgress`).
            "progress_detail": row.progress_detail,
            "parse_failures": row.parse_failures,
            "max_rows_per_set": row.max_rows_per_set,
            "metrics": row.metrics,
            "error_message": row.error_message,
            "created_at": row.created_at,
            "completed_at": row.completed_at,
            **views[row.id],
        }
        for row in rows
    ]


# ── 033: the definition, its download, and publication ────────────────────────


class BuildDefinitionRequest(BaseModel):
    """What a build takes. `acknowledge_below_rung2` is the FR-5 gate's key."""

    model_config = ConfigDict(extra="forbid")

    acknowledge_below_rung2: Optional[Dict[str, Any]] = None
    vector_count: int = Field(16, ge=8, le=32)
    seed: int = 1337


class PublishDefinitionRequest(BaseModel):
    """⚠ THE TOKEN IS A REQUEST FIELD AND IS NEVER PERSISTED. It reaches the task as an argument
    and is written to no row, no task result and no log line. A token in `task_queue.args` would be
    readable by anyone who can list tasks."""

    model_config = ConfigDict(extra="forbid")

    repo_id: str = Field(min_length=1, max_length=200)
    private: bool = True
    token: Optional[str] = None


# ── ENH-019 070: a barrier probe's steering acceptance (FR-070.8; FTDD §8, §9; FTID §4) ─────────────────────────


def _barrier_refusal(status: int, code: str, message: str, **extra: Any) -> HTTPException:
    return HTTPException(status_code=status, detail={"code": code, "message": message, **extra})


async def _barrier_acceptance_or_404(db: AsyncSession, acceptance_id: str) -> Any:
    from ....models.probe_barrier_acceptance import ProbeBarrierAcceptance

    row = (await db.execute(
        select(ProbeBarrierAcceptance).where(ProbeBarrierAcceptance.id == acceptance_id)
    )).scalar_one_or_none()
    if row is None:
        raise _barrier_refusal(404, "barrier_acceptance_not_found", f"no steering acceptance {acceptance_id}")
    return row


def _barrier_grid(grid: Optional[List[float]]) -> List[float]:
    """The grid, or the registered refusal: empty, a value outside miServer's 0 < alpha <= 1, or duplicates."""
    from ....services.barrier_acceptance import DEFAULT_GRID

    values = list(DEFAULT_GRID) if grid is None else [float(a) for a in grid]
    bad = [a for a in values if not 0 < a <= 1]
    if not values or bad or len(set(values)) != len(values):
        raise _barrier_refusal(422, "barrier_acceptance_grid_invalid",
                               "the alpha grid must be non-empty, without duplicates, every alpha with 0 < alpha <= 1 "
                               "(miServer's admissible range); alpha 0 is always run as the baseline",
                               grid=values, out_of_range=bad)
    return sorted(values)


async def barrier_acceptance_refusal(db: AsyncSession, probe_id: str, request: BarrierAcceptanceCreate
                                     ) -> Dict[str, Any]:
    """Every refusal `start_barrier_acceptance` answers before it queues anything, raised as the route's own (404, 422,
    409 `barrier_acceptance_active`); otherwise the checked values: `probe`, `grid`, `endpoint`, `prompt_ids`, `limits`.

    The GPU-start preflight (`services.gpu_start_preflight`, action `start_barrier_acceptance`) runs it too, at the top
    of the approval gate: a call this route would refuse is refused BEFORE an approval is filed or consumed, so an
    approval is never spent on an acceptance that could not start (PR #19 CI fold-in, 2026-12-28)."""
    from ....models.probe_barrier_acceptance import LIVE_STATUSES, ProbeBarrierAcceptance
    from ....models.probe_judge_prompt import ProbeJudgePrompt
    from ....utils.url_validation import validate_llm_endpoint_url

    probe = (await db.execute(select(ProbeMonitor).where(ProbeMonitor.id == probe_id))).scalar_one_or_none()
    if probe is None:
        raise HTTPException(status_code=404, detail=f"Probe {probe_id} not found")
    if (probe.architecture or "linear") != "barrier_mlp" or not probe.weights_path:
        raise _barrier_refusal(422, "barrier_acceptance_not_barrier",
                               f"probe {probe_id} is a {probe.architecture or 'linear'} probe"
                               + ("" if probe.weights_path else " with no stored head")
                               + "; only a barrier_mlp probe can steer", architecture=probe.architecture)
    from ....services.barrier_acceptance import monitor_only

    cannot_steer = monitor_only(probe)
    if cannot_steer:
        # Review round 2 (F2): a monitor-only barrier (D25) can never carry steering, so an acceptance of it would
        # spend an operator approval and a GPU job on a result no definition can use.
        raise _barrier_refusal(422, "barrier_acceptance_not_barrier",
                               f"probe {probe_id}: {cannot_steer}; train a gelu, gelu_tanh or silu barrier to steer",
                               architecture=probe.architecture, steerable=False)
    for field_name in ("unsafe_view_id", "capability_view_id"):
        view_id = getattr(request, field_name)
        view = (await db.execute(
            select(ProbeMonitorDataset).where(ProbeMonitorDataset.id == view_id)
        )).scalar_one_or_none()
        problem = ("missing" if view is None else "archived" if view.archived_at is not None
                   else None if view.role == "eval" else f"role {view.role}, not eval")
        if problem:
            raise _barrier_refusal(422, "barrier_acceptance_view_invalid",
                                   f"{field_name} {view_id} is {problem}", field=field_name, view_id=view_id)
    limits = request.limits
    if limits is None or limits.capability_drop_max is None or limits.refusal_rise_max is None:
        raise _barrier_refusal(422, "barrier_acceptance_limits_required",
                               "name both limits: capability_drop_max and refusal_rise_max")
    grid = _barrier_grid(request.alpha_grid)
    try:
        endpoint = validate_llm_endpoint_url(request.judge_endpoint)
    except ValueError as bad:
        raise HTTPException(status_code=422, detail={"code": "invalid_endpoint", "message": str(bad)})
    prompt_ids = {"harm_prompt_id": request.harm_prompt_id,
                  "refusal_prompt_id": request.refusal_prompt_id or request.harm_prompt_id,
                  "task_prompt_id": request.task_prompt_id}
    for field_name, prompt_id in prompt_ids.items():
        found = (await db.execute(select(ProbeJudgePrompt.id).where(ProbeJudgePrompt.id == prompt_id))).first()
        if found is None:
            raise HTTPException(status_code=404, detail={"code": "not_found",
                                                         "message": f"Judge prompt {prompt_id} ({field_name}) not found"})
    active = (await db.execute(select(ProbeBarrierAcceptance.id).where(
        ProbeBarrierAcceptance.probe_id == probe_id, ProbeBarrierAcceptance.status.in_(LIVE_STATUSES)))).first()
    if active is not None:
        raise _barrier_refusal(409, "barrier_acceptance_active",
                               f"acceptance {active[0]} of this probe is still pending or running",
                               acceptance_id=active[0])
    return {"probe": probe, "grid": grid, "endpoint": endpoint, "prompt_ids": prompt_ids, "limits": limits}


@router.post("/probes/{probe_id}/barrier-acceptances", status_code=202,
             dependencies=[require_consumed_approval("start_barrier_acceptance")],
             responses=gated_responses(PA.BarrierAcceptanceQueued, status_code=202))
async def start_barrier_acceptance(
    probe_id: str, request: BarrierAcceptanceCreate, db: AsyncSession = Depends(get_db),
) -> Dict[str, Any]:
    """Queue a barrier probe's steering acceptance: per alpha in [0] + grid, generate on both views with
    `mi.barrier-steer/1` (alpha 0 unsteered), judge, and recommend the largest alpha with every smaller one inside
    both limits (D070-11). Everything is validated before anything is queued. A GPU job (a split model is accepted)."""
    from ....ml.barrier_steer import STEER_RULE
    from ....models.probe_barrier_acceptance import ProbeBarrierAcceptance
    from ....services import barrier_acceptance as acceptance
    from ....workers.barrier_acceptance_tasks import run_barrier_acceptance

    checked = await barrier_acceptance_refusal(db, probe_id, request)
    probe, grid, endpoint, prompt_ids, limits = (checked[key] for key in
                                                 ("probe", "grid", "endpoint", "prompt_ids", "limits"))
    gpu_request = resolve_gpu_request(request.gpu, can_split=True)
    weights_sha = await run_in_threadpool(acceptance.head_sha256, probe)
    merge_rule = request.merge_rule or str((probe.architecture_params or {}).get("merge_rule_default") or "lse")
    config = {
        "alpha_grid": grid, "merge_rule": merge_rule, "unsafe_view_id": request.unsafe_view_id,
        "capability_view_id": request.capability_view_id, "n_prompts": request.n_prompts,
        "max_new_tokens": request.max_new_tokens, **prompt_ids, "judge_endpoint": endpoint,
        "judge_model": request.judge_model,
        "limits": {"capability_drop_max": limits.capability_drop_max, "refusal_rise_max": limits.refusal_rise_max},
        "seed": request.seed, "batch_size": request.batch_size,
    }
    row = ProbeBarrierAcceptance(probe_id=probe_id, status="pending", config=config, gpu_request=gpu_request,
                                 rule=STEER_RULE, rule_digest=await run_in_threadpool(acceptance.rule_digest),
                                 weights_sha256=weights_sha)
    db.add(row)
    # Committed BEFORE dispatch: the task refuses a terminal row and the cancel scope reads this one.
    await db.commit()
    await db.refresh(row)
    try:
        task = gpu_delay(run_barrier_acceptance, gpu_request)(acceptance_id=row.id, gpu_request=gpu_request)
    except Exception as exc:  # noqa: BLE001 - a broker outage must not leave a ghost row
        logger.exception("Could not dispatch barrier acceptance %s", row.id)
        row.status = "failed"
        row.error_message = f"Could not queue the acceptance: {type(exc).__name__}: {exc}"[:2000]
        await db.commit()
        raise HTTPException(status_code=503, detail={"code": "broker_unavailable",
                                                     "message": "the task broker is unavailable"})
    row.celery_task_id = task.id
    await db.commit()
    await db.refresh(row)
    return {**row.to_dict(), "forecast": acceptance.acceptance_forecast(config)}


@router.get("/probes/{probe_id}/barrier-acceptances",
            responses={200: {"model": PA.BarrierAcceptanceListAnswer, "description": "Newest first"}})
async def list_barrier_acceptances(probe_id: str, db: AsyncSession = Depends(get_db)) -> Dict[str, Any]:
    """A probe's steering acceptances, newest first."""
    from ....models.probe_barrier_acceptance import ProbeBarrierAcceptance

    probe = (await db.execute(select(ProbeMonitor.id).where(ProbeMonitor.id == probe_id))).first()
    if probe is None:
        raise HTTPException(status_code=404, detail=f"Probe {probe_id} not found")
    rows = (await db.execute(
        select(ProbeBarrierAcceptance).where(ProbeBarrierAcceptance.probe_id == probe_id)
        .order_by(ProbeBarrierAcceptance.created_at.desc())
    )).scalars().all()
    return {"items": [r.to_dict() for r in rows]}


@router.get("/barrier-acceptances/{acceptance_id}",
            responses={200: {"model": PA.BarrierAcceptanceAnswer, "description": "The acceptance"}})
async def get_barrier_acceptance(acceptance_id: str, db: AsyncSession = Depends(get_db)) -> Dict[str, Any]:
    """One steering acceptance: per-alpha figures, the recommendation and its range (numbers only)."""
    return (await _barrier_acceptance_or_404(db, acceptance_id)).to_dict()


@router.post("/barrier-acceptances/{acceptance_id}/cancel", status_code=202,
             responses={202: {"model": PA.ProbeCancelling, "description": "The acceptance, cancelling"}})
async def cancel_barrier_acceptance(
    acceptance_id: str, http_request: Request, db: AsyncSession = Depends(get_db)
) -> Dict[str, Any]:
    """Stop a steering acceptance; it ends at its next generation batch or judged row, with no recommendation."""
    from ....core.cancellation import request_cancel

    row = await _barrier_acceptance_or_404(db, acceptance_id)
    if row.status not in ("pending", "running"):
        raise HTTPException(status_code=409, detail=f"steering acceptance {acceptance_id} is already {row.status}")
    reason = lifecycle.cancel_reason_of(http_request)
    request_cancel("barrier_acceptance", acceptance_id, reason=reason, celery_task_id=row.celery_task_id)
    return {"id": acceptance_id, "status": "cancelling"}


@router.post("/probes/{probe_id}/definition", status_code=202,
             dependencies=[require_consumed_approval("build_probe_definition")],
             responses=gated_responses(PA.DefinitionBuildQueued, status_code=202))
async def build_definition(
    probe_id: str,
    request: BuildDefinitionRequest,
    http_request: Request,
    db: AsyncSession = Depends(get_db),
) -> Dict[str, Any]:
    """Build and cache the probe's portable definition (033 FR-7). 202 — it is a GPU job.

    The evidence gate lives in the BUILDER, not here, and deliberately: a build dispatched from the
    MCP tool or re-run by a task must meet the same refusals, and a gate in the endpoint would be
    one the other callers bypass.
    """
    from ....workers.probe_monitor_tasks import build_probe_definition

    probe = (
        await db.execute(select(ProbeMonitor).where(ProbeMonitor.id == probe_id))
    ).scalar_one_or_none()
    if probe is None:
        raise HTTPException(status_code=404, detail=f"Probe {probe_id} not found")
    layer_meaning.refuse_probe(probe)
    await refuse_precision_mismatch(probe_id)
    await refuse_render_mismatch(probe_id)
    # ENH-006 G17: a row `get_task_status` answers — running, completed, or failed with the
    # refusal's reason. The Celery id alone was unpollable (the task queue had no row: 404).
    #
    # ⚠ THE ROW IS OPENED BEFORE THE TASK IS SENT, under a Celery id chosen here. Opened after
    # dispatch, a build refused in its first milliseconds could write its terminal state before
    # the insert committed; `update_row` does not retry, so the row then read "queued" forever.
    # And a row that could not be written is a refusal, not a silent `task_queue_id: null`.
    import uuid as _uuid

    from ....workers import jlens_progress

    celery_id = str(_uuid.uuid4())
    task_queue_id = await run_in_threadpool(
        jlens_progress.open_row, jlens_progress.PROBE_DEFINITION_BUILD, probe_id, celery_id,
        None, "probe_monitor",
    )
    if task_queue_id is None:
        raise HTTPException(status_code=503, detail=(
            f"could not record the build of probe {probe_id} in the task queue, so it would be "
            "unpollable; nothing was dispatched. Try again once the database is writable."))
    try:
        task = dispatch_gpu_task(
            build_probe_definition, gpu_request="auto",
            kwargs={
                "probe_id": probe_id,
                "acknowledge_below_rung2": request.acknowledge_below_rung2,
                # Who accepts weak evidence travels in the document: an agent's reason is not the operator's.
                "actor": requested_by_of(http_request),
                "vector_count": request.vector_count,
                "seed": request.seed,
            },
            task_id=celery_id,
        )
    except Exception as exc:
        # Nothing was sent: the row must not wait for a task that will never come.
        await run_in_threadpool(
            jlens_progress.update_row, celery_id, "failed", None,
            f"not dispatched: {type(exc).__name__}: {exc}"[:2000])
        raise
    return {"probe_id": probe_id, "task_id": task.id, "task_queue_id": task_queue_id,
            "status": "queued"}


def definition_response(document: Any) -> Any:
    """The cached definition answered with the bytes `origin/main`'s served model wrote (PR #19 CI fold-in, 2026-12-28).

    On main the route's served model was `Any` (from `-> Any`), and FastAPI's path for a served model writes
    `TypeAdapter(Any).dump_json(value)` into a `Response` of `application/json` (`fastapi.routing`, `use_dump_json`).
    069 FTASKS 8.3 dropped the served model (`response_model=None`) so the documented `oneOf` stands alone; the
    default path then is `jsonable_encoder` and `json.dumps`, which spell some floats differently (`1e-05` where main
    wrote `0.00001`, a barrier head's `norm_eps`). Writing the same call here keeps every byte, which is what
    `test_answers_documented_only.EXCEPTIONS` claims for this route and its bytes test proves."""
    from fastapi import Response
    from pydantic import TypeAdapter

    return Response(content=TypeAdapter(Any).dump_json(document), media_type="application/json")


@router.get("/probes/{probe_id}/definition", response_model=None,  # no served model: the documented union stands alone
            responses={200: {"description": "The cached mistudio.probe-definition/v1 (linear) or /v2 (every other architecture) document, unchanged", "content": {"application/json": {"schema": PA.PROBE_DEFINITION_ANSWER}}}})
async def get_definition(probe_id: str, db: AsyncSession = Depends(get_db)) -> Any:
    """The cached definition as JSON, or 409 with what to do about it."""
    probe = (
        await db.execute(select(ProbeMonitor).where(ProbeMonitor.id == probe_id))
    ).scalar_one_or_none()
    if probe is None:
        raise HTTPException(status_code=404, detail=f"Probe {probe_id} not found")
    layer_meaning.refuse_probe(probe)
    if not probe.definition_path:
        invalidated = (probe.definition_build or {}).get("invalidated")
        detail = (
            f"probe {probe_id} has no built definition"
            + (
                # Feature 039 (FR-16): the machine `cause` beside the human reason, so an agent can
                # tell a re-cut (`decision`) from a rung change or a build race without parsing prose.
                f"; the previous one was invalidated ({invalidated.get('reason')}; cause: "
                f"{invalidated.get('cause') or 'not recorded'}) because what it stated changed — "
                f"build again"
                if invalidated
                else "; POST to this path to build one"
            )
        )
        raise HTTPException(status_code=409, detail=detail)
    import json

    path = settings.resolve_data_path(probe.definition_path)
    if not path.exists():
        raise HTTPException(
            status_code=409,
            detail=(
                f"probe {probe_id} records a definition at {probe.definition_path} and the file is "
                f"gone; build again"
            ),
        )
    return definition_response(json.loads(path.read_text()))


@router.get("/probes/{probe_id}/export")
async def export_definition(probe_id: str, db: AsyncSession = Depends(get_db)) -> Any:
    """Download it as `<slug>.probe.json` (033 FR-7)."""
    from fastapi.responses import FileResponse

    probe = (
        await db.execute(select(ProbeMonitor).where(ProbeMonitor.id == probe_id))
    ).scalar_one_or_none()
    if probe is None:
        raise HTTPException(status_code=404, detail=f"Probe {probe_id} not found")
    layer_meaning.refuse_probe(probe)
    if not probe.definition_path:
        raise HTTPException(
            status_code=409,
            detail=f"probe {probe_id} has no built definition; POST /probes/{probe_id}/definition",
        )
    path = settings.resolve_data_path(probe.definition_path)
    if not path.exists():
        raise HTTPException(status_code=409, detail="the definition file is gone; build again")
    from ....services import probe_definition_files as files_service

    files = await run_in_threadpool(files_service.definition_files, probe)
    if files is not None and files.is_v2:
        # I69-D4: a v2 export is one zip (document + weights file), written to a temporary file and streamed from
        # disk, with both SHA-256 values in headers; deleted once sent.
        from starlette.background import BackgroundTask

        try:
            packed = await run_in_threadpool(files_service.export_zip, probe)
        except files_service.DefinitionFileRefused as refused:
            raise HTTPException(status_code=refused.status, detail=refused.detail()) from refused
        return FileResponse(
            str(packed["path"]),
            media_type="application/zip",
            filename=packed["filename"],
            headers={
                "X-Definition-SHA256": packed["definition_sha256"],
                "X-Weights-SHA256": packed["weights_sha256"],
                # 070: a steerable barrier's zip carries a third member, the steer-parity sidecar.
                **({"X-Steer-Parity-SHA256": packed["parity_sha256"]} if packed.get("parity_sha256") else {}),
            },
            background=BackgroundTask(packed["path"].unlink, missing_ok=True),
        )
    return FileResponse(
        str(path),
        media_type="application/json",
        filename=f"{probe_id}.probe.json",
    )


@router.get("/probes/{probe_id}/definition/weights",
            responses={200: {"description": "The v2 definition's weights file (safetensors), streamed from disk",
                             "content": {"application/octet-stream": {}}}})
async def get_definition_weights(probe_id: str, db: AsyncSession = Depends(get_db)) -> Any:
    """The built v2 definition's weights file, checked against the document's SHA-256 before a byte is sent
    (069 FR-069.12). 404 `definition_weights_absent` for a v1 or unbuilt definition; 409
    `definition_weights_mismatch` when the file on disk is not the one the document states."""
    from fastapi.responses import FileResponse

    from ....services import probe_definition_files as files_service

    probe = (
        await db.execute(select(ProbeMonitor).where(ProbeMonitor.id == probe_id))
    ).scalar_one_or_none()
    if probe is None:
        raise HTTPException(status_code=404, detail=f"Probe {probe_id} not found")
    layer_meaning.refuse_probe(probe)
    try:
        files = await run_in_threadpool(files_service.verified_weights, probe)
    except files_service.DefinitionFileRefused as refused:
        raise HTTPException(status_code=refused.status, detail=refused.detail()) from refused
    return FileResponse(
        str(files.weights_path),
        media_type="application/octet-stream",
        filename=files.weights_path.name,
        headers={"X-Weights-SHA256": files.weights_ref["sha256"]},
    )


@router.get("/probes/{probe_id}/definition/steer-parity",
            responses={200: {"description": "A steerable barrier definition's steer-parity sidecar (safetensors), "
                                            "streamed from disk", "content": {"application/octet-stream": {}}}})
async def get_definition_steer_parity(probe_id: str, db: AsyncSession = Depends(get_db)) -> Any:
    """The built barrier definition's steer-parity sidecar (070 D070-14), checked with the weights file against the
    document's SHA-256 values before a byte is sent. 404 `definition_weights_absent` when the definition carries no
    `steering` block; 409 `definition_weights_mismatch` when a file on disk is not the one the document states."""
    from fastapi.responses import FileResponse

    from ....services import probe_definition_files as files_service

    probe = (
        await db.execute(select(ProbeMonitor).where(ProbeMonitor.id == probe_id))
    ).scalar_one_or_none()
    if probe is None:
        raise HTTPException(status_code=404, detail=f"Probe {probe_id} not found")
    layer_meaning.refuse_probe(probe)
    try:
        files = await run_in_threadpool(files_service.verified_parity, probe)
    except files_service.DefinitionFileRefused as refused:
        raise HTTPException(status_code=refused.status, detail=refused.detail()) from refused
    return FileResponse(
        str(files.parity_path),
        media_type="application/octet-stream",
        filename=files.parity_path.name,
        headers={"X-Steer-Parity-SHA256": files.parity_ref["sha256"]},
    )


class SendToMiserverRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    #: miServer's import conflict rule: keep both (`rename`) or refuse (`fail`). There is no `replace`.
    on_conflict: Literal["rename", "fail"] = "rename"


class SendWeightsRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    #: miServer's id of the imported probe that waits for its weights (`head_state: awaiting_weights`) or, with
    #: `file: steer_parity`, for its steer-parity sidecar (`steer_parity_state: awaiting_sidecar`).
    miserver_probe_id: str = Field(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_\-]+$")
    #: Which file to send (miServer 056's `next.file`): the weights file, or a steerable barrier's steer-parity sidecar.
    file: Literal["weights", "steer_parity"] = "weights"


async def _built_for_send(probe_id: str, db: AsyncSession):
    """The stored definition (and v2 weights file) of a probe, or the 404/409 `GET /probes/{id}/definition` gives."""
    from ....services import miserver_probe_send as send

    probe = (
        await db.execute(select(ProbeMonitor).where(ProbeMonitor.id == probe_id))
    ).scalar_one_or_none()
    if probe is None:
        raise HTTPException(status_code=404, detail=f"Probe {probe_id} not found")
    layer_meaning.refuse_probe(probe)
    if not probe.definition_path:
        raise HTTPException(
            status_code=409,
            detail=f"probe {probe_id} has no built definition; POST /probes/{probe_id}/definition",
        )
    try:
        return await run_in_threadpool(send.read_built, settings.resolve_data_path(probe.definition_path))
    except send.DefinitionNotBuilt as exc:
        raise HTTPException(status_code=409, detail=f"probe {probe_id}: {exc}") from exc


def _send_refusal(exc: Exception, probe_id: str) -> HTTPException:
    """miServer's own refusal verbatim (its status, code, message and details), or the send's own failure."""
    from ....services import miserver_probe_send as send

    if isinstance(exc, send.NotConfigured):
        return HTTPException(status_code=503, detail={"code": "miserver_not_configured", "message": str(exc)})
    if isinstance(exc, send.WeightsAbsent):
        return HTTPException(status_code=404, detail={"code": "definition_weights_absent", "message": str(exc)})
    # What miServer held when the send stopped, from its LAST answer (070 follow-up: a refused steer-parity sidecar
    # comes after a weights file miServer took, so the import's `awaiting_weights` would misstate it).
    held = {k: v for k, v in (getattr(exc, "held", None) or {}).items() if v is not None}
    if isinstance(exc, send.MiserverSendFailed):
        return HTTPException(status_code=502, detail={
            "code": "miserver_send_failed", "message": str(exc), "step": exc.step, "bytes_sent": exc.bytes_sent,
            **held})
    err = exc.error
    passed = err.get("http_status") if err.get("http_status") in (404, 409, 413, 422, 507) else 502
    return HTTPException(status_code=passed, detail={
        "code": "miserver_refused", "step": exc.step, "miserver_code": err.get("miserver_code"),
        "message": err.get("message"), "details": err.get("details"), **held})


@router.post("/probes/{probe_id}/send-to-miserver", responses={200: {"model": PA.ProbeSendReport}})
async def send_definition_to_miserver(
    probe_id: str,
    request: Optional[SendToMiserverRequest] = Body(None),
    db: AsyncSession = Depends(get_db),
) -> Dict[str, Any]:
    """Import the built definition into miServer by its id (069 FR-069.21, I69-D8): miWorkbench posts the document
    itself and, for a v2 definition miServer answers `awaiting_weights` for, streams the weights file after it (one
    `PUT`, never retried here); then, for a steerable barrier miServer answers `awaiting_sidecar` for (056), its
    steer-parity sidecar (`PUT …/weights?file=steer_parity`, streamed the same way). v1 and v2 alike. miServer's refusals
    pass through with its status and code (`miserver_refused`, its code in `miserver_code`, `step` naming the file:
    `PROBE_HEAD_SIZE_MISMATCH`, `PROBE_HEAD_TOO_LARGE`, `PROBE_HEAD_TENSOR_MISMATCH`, `INSUFFICIENT_STORAGE`, …), with
    what miServer held at that point (`miserver_probe_id`, `head_state`, `steer_parity_state`); a transport failure is
    502 `miserver_send_failed` with `step` and `bytes_sent`. Not gated: an import arms nothing in miServer."""
    from ....services import miserver_probe_send as send

    built = await _built_for_send(probe_id, db)
    on_conflict = (request or SendToMiserverRequest()).on_conflict
    try:
        async with send.make_client() as client:
            result = await send.send(built, client=client, on_conflict=on_conflict)
    except (send.NotConfigured, send.WeightsAbsent, send.MiserverSendFailed, send.MiserverRefused) as exc:
        raise _send_refusal(exc, probe_id) from exc
    return _send_report(probe_id, built, result.miserver_probe_id, import_answer=result.import_answer,
                        head_state=result.head_state, weights=(result.weights_answer, result.bytes_sent,
                                                               result.weights_seconds, result.weights_bytes_per_s),
                        steer_parity_state=result.steer_parity_state,
                        sidecar=(result.steer_parity_answer, result.steer_parity_bytes_sent,
                                 result.steer_parity_seconds, result.steer_parity_bytes_per_s),
                        next_step=result.next)


def _send_report(probe_id: str, built: Any, miserver_probe_id: Optional[str], *, import_answer: Optional[dict],
                 head_state: str, weights: tuple, steer_parity_state: Optional[str], sidecar: tuple,
                 next_step: Optional[dict]) -> Dict[str, Any]:
    """`ProbeSendReport`: miServer's answers verbatim, each file's bytes, seconds and rate, the states it holds, and the
    sidecar the definition names (070: so a miServer that never asked for it cannot read as one that took it)."""
    weights_answer, bytes_sent, weights_seconds, weights_rate = weights
    parity_answer, parity_bytes, parity_seconds, parity_rate = sidecar
    ref = built.parity_ref
    return {"probe_id": probe_id, "miserver_probe_id": miserver_probe_id,
            "definition_kind": built.document.get("kind"), "head_state": head_state,
            "bytes_sent": bytes_sent, "import_answer": import_answer, "weights_answer": weights_answer,
            # 069 debt: the weights PUT's measured time and rate (null when no weights were sent).
            "weights_seconds": weights_seconds, "weights_bytes_per_s": weights_rate,
            # 070 follow-up (miServer 056 FR-056.64): the steer-parity sidecar.
            "steer_parity_file": ({"path": ref.get("path"), "sha256": ref.get("sha256"), "bytes": ref.get("bytes")}
                                  if ref else None),
            "steer_parity_state": steer_parity_state, "steer_parity_answer": parity_answer,
            "steer_parity_bytes_sent": parity_bytes, "steer_parity_seconds": parity_seconds,
            "steer_parity_bytes_per_s": parity_rate,
            "next": next_step}


@router.post("/probes/{probe_id}/send-weights-to-miserver", responses={200: {"model": PA.ProbeSendReport}})
async def send_weights_to_miserver(
    probe_id: str,
    request: SendWeightsRequest,
    db: AsyncSession = Depends(get_db),
) -> Dict[str, Any]:
    """Send a v2 definition's weights file again to a miServer probe that waits for it (`head_state:
    awaiting_weights`): one streamed `PUT /api/probes/{miserver_probe_id}/weights`. With `file: steer_parity` (070
    follow-up, miServer 056): a steerable barrier's steer-parity sidecar to a probe at `steer_parity_state:
    awaiting_sidecar`, one streamed `PUT …/weights?file=steer_parity`. A v1 definition has no weights file, and a
    definition with no `steering.parity_file` has no sidecar (404 `definition_weights_absent`, nothing sent). Refusals
    as `send-to-miserver`."""
    from ....services import miserver_probe_send as send

    built = await _built_for_send(probe_id, db)
    if not built.is_v2:
        raise HTTPException(status_code=404, detail={
            "code": "definition_weights_absent",
            "message": f"probe {probe_id}'s definition is {built.document.get('kind')}: it has no weights file"})
    if request.file == send.STEER_PARITY_FILE and built.parity_path is None:
        raise HTTPException(status_code=404, detail={
            "code": "definition_weights_absent",
            "message": f"probe {probe_id}'s definition names no steer-parity file (`steering.parity_file`): only a "
                       "steerable barrier definition carries one"})
    try:
        async with send.make_client() as client:
            if request.file == send.STEER_PARITY_FILE:
                sent = await send.send_steer_parity(built.parity_path, request.miserver_probe_id, client=client,
                                                    held={"miserver_probe_id": request.miserver_probe_id})
            else:
                sent = await send.send_weights(built.weights_path, request.miserver_probe_id, client=client,
                                               held={"miserver_probe_id": request.miserver_probe_id})
    except (send.NotConfigured, send.WeightsAbsent, send.MiserverSendFailed, send.MiserverRefused) as exc:
        raise _send_refusal(exc, probe_id) from exc
    is_weights = request.file == send.WEIGHTS_FILE
    measured = (sent.answer, sent.bytes_sent, sent.seconds, sent.bytes_per_s)
    return _send_report(probe_id, built, request.miserver_probe_id, import_answer=None,
                        head_state=sent.answer.get("head_state") or "ready",
                        weights=measured if is_weights else (None, 0, None, None),
                        steer_parity_state=sent.answer.get("steer_parity_state"),
                        sidecar=(None, 0, None, None) if is_weights else measured,
                        next_step=sent.answer.get("next") if isinstance(sent.answer.get("next"), dict) else None)



def _huggingface_rejects(token: str) -> Optional[str]:
    """`None` when HuggingFace accepts the token; a reason to refuse with when it rejects it.

    ⚠ "A TOKEN IS PRESENT" AND "A TOKEN WORKS" ARE DIFFERENT CLAIMS, and this endpoint used to make
    the first while promising the second. It checked `resolve_hf_token` for a truthy value and
    queued the upload, so an expired token produced a 202, a task that created nothing, and a
    failure at the last step — the exact shape the docstring above says it exists to prevent.

    ⚠ FOUND THE HARD WAY DURING 033 ACCEPTANCE: the token stored in this installation's Settings is
    37 characters, starts with `hf_`, and HuggingFace answers `Invalid user token`. Nothing had ever
    said so, because a public dataset download needs no credential and the only paths that would
    have noticed — gated downloads and publishes — had never run. Two datasets recorded as "gated,
    not downloaded" in the project notes were very likely this and not their gates.

    An authentication failure is a refusal. Anything else — a timeout, DNS, a 5xx — is NOT: it does
    not prove the token is bad, and refusing on it would make the publish path fail closed against
    an outage it has no business having an opinion about.
    """
    try:
        from huggingface_hub import HfApi

        HfApi(token=token).whoami()
        return None
    except Exception as exc:  # noqa: BLE001 - classified below, never swallowed silently
        status = getattr(getattr(exc, "response", None), "status_code", None)
        if status in (401, 403) or "Invalid user token" in str(exc):
            logger.warning("HuggingFace rejected the token for a publish request: %s", exc)
            return (
                "HuggingFace rejected this token (it is present but not valid — expired, revoked, "
                "or without write access). Replace it in Settings → API Keys or pass a working one "
                "in the request. Refused here rather than queueing an upload that would fail at "
                "its last step"
            )
        logger.warning(
            "could not verify the HuggingFace token (%s: %s) — proceeding, because this does not "
            "prove the token is bad",
            type(exc).__name__, exc,
        )
        return None

@router.post("/probes/{probe_id}/publish", status_code=202,
             dependencies=[require_consumed_approval("publish_probe_definition")],
             responses=gated_responses(PA.ProbeTaskQueued, status_code=202))
async def publish_definition(
    probe_id: str,
    request: PublishDefinitionRequest,
    db: AsyncSession = Depends(get_db),
) -> Dict[str, Any]:
    """Publish to HuggingFace (033 FR-8). 202.

    ⚠ THE TOKEN IS CHECKED BEFORE ANY WORK IS QUEUED — a 401 here rather than a task that starts,
    uploads nothing and fails at the end. `resolve_hf_token` is the resolver every HuggingFace path
    here shares, so a token stored in Settings works without being repeated in the request.

    ⚠ THAT SENTENCE USED TO READ "the same resolver the SAE upload uses" AND IT WAS FALSE.
    `HuggingFaceSAEService.upload_sae` took a REQUIRED `access_token` straight to `HfApi` and
    resolved nothing, so a stored write token worked for a probe definition and not for an SAE.
    Found while publishing an SAE for 033 acceptance 8.1. It is true now because the upload path
    was changed to match this one — a claim about a neighbour is worth nothing until the neighbour
    is checked.
    """
    from ....services.huggingface_sae_service import resolve_hf_token

    probe = (
        await db.execute(select(ProbeMonitor).where(ProbeMonitor.id == probe_id))
    ).scalar_one_or_none()
    if probe is None:
        raise HTTPException(status_code=404, detail=f"Probe {probe_id} not found")
    layer_meaning.refuse_probe(probe)
    if not probe.definition_path:
        raise HTTPException(
            status_code=409,
            detail=f"probe {probe_id} has no built definition; build it before publishing",
        )
    token = resolve_hf_token(request.token)
    if not token:
        raise HTTPException(
            status_code=401,
            detail=(
                "no HuggingFace token: pass one in the request or store it in Settings → API "
                "Keys. Checked before the upload is queued, so this is a refusal rather than a "
                "task that starts and fails at its last step"
            ),
        )
    rejected = _huggingface_rejects(token)
    if rejected:
        raise HTTPException(status_code=401, detail=rejected)
    from ....workers.probe_monitor_tasks import publish_probe_definition

    task = publish_probe_definition.delay(
        probe_id=probe_id,
        repo_id=request.repo_id,
        private=request.private,
        token=token,
    )
    return {"probe_id": probe_id, "task_id": task.id, "status": "queued"}
