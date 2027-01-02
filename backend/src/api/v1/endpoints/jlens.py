"""
J-space readout endpoints.

Emits the upstream lens wire format verbatim (BR-029, PADR IDL-45) so a
miWorkbench stream and a Neuronpedia stream are interchangeable at the client and
the readout panel is driven by either with no adaptation layer.

The LOGIT lens needs no artifact and is the default (BR-005). Requesting
JACOBIAN_LENS without an artifact is refused at the schema, not silently served
as logit data under a Jacobian label — that would breach rung discipline
(BR-019).
"""

import logging
import os
from pathlib import Path
from typing import Annotated, Any, Dict, List, Literal, Optional, Sequence, Tuple, Union

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response, status
from pydantic import BaseModel, Field, WithJsonSchema, model_validator
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from ....core.config import settings
from ....core.hub_auth import hub_auth_for  # 045 FR-18: the acquire task's Hub policy
from ....core.deps import get_db
from ....schemas.gpu import AUTO, GPU_REQUEST_DESCRIPTION, GpuRequestStr
from ..gpu_request import resolve_gpu_request
from ....services.gpu_dispatch import dispatch_gpu_task, gpu_delay
from ....schemas.jlens import (
    LensDoneMessage,
    LensMetaMessage,
    LensTokenMessage,
    DecomposeRequest,
    GateOverrideFields,
    HandoffExportRequest,
    HandoffSendRequest,
    MiServerProfileRenameRequest,
    MiServerProfileScopeRequest,
    HubDocumentsPublishRequest,
    ProbeRequest,
    ProbeScore,
    ReadoutRequest,
)
from ....services.jlens_artifact_service import (
    ArtifactConflict,
    ArtifactNotValidated,
    JLensArtifactService,
    lens_dir_name,
    with_variant,
)
from ....services.jlens_model_registry import ModelNotAvailable, load_for_readout
from ....core.approval_gate import AGENT_HEADER, EVERY_AGENT, gated_responses, require_consumed_approval  # 045 FR-13: the REST approval gate
from ....services.jlens_gate import PathClass  # 050: the J-Lens gate's path classes (BR-104)
from ....schemas.answer_fields import PendingApprovalAnswer  # 050 P4: an agent's override request answers it
from .mcp_approvals import requested_by_of
from .jlens_gate_deps import gate_of, require_jlens_gate, resolve_sae  # 050 FR-050.8: the gate, first
from ....schemas import jlens_answers as JL  # 046 FTASKS 8.x: documented answers (decorators only)
from ....schemas.answer_fields import history_form  # 046 WT9: stored fields
from ....api.answers_code_sets import code_set  # 050 P4: the override answer's status set

logger = logging.getLogger(__name__)

from ....schemas.jlens_handoff import PublicationRecord  # noqa: E402  (051 FR-051.6)
from ....services.jlens_watchlist import OperationClass as _OP  # noqa: E402  (055 FR-2: the priced operations)
router = APIRouter(prefix="/jlens", tags=["jlens"])

#: The per-prompt character bound, shared by `prompt` and every entry of
#: `prompts`. One bound, one place: they are the same thing to the worker, which
#: runs a forward pass per arm per trial over whichever it is given.
MAX_PROMPT_CHARS = 8000

#: How many layers one intervention may hook. Each is a hook on every forward
#: pass of every arm of every trial; the intervened arm additionally perturbs
#: the output of the hook before it, so this is not merely a cost bound.
MAX_INTERVENED_LAYERS = 64


def _service() -> JLensArtifactService:
    return JLensArtifactService(settings.jlens_artifacts_dir)


def _derived_variant(as_variant: bool, kind: str, repo_id: str, *, upstream_repo: Optional[str] = None) -> Optional[str]:
    """ENH-016 B5, D1: the DERIVED variant for a new lens slot, free among this model's lenses; None for the default."""
    from ....services.jlens_artifact_service import derive_variant, free_variant

    if not as_variant:
        return None
    return free_variant(settings.jlens_artifacts_dir, repo_id, derive_variant(kind, upstream_repo=upstream_repo))


def _lens_key_or_400(repo_id: str, lens_id: Optional[str]) -> str:
    """`_lens_key` for a route: another model's lens id (or a malformed one) is a 400 naming it."""
    try:
        return _lens_key(repo_id, lens_id)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc


def _lens_key(repo_id: str, lens_id: Optional[str]) -> str:
    """ENH-016 B5: the service's lens key for a model and an optional lens id (None/bare slug = the default lens).
    Raises `ForeignLens` (a ValueError) for another model's lens."""
    from ....services.jlens_artifact_service import lens_key_for

    return lens_key_for(repo_id, lens_id)


def _jacobian_transport(loaded: Any, artifact_id: Optional[str] = None, *, use: str):
    """Build a JacobianTransport for `loaded`, WITH its recorded scales and its weights-identity check.

    One helper rather than five construction sites. The scale has to travel
    with the matrices — an unscaled transport reads out ranked results that
    look perfect and probe/intervention magnitudes that are silently wrong by a
    per-layer factor — and five call sites is five chances to forget it.

    THE IDENTITY CHECK IS HERE FOR THE SAME REASON (050 FR-050.21, FR-050.22, FTID 3.8): a lens fitted on other
    weights than the ones loaded refuses `jlens_stale_lens` on every use; a lens that records no identity is used and
    the transport carries `identity_check = "not_checked"` and `warning = "identity_unrecorded"`, which the caller
    copies onto its result. `use` (required, keyword-only) names the caller in the refusal and the log; a test walks
    every call site to keep it passed.
    """
    from ....services import jlens_gate, jlens_identity
    from ....services.jlens_readout_service import JacobianTransport

    service = _service()
    report = _validated_report(loaded, artifact_id)
    # ENH-016 B5: the lens the caller named (a lens id), the model's default when none or the bare slug.
    key = _lens_key(loaded.name, artifact_id)
    ref = service.find(key)
    check = jlens_identity.check_loaded(loaded, ref)
    warning = jlens_gate.refuse_stale(
        check, slug=getattr(ref, "slug", loaded.name), model_id=getattr(loaded, "model_id", None))
    if warning:
        logger.info("J-lens %s for %s uses a lens whose identity is %s", use, loaded.name, check.result)
    jacobians = service.load_for_readout(key, report=report)
    scales = service.layer_scales(ref) if ref is not None else {}
    transport = JacobianTransport(jacobians, scales=scales)
    transport.identity_check = check.result
    transport.identity_warning = warning
    # 054 (R5): which lens made a result, for rows that record their lens binding (`lens_binding`).
    transport.lens_slug = getattr(ref, "slug", None)
    transport.lens_path = getattr(ref, "lens_path", None)
    return transport


class ArtifactSummary(BaseModel):
    """One artifact as it exists ON DISK — presence, not validity.

    `validated` is deliberately absent from this shape: an artifact's validity
    is the outcome of running the suite, not a property of the file, and a
    field here would be read as a verdict the listing never computed.
    """

    slug: str
    directory: str
    lens_file: str
    size_bytes: int
    has_config: bool
    #: ENH-016 B5 (multi-lens slots): the LENS ID, which equals `slug` (the directory name): `<model-slug>` for a
    #: model's default lens, `<model-slug>@<variant>` for another lens of the same model. Every route and tool that
    #: names a lens takes it; a bare model slug means the default lens.
    lens_id: str
    model_slug: str
    #: None for the default lens.
    variant: Optional[str] = None
    is_default: bool
    #: Layers this artifact covers. EMPTY MEANS UNKNOWN, not "none" — an
    #: artifact whose config cannot be read still holds whatever it holds, and
    #: rendering unknown as zero coverage would be a claim the listing did not
    #: check. A partial fit was previously indistinguishable from a full one
    #: here, which is how a 9-of-16-layer lens reached a readout asking for 16.
    layers: List[int] = []
    #: Layers where J is the identity — the lens there IS the logit lens. A
    #: Diff at such a layer is empty by construction, and saying so is the
    #: difference between "no signal" and "the same lens twice".
    degenerate_layers: List[int] = []
    #: Which block the Jacobian was taken TO. With a `penultimate` target a
    #: COMPLETE fit covers 0..N-2, so a client comparing coverage against the
    #: model's layer count would render a full artifact as incomplete.
    target_layer: Optional[str] = None
    #: How many intervention results are recorded beside this lens and still
    #: describe its current weights. A COUNT, not the records: a listing should
    #: not carry every experiment, and zero is a real answer meaning "nothing
    #: has been demonstrated about this lens yet" — not "it does not work".
    intervention_records: int = 0
    #: The lens's gate block (050 FR-050.12, 4.7): `state` none / go / go_at_larger_scale / no_go / stale and the
    #: weights `identity_check`, as every result of this lens is stamped. Present for every lens, "none" included.
    gate: Optional[Dict[str, Any]] = None
    #: ENH-016 056 FR-3: a lens imported from a miForge repair names its parent (`wsp_derived_from.json`: parent lens id
    #: and sha256, patch, provider, verdict, edited layers); null on every other lens.
    derived_from: Optional[Dict[str, Any]] = None


class CheckOutcome(BaseModel):
    check: str
    status: str
    detail: str
    evidence: Dict[str, Any] = {}


class ValidationResponse(BaseModel):
    """The suite's verdict, with every class reported individually.

    `passed` is FAIL-CLOSED: a class that could not run is not a pass. The
    three live checks need a loaded model or a running consumer, so a
    validation performed from here reports them NOT_RUN and `passed` is False
    — which is the honest answer, not a defect.
    """

    slug: str
    passed: bool
    summary: str
    results: List[CheckOutcome]


@router.get(
    "/artifacts",
    response_model=List[ArtifactSummary],
    summary="J-lens artifacts present in the mounted registry",
)
async def list_artifacts(db: AsyncSession = Depends(get_db)) -> List[ArtifactSummary]:
    """List conformant artifact directories.

    Staging directories are excluded — an artifact still being written is not
    an artifact, and the whole point of staging is that it is invisible until
    it commits.
    """
    from starlette.concurrency import run_in_threadpool

    service = _service()
    refs = await run_in_threadpool(service.list_artifacts)
    blocks = {ref.slug: (await gate_block_for(db, ref)).to_dict() for ref in refs}
    # OFF THE EVENT LOOP. Each summary reads config files and, for a lens with intervention records, hashes the whole
    # lens file (~1 GB for an 8B model). Run inline, one listing of a dozen lenses blocked the loop for 55 s+, the
    # liveness probe failed four times and the kubelet restarted the backend mid-sweep (2026-12-25 19:44Z).
    return await run_in_threadpool(_artifact_summaries, service, refs, blocks)


def _artifact_summaries(service: Any, refs: List[Any], blocks: Dict[str, Any]) -> List[ArtifactSummary]:
    """The listing's rows (sync: file reads and lens digests; called in a worker thread)."""
    return [
        ArtifactSummary(
            slug=ref.slug,
            lens_id=ref.lens_id,
            model_slug=ref.model_slug,
            variant=ref.variant,
            is_default=ref.is_default,
            directory=str(ref.directory),
            lens_file=ref.lens_path.name,
            size_bytes=ref.size_bytes,
            has_config=ref.config_path is not None,
            layers=service.fitted_layers(ref),
            degenerate_layers=service.degenerate_layers(ref),
            target_layer=service.target_layer(ref),
            intervention_records=len(service.intervention_results(ref)),
            gate=blocks[ref.slug],
            derived_from=_derived_from(ref),
        )
        for ref in refs
    ]


def _derived_from(ref: Any) -> Optional[Dict[str, Any]]:
    """056 FR-3: the lens's `derived_from`, or None (not a WSP import, or an unreadable record)."""
    from ....services.jlens_wsp_import import read_derived_from

    return read_derived_from(ref)


@router.post(
    "/artifacts/{slug}/validate",
    response_model=ValidationResponse,
    summary="Run the artifact validation suite (BR-030)",
)
def validate_artifact(
    slug: str,
    d_model: int,
    n_layers: int,
    n_vocab: int,
) -> ValidationResponse:
    """Run every check that does not require a loaded model or a live consumer.

    The model's dimensions are REQUIRED parameters rather than looked up,
    because the envelope bound must come from the model the artifact was fitted
    for. Defaulting them would produce a bound derived from nothing, and a
    wrong envelope bound passes on one model while missing a real
    materialisation on another.
    """
    service = _service()
    ref = next((a for a in service.list_artifacts() if a.slug == slug), None)
    if ref is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No conformant J-lens artifact directory named {slug!r}",
        )

    # Same correction as the readout path: the artifact declares which layers it
    # holds. `range(n_layers)` failed every PARTIAL fit with "missing layers
    # [0..23]" — a fit shape the API, the MCP tool and the UI all offer. The
    # envelope bound is derived from the count actually present, so a partial
    # artifact is measured against what it contains rather than a full stack it
    # never claimed to be.
    payload = service._load_payload(ref)  # noqa: SLF001 - same package concern
    present = sorted(int(k) for k in payload) if isinstance(payload, dict) else []

    report = service.validate(
        ref,
        d_model=d_model,
        expected_layers=present or range(n_layers),
        n_vocab=n_vocab,
    )
    return ValidationResponse(
        slug=slug,
        passed=report.passed,
        summary=report.summary(),
        results=[
            CheckOutcome(
                check=r.check.value,
                status=r.status.value,
                detail=r.detail,
                evidence=r.evidence,
            )
            for r in report.results
        ],
    )


class InterventionRecordsResponse(BaseModel):
    """Interventions that were run against this lens, and what they measured.

    Separate from the artifact listing on purpose: the listing answers "what is
    on disk", and a measurement of behaviour is not a property of a file. It is
    also the shape a serving runtime wants — a list of recipes it could apply,
    each with the evidence for applying it.
    """

    slug: str
    lens_sha256: str
    # 046 WT9: each record is read back from the artifact directory, as an earlier release may have written it.
    # Gap G-J (2026-12-19): every record (full or summary) carries its `record_key`.
    records: List[Dict[str, Any]] = history_form()
    # A plain string, not an enum: answers v1 is additive-only, and a new enum constraint reads as breaking.
    view: str = Field("full", description="`full`: each record whole; `summary`: one compact row per record (key, "
                                          "recipe, headline rates, profile eligibility)")
    total: int = Field(0, description="Records of this lens file, before paging")
    offset: int = Field(0, description="The first record returned")


class InterventionRecordRead(BaseModel):
    """One intervention record of a lens, whole, by its `record_key` (gap G-J, 2026-12-19)."""

    record_key: str
    slug: str
    lens_sha256: str
    # 046 WT9: read back from the artifact directory, as an earlier release may have written it.
    record: Dict[str, Any] = history_form()


@router.get(
    "/artifacts/{slug}/interventions",
    response_model=InterventionRecordsResponse,
    summary="Intervention results recorded beside this lens",
)
async def intervention_records(
    slug: str,
    view: Literal["full", "summary"] = Query("full", description="`summary` answers one compact row per record"),
    offset: int = Query(0, ge=0, description="Skip this many records"),
    limit: Optional[int] = Query(None, ge=1, le=1000, description="At most this many records; omit for all"),
) -> InterventionRecordsResponse:
    """Records that describe THIS lens file; others are dropped.

    Each record carries a `steering_recipe` — primitive, direction, layers,
    positions, strength and hook target — beside the rates that justify it. A
    consumer can therefore pick a direction whose intervened rate separated from
    its matched control and apply exactly what was tested, rather than inferring
    a recipe from a score.

    AN EMPTY LIST IS AN ANSWER. It means no intervention has been run against
    this lens yet, which is different from one that was run and moved nothing —
    the latter appears here with overlapping intervals.
    """
    from starlette.concurrency import run_in_threadpool

    service = _service()
    ref = await run_in_threadpool(lambda: next((a for a in service.list_artifacts() if a.slug == slug), None))
    if ref is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No conformant J-lens artifact directory named {slug!r}",
        )
    from ....services import jlens_handoff_builder as hb

    def read() -> InterventionRecordsResponse:
        # Off the event loop: two whole-file digests of the lens (see list_artifacts).
        records = service.intervention_results(ref)
        page = records[offset:] if limit is None else records[offset:offset + limit]
        if view == "summary":
            rows = hb.intervention_summaries(page)
        else:
            rows = [{"record_key": hb.record_key(r), **r} for r in page]
        return InterventionRecordsResponse(
            slug=slug,
            lens_sha256=service._lens_digest(ref.lens_path),  # noqa: SLF001
            records=rows, view=view, total=len(records), offset=offset,
        )

    return await run_in_threadpool(read)


@router.get(
    "/interventions/{record_key}",
    response_model=InterventionRecordRead,
    summary="One intervention record, whole, by its record key (ir_…)",
)
def intervention_record_route(record_key: str) -> InterventionRecordRead:
    """The record `get_jlens_interventions` (summary) and the handoff readiness name by `record_key`, read from the lens
    it describes. Only records of a lens's CURRENT file are found (a refit drops the old ones, as the list does).
    404 `jlens_intervention_record_unknown`."""
    from ....services import jlens_handoff_builder as hb

    service = _service()
    for ref in service.list_artifacts():
        for record in service.intervention_results(ref):
            if hb.record_key(record) == record_key:
                return InterventionRecordRead(record_key=record_key, slug=ref.slug,
                                              lens_sha256=service._lens_digest(ref.lens_path),  # noqa: SLF001
                                              record=record)
    raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail={
        "code": "jlens_intervention_record_unknown",
        "message": f"No intervention record {record_key!r} describes a current lens file (list them with "
                   "get_jlens_interventions).", "record_key": record_key})


class RestoreResponse(BaseModel):
    """What was promoted and what was archived in its place.

    Both recipes travel back, because "restored" without saying WHAT it
    replaced is unverifiable — the caller cannot tell whether the swap did what
    they intended, and this operation exists precisely because the wrong lens
    was serving.
    """

    slug: str
    restored: Dict[str, Any]
    displaced: Dict[str, Any]


@router.post(
    "/artifacts/{slug}/restore-superseded",
    response_model=RestoreResponse,
    summary="Promote the archived artifact back into service",
)
async def restore_superseded(slug: str) -> RestoreResponse:
    """Swap `<slug>.superseded` back into `<slug>`.

    A SWAP, so this is its own undo and nothing is deleted. Call it twice and
    you are back where you started.

    Publishing is last-writer-wins, and "last" means finished last, not best. A
    stale 400-prompt fit that never converged once published over a 1097-prompt
    fit that did; `allow_quality_regression` now refuses that, but an artifact
    already displaced could only be recovered by a shell rename inside the pod
    — no audit trail, no digest check, and a typo away from destroying the
    archive. This is that operation, supported.
    """
    from ....services.jlens_artifact_service import ArtifactNotValidated
    from ....utils.path_containment import PathEscape

    service = _service()
    try:
        outcome = service.restore_superseded(slug)
    except PathEscape as exc:
        # Not a slug: `..`, a separator, or a name whose real path leaves the root.
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)
        ) from exc
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)
        ) from exc
    except ArtifactConflict as exc:
        # 409 FOR THE SAME REASON THE CLAUSE BELOW IS ONE: the request is
        # well-formed and the conflict is with the state on disk. As a bare
        # RuntimeError it matched neither handler and left as an opaque 500 —
        # so the actionable text the refusal was written to deliver ("inspect
        # it and move it aside by hand") never reached the operator retrying
        # the recovery.
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT, detail=str(exc)
        ) from exc
    except ArtifactNotValidated as exc:
        # 409, not 400: the request is well-formed and the CONFLICT is with the
        # state on disk. A 400 would read as "you asked wrongly".
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT, detail=str(exc)
        ) from exc

    logger.info("Restored the archived J-lens artifact for %s", slug)
    return RestoreResponse(**outcome)



class SetDefaultResponse(BaseModel):
    """ENH-016 B5: what `make-default` did. `lens_id` is the default lens id after the swap (the bare model slug);
    `displaced_to` is where the previous default went (the promoted lens's old id), or null when there was none."""

    lens_id: str
    promoted_from: str
    displaced_to: Optional[str] = None
    promoted: Dict[str, Any]
    displaced: Dict[str, Any]


#: Statuses of a `task_queue` row that may still read a lens.
_LIVE_TASK_STATUSES = ("queued", "pending", "running")


async def _busy_lens_tasks(db: AsyncSession, model_slug: str) -> List[str]:
    """Ids of J-lens tasks of the model a lens id names that are queued or running (ENH-016 B5).

    EVERY LENS OF THE MODEL, not only the two being swapped: a task queued with the bare model slug resolves "the
    default" when it runs, so after a swap it would read the other lens. Refusing on the model is the superset that
    covers both directories.
    """
    from ....models.model import Model
    from ....models.task_queue import TaskQueue
    from ....services.jlens_artifact_service import slug_for

    rows = (await db.execute(select(Model).where(Model.repo_id.is_not(None)))).scalars().all()
    model_ids = [r.id for r in rows if slug_for(r.repo_id) == model_slug]
    if not model_ids:
        return []
    live = (await db.execute(
        select(TaskQueue.task_id).where(
            TaskQueue.task_type.like("jlens_%"),
            TaskQueue.entity_id.in_(model_ids),
            TaskQueue.status.in_(_LIVE_TASK_STATUSES),
        )
    )).scalars().all()
    return [t for t in live if t]


async def _part_writers(db: AsyncSession, model_id: str, labels: List[str]) -> Dict[str, str]:
    """Debt 2026-12-15 (O1): `{label: task_id}` for each named part that a QUEUED or RUNNING fit of this model writes
    (`part_label`, which keeps or replaces it) or continues (`resume_from_part`). A merge reading such a part could
    read a lens file mid-replace, or stage a part a step behind the one its continuation is about to keep. A fit
    queued before its row recorded these keys is not seen (a deploy kills in-flight fits, so none outlive it)."""
    from ....models.task_queue import TaskQueue
    from ....workers import jlens_progress

    wanted = set(labels)
    rows = (await db.execute(
        select(TaskQueue.task_id, TaskQueue.retry_params).where(
            TaskQueue.task_type == jlens_progress.FIT,
            TaskQueue.entity_id == model_id,
            TaskQueue.status.in_(_LIVE_TASK_STATUSES),
        )
    )).all()
    out: Dict[str, str] = {}
    for task_id, params in rows:
        params = params or {}
        for key in ("part_label", "resume_from_part"):
            label = params.get(key)
            if task_id and label in wanted and label not in out:
                out[label] = task_id
    return out


@router.post(
    "/artifacts/{lens_id}/make-default",
    response_model=SetDefaultResponse,
    summary="Make this lens its model's default lens (a swap; its own undo)",
)
async def set_default_jlens(lens_id: str, db: AsyncSession = Depends(get_db)) -> SetDefaultResponse:
    """Swap `<model-slug>@<variant>` with `<model-slug>` (ENH-016 B5, plan item 4).

    A three-way rename, like `restore-superseded`: nothing is deleted, the previous default takes the promoted lens's
    id, and calling it again with the same id swaps them back. Each lens directory carries its own verdict, gate,
    band report, interventions and replication reports, so they move with their lens.

    REFUSED (409 `jlens_lens_in_use`) while a J-lens task of the model is queued or running: a worker reading
    "the default" mid-swap would read the other lens. 404 when there is no such lens, 400 for a default lens id or
    a malformed one, 409 for a lens with no matching verdict or leftover swap debris.
    """
    from starlette.concurrency import run_in_threadpool

    from ....services import jlens_gate
    from ....services.jlens_artifact_service import split_lens_id
    from ....utils.path_containment import PathEscape

    try:
        model_slug, variant = split_lens_id(lens_id)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    if variant is None:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST,
                            detail=f"{lens_id!r} is already a default lens id; name a <model-slug>@<variant> lens")
    busy = await _busy_lens_tasks(db, model_slug)
    if busy:
        raise jlens_gate.JLensRefusal(
            409, "jlens_lens_in_use",
            f"{len(busy)} J-lens task(s) of this model are queued or running; a lens cannot change slot while a task "
            "may read it. Wait for them or cancel them, then retry.",
            {"lens_id": lens_id, "task_ids": busy}).to_http()
    try:
        outcome = await run_in_threadpool(_service().set_default, lens_id)
    except PathEscape as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except (ArtifactConflict, ArtifactNotValidated) as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    _VALIDATION_CACHE.clear()
    return SetDefaultResponse(**outcome)


class CancelResponse(BaseModel):
    task_id: str
    cancelled: bool
    was_running: bool
    detail: str


@router.post(
    "/tasks/{task_id}/cancel",
    response_model=CancelResponse,
    summary="Cancel a running or queued J-space task",
)
async def cancel_task(task_id: str, http_request: Request) -> CancelResponse:
    """Stop a J-space task. Cooperative, because it has to be.

    THE OBVIOUS IMPLEMENTATION DOES NOT WORK HERE, and every other cancel in
    this codebase uses it. `celery_app.control.revoke(terminate=True)` only
    signals a POOL CHILD, and the GPU worker runs `--pool=solo` because CUDA and
    fork do not mix — there is no child to signal. Worse, a solo worker busy in
    a task is not reading the control queue, so the revoke is never delivered:
    it returns cleanly, changes nothing, and the worker does not even appear in
    `inspect()`. Verified on hardware 2026-09-05 against a running gemma-4-12B
    fit, which then needed a SIGKILL on the worker PID.

    So this writes "cancelled" to the row and the task notices at its next
    checkpoint — one prompt for a fit. The revoke below is still issued, for the
    ONE case it does handle: a task that has not started yet never will.
    """
    from ....core.celery_app import celery_app
    from ....core.database import get_sync_db
    from ....models.task_queue import TaskQueue
    from ....services.probe_dataset_lifecycle import cancel_reason_of
    from ....workers import jlens_progress

    reason = cancel_reason_of(http_request)
    with get_sync_db() as db:
        row = db.query(TaskQueue).filter(TaskQueue.task_id == task_id).first()
        if row is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"No task_queue row for task {task_id!r}",
            )
        prior = row.status
        group_params = row.retry_params

    if prior in ("completed", "failed", "cancelled"):
        return CancelResponse(
            task_id=task_id,
            cancelled=False,
            was_running=False,
            detail=f"Task is already {prior}; nothing to cancel.",
        )

    # Stops a task that has NOT started. Harmless and useless for one that has,
    # which is exactly why it is not the whole implementation.
    try:
        celery_app.control.revoke(task_id)
    except Exception:  # noqa: BLE001 - the row is the channel that matters
        logger.warning("revoke() failed for %s; the row still carries the request", task_id)

    ok = jlens_progress.request_cancel(task_id, reason=reason)
    # A GROUPED FIT'S PARENT CANCELS EVERY GROUP (D-053-A): each stops at its next prompt and keeps its checkpoint.
    from ....services.jlens_fit_groups import group_task_ids

    for group_id in group_task_ids(group_params):
        try:
            celery_app.control.revoke(group_id)
        except Exception:  # noqa: BLE001
            logger.warning("revoke() failed for group %s", group_id)
        jlens_progress.request_cancel(group_id, reason=reason)
    return CancelResponse(
        task_id=task_id,
        cancelled=ok,
        was_running=(prior == "running"),
        detail=(
            "Cancellation requested. A running fit stops at its next prompt "
            "boundary, which is minutes on a large model."
            if prior == "running"
            else "Task had not started; it will not run."
        ),
    )


class FitRequest(BaseModel):
    """Start a fit. The corpus is named or supplied, never chosen server-side.

    The corpus is part of the recipe (BR-007), so it is the caller's choice and
    is recorded in `config.yaml`. A server-chosen DEFAULT corpus would produce
    artifacts whose provenance says nothing — which is why there is no default
    here and exactly one of `prompts` or `dataset_id` is required.

    NAMING A DATASET IS BETTER PROVENANCE THAN INLINING ITS TEXT, not worse.
    `dataset_id + n_prompts + max_chars + sample_seed` re-derives the exact
    corpus; 1200 opaque strings in a request body cannot be re-derived from the
    artifact at all. It is also the only way to reach a reference-sized corpus
    over MCP or HTTP: 1200 documents at the reference's 2000-char cap is 2.2 MB
    and the body cap is 1024 KB, so the inline path 413s on the recipe it is
    meant to reproduce.
    """

    model_id: str
    #: Supply the corpus inline, OR name a registered dataset, OR a miDataworks version below. At most one.
    prompts: Optional[List[str]] = None
    #: A registered miWorkbench dataset to sample the fitting corpus from.
    dataset_id: Optional[str] = None
    #: 052 FR-052.7: the dataset's split and column. Needed when the dataset has several splits or no `text` column;
    #: the plain path used to take the first of each silently. Recorded in the recipe.
    split: Optional[str] = Field(None, min_length=1, max_length=255)
    column: Optional[str] = Field(None, min_length=1, max_length=255)
    #: 052 FR-052.1: a published, non-sensitive miDataworks `fit_corpus` version, read whole at its publish commit
    #: (its J-Lens mark supplies n, band and seed; fewer prompts is a recorded subsample). Needs miDataworks.
    dataset_version: Optional["DatasetVersionSource"] = None
    #: How many documents to draw from `dataset_id` or the default corpus. 1000 is the paper's default.
    n_prompts: int = Field(1000, ge=100, le=20000)
    #: A TRANSPORT cap in characters, not the length control (ENH-016 B4): the fitter truncates every prompt to
    #: `max_seq_len` TOKENS, as the reference does. 2000 is the reference recipe's `max_chars`, comfortably above
    #: 128 tokens of English, so the token cap is what decides what the model reads.
    max_chars: int = Field(2000, ge=50, le=8000)
    #: Documents shorter than this are skipped, as the reference's WikiText loader skips records under 600
    #: characters: a near-empty prompt keeps few positions after the first 16 are excluded. `records` only: with
    #: `corpus_construction` chunks (the default) it does not apply, and a value other than 600 is refused.
    min_chars: int = Field(600, ge=0, le=8000)
    #: The DEFAULT CORPUS (ENH-016 B4): when neither `prompts` nor `dataset_id` is given, the worker streams
    #: WikiText-103 (Salesforce/wikitext, wikitext-103-raw-v1, train) and builds `n_prompts` prompts from it the way
    #: `corpus_construction` says, after `corpus_offset` of them. Recorded in the recipe by name.
    corpus_offset: Optional[int] = Field(None, ge=0)
    #: HOW THE DEFAULT CORPUS OR `dataset_id` IS TURNED INTO PROMPTS (the standard recipe). `chunks` (default): the
    #: rows' stripped texts from the start (blank rows and `=` headers skipped), joined by a space and cut into
    #: consecutive `max_chars`-character chunks that cross record boundaries; the leftover is one more prompt if it
    #: has >= 200 characters; `min_chars` and `sample_seed` do not apply and `corpus_offset` counts chunks.
    #: `records`: one prompt per row of at least `min_chars` characters (the default corpus's first rows; a dataset's
    #: seeded stride). Inline `prompts` and a `dataset_version` are fitted as given. A continuation must use its
    #: part's construction.
    corpus_construction: Literal["chunks", "records"] = "chunks"
    #: ENH-016 B4: leading positions excluded from source and target (the reference's 16); the last is always
    #: excluded. A prompt that keeps no position is skipped and not counted.
    skip_first_positions: int = Field(16, ge=0, le=4096)
    #: ENH-016 B4: tokens each prompt is truncated to (the reference's and the paper's 128).
    max_seq_len: int = Field(128, ge=2, le=32768)
    #: The standard recipe's stop rule, `window_mean` (default): after each prompt the running mean's change (max over
    #: layers, relative to the previous mean) is recorded, and the fit stops once 100 prompts are counted and the
    #: MEAN of the last `stop_window` (10) changes is under `convergence_delta` (0.002). Alternatives: `running_mean`
    #: (one change over `stop_window` prompts under the threshold) and `fixed_count` (fit `max_prompts` or the whole
    #: corpus). An automatic layer-group fit runs `fixed_count`, so its merge equals a one-pass fit.
    stop_rule: Literal["window_mean", "running_mean", "fixed_count"] = "window_mean"
    stop_window: int = Field(10, ge=1, le=10000)
    #: Cap on the prompts THIS run counts. None: the whole corpus.
    max_prompts: Optional[int] = Field(None, ge=1, le=100000)
    #: Recorded in the recipe so the sample is reproducible.
    sample_seed: int = 0
    layers: Optional[List[int]] = None
    #: FULL BACKWARD IS THE STANDARD RECIPE (D4); frozen Q/K is an ABLATION.
    #: Defaulting this to True made the ablation the only thing an API or
    #: MCP caller could get without naming the flag, and the recipe written
    #: beside the artifact then honestly recorded `frozen_qk` — an aligned
    #: request producing an unaligned lens, with the provenance telling the
    #: truth about it and nobody reading.
    freeze_qk: bool = False
    corpus_name: str = "unspecified"
    #: Fixture for the SEMANTIC validation class: {prompt, expected_intermediate,
    #: layer?, top_k?}. Optional, and its absence FAILS CLOSED — the artifact is
    #: fitted and then discarded unpublished, because publishing on a check that
    #: never ran is the failure this suite exists to prevent. The intermediate
    #: must not appear in the prompt: a token already present is recovered by an
    #: artifact encoding nothing at all.
    semantic_probe: Optional[Dict[str, Any]] = None
    #: Publish even though the existing artifact covers layers this fit does
    #: not. Off by default: a refit is not automatically an upgrade, and a
    #: 16-layer lens was destroyed by a 9-layer one with no warning at all.
    allow_coverage_loss: bool = False
    #: Publish even when this fit is WEAKER evidence than the artifact it
    #: replaces — fewer prompts, or not converged where the incumbent was.
    #: Default False because publishing is otherwise last-writer-wins, and a
    #: stale job that finishes last is still last.
    allow_quality_regression: bool = False
    #: ENH-016 B4: the RUNNING-MEAN threshold (the reference recipe's `stop_at_delta`, default 0.002):
    #: the MEAN over fitted source layers of ||mean_n - mean_{n-1}|| / ||mean_n|| (the reference's mean_rel_change),
    #: averaged over the last W prompts by window_mean. Split-half agreement is recorded beside it as a
    #: diagnostic and no longer stops the fit.
    #:
    #: EXPOSED BECAUSE BUYING CONVERGENCE WITH GPU HOURS IS NOT THE ONLY
    #: OPTION. Both 400-prompt fits reported converged=false at the built-in
    #: 1e-3, and the only lever was more corpus. A caller who wants a looser
    #: criterion should be able to ask for one and have it RECORDED, rather
    #: than have the artifact silently describe a threshold it was not fitted
    #: against.
    #:
    #: None keeps the fitter's own default. Bounded below at 0 because a
    #: non-positive delta can never be met and would fit the entire corpus
    #: while reporting "not converged" — indistinguishable from a genuine
    #: failure to settle.
    convergence_delta: Optional[float] = Field(None, gt=0)
    #: Freeze normalisation statistics as well. Off by default: freezing makes
    #: the map exactly affine, which is convenient and is NOT what the paper
    #: computes — its J is a local linearisation whose departure is reported.
    freeze_norms: bool = False
    #: Which block's output the Jacobian runs TO. Penultimate by default per
    #: BRD A.2: the last block is specialised for next-token calibration and
    #: adds noise. Layers ABOVE the target are refused — their gradient to it is
    #: zero by causality and a zero lens reads out as confident uniform noise.
    target_layer: Literal["final", "penultimate"] = "final"
    #: WHICH GPU. A fit used to take `"cuda"`, the current device — index 0,
    #: which on this node is the 12 GB card whatever else was free.
    gpu: GpuRequestStr = Field(AUTO, description=GPU_REQUEST_DESCRIPTION)
    #: ENH-016 053 (operator, 2026-12-10): keep this fit as a LAYER-GROUP PART under this label instead of publishing
    #: it. Fit each group of `layers` with its own label, the same corpus and recipe, then merge the parts
    #: (`POST /jlens/parts/merge`). A model whose full-layer fit does not fit one card is fitted this way.
    part_label: Optional[str] = Field(None, pattern=r"^[a-z0-9][a-z0-9._-]{0,63}$")
    #: Overwrite a part already kept under `part_label`. Off by default: a part is completed GPU work.
    replace_part: bool = False
    #: ENH-016 B4 Part B: CONTINUE this kept part from its saved fit state with new prompts (none it already
    #: consumed). The recipe and weights must match the state's, or the fit is refused naming the field. With the
    #: default corpus and no `corpus_offset`, the draw starts after the records the part already consumed.
    resume_from_part: Optional[str] = Field(None, pattern=r"^[a-z0-9][a-z0-9._-]{0,63}$")
    #: Checkpoint the fit state every N counted prompts, so a killed part fit resumes from there (default 50).
    checkpoint_every: Optional[int] = Field(None, ge=1, le=100000)
    #: 2026-12-15: CONTINUE `resume_from_part` although its saved state was fitted by other fitter source
    #: (`fitter_code`). Every other provenance field is still compared. The continuation then spans two fitter
    #: versions, and the part records both digests in order with the prompts each produced (`fitter_code_chain`).
    #: Off: such a continuation is refused (409 `jlens_fit_state_mismatch`, field `fitter_code`).
    acknowledge_fitter_change: bool = False
    #: ENH-016 B5: keep the result as a NEW lens of the model, `<model-slug>@<variant>`, beside its default lens,
    #: instead of replacing the default. The variant name is DERIVED (D1, operator 2026-12-12; never typed):
    #: `fit-<YYYYMMDD>` for a fit, `merge-<YYYYMMDD>` for a merge, `<hf-owner>` for an acquisition, with `-2`, `-3`...
    #: when taken. The answer names it as `lens_id`.
    as_variant: bool = False
    #: ENH-016 053 (BR-109): MEASURE, DO NOT PUBLISH. The fit runs exactly as asked (same approval, same fitter) and
    #: records its time, card peak and host peak as a `jlens_fit_measurements` row; no artifact, part or staging
    #: directory is written. Read the rows with `GET /jlens/fit-measurements`.
    measure_only: bool = False
    #: ENH-016 053 (I53-D5): the captured-layer count the backward's chunk width is computed for. Give a LAYER-GROUP
    #: fit the one-pass layer count so it runs the one-pass widths and its merge equals the one-pass fit bit for bit.
    #: None: this fit's own layer count.
    chunk_n_inputs: Optional[int] = Field(None, ge=1, le=4096)

    @model_validator(mode="after")
    def _at_most_one_corpus_source(self):
        """Two is an ambiguous recipe. None is the DOCUMENTED default corpus (ENH-016 B4), the reference's
        WikiText-103 draw, which the recipe names in full; it is no longer a silent server choice."""
        named = [k for k in ("prompts", "dataset_id", "dataset_version") if getattr(self, k)]
        if len(named) > 1:
            raise ValueError(
                "supply at most one of `prompts` (inline corpus), "
                "`dataset_id` (name a registered dataset) or `dataset_version` (a miDataworks version); "
                f"{' and '.join(named)} leaves the "
                "recipe ambiguous about which one the artifact was fitted on. "
                "Supply none for the default corpus (WikiText-103, as the reference fits)."
            )
        if (self.split or self.column) and not self.dataset_id:
            raise ValueError("`split` and `column` name a part of `dataset_id`; a version's split is "
                             "`dataset_version.split` and its column is always `text`")
        if self.corpus_construction == "chunks" and not (self.prompts or self.dataset_version) and \
                "min_chars" in self.model_fields_set and self.min_chars != 600:
            raise ValueError(
                "min_chars does not apply to corpus_construction 'chunks' (every chunk is max_chars long; only the "
                "leftover needs 200 characters). Drop min_chars, or pass corpus_construction 'records'.")
        if "corpus_construction" in self.model_fields_set and (self.prompts or self.dataset_version):
            raise ValueError(
                "corpus_construction applies to the default corpus and `dataset_id`; inline `prompts` and a "
                "miDataworks `dataset_version` are fitted as given. Drop corpus_construction or the source.")
        if self.acknowledge_fitter_change and not self.resume_from_part:
            raise ValueError("acknowledge_fitter_change applies to a continuation; pass resume_from_part, or drop it.")
        if self.measure_only and (self.part_label or self.resume_from_part):
            raise ValueError(
                "measure_only writes nothing, so it cannot keep or continue a part; drop part_label and "
                "resume_from_part, or drop measure_only."
            )
        return self

    def effective_construction(self) -> str:
        """The construction recorded for this fit: `as_given` for inline prompts and a miDataworks version."""
        return "as_given" if (self.prompts or self.dataset_version) else self.corpus_construction

    def default_corpus_source(self) -> Optional[Dict[str, Any]]:
        """The worker's corpus draw when the request names none; None when it does."""
        if self.prompts or self.dataset_id or self.dataset_version:
            return None
        from ....services.jlens_fit_corpus import DEFAULT_CORPUS_SOURCE

        source = {**DEFAULT_CORPUS_SOURCE, "n_prompts": self.n_prompts, "min_chars": self.min_chars,
                  "offset": self.corpus_offset or 0}
        source["construction"] = self.corpus_construction
        if self.corpus_construction == "chunks":
            source["max_chars"] = self.max_chars
        return source


class DatasetVersionSource(BaseModel):
    """052 FR-052.1: a miDataworks dataset version as a fit's corpus."""

    version_id: str = Field(..., min_length=1, max_length=255, description="The miDataworks version id")
    split: Literal["fit"] = Field("fit", description="Always `fit`: a fitting corpus has exactly that one split")


FitRequest.model_rebuild()


class FitAccepted(BaseModel):
    task_id: str
    model_id: str
    queue: str
    #: ENH-016 B5: the lens id written or read; for a variant slot `<model-slug>@<variant>`.
    lens_id: Optional[str] = None
    #: 052 FR-052.5: what the fit samples, as the recipe records it (`corpus_source` in config.yaml).
    corpus_source: Optional[Dict[str, Any]] = None
    #: ENH-016 053 D-053-A: True when the capacity plan answered `groups` and this ONE call dispatched every layer
    #: group as its own GPU task. `task_id` is then the PARENT's id: its task-queue row carries the groups' mean
    #: progress, cancelling it cancels every group, and its result is the merged, staged artifact.
    grouped: bool = False
    #: Each group: {index, label (the part it is kept as), layers, task_id}. Empty for a one-pass fit.
    groups: List[Dict[str, Any]] = Field(default_factory=list)


def _pack_dataset_prompts(dataset, rows, split: str, field: str, request: "FitRequest", *, offset: int):
    """`corpus_construction=chunks` over a registered dataset: the packed stream over the split's
    rows in order, after `offset` chunks. Refuses a short draw like the stride path does."""
    from ....services.jlens_fit_corpus import pack_chunks

    prompts = pack_chunks(iter(rows), n_prompts=request.n_prompts, max_chars=request.max_chars, offset=offset,
                          text_field=field)
    if len(prompts) < request.n_prompts:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=(f"Asked for {request.n_prompts} packed chunks of {request.max_chars} characters after {offset} "
                    f"but {dataset.name!r} yielded only {len(prompts)}. Lower n_prompts or max_chars rather than "
                    "fitting on a smaller corpus than the recipe claims."),
        )
    name = f"{dataset.name}-{len(prompts)}packed-{request.max_chars}chars-offset{offset}"
    record = {"kind": "dataset", "dataset_id": str(dataset.id), "repo_id": dataset.hf_repo_id,
              "commit": dataset.revision, "split": split, "column": field, "n": len(prompts),
              "construction": "chunks", "max_chars": request.max_chars, "offset": offset}
    return prompts, name, record


async def _sample_dataset_prompts(db: AsyncSession, request: "FitRequest", *, offset: int = 0):
    """Draw a reproducible fitting corpus from a registered dataset.

    Returns (prompts, corpus_name, record). The name records everything needed to re-derive the sample, which inline
    prompts cannot express; the record is the recipe's `corpus_source` (052 FR-052.5).

    Sampling is a DETERMINISTIC STRIDE from a seeded offset, not `random`:
    the artifact records the seed, so the same request must reproduce the same
    corpus on any machine and after any library upgrade.

    052 FR-052.7: the split and column are NAMED when the dataset has several splits or no `text` column
    (`jlens_dataset_ambiguous`); this took the first split and the first column silently.
    """
    from datasets import load_from_disk

    from ....models.dataset import Dataset
    from ....services.jlens_version_source import pick_split_and_column, sample_prompts

    row = await db.execute(select(Dataset).where(Dataset.id == request.dataset_id))
    dataset = row.scalar_one_or_none()
    if dataset is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No dataset with id {request.dataset_id!r}",
        )
    if not dataset.raw_path or not os.path.isdir(dataset.raw_path):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=(
                f"Dataset {dataset.name!r} has no readable raw_path "
                f"({dataset.raw_path!r}); it cannot be sampled for a fit."
            ),
        )

    try:
        ds = load_from_disk(dataset.raw_path)
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Could not open dataset {dataset.name!r}: {exc}",
        ) from exc
    from ....services.jlens_gate import JLensRefusal

    try:
        rows, split, field = pick_split_and_column(ds, request.split, request.column,
                                                   what=f"Dataset {dataset.name!r}")
    except JLensRefusal as refusal:
        raise refusal.to_http() from None

    total = len(rows)
    stride = max(1, total // max(request.n_prompts, 1))
    if request.corpus_construction == "chunks":
        return _pack_dataset_prompts(dataset, rows, split, field, request, offset=offset)
    prompts = sample_prompts(rows, field, n=request.n_prompts, min_chars=request.min_chars,
                             max_chars=request.max_chars, seed=request.sample_seed)

    # REFUSE A SHORT SAMPLE rather than fit on it. The fitter's own floor is
    # 100, but a caller who asked for 1200 and would silently get 300 has been
    # given a different experiment under the same name.
    if len(prompts) < request.n_prompts:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=(
                f"Asked for {request.n_prompts} prompts of at least "
                f"{request.min_chars} characters but {dataset.name!r} yielded "
                f"only {len(prompts)} at stride {stride} over {total} rows. "
                f"Lower n_prompts or min_chars rather than fitting on a "
                f"smaller corpus than the recipe claims."
            ),
        )

    name = (
        f"{dataset.name}-{len(prompts)}docs"
        f"-{request.max_chars}chars-seed{request.sample_seed}"
    )
    record = {"kind": "dataset", "dataset_id": str(dataset.id), "repo_id": dataset.hf_repo_id,
              "commit": dataset.revision, "split": split, "column": field, "n": len(prompts),
              "min_chars": request.min_chars, "max_chars": request.max_chars, "seed": request.sample_seed}
    return prompts, name, record


async def _sample_version_prompts(db: AsyncSession, request: "FitRequest"):
    """052 FR-052.1 to .5: the version source resolved with every refusal BEFORE any download or dispatch
    (`jlens_version_source.resolve_fit_corpus`), then sampled whole. Returns (prompts, corpus_name, record)."""
    from ....services import midataworks_reader
    from ....services.jlens_version_source import TEXT_COLUMN, corpus_name, resolve_fit_corpus, sample_prompts

    if not midataworks_reader.is_present():
        raise midataworks_reader.MidataworksUnavailable(
            "midataworks_not_connected", 503,
            "miDataworks is not connected to this miWorkbench (MIDATAWORKS_API_URL is not set), so a fit cannot read "
            "a miDataworks version. Fit from a dataset or inline prompts instead.").to_refusal().to_http()
    named = {k: getattr(request, k) for k in ("n_prompts", "min_chars", "max_chars", "sample_seed")
             if k in request.model_fields_set}
    from ....services.jlens_gate import JLensRefusal
    from ....services.jlens_version_source import load_rows

    try:
        corpus = await resolve_fit_corpus(db, request.dataset_version.version_id,
                                          split=request.dataset_version.split, requested=named)
        rows = load_rows(corpus.raw_path, corpus.record["version_id"])
    except JLensRefusal as refusal:
        raise refusal.to_http() from None
    prompts = sample_prompts(rows, TEXT_COLUMN, n=corpus.n, min_chars=corpus.min_chars, max_chars=corpus.max_chars,
                             seed=corpus.seed)
    return prompts, corpus_name(corpus.record, corpus.dataset.name), corpus.record


@router.post(
    "/fit",
    response_model=FitAccepted,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Fit a J-lens artifact for a model",
    dependencies=[require_consumed_approval("fit_jlens_artifact")],
    responses=gated_responses(FitAccepted, status_code=status.HTTP_202_ACCEPTED),
)
async def fit(request: FitRequest, db: AsyncSession = Depends(get_db)) -> FitAccepted:
    """Queue a fit. GPU-bound and long-running, so it never runs inline.

    The prompt floor (Appendix A.2) is enforced by the fitter itself and
    REFUSED rather than warned about: an under-fitted lens is indistinguishable
    from a fitted one by inspection.
    """
    from ....models.model import Model
    from ....workers.jlens_fit_tasks import fit_jlens_artifact

    result = await db.execute(select(Model).where(Model.id == request.model_id))
    model_row = result.scalar_one_or_none()
    if model_row is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No model with id {request.model_id!r}",
        )

    # A CONTINUATION NEEDS A RESUMABLE PART, checked before the GPU runs (ENH-016 B4 Part B).
    resume_summary = None
    if request.resume_from_part:
        from ....services import jlens_gate
        from ....services.jlens_fit_state import STATE_FILE, read_summary
        from ....services.jlens_merge import parts_dir

        if request.part_label and request.part_label != request.resume_from_part:
            raise jlens_gate.JLensRefusal(
                400, "jlens_fit_state_mismatch", "part_label must be omitted or equal resume_from_part",
                {"field": "part_label"}).to_http()
        resume_summary = read_summary(parts_dir(_service(), model_row.repo_id) / request.resume_from_part / STATE_FILE)
        if not resume_summary:
            raise jlens_gate.JLensRefusal(
                409, "jlens_part_not_resumable",
                f"part {request.resume_from_part!r} has no saved fit state; parts fitted before ENH-016 B4 keep none "
                "and must be refitted from scratch", {"field": "resume_from_part"}).to_http()
        saved_construction = (resume_summary.get("provenance") or {}).get("corpus_construction") or "records"
        # A CONTINUATION INHERITS ITS PART'S RECIPE where the caller left a field unset: the defaults changed
        # (chunks, window_mean/10), and a part drawn as records, an automatic group part (fixed_count) or a part
        # fitted before the change (running_mean/1) would otherwise be refused by the worker after the GPU started.
        if "corpus_construction" not in request.model_fields_set and saved_construction in ("chunks", "records") \
                and request.effective_construction() != "as_given":
            request.corpus_construction = saved_construction
        saved_recipe = resume_summary.get("recipe") or {}
        for key in ("stop_rule", "stop_window"):
            saved = saved_recipe.get(key)
            if saved is None:
                continue
            if key in request.model_fields_set and getattr(request, key) != saved:
                raise jlens_gate.JLensRefusal(
                    409, "jlens_fit_state_mismatch",
                    f"{key} {getattr(request, key)!r} differs from the part's {saved!r}; a continuation under a "
                    "different stop rule is a different lens", {"field": key, "saved": saved}).to_http()
            setattr(request, key, saved)
        if request.effective_construction() != "as_given" and saved_construction != "as_given" and \
                saved_construction != request.effective_construction():
            raise jlens_gate.JLensRefusal(
                409, "jlens_fit_state_mismatch",
                f"corpus_construction {request.corpus_construction!r} differs from the part's {saved_construction!r}; "
                "a continuation must draw its corpus the way the part did",
                {"field": "corpus_construction", "saved": saved_construction}).to_http()
        # THE FITTER'S OWN SOURCE, checked before the GPU runs (2026-12-15): refused unless acknowledged, and the
        # refusal names the flag that admits it.
        from ....services.jlens_fit_state import fitter_code_digest

        saved_code = (resume_summary.get("provenance") or {}).get("fitter_code")
        if saved_code and saved_code != fitter_code_digest() and not request.acknowledge_fitter_change:
            from ....services import jlens_next

            raise jlens_gate.JLensRefusal(
                409, "jlens_fit_state_mismatch",
                f"part {request.resume_from_part!r} was fitted by other fitter source (fitter_code {saved_code[:12]}…, "
                f"this build {fitter_code_digest()[:12]}…); pass acknowledge_fitter_change=true to continue it anyway: "
                "the continuation spans two fitter versions and the part records both digests (fitter_code_chain)",
                {"field": "fitter_code", "saved": saved_code, "requested": fitter_code_digest()},
                next=[jlens_next.next_continue_across_fitter_change(request.model_id, request.resume_from_part)],
            ).to_http()
        if resume_summary.get("recipe", {}).get("layers") is not None and request.layers is not None and \
                sorted(request.layers) != resume_summary["recipe"]["layers"]:
            raise jlens_gate.JLensRefusal(
                409, "jlens_fit_state_mismatch", "layers differ from the part's saved state",
                {"field": "layers", "saved": resume_summary["recipe"]["layers"]}).to_http()

    # A KEPT PART IS REFUSED BEFORE THE GPU RUNS, not after hours of it (review 2026-12-11).
    if request.part_label and not request.replace_part and not request.resume_from_part:
        from ....services import jlens_gate
        from ....services.jlens_merge import refuse_existing_part

        try:
            refuse_existing_part(_service(), model_row.repo_id, request.part_label)
        except ArtifactConflict as exc:
            raise jlens_gate.JLensRefusal(409, "jlens_part_exists", str(exc), {"field": "replace_part"}).to_http()

    # BEFORE THE CORPUS IS SAMPLED. An unknown card is a 400 naming the cards
    # that exist, and sampling a dataset first would make that answer wait on
    # a `load_from_disk` it did not need. "all" is a 400 too: a fit runs on ONE
    # card (see `fit_jlens_artifact`), and a 202 would queue a job that can only
    # be refused when the worker places it.
    gpu_request = resolve_gpu_request(request.gpu, can_split=False)
    # ENH-016 B5 (D1): a derived variant name, chosen here so the route and the worker agree on it. A part fit is
    # never published, so it takes no slot.
    variant = None if request.part_label else _derived_variant(request.as_variant, "fit", model_row.repo_id)

    prompts = request.prompts or []
    corpus_name = request.corpus_name
    corpus_source = request.default_corpus_source()
    if corpus_source is not None and resume_summary and request.corpus_offset is None:
        # NEW RECORDS, not the ones already consumed: the default stream continues where the part stopped.
        corpus_source["offset"] = int(resume_summary.get("prompts_consumed") or 0)
    corpus_record = {"kind": "prompts", "n": len(prompts)} if prompts else (
        {"kind": "hf", **corpus_source} if corpus_source is not None else None)
    if request.dataset_id and request.corpus_construction == "chunks":
        # A packed dataset draw continues after the chunks the part consumed, like the default stream.
        offset = request.corpus_offset if request.corpus_offset is not None else (
            int(resume_summary.get("prompts_consumed") or 0) if resume_summary else 0)
        prompts, resolved_name, corpus_record = await _sample_dataset_prompts(db, request, offset=offset)
        if corpus_name in (None, "", "unspecified"):
            corpus_name = resolved_name
    elif request.dataset_id or request.dataset_version:
        sampler = _sample_dataset_prompts if request.dataset_id else _sample_version_prompts
        prompts, resolved_name, corpus_record = await sampler(db, request)
        # Only fill a corpus name the caller did not give. Overwriting theirs
        # would put a name in the recipe they never chose.
        if corpus_name in (None, "", "unspecified"):
            corpus_name = resolved_name

    # THE CAPACITY PLAN, BEFORE DISPATCH (053 FR-3). A fit whose card peak no detected card holds, or whose
    # accumulators the host cannot hold, is refused here with the figures instead of dying hours in. When smaller
    # layer groups would fit, the refusal carries the group plan (fit each group with a part_label, then merge).
    # `unknown` (no card visible here, or the model's dimensions unrecorded) is not refused: the worker places it.
    fit_layers = request.layers if request.layers is not None else (
        resume_summary.get("recipe", {}).get("layers") if resume_summary else None)
    plan = await _fit_plan(model_row, layers=fit_layers, target_layer=request.target_layer,
                           max_seq_len=request.max_seq_len, gpu_request=gpu_request)
    # AUTOMATIC GROUPS (D-053-A, operator 2026-12-14): a grouped plan is no longer refused. ONE call dispatches every
    # group as its own GPU task, each kept as a part with the chunk width pinned to the one-pass layer count, and the
    # last group to finish merges them under an exclusive claim. A caller fitting in steps (part_label,
    # resume_from_part) or measuring (measure_only) is refused with the manual plan as before.
    automatic = plan.mode == "groups" and not (request.part_label or request.resume_from_part or request.measure_only)
    if automatic:
        return await _dispatch_groups(request, model_row, plan, prompts=prompts, corpus_name=corpus_name,
                                      corpus_source=corpus_source, corpus_record=corpus_record,
                                      gpu_request=gpu_request)
    if plan.mode in ("does_not_fit", "groups"):
        from ....services import jlens_gate
        from ....services.jlens_fit_plan import REFUSAL_CODE

        from ....services.jlens_next import _call

        next_calls = (
            [_call("fit_jlens_artifact", {"model_id": request.model_id, "layers": group, "part_label": f"g{i:02d}",
                                          "chunk_n_inputs": len(plan.layers), "stop_rule": "fixed_count"},
                   f"Layer group {i + 1} of {len(plan.groups)}, kept as a part; the same corpus and recipe for every "
                   "group, chunk_n_inputs pinned to the one-pass count and stop_rule fixed_count, so the merge equals a "
                   "one-pass fit.")
             for i, group in enumerate(plan.groups)]
            + [_call("merge_jlens_parts", {"model_id": request.model_id},
                     "Merge the group parts on the CPU, then publish the merged lens with revalidate_jlens_artifact.")]
            if plan.mode == "groups"
            else [_call("get_gpu_status", {}, "See what holds each card's memory now; free it, then quote again.")]
        )
        raise jlens_gate.JLensRefusal(409, REFUSAL_CODE, plan.reason, {"plan": plan.to_dict()},
                                      next=next_calls).to_http()

    from ....workers import jlens_progress

    task = gpu_delay(fit_jlens_artifact)(
        model_id=request.model_id,
        prompts=prompts,
        # A continuation fits the part's own layers unless the caller names them (a mismatch was refused above).
        layers=request.layers if request.layers is not None or not resume_summary
        else resume_summary.get("recipe", {}).get("layers"),
        freeze_qk=request.freeze_qk,
        corpus_name=corpus_name,
        semantic_probe=request.semantic_probe,
        allow_coverage_loss=request.allow_coverage_loss,
        allow_quality_regression=request.allow_quality_regression,
        freeze_norms=request.freeze_norms,
        target_layer=request.target_layer,
        convergence_delta=request.convergence_delta,
        gpu_request=gpu_request,
        part_label=request.part_label,
        replace_part=request.replace_part,
        skip_first_positions=request.skip_first_positions,
        max_seq_len=request.max_seq_len,
        stop_rule=request.stop_rule,
        stop_window=request.stop_window,
        max_prompts=request.max_prompts,
        corpus_source=corpus_source,
        resume_from_part=request.resume_from_part,
        checkpoint_every=request.checkpoint_every,
        acknowledge_fitter_change=request.acknowledge_fitter_change,
        variant=variant,
        corpus_record=corpus_record,
        corpus_construction=request.effective_construction(),
        measure_only=request.measure_only,
        chunk_n_inputs=request.chunk_n_inputs,
        quoted=_quoted_figures(plan, request, model_row),
    )
    # VISIBLE WHILE IT RUNS. A 45-minute fit used to burn the GPU with nothing
    # in the product saying so — the panel's fit card only knew about a fit the
    # same browser tab had started. The resolved GPU request rides in
    # `retry_params`, so a re-run lands on the card this one was asked for.
    # Debt 2026-12-15 (O1): the part this fit writes and the part it continues ride in the row, so a merge can refuse
    # a part a queued or running fit is writing (`_part_writers`).
    jlens_progress.open_row(
        jlens_progress.FIT, request.model_id, task.id,
        retry_params={"gpu": gpu_request, **{k: v for k, v in (("part_label", request.part_label), ("resume_from_part", request.resume_from_part)) if v}},
    )
    return FitAccepted(task_id=task.id, model_id=request.model_id, queue="extraction",
                       lens_id=None if request.part_label else lens_dir_name(with_variant(model_row.repo_id, variant)),
                       corpus_source=corpus_record)


async def _dispatch_groups(request: "FitRequest", model_row, plan, *, prompts, corpus_name, corpus_source,
                           corpus_record, gpu_request) -> FitAccepted:
    """D-053-A: open the PARENT row, then dispatch one `fit_jlens_artifact` per layer group (same task, same
    `gpu_job` placement), each kept as the part `auto-<id>-gNN` with `chunk_n_inputs` pinned to the one-pass layer
    count, so the last finisher's merge equals a one-pass fit bit for bit."""
    from ....services import jlens_fit_groups
    from ....workers import jlens_progress
    from ....workers.jlens_fit_tasks import fit_jlens_artifact

    parent_id = jlens_fit_groups.new_parent_id()
    labels = [jlens_fit_groups.group_label(parent_id, i) for i in range(len(plan.groups))]
    variant = _derived_variant(request.as_variant, "fit", model_row.repo_id)
    jlens_progress.open_row(jlens_progress.FIT, request.model_id, parent_id,
                            retry_params={"gpu": gpu_request, "plan_mode": plan.mode})
    groups: List[Dict[str, Any]] = []
    for i, layers in enumerate(plan.groups):
        task = gpu_delay(fit_jlens_artifact)(
            model_id=request.model_id, prompts=prompts, layers=list(layers), freeze_qk=request.freeze_qk,
            corpus_name=corpus_name, semantic_probe=None, allow_coverage_loss=request.allow_coverage_loss,
            allow_quality_regression=request.allow_quality_regression, freeze_norms=request.freeze_norms,
            target_layer=request.target_layer, convergence_delta=request.convergence_delta, gpu_request=gpu_request,
            part_label=labels[i], replace_part=False, skip_first_positions=request.skip_first_positions,
            # FIXED_COUNT FOR EVERY GROUP: a stop rule read over one group's layers would stop each group at its own
            # count, and the merge would no longer equal a one-pass fit. Every group fits the same prompts.
            max_seq_len=request.max_seq_len, stop_rule="fixed_count", stop_window=request.stop_window,
            max_prompts=request.max_prompts, corpus_source=corpus_source, checkpoint_every=request.checkpoint_every,
            corpus_record=corpus_record, corpus_construction=request.effective_construction(),
            chunk_n_inputs=len(plan.layers),
            quoted=_quoted_figures(plan, request, model_row),
            auto_group=jlens_fit_groups.group_spec(parent_id, model_row.repo_id, labels, i, variant=variant),
        )
        jlens_progress.open_row(jlens_progress.FIT, request.model_id, task.id,
                                retry_params={"gpu": gpu_request, "parent": parent_id, "part_label": labels[i]})
        groups.append({"index": i, "label": labels[i], "layers": list(layers), "task_id": task.id})
    jlens_fit_groups.record_groups(parent_id, groups)
    return FitAccepted(task_id=parent_id, model_id=request.model_id, queue="extraction",
                       lens_id=lens_dir_name(with_variant(model_row.repo_id, variant)), corpus_source=corpus_record,
                       grouped=True, groups=groups)


class FitGroup(BaseModel):
    index: int
    #: The part this group is kept as (`<slug>.parts/<label>/`).
    label: str
    layers: List[int]
    task_id: str
    status: str
    progress: float
    error_message: Optional[str] = None


class FitGroupsAnswer(BaseModel):
    """An automatic grouped fit (053 D-053-A): the parent and each group's own state."""

    task_id: str
    status: str
    #: The groups' mean progress (below 100 until the merge lands).
    progress: float
    error_message: Optional[str] = None
    grouped: bool
    groups: List[FitGroup]
    #: Once completed: the merged, staged artifact (slug, lens_id, layers, lens_sha256, parts).
    result: Optional[Dict[str, Any]] = None


@router.get(
    "/fit-groups/{task_id}",
    response_model=FitGroupsAnswer,
    summary="An automatic grouped J-lens fit: the parent's state and every group's progress",
)
async def get_fit_groups(task_id: str) -> FitGroupsAnswer:
    """The parent task of an automatic grouped fit (`POST /jlens/fit` answered `grouped: true`): its status and mean
    progress, each group's label, layers, task id, status and progress, and, once the last group merged, the staged
    artifact. A one-pass fit's task id answers `grouped: false` with no groups. 404 for an unknown id."""
    from starlette.concurrency import run_in_threadpool

    from ....services.jlens_fit_groups import read_grouped

    found = await run_in_threadpool(read_grouped, task_id)
    if found is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"No J-lens fit task {task_id!r}")
    return FitGroupsAnswer(**{**found, "groups": [FitGroup(**g) for g in found["groups"]]})


class FitMeasurement(BaseModel):
    """One measured fit (053 FR-1, FR-2): measured time and peaks beside what the plan quoted."""

    id: str
    kind: Literal["fit", "measure_only"]
    task_id: Optional[str] = None
    model_id: str
    repo_id: str
    #: The lens slot the fit was for, when named (B5's lens identity); null for a measure-only fit.
    lens_id: Optional[str] = None
    layers: List[int]
    layers_to_target: int
    d_model: int
    n_prompts: int
    max_seq_len: int
    recipe: Dict[str, Any]
    seconds_total: float
    seconds_per_prompt: float
    #: torch's max_memory_allocated / max_memory_reserved on the fit's card; null on a CPU run.
    card_peak_allocated_bytes: Optional[int] = None
    card_peak_reserved_bytes: Optional[int] = None
    #: The worker's peak RSS, sampled every 0.5 s during the fit.
    host_peak_rss_bytes: Optional[int] = None
    gpu_uuid: Optional[str] = None
    gpu_name: Optional[str] = None
    #: What the plan quoted at the route: plan_mode, card_peak_bytes, host_peak_bytes, seconds.
    quoted: Optional[Dict[str, Any]] = None
    created_at: Optional[str] = None


class FitMeasurementList(BaseModel):
    measurements: List[FitMeasurement]


@router.get(
    "/fit-measurements",
    response_model=FitMeasurementList,
    summary="List measured J-lens fits: time, card peak and host peak beside the quote (053)",
)
async def list_fit_measurements(
    model_id: Optional[str] = None,
    kind: Optional[Literal["fit", "measure_only"]] = None,
    limit: int = Query(50, ge=1, le=500),
) -> FitMeasurementList:
    """Newest first. Every fit that ran to the end writes one row (kind `fit`); a `measure_only` fit writes only this
    row. Each row carries the measured wall time, card peak (allocated and reserved) and host peak beside the plan's
    quote, which is what the cost model is checked against (BR-109)."""
    from starlette.concurrency import run_in_threadpool

    from ....core.database import get_sync_db
    from ....services.jlens_fit_measure import list_measurements

    def read():
        with get_sync_db() as session:
            return list_measurements(session, model_id=model_id, kind=kind, limit=limit)

    rows = await run_in_threadpool(read)
    return FitMeasurementList(measurements=[FitMeasurement(**row) for row in rows])


class FitPart(BaseModel):
    """One layer-group part kept for a model (ENH-016 053)."""

    label: str
    layers: List[int]
    lens_sha256: str
    corpus: Optional[str] = None
    n_prompts: Optional[int] = None
    converged: Optional[bool] = None
    #: When the part's lens file was written (its modification time, UTC): the fit's finish time.
    lens_written_at: str
    #: ENH-016 B4 Part B: a saved fit state lets this part be fitted further (`resume_from_part`).
    resumable: bool = False
    #: Prompts counted into the part over every run so far.
    prompts_total: Optional[int] = None
    #: The running-mean relative change at the part's last check.
    last_delta: Optional[float] = None
    #: Which per-prompt statistic `last_delta` and the part's deltas are: `mean_source_layers_rel_new_mean` (the
    #: reference's mean_rel_change), or null for a part saved before 2026-12-16 (max over layers, previous mean).
    delta_statistic: Optional[str] = None
    #: The prompt count at which a continued legacy part switched to the corrected statistic; null if it never did.
    delta_statistic_since_prompt: Optional[int] = None
    #: 2026-12-17: what `last_delta` is. `corrected` (the mean over source layers); `legacy_max_over_layers` for a
    #: part saved before 2026-12-16 and never continued, for which NO corrected figure exists (never read it as one);
    #: null when the part has no delta.
    last_delta_kind: Optional[str] = None
    #: Size of the saved fit state on disk (fp32 halves: ~2 x d_model^2 x 4 B per layer).
    state_bytes: Optional[int] = None
    #: How the part's corpus was drawn (`records` or `chunks`); a resumable part's continuation must match.
    corpus_construction: Optional[str] = None
    #: The fitter source digests that produced the part's prompts, oldest first ({fitter_code, prompts}), when a
    #: continuation was admitted across a fitter change (`acknowledge_fitter_change`); null for one fitter version.
    fitter_code_chain: Optional[List[Dict[str, Any]]] = None
    #: True when the part's prompts were fitted by more than one fitter version (see `fitter_code_chain`).
    spans_fitter_versions: bool = False
    #: 2026-12-15: set on a `pub-<lens id>` part, which a PUBLISHING fit keeps so the published lens can be continued
    #: (`resume_from_part`); the lens id it was kept from. A continued `pub-` part keeps it. Null on other parts.
    published_lens_id: Optional[str] = None


class FitPartList(BaseModel):
    model_id: str
    parts: List[FitPart]


class MergePartsRequest(BaseModel):
    """Merge layer-group parts of ONE model into one artifact, on the CPU (ENH-016 053)."""

    model_id: str
    #: The part labels to merge (at least two); omit to merge every part kept for the model. ONE part is staged as a
    #: lens only with `as_variant` (never into the default slot); the part itself is left untouched and resumable.
    parts: Optional[List[str]] = Field(None, min_length=1, max_length=256)
    #: Overwrite a fit already in the model's staging directory. Off by default: it may be completed work a gate
    #: refused.
    replace_staged: bool = False
    #: ENH-016 B5: keep the result as a NEW lens of the model, `<model-slug>@<variant>`, beside its default lens,
    #: instead of replacing the default. The variant name is DERIVED (D1, operator 2026-12-12; never typed):
    #: `fit-<YYYYMMDD>` for a fit, `merge-<YYYYMMDD>` for a merge, `<hf-owner>` for an acquisition, with `-2`, `-3`...
    #: when taken. The answer names it as `lens_id`.
    as_variant: bool = False


class MergePartsAnswer(BaseModel):
    model_id: str
    slug: str
    #: ENH-016 B5: the lens id the merged artifact will be served under once `revalidate` commits it (pass it there).
    lens_id: Optional[str] = None
    #: Always true: the merged artifact is STAGED, never served. Publish it with `POST /jlens/artifacts/revalidate`.
    staged: bool
    layers: List[int]
    #: The merged lens file's SHA-256: new bytes, so a new identity. Its gate starts at `none`.
    lens_sha256: str
    #: The gate of the merged lens: always `none`. The parts' gates never carry over.
    gate_state: Literal["none"]
    parts: List[FitPart]
    validation: Dict[str, Any]
    detail: str


async def _model_row(db: AsyncSession, model_id: str) -> Any:
    from ....models.model import Model

    row = (await db.execute(select(Model).where(Model.id == model_id))).scalar_one_or_none()
    if row is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"No model with id {model_id!r}")
    return row


async def _model_row_or_lens_id(db: AsyncSession, model_id: str) -> Any:
    """The model by its id, or (2026-12-17) by a lens id from `list_jlens_artifacts` (`<model-slug>` or
    `<model-slug>@<variant>`), which agents passed to the parts routes and got a 404. A lens id that several models'
    repos share is refused `model_ambiguous`, with one `next` per model id; one that names no model is a 404."""
    row, _lens_id = await _model_and_lens_id(db, model_id)
    return row


async def _model_and_lens_id(db: AsyncSession, model_id: str) -> Tuple[Any, Optional[str]]:
    """`(model row, lens id or None)` for a model id or a lens id. The lens id is None for a model id.

    055 (2026-12-17): a lens id is matched case-insensitively (lens ids are lowercase directory names; a mixed-case one
    typed from the repository name answered 404), and a `@<variant>` that names no lens of the model is refused
    `jlens_artifact_unknown` (404) rather than silently read as the model."""
    from ....models.model import Model
    from ....services import jlens_gate, jlens_next
    from ....services.jlens_artifact_service import lens_key_for, slug_for

    row = (await db.execute(select(Model).where(Model.id == model_id))).scalar_one_or_none()
    if row is not None:
        return row, None
    lens_id = (model_id or "").strip().lower()
    wanted, _, variant = lens_id.partition("@")
    matches = []
    for candidate in (await db.execute(select(Model))).scalars().all():
        try:
            if candidate.repo_id and slug_for(candidate.repo_id) == wanted:
                matches.append(candidate)
        except ValueError:
            continue
    if len(matches) == 1:
        found = matches[0]
        if variant:
            try:
                ref = _service().find(lens_key_for(found.repo_id, lens_id))
            except ValueError:
                ref = None
            if ref is None:
                raise jlens_gate.JLensRefusal(
                    404, "jlens_artifact_unknown",
                    f"The model {found.repo_id} has no lens {lens_id!r}; list_jlens_artifacts names its lenses.",
                    {"artifact_id": lens_id, "model_id": found.id},
                    next=[jlens_next.next_list_artifacts()]).to_http()
        return found, lens_id
    if matches:
        ids = sorted(m.id for m in matches)
        raise jlens_gate.JLensRefusal(
            422, "model_ambiguous", f"The lens id {model_id!r} names {len(ids)} models ({', '.join(ids)}); "
            "name one by its model id.", {"model_ids": ids},
            next=[jlens_next.next_list_fit_parts(i) for i in ids]).to_http()
    raise HTTPException(status_code=status.HTTP_404_NOT_FOUND,
                        detail=f"No model with id {model_id!r}, and no model whose lens id it is; list_models names "
                               "the model ids and list_jlens_artifacts the lens ids")


@router.get(
    "/parts",
    response_model=FitPartList,
    summary="List the layer-group fit parts kept for a model",
)
async def list_fit_parts(model_id: str, db: AsyncSession = Depends(get_db)) -> FitPartList:
    """Every layer-group part kept for the model (fits started with `part_label`, and the `pub-<lens id>` part a
    publishing fit keeps so its lens can be continued), with its layers, lens SHA-256, corpus, prompt count and when
    it was written. Empty when none are kept."""
    from starlette.concurrency import run_in_threadpool

    from ....services.jlens_merge import list_parts

    row = await _model_row_or_lens_id(db, model_id)
    parts = await run_in_threadpool(list_parts, _service(), row.repo_id)
    return FitPartList(model_id=row.id, parts=[FitPart(**p.to_dict()) for p in parts])


@router.post(
    "/parts/merge",
    response_model=MergePartsAnswer,
    summary="Merge a model's layer-group fit parts into one staged artifact (CPU)",
)
async def merge_fit_parts(request: MergePartsRequest, db: AsyncSession = Depends(get_db)) -> MergePartsAnswer:
    """Combine J-lens parts fitted on DISJOINT layer groups of the same model into one artifact, on the CPU.

    Refused (409, naming the field) when the parts disagree on the weights identity, `d_model`, the target layer,
    freeze_qk or freeze_norms, the library versions, the corpus, the convergence threshold or the dtype, or overlap
    in layers; refused (409 `jlens_part_being_written`, `parts` and `task_ids`) while a queued or running fit writes
    or continues a named part. The merged artifact records each part's provenance (`merged_from`: lens SHA-256, corpus, prompts,
    when written), gets a fresh lens SHA-256, and passes NAMING, STRUCTURAL and ENVELOPE before it is staged. It is
    STAGED, not served: publish it with `POST /jlens/artifacts/revalidate` (the SEMANTIC check needs the model), and
    record its own gate; the parts' gates do not carry over.
    """
    from starlette.concurrency import run_in_threadpool

    from ....services import jlens_gate
    from ....services.jlens_merge import MergeInvalid, MergeMismatch, MergeRefused, list_parts, merge_parts
    from ....workers.jlens_fit_tasks import _validation_block

    row = await _model_row_or_lens_id(db, request.model_id)
    service = _service()
    labels = request.parts
    if labels is None:
        labels = [p.label for p in await run_in_threadpool(list_parts, service, row.repo_id)]
    writers = await _part_writers(db, row.id, list(labels))
    if writers:
        raise jlens_gate.JLensRefusal(
            409, "jlens_part_being_written",
            "a queued or running fit writes or continues "
            + "; ".join(f"part {label!r} (task {task_id})" for label, task_id in sorted(writers.items()))
            + ". Wait for it to finish or cancel it, then merge.",
            {"parts": writers, "task_ids": sorted(set(writers.values()))}).to_http()
    variant = _derived_variant(request.as_variant, "merge", row.repo_id)
    try:
        outcome = await run_in_threadpool(
            lambda: merge_parts(service, row.repo_id, labels, replace_staged=request.replace_staged, variant=variant)
        )
    except MergeInvalid as exc:
        raise jlens_gate.JLensRefusal(422, "jlens_merge_invalid", str(exc),
                                      {"validation": _validation_block(exc.report)}).to_http()
    except MergeMismatch as exc:
        raise jlens_gate.JLensRefusal(409, "jlens_merge_mismatch", str(exc),
                                      {"field": exc.field, "values": exc.values}).to_http()
    except MergeRefused as exc:
        raise jlens_gate.JLensRefusal(409, "jlens_merge_refused", str(exc), {"field": exc.field}).to_http()
    except ArtifactConflict as exc:
        raise jlens_gate.JLensRefusal(409, "jlens_staging_occupied", str(exc), {"field": "replace_staged"}).to_http()
    logger.info("Merged J-lens parts %s for %s into staging", labels, row.repo_id)
    return MergePartsAnswer(
        model_id=row.id,
        slug=outcome.ref.slug,
        lens_id=lens_dir_name(with_variant(row.repo_id, variant)),
        staged=True,
        layers=outcome.layers,
        lens_sha256=outcome.lens_sha256,
        gate_state="none",
        parts=[FitPart(**p.to_dict()) for p in outcome.parts],
        validation=_validation_block(outcome.report),
        detail=(
            f"Merged {len(outcome.parts)} part(s) ({len(outcome.layers)} layers) into the staging directory. Nothing "
            "serves it yet: publish it with revalidate_jlens_artifact (a semantic_probe is needed), then record its "
            "gate."
        ),
    )


class LensComparisonRequest(BaseModel):
    """Compare two lenses of one model, layer by layer (Part C gap 5). CPU only: two lens files, no model."""

    model_id: str
    #: Lens ids from `GET /jlens/artifacts` (`<model-slug>` = the default lens, `<model-slug>@<variant>` another).
    lens_a: str = Field(..., min_length=1, max_length=200)
    #: The reference: `relative_frobenius` is ||J_a - J_b|| / ||J_b||.
    lens_b: str = Field(..., min_length=1, max_length=200)
    #: Absolute layers to compare; omitted, every layer both lenses cover.
    layers: Optional[List[int]] = Field(None, max_length=512)
    #: k of the top singular subspaces compared (`subspace_overlap`).
    top_k: int = Field(16, ge=1, le=256)


class LensComparisonAccepted(BaseModel):
    task_id: str
    model_id: str
    lens_a: str
    lens_b: str
    queue: str = "processing"


class LensComparisonResult(BaseModel):
    """A lens comparison's state, and its figures once done (`result` null until `status` is SUCCESS)."""

    task_id: str
    status: str
    stage: Optional[str] = None
    progress_detail: Optional[Dict[str, Any]] = None
    #: model_id, lens_a / lens_b ({lens_id, lens_sha256}), layers (per layer: cosine, relative_frobenius,
    #: norm_ratio, subspace_overlap, subspace_k), only_in_a, only_in_b, top_k, mean, note.
    result: Optional[Dict[str, Any]] = None
    error: Optional[str] = None


@router.post(
    "/lens-comparisons",
    response_model=LensComparisonAccepted,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Compare two lenses' J matrices per shared layer (CPU, queued; Part C gap 5)",
)
async def compare_lenses(request: LensComparisonRequest, db: AsyncSession = Depends(get_db)) -> LensComparisonAccepted:
    """Queue a comparison of two lenses of the same model: per layer both cover, the cosine of the flattened
    matrices, ||J_a - J_b|| / ||J_b||, the norm ratio and the top-k singular-subspace overlap. CPU only (the
    `processing` queue): it reads two lens files and loads no model. Both lenses must exist (404) and differ (400).
    Poll `GET /jlens/lens-comparisons/{task_id}`."""
    from ....workers import jlens_progress
    from ....workers.jlens_lens_compare_tasks import compare_jlens_lenses

    row = await _model_row(db, request.model_id)
    keys = [_lens_key_or_400(row.repo_id, lens) for lens in (request.lens_a, request.lens_b)]
    if keys[0] == keys[1]:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST,
                            detail="lens_a and lens_b name the same lens; compare two different lenses")
    service = _service()
    for lens, key in zip((request.lens_a, request.lens_b), keys):
        if service.find(key) is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND,
                                detail=f"No J-lens {lens!r} for {row.repo_id}; list_jlens_artifacts names them")
    task = compare_jlens_lenses.delay(model_id=request.model_id, repo_id=row.repo_id, lens_a=request.lens_a,
                                      lens_b=request.lens_b, layers=request.layers, top_k=request.top_k)
    jlens_progress.open_row(jlens_progress.LENS_COMPARISON, request.model_id, task.id)
    return LensComparisonAccepted(task_id=task.id, model_id=request.model_id, lens_a=request.lens_a,
                                  lens_b=request.lens_b)


@router.get(
    "/lens-comparisons/{task_id}",
    response_model=LensComparisonResult,
    summary="Poll a lens comparison (Part C gap 5)",
)
async def lens_comparison_result(task_id: str, db: AsyncSession = Depends(get_db)) -> LensComparisonResult:
    """The comparison's state; its figures once done, kept past Celery's expiry (`task_results`).

    Only a lens comparison's task (train 3 fix B, 2026-12-13): the id must name the `task_queue` row `compare_lenses`
    opened (`task_type` `jlens_lens_comparison`); any other task's id, whose kept result this route would otherwise
    answer, is a 404.
    """
    import asyncio

    from sqlalchemy import select

    from ....core.celery_app import celery_app
    from ....models.task_queue import TaskQueue
    from ....services import task_results
    from ....workers import jlens_progress

    owned = (await db.execute(
        select(TaskQueue.id).where(TaskQueue.task_id == task_id,
                                   TaskQueue.task_type == jlens_progress.LENS_COMPARISON).limit(1)
    )).scalar_one_or_none()
    if owned is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND,
                            detail=f"No lens comparison {task_id!r}; compare_jlens_lenses starts one")

    kept = await asyncio.to_thread(task_results.read, task_id)
    if kept is not None:
        return LensComparisonResult(task_id=task_id, status="SUCCESS", result=kept)

    def _read():
        async_result = celery_app.AsyncResult(task_id)
        return async_result.state, async_result.info

    state, info = await asyncio.to_thread(_read)
    if state == "SUCCESS":
        stopped = returned_without_building(info)
        if stopped is not None:
            return LensComparisonResult(task_id=task_id, status="FAILURE", error=stopped)
        return LensComparisonResult(task_id=task_id, status=state, result=info if isinstance(info, dict) else None)
    if state == "FAILURE":
        return LensComparisonResult(task_id=task_id, status=state, error=str(info))
    meta = info if isinstance(info, dict) else {}
    return LensComparisonResult(task_id=task_id, status=state, stage=meta.get("stage"),
                                progress_detail=meta.get("progress_detail"))


class RevalidateRequest(BaseModel):
    """Re-run validation against an already-fitted STAGED artifact."""

    model_id: str
    #: The fixture the SEMANTIC class needs. Usually the whole point of a
    #: re-validation: the previous refusal was a bad probe, not a bad lens.
    semantic_probe: Optional[Dict[str, Any]] = None
    allow_coverage_loss: bool = False
    allow_quality_regression: bool = False
    #: WHICH GPU. SEMANTIC runs a real forward pass, so this loads the model.
    gpu: GpuRequestStr = Field(AUTO, description=GPU_REQUEST_DESCRIPTION)
    #: ENH-016 B5: the lens id whose STAGED artifact to re-validate and commit (`<model-slug>@<variant>`, as a fit,
    #: merge or acquisition with `as_variant` answered it); omitted: the model's default slot.
    lens_id: Optional[str] = Field(None, max_length=200)


class RevalidateAccepted(BaseModel):
    task_id: str
    model_id: str
    slug: str
    #: ENH-016 B5: the lens id written or read; for a variant slot `<model-slug>@<variant>`.
    lens_id: Optional[str] = None


@router.post(
    "/artifacts/revalidate",
    response_model=RevalidateAccepted,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Re-validate a staged J-lens artifact and commit it if it passes",
    dependencies=[require_consumed_approval("revalidate_jlens_artifact")],
    responses=gated_responses(RevalidateAccepted, status_code=status.HTTP_202_ACCEPTED),
)
async def revalidate_staged(
    request: RevalidateRequest, db: AsyncSession = Depends(get_db)
) -> RevalidateAccepted:
    """Validate work a fit already did, without paying for the fit again.

    THE ROUTE THE REFUSAL MESSAGE ALREADY ASSUMED. When validation refuses, the
    worker keeps the staging directory and logs "so it can be re-validated
    without refitting" — and nothing could. `/artifacts/{slug}/validate` sees
    only COMMITTED artifacts and cannot run SEMANTIC (no loaded model);
    `/publish` is a HuggingFace upload and explicitly refuses a staged
    artifact. The only path back was a full refit.

    Refuses HERE what is knowable here — a missing model and an empty staging
    directory both cost a slot on the single-GPU queue to discover in the
    worker, possibly behind a running fit.
    """
    from ....models.model import Model
    from ....services.jlens_artifact_service import JLensArtifactService
    from ....workers import jlens_progress
    from ....workers.jlens_fit_tasks import revalidate_staged_artifact

    result = await db.execute(select(Model).where(Model.id == request.model_id))
    record = result.scalar_one_or_none()
    if record is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No model with id {request.model_id!r}",
        )
    repo_of_model = getattr(record, "repo_id", None)
    if not repo_of_model:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Model {request.model_id!r} has no repo_id",
        )

    service = JLensArtifactService(settings.jlens_artifacts_dir)
    lens_key = _lens_key_or_400(repo_of_model, request.lens_id)
    staging = service.staging_dir(lens_key)
    ref = service._ref_for(staging) if staging.is_dir() else None  # noqa: SLF001
    if ref is None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=(
                f"No staged J-lens artifact {request.lens_id or ''} for {repo_of_model}. A "
                "re-validation reads work a fit already did; fit one first."
            ),
        )

    gpu_request = resolve_gpu_request(request.gpu, can_split=True)
    task = gpu_delay(revalidate_staged_artifact)(
        model_id=request.model_id,
        semantic_probe=request.semantic_probe,
        allow_coverage_loss=request.allow_coverage_loss,
        allow_quality_regression=request.allow_quality_regression,
        gpu_request=gpu_request,
        lens_id=request.lens_id,
    )
    # VISIBLE WHILE IT RUNS, like every other J-space task. It takes the GPU and
    # can queue behind a fit, so a job with no row looks like nothing happened.
    jlens_progress.open_row(
        jlens_progress.REVALIDATE,
        request.model_id,
        task.id,
        retry_params={"gpu": gpu_request},
    )
    return RevalidateAccepted(
        task_id=task.id, model_id=request.model_id, slug=ref.slug, lens_id=lens_dir_name(lens_key)
    )


class BandReportResponse(BaseModel):
    """A model's measured profile and the boundaries it does or does not support.

    `boundaries` is nullable and a null is the HONEST answer, not a missing
    value: bands are drawn only from a report computed for this model, and
    there is no default anywhere in the product (BR-002). The client renders
    nothing when this is null.
    """

    model_id: str
    has_bands: bool
    # 046 WT9: `boundaries` and `profiles` are read back from the stored band report, as an earlier release wrote it.
    boundaries: Optional[Dict[str, int]] = history_form()
    derivation: str
    control_seed: Optional[int]
    profiles: List[Dict[str, Any]] = history_form()
    # 053 FR-9: the two LABELLED layer sets (`every_layer`, `paper_25_point` or null with `coincide`) and the prompts'
    # provenance. Null on a report stored before 053, which recorded neither.
    layer_sets: Optional[Dict[str, Any]] = None
    prompts_source: Optional[str] = None
    # true, false or "unknown" (typed loosely on the answer: the request side holds the literal).
    disjoint_from_fit_corpus: Optional[Union[bool, str]] = None


#: What a recorded gate is bound to (`jlens_gate.bind_gate`, FR-050.2), published so a consumer can check the gate judged
#: the lens it is about to use (miForge 026 reads `lens_sha256` fail-closed, finding F8). Still an open object (the
#: answers contract's v1 shape): the named properties are ADDED to it, so a reader of the old answer reads every answer.
GATE_BOUND_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "additionalProperties": True,
    "properties": {
        "lens_sha256": {"type": "string",
                        "description": "SHA-256 (64 lowercase hex) of the lens file the gate judged."},
        "band_report_sha256": {"type": "string"},
        "replication_report_id": {"anyOf": [{"type": "string"}, {"type": "null"}]},
        # The lens's recorded weights identity (`jlens_identity.WeightsIdentity`, dumped), or null. Named by its one
        # always-present field and left open, so the answer stays typed (FR-046.4: a bare `{}` is untyped).
        "identity": {"anyOf": [{"type": "object", "additionalProperties": True,
                                "properties": {"repo_id": {"type": "string"}}},
                               {"type": "null"}]},
    },
    "required": ["lens_sha256"],
}


class GateResponse(BaseModel):
    """A lens's recorded gate and (050 FR-050.12) the BLOCK every result of the lens is stamped with.

    `blocking` is `GateRecord.is_blocking()` of the recorded decision (only NO-GO blocks, D18); whether the lens may be
    used now is `gate.state`, which also weighs staleness and the weights identity. The route answers null when no
    gate is recorded (the answers contract's v1 shape; a non-null answer for that case is a breaking change that
    needs v2): the block of every lens, "none" included, is on `GET /jlens/artifacts` (`ArtifactSummary.gate`).
    """

    model_id: str
    decision: str
    rationale: str
    blocking: bool
    has_bands: bool
    gate: Optional[Dict[str, Any]] = None
    #: A gate written before gates were bound to a lens: shown, and read as NO gate for enforcement (FR-050.3).
    legacy_unbound: Optional[bool] = None
    #: Null only on a legacy unbound gate.
    bound: Optional[Annotated[Dict[str, Any], WithJsonSchema(GATE_BOUND_SCHEMA)]] = None
    decided_by: Optional[str] = None
    decided_at: Optional[str] = None
    approval_id: Optional[str] = None


class BandReportRequest(BaseModel):
    """Compute a band report for one model, from ITS OWN measured profile.

    `control_seed` is REQUIRED and not defaulted, all the way from here down:
    the autocorrelation null is drawn from it, and a report whose control cannot
    be reproduced is not evidence.

    There is no `boundaries` field to supply and never will be. Bands come from
    the model's own kurtosis profile or they do not exist for it — BR-002
    requires that porting another model's boundaries be impossible by
    construction, not merely discouraged.
    """

    model_id: str
    #: The profiling prompts inline, OR a registered miWorkbench dataset (`dataset_id`, with `split`/`column` when
    #: ambiguous), OR a miDataworks version (`dataset_version`): exactly one (Part C gap 6: prompts had to be pasted).
    #: A dataset or version is sampled by the fit's own samplers (a deterministic stride from `sample_seed`).
    prompts: Optional[List[str]] = Field(None, min_length=1)
    dataset_id: Optional[str] = None
    split: Optional[str] = Field(None, min_length=1, max_length=255)
    column: Optional[str] = Field(None, min_length=1, max_length=255)
    dataset_version: Optional[DatasetVersionSource] = None
    #: How many prompts to draw from `dataset_id` (a version's own mark supplies its count unless this is given).
    n_prompts: int = Field(100, ge=1, le=20000)
    #: Prompts shorter than this are skipped; longer ones are cut to `max_chars` (as a fit's sampler does).
    min_chars: int = Field(0, ge=0, le=8000)
    max_chars: int = Field(2000, ge=50, le=8000)
    sample_seed: int = 0
    control_seed: int
    layers: Optional[List[int]] = None
    #: Use the fitted lens dictionary when one exists. Effective dimensionality
    #: is a property of that dictionary; for the logit lens it is the identity,
    #: whose effective dimensionality says nothing and is recorded ABSENT.
    use_artifact: bool = True
    #: WHICH GPU runs the profiling forward passes.
    gpu: GpuRequestStr = Field(AUTO, description=GPU_REQUEST_DESCRIPTION)
    #: ENH-016 B5: the lens (a lens id from `GET /jlens/artifacts`: `<model-slug>` or `<model-slug>@<variant>`).
    #: Omitted or the bare model slug: the model's DEFAULT lens.
    lens_id: Optional[str] = Field(None, max_length=200)
    #: 053 FR-9: where the prompts came from (a dataset version, an eval set, free text), recorded with the report.
    prompts_source: str = Field("free text", max_length=500)
    #: 053 FR-9: are these prompts disjoint from the lens's fit corpus? `unknown` (the default) for free text the
    #: caller has not checked; a band report on the fit corpus describes the corpus as much as the model.
    disjoint_from_fit_corpus: Union[bool, Literal["unknown"]] = "unknown"

    @property
    def corpus_construction(self) -> str:
        """2026-12-17: the fit's dataset sampler (`_sample_dataset_prompts`) reads this. A band report's dataset is
        always drawn as `records` (the deterministic stride over `n_prompts` rows of `min_chars`..`max_chars`, which
        this request's fields describe), never the fit's packed chunks; its absence answered a 500."""
        return "records"

    @model_validator(mode="after")
    def _exactly_one_prompt_source(self):
        named = [k for k in ("prompts", "dataset_id", "dataset_version") if getattr(self, k)]
        if len(named) != 1:
            raise ValueError(
                "supply exactly one of `prompts` (inline), `dataset_id` (a registered miWorkbench dataset) or "
                f"`dataset_version` (a miDataworks version); got {named or 'none'}")
        if (self.split or self.column) and not self.dataset_id:
            raise ValueError("`split` and `column` name a part of `dataset_id`")
        return self


class BandTaskAccepted(BaseModel):
    task_id: str
    model_id: str
    queue: str = "extraction"
    #: ENH-016 B5: the lens id the queued work writes or reads: acquire (the slot it writes), band report (the lens it
    #: profiles through; null for a logit-lens-only report), publish (the lens uploaded). Null for the gate record and
    #: the intervention, which answer their lens elsewhere (Part C gap 9).
    lens_id: Optional[str] = None


@router.post(
    "/band-report",
    response_model=BandTaskAccepted,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Compute this model's band report (BR-002)",
    dependencies=[require_consumed_approval("compute_jlens_band_report")],
    responses=gated_responses(BandTaskAccepted, status_code=status.HTTP_202_ACCEPTED),
)
async def compute_band_report(
    request: BandReportRequest, db: AsyncSession = Depends(get_db)
) -> BandTaskAccepted:
    """Queue a band-report computation.

    THE ONLY THING IN THE PRODUCT THAT CAN MAKE BANDS APPEAR. Until this runs
    for a given model, every band surface renders nothing and
    `classify_behaviour` returns UNKNOWN — which is the honest answer, not a
    defect, because the published boundaries were measured on one specific
    model and do not transfer.
    """
    from ....workers.jlens_band_tasks import compute_band_report_task

    # 055 (2026-12-17): `model_id` may be a lens id, as for `list_jlens_fit_parts`; a variant lens id also names the
    # lens when `lens_id` is omitted. The worker gets the model id.
    model_row, named_lens = await _model_and_lens_id(db, request.model_id)
    lens_id_requested = request.lens_id if request.lens_id is not None else named_lens
    if lens_id_requested is not None:
        lens_id_requested = lens_id_requested.strip().lower() or None
    # The id the caller sent when it was a model id (as before); the resolved model's id when it was a lens id.
    model_id = request.model_id if named_lens is None else model_row.id
    # A STALE LENS IS REFUSED BEFORE THE QUEUE (050 FR-050.21) when the report would profile through it; an
    # unrecorded identity runs and the report stores `not_checked` with its warning (FR-050.22). Weights not on
    # disk are the worker's to refuse, as before.
    repo_of_model = getattr(model_row, "repo_id", None)
    lens_key = _lens_key_or_400(repo_of_model, lens_id_requested) if repo_of_model else None
    ref = _service().find(lens_key) if request.use_artifact and lens_key else None
    if ref is None and lens_key and "@" in lens_key and request.use_artifact:
        # 055: a named lens that does not exist is refused, never profiled silently through the logit lens.
        from ....services import jlens_gate as _gate, jlens_next as _next

        raise _gate.JLensRefusal(
            404, "jlens_artifact_unknown",
            f"The model {repo_of_model} has no lens {lens_id_requested!r}; list_jlens_artifacts names its lenses.",
            {"artifact_id": lens_id_requested, "model_id": model_id}, next=[_next.next_list_artifacts()]).to_http()
    if ref is not None:
        from ....services import jlens_gate, jlens_identity

        try:
            identity_check = jlens_identity.check(model_row, ref)
        except ModelNotAvailable:
            identity_check = None
        if identity_check is not None:
            try:
                jlens_gate.refuse_stale(identity_check, slug=ref.slug, model_id=model_id)
            except jlens_gate.JLensRefusal as refusal:
                raise refusal.to_http() from refusal

    from ....workers import jlens_progress

    gpu_request = resolve_gpu_request(request.gpu, can_split=True)
    # Part C gap 6: a dataset or a miDataworks version is sampled here by the fit's own samplers, so the report's
    # prompts are reproducible from the request (seed, count, lengths) and named in its provenance.
    prompts = list(request.prompts or [])
    prompts_source = request.prompts_source
    if request.dataset_id or request.dataset_version:
        sampler = _sample_dataset_prompts if request.dataset_id else _sample_version_prompts
        prompts, sampled_name, _record = await sampler(db, request)
        if "prompts_source" not in request.model_fields_set:
            prompts_source = sampled_name
    task = gpu_delay(compute_band_report_task)(
        model_id=model_id,
        prompts=prompts,
        control_seed=request.control_seed,
        layers=request.layers,
        use_artifact=request.use_artifact,
        gpu_request=gpu_request,
        lens_id=lens_id_requested,
        prompts_source=prompts_source,
        disjoint_from_fit_corpus=request.disjoint_from_fit_corpus,
    )
    jlens_progress.open_row(
        jlens_progress.BAND_REPORT,
        model_id,
        task.id,
        retry_params={"gpu": gpu_request},
    )
    # Part C gap 9: the answer names the lens the report profiles through (null was answered for a report on the
    # `@neuronpedia` slot). A logit-lens-only report (`use_artifact` false) reads no lens and names none.
    from ....services.jlens_artifact_service import lens_dir_name

    return BandTaskAccepted(task_id=task.id, model_id=model_id,
                            lens_id=lens_dir_name(lens_key) if ref is not None else None)


class GateRequest(BaseModel):
    """Record the Phase-0 decision (BR-003).

    THE INPUTS ARE FINDINGS, NOT SCORES. `claim_set_replicated` is the question
    BR-003 actually asks and is supplied by the analysis; there is deliberately
    no numeric criterion anywhere on this path. A threshold on any single metric
    would become the definition of the gate, and the one most likely to be
    reached for is next-token agreement, which BR-004 forbids scoring on.
    """

    model_id: str
    claim_set_replicated: bool
    larger_scale_indicated: bool = False
    #: Mandatory. A recorded decision without its reasoning is not a record.
    rationale: str = Field(..., min_length=1)
    replication_report_id: Optional[str] = None
    #: ENH-016 B5: the lens (a lens id from `GET /jlens/artifacts`: `<model-slug>` or `<model-slug>@<variant>`).
    #: Omitted or the bare model slug: the model's DEFAULT lens.
    lens_id: Optional[str] = Field(None, max_length=200)


async def _bind_gate_request(request: GateRequest, db: AsyncSession) -> str:
    """The refusals a gate record makes BEFORE anything is queued or filed (050 FR-050.2 to .5): no model, no lens, no
    band report, a band report without its control seed, a cited replication report this lens does not have, and a GO
    or GO-AT-LARGER-SCALE that cites no report measured on this lens file. The task binds again before writing."""
    from ....models.model import Model
    from ....services import jlens_gate, jlens_identity
    from ....services.jlens_band_report import decision_for

    result = await db.execute(select(Model).where(Model.id == request.model_id))
    model = result.scalar_one_or_none()
    if model is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No model with id {request.model_id!r}",
        )
    ref = _service().find(_lens_key_or_400(model.repo_id, request.lens_id))
    if ref is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No J-lens artifact directory for {model.repo_id}",
        )
    decision = decision_for(request.claim_set_replicated, request.larger_scale_indicated)
    try:
        bound = jlens_gate.bind_gate(ref, model_id=request.model_id, decision=decision,
                                     report_id=request.replication_report_id,
                                     identity_check=jlens_identity.check(model, ref))
    except ModelNotAvailable as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    except jlens_gate.JLensRefusal as refusal:
        raise refusal.to_http() from refusal
    return bound["lens_sha256"]


async def _queue_gate_record(request: GateRequest, http_request: Request, lens_sha256: str) -> BandTaskAccepted:
    """Queue the gate record. `decided_by` comes from the agent header, never the body (050 FTDD §8): the UI records as
    `operator`, an agent's approved request as `agent:<name>` with the approval it spent (the approval header, or
    `approval_request_id` in the body, as the approval gate reads it)."""
    from ....core.approval_gate import read_json_body
    from ....core.approval_payload import APPROVAL_ID_KEY, APPROVAL_REQUEST_HEADER
    from ....workers.jlens_band_tasks import record_gate_task

    agent = http_request.headers.get(AGENT_HEADER)
    approval_id = http_request.headers.get(APPROVAL_REQUEST_HEADER)
    if approval_id is None:
        raw = await read_json_body(http_request)
        approval_id = raw.get(APPROVAL_ID_KEY) if isinstance(raw, dict) else None
    task = record_gate_task.delay(
        model_id=request.model_id,
        claim_set_replicated=request.claim_set_replicated,
        larger_scale_indicated=request.larger_scale_indicated,
        rationale=request.rationale,
        replication_report_id=request.replication_report_id,
        decided_by="operator" if agent is None else f"agent:{agent}",
        approval_id=approval_id,
        lens_id=request.lens_id,
        # ENH-016 B5 review: the FILE this decision was judged against. A gate task opens no task_queue row, so the
        # make-default busy refusal cannot see it; the task refuses instead when another file is under the id by then.
        queued_lens_sha256=lens_sha256,
    )
    return BandTaskAccepted(task_id=task.id, model_id=request.model_id)


def _refuse_agents_on_operator_gate(request: GateRequest, http_request: Request) -> None:
    """050 P4 task 4.5 (FR-050.7; suite agent, 2026-12-09, option (c)): `POST /gate` is the operator's (the UI sends
    no agent header). An agent's gate record waits for the operator on `POST /gate-requests`, so this route refuses
    every agent, the MCP pod included, before it reads anything else."""
    from ....services import jlens_next
    from ....services.jlens_gate import JLensRefusal

    agent = http_request.headers.get(AGENT_HEADER)
    if agent is None:
        return
    raise JLensRefusal(
        403, "jlens_gate_record_needs_approval",
        "An agent's gate record waits for the operator: send it to POST /jlens/gate-requests (MCP: record_jlens_gate), "
        "which files it for the operator's approval. POST /jlens/gate records the operator's own decision from the UI.",
        {"agent": agent}, next=[jlens_next.next_request_gate_record(
            request.model_id, request.claim_set_replicated, request.rationale,
            larger_scale_indicated=request.larger_scale_indicated,
            replication_report_id=request.replication_report_id)]).to_http()


@router.post(
    "/gate",
    response_model=BandTaskAccepted,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Record the operator's Phase-0 GO / NO-GO decision (BR-003); agents use POST /gate-requests",
    responses={403: {"description": "An agent's call (jlens_gate_record_needs_approval): use POST /gate-requests"}},
)
async def record_gate(
    request: GateRequest, http_request: Request, db: AsyncSession = Depends(get_db)
) -> BandTaskAccepted:
    """Queue the operator's gate record. REFUSES every agent (`jlens_gate_record_needs_approval`, 403): an agent's gate
    record waits for the operator on `POST /gate-requests` (FR-050.7). Then refuses, before queuing, what the gate could
    not be bound to (050 FR-050.2 to .5); the task binds again before writing."""
    _refuse_agents_on_operator_gate(request, http_request)
    lens_sha256 = await _bind_gate_request(request, db)
    return await _queue_gate_record(request, http_request, lens_sha256)


async def _gate_request_bindable(request: Request, db: AsyncSession = Depends(get_db)) -> None:
    """First dependency of `POST /gate-requests`: a request the gate could not be bound to is refused BEFORE the
    approval gate files anything, so the operator is never asked to approve a record that cannot be written. A body
    that is not a gate request is left to the handler's own 422."""
    from pydantic import ValidationError

    from ....core.approval_gate import read_json_body

    raw = await read_json_body(request)
    try:
        parsed = GateRequest(**raw) if isinstance(raw, dict) else None
    except (ValidationError, TypeError):
        parsed = None
    if parsed is not None:
        await _bind_gate_request(parsed, db)


@router.post(
    "/gate-requests",
    response_model=BandTaskAccepted,
    status_code=status.HTTP_202_ACCEPTED,
    summary="An agent's Phase-0 gate record: waits for the operator's approval, then records (FR-050.7)",
    dependencies=[Depends(_gate_request_bindable),
                  require_consumed_approval("record_jlens_gate", exempt_agents=EVERY_AGENT)],
    responses=gated_responses(BandTaskAccepted, status_code=202),
)
async def request_gate_record(
    request: GateRequest, http_request: Request, db: AsyncSession = Depends(get_db)
) -> BandTaskAccepted:
    """050 P4 task 4.5 (FR-050.7; suite agent, 2026-12-09, option (c)). Every agent, the MCP pod included: the first
    call files `record_jlens_gate` for the operator and answers pending, queuing nothing; the approved re-call (the
    same body plus the id) records, with `decided_by` naming the agent and `approval_id` the approval it spent. The
    refusals of `POST /gate` come first and file nothing. A call without the agent header (the UI) records directly."""
    lens_sha256 = await _bind_gate_request(request, db)
    return await _queue_gate_record(request, http_request, lens_sha256)


class IdentityRecordRequest(BaseModel):
    """Gap G-M (2026-12-19): record the weights identity of an ACQUIRED lens, which carries none of its own."""

    #: The lens (a lens id from list_jlens_artifacts: `<model-slug>` or `<model-slug>@<variant>`).
    slug: str = Field(..., min_length=1)
    #: The Hub commit the lens was fitted on, as its publisher states it (40 hex). Omitted: the commit of the weights
    #: the model row names now, i.e. the statement "this lens was fitted on the weights loaded here".
    revision: Optional[str] = Field(None, pattern=r"^[0-9a-f]{40}$")
    #: MANDATORY. Why these are the lens's weights (the publisher's model card, a readout that agrees, ...).
    reason: str = Field(..., min_length=1, max_length=2000)


async def _identity_record_plan(request: IdentityRecordRequest, db: AsyncSession) -> Tuple[Any, Any, Any]:
    """`(ref, identity, current)` for a record that can be written, else the refusal. Runs before the approval gate
    files anything and again in the handler (the lens or the weights can change while an approval waits)."""
    from starlette.concurrency import run_in_threadpool

    from ....services import jlens_identity
    from ....services.jlens_gate import JLensRefusal

    ref = await run_in_threadpool(_ref_by_slug, request.slug)
    if await run_in_threadpool(jlens_identity.lens_identity, ref) is not None:
        raise JLensRefusal(
            409, "jlens_identity_recorded",
            f"The lens {ref.slug!r} already records a weights identity; a measured or recorded identity is never "
            "overwritten. A lens fitted on other weights is refitted.", {"slug": ref.slug}).to_http()
    row = await _model_for_lens(db, ref)
    if row is None:
        raise JLensRefusal(
            409, "jlens_identity_unreadable",
            f"No model registered here is the model of {ref.slug!r}, so there are no weights to record it against; "
            "download the model first.", {"slug": ref.slug, "why": "no_model_row"}).to_http()
    try:
        current = await run_in_threadpool(jlens_identity.current_identity, row)
    except ModelNotAvailable as exc:
        raise JLensRefusal(409, "jlens_identity_unreadable",
                           f"The weights of {row.id!r} are not on disk ({exc}); download the model first.",
                           {"slug": ref.slug, "why": "not_downloaded"}).to_http() from None
    identity = jlens_identity.identity_to_record(current, request.revision)
    if identity.revision is None:
        raise JLensRefusal(
            409, "jlens_identity_unreadable",
            f"The weights of {row.id!r} record no commit ({current.unrecorded.get('revision')}), so nothing would "
            "identify them: pass the revision the lens was fitted on.",
            {"slug": ref.slug, "why": current.unrecorded.get("revision")}).to_http()
    return ref, identity, current


async def _identity_record_bindable(request: Request, db: AsyncSession = Depends(get_db)) -> None:
    """First dependency of `POST /identity-records`: a record that cannot be written is refused BEFORE the approval
    gate files anything. A body that is not a record request is left to the handler's own 422."""
    from pydantic import ValidationError

    from ....core.approval_gate import read_json_body

    raw = await read_json_body(request)
    try:
        parsed = IdentityRecordRequest(**raw) if isinstance(raw, dict) else None
    except (ValidationError, TypeError):
        parsed = None
    if parsed is not None:
        await _identity_record_plan(parsed, db)


@router.post(
    "/identity-records",
    response_model=JL.IdentityRecordAnswer,
    summary="Record the weights identity of an acquired lens (gap G-M); an agent's call waits for the operator",
    dependencies=[Depends(_identity_record_bindable),
                  require_consumed_approval("record_jlens_identity", exempt_agents=EVERY_AGENT)],
    responses=gated_responses(JL.IdentityRecordAnswer),
)
async def record_identity(
    request: IdentityRecordRequest, http_request: Request, db: AsyncSession = Depends(get_db)
) -> JL.IdentityRecordAnswer:
    """An acquired lens (`acquire_jlens_artifact`) records no weights identity: miWorkbench never saw the weights it
    was fitted on, so its check reads `not_checked` and it cannot be gated (D50). This records the operator's
    statement of those weights: the model row's current identity, at `revision` when given. The check then reads
    `match`, or `stale` naming `revision` when the stated commit is not the loaded one. The record says it was STATED
    (`weights_identity_attestation`, basis `operator_recorded`), by whom and why.

    Every agent's call (the MCP pod's included) files `record_jlens_identity` for the operator and records nothing; the
    approved re-call (same body plus the id) records. The UI records directly. REFUSES, before anything is filed: an
    unknown lens (404), a lens that already records an identity (`jlens_identity_recorded`), and a lens whose model
    weights cannot be read here (`jlens_identity_unreadable`)."""
    from datetime import datetime, timezone

    from starlette.concurrency import run_in_threadpool

    from ....core.approval_gate import read_json_body
    from ....core.approval_payload import APPROVAL_ID_KEY, APPROVAL_REQUEST_HEADER
    from ....services import jlens_identity
    from ....services.jlens_gate import JLensRefusal

    ref, identity, current = await _identity_record_plan(request, db)
    agent = http_request.headers.get(AGENT_HEADER)
    approval_id = http_request.headers.get(APPROVAL_REQUEST_HEADER)
    if approval_id is None:
        raw = await read_json_body(http_request)
        approval_id = raw.get(APPROVAL_ID_KEY) if isinstance(raw, dict) else None
    attestation = {
        "basis": jlens_identity.OPERATOR_RECORDED, "by": "operator" if agent is None else f"agent:{agent}",
        "reason": request.reason.strip(), "at": datetime.now(timezone.utc).isoformat(), "approval_id": approval_id,
        "revision_source": "stated" if request.revision else "loaded_weights",
    }
    try:
        await run_in_threadpool(jlens_identity.record_identity, ref, identity, attestation)
    except jlens_identity.IdentityAlreadyRecorded as exc:
        raise JLensRefusal(409, "jlens_identity_recorded", str(exc), {"slug": ref.slug}).to_http() from None
    _VALIDATION_CACHE.clear()
    check = jlens_identity.compare(identity, current)
    return JL.IdentityRecordAnswer(slug=ref.slug, identity_check=check.result, changed=check.changed,
                                   identity=identity.model_dump(mode="json"), attestation=attestation)


@router.get(
    "/artifacts/{slug}/band-report",
    response_model=Optional[BandReportResponse],
    summary="This model's own sensory / workspace / motor boundaries",
)
async def band_report(slug: str) -> Optional[BandReportResponse]:
    """Return the stored band report, or NULL when there is none.

    A null body is the honest answer and the client draws no bands (BR-002).
    It is not a 404: the artifact exists, it simply has no report yet, and
    those are different facts. Boundaries measured on another model are never
    substituted — there is no default anywhere in the product.
    """
    from ....services.jlens_band_service import load_band_report

    ref = next((a for a in _service().list_artifacts() if a.slug == slug), None)
    if ref is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No conformant J-lens artifact directory named {slug!r}",
        )

    stored = load_band_report(ref.directory)
    if stored is None:
        return None

    return BandReportResponse(
        model_id=stored.get("model_id", slug),
        has_bands=stored.get("boundaries") is not None,
        boundaries=stored.get("boundaries"),
        derivation=stored.get("derivation", ""),
        control_seed=stored.get("control_seed"),
        profiles=stored.get("profiles", []),
        layer_sets=stored.get("layer_sets"),
        prompts_source=stored.get("prompts_source"),
        disjoint_from_fit_corpus=stored.get("disjoint_from_fit_corpus"),
    )


async def _model_for_lens(db: AsyncSession, ref: Any) -> Any:
    """The model row a lens belongs to: the one whose repo id makes the lens's slug (`slug_for`). None when no row
    does (a lens acquired for a model not registered here)."""
    from ....models.model import Model
    from ....services.jlens_artifact_service import slug_for

    rows = (await db.execute(select(Model).where(Model.repo_id.is_not(None)))).scalars().all()
    # ENH-016 B5: the MODEL part of the lens id (`<model-slug>[@<variant>]`), so every lens of a model finds its row.
    model_slug = getattr(ref, "model_slug", ref.slug)
    matches = [r for r in rows if slug_for(r.repo_id) == model_slug]
    # Several rows can name one repo (a re-download, another quantization). The first in table order used to win, so
    # a row whose weights are gone could judge the lens ("not downloaded locally") while another row's are on disk
    # (CI 2026-12-20, the override case). Prefer a row whose weights are on disk, then the newest.

    def on_disk(r: Any) -> bool:
        path = settings.resolve_data_path(r.file_path) if getattr(r, "file_path", None) else None
        return bool(path and path.exists())

    matches.sort(key=lambda r: (on_disk(r), getattr(r, "created_at", None) is not None,
                                getattr(r, "created_at", None) or 0), reverse=True)
    return matches[0] if matches else None


async def gate_block_for(db: AsyncSession, ref: Any, row: Any = None) -> Any:
    """The gate block of a lens as the gate route shows it (FR-050.12): `assess` against the identity of the weights
    its model row names now. A lens with no model row here, or whose weights are not on disk, reads `not_checked`;
    the block never refuses."""
    from starlette.concurrency import run_in_threadpool

    from ....services import jlens_gate, jlens_identity

    if ref is None:
        return jlens_gate.NO_LENS
    if row is None:
        row = await _model_for_lens(db, ref)

    def block():
        try:
            if row is None:
                raise ModelNotAvailable("no model row names this lens")
            check = jlens_identity.check(row, ref)
        except ModelNotAvailable:
            lens = jlens_identity.lens_identity(ref)
            check = jlens_identity.IdentityCheck(
                result="not_checked", lens=None if lens is None else lens.model_dump(mode="json"))
        return jlens_gate.assess(ref, check)

    return await run_in_threadpool(block)


async def rung0_gate(db: AsyncSession, model_id: str, lens_id: Optional[str] = None) -> Dict[str, Any]:
    """The stamp a rung-0 answer carries (FR-050.12, D19): the gate block of the lens the answer READ, exactly as the
    gate route and the artifact listing show it. Rung-0 routes stay open in every state; the stamp says what state
    they ran in. A model with no lens is stamped `no_lens`.

    `lens_id` is the lens the request named (`<model-slug>@<variant>` for a variant slot). Omitted, the model's
    default lens. Stamping the default's block on a readout of a variant described a lens the readout never used
    (Part C run, 2026-12-13, gap 1)."""
    from ....models.model import Model

    row = (await db.execute(select(Model).where(Model.id == model_id))).scalar_one_or_none()
    repo_id = getattr(row, "repo_id", None) or getattr(row, "name", None)
    ref = None
    if repo_id:
        try:
            ref = _service().find(_lens_key(repo_id, lens_id))
        except ValueError:
            # A foreign lens id is refused by the worker with its own message; the stamp names no lens.
            ref = None
    return (await gate_block_for(db, ref, row=row)).to_dict()


@router.get(
    "/artifacts/{slug}/publications",
    response_model=List[PublicationRecord],
    summary="The lens's Hub publications, oldest first: uploaded files and both digests (051 FR-051.6)",
)
async def publications(slug: str) -> List[PublicationRecord]:
    """Each record: `repo`, `revision`, `path_in_repo`, `files` (as uploaded), `local_lens_sha256` (this
    installation's file), `shipped_lens_sha256` (the bytes on the Hub), `published_at`, `published_by`. Empty when the
    lens was never published from here."""
    from ....services import jlens_publications

    ref = next((a for a in _service().list_artifacts() if a.slug == slug), None)
    if ref is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No conformant J-lens artifact directory named {slug!r}",
        )
    return [PublicationRecord(**r) for r in jlens_publications.list_for(ref.directory)]


@router.get(
    "/artifacts/{slug}/gate",
    response_model=Optional[GateResponse],
    summary="The recorded Phase-0 decision and the lens's gate block (state, decision, identity)",
)
async def gate(slug: str, db: AsyncSession = Depends(get_db)) -> Optional[GateResponse]:
    """The gate block every result of this lens is stamped with, and the recorded decision when there is one.

    NO_GO reads back exactly like GO and is a complete, publishable outcome
    (BR-003) — not an error state and not an absence.
    """
    from ....services.jlens_band_report import GateDecision, GateRecord
    from ....services.jlens_band_service import load_gate

    ref = next((a for a in _service().list_artifacts() if a.slug == slug), None)
    if ref is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No conformant J-lens artifact directory named {slug!r}",
        )

    stored = load_gate(ref.directory)
    if stored is None:
        return None
    block = await gate_block_for(db, ref)
    decision = GateDecision(stored["decision"])
    record = GateRecord(model_id=stored.get("model_id", slug), decision=decision,
                        rationale=stored.get("rationale", ""), band_report=None)  # type: ignore[arg-type]
    return GateResponse(
        gate=block.to_dict(),
        model_id=stored.get("model_id", slug),
        decision=decision.value,
        rationale=stored.get("rationale", ""),
        # READ FROM THE RULE, NOT THE FILE: a stored `blocking` was computed by whatever rule wrote it (a pre-050
        # GO-AT-LARGER-SCALE file says `true`), and D18 decides it now.
        blocking=record.is_blocking(),
        has_bands=stored.get("has_bands", False),
        legacy_unbound=stored.get("legacy_unbound"),
        bound=stored.get("bound"),
        decided_by=stored.get("decided_by"),
        decided_at=stored.get("decided_at"),
        approval_id=stored.get("approval_id"),
    )


# ── 050 P4: overrides of a blocked gate (FR-050.13 to FR-050.17; D20) ─────────────────────────────────────────


class OverrideRequest(BaseModel):
    """Run BR-104 work of one path class on a lens whose gate blocks it. From the UI the grant is written at once;
    from an agent it waits for the operator (`acknowledge_jlens_ungated`)."""

    slug: str = Field(..., min_length=1, description="The lens (artifact slug) the override is for")
    path_class: Literal["intervention", "watchlist", "annotation", "decomposition", "export_miserver", "export_hf"] = \
        Field(..., description="The BR-104 use the override covers; one approval stands per lens file and use (D20)")
    reason: str = Field(..., min_length=1, max_length=2000, description="Why this lens may be used while blocked")


class OverrideRecordAnswer(BaseModel):
    approval_id: str
    approved_at: Optional[str] = None
    reason: str
    lens_sha256: str
    path_class: str
    slug: str
    requested_by: Optional[str] = None
    decided_in: str = "miworkbench"
    revoked_at: Optional[str] = None
    revoke_reason: Optional[str] = None
    standing: Optional[bool] = None


class OverrideGrantAnswer(BaseModel):
    """`granted`: written now; `standing`: one already stands for this lens file and use; `not_needed`: the gate does
    not block this use. `gate` is the lens's block with the override it now runs under."""

    status: Literal["granted", "standing", "not_needed"] = code_set("jlens_override_grant_status")
    override: Optional[OverrideRecordAnswer] = None
    gate: Dict[str, Any]


class OverrideRevokeRequest(BaseModel):
    reason: str = Field(..., min_length=1, max_length=2000, description="Why the override ends")


class OverrideListAnswer(BaseModel):
    overrides: List[OverrideRecordAnswer]


def _ref_by_slug(slug: str) -> Any:
    ref = next((a for a in _service().list_artifacts() if a.slug == slug), None)
    if ref is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND,
                            detail=f"No conformant J-lens artifact directory named {slug!r}")
    return ref


_OVERRIDE_PENDING = {202: {"model": PendingApprovalAnswer, "description": "An agent's request, filed for the operator"}}
#: `POST /overrides` also answers 200 (`standing`, `not_needed`): declared, so the contract carries every status it sends.
_OVERRIDE_ANSWERS = {200: {"model": OverrideGrantAnswer,
                           "description": "One already stands for this lens file and use, or the gate does not block it"},
                     **_OVERRIDE_PENDING}


@router.post(
    "/overrides",
    response_model=OverrideGrantAnswer,
    status_code=status.HTTP_201_CREATED,
    summary="Override a blocked J-lens gate for one use (the operator at once; an agent's waits)",
    responses=_OVERRIDE_ANSWERS,
)
async def request_override(body: OverrideRequest, http_request: Request, response: Response,
                           db: AsyncSession = Depends(get_db)) -> OverrideGrantAnswer:
    from starlette.concurrency import run_in_threadpool

    from ....services import jlens_gate, jlens_overrides
    from ....services.jlens_gate import PathClass

    ref = _ref_by_slug(body.slug)
    row = await _model_for_lens(db, ref)
    if row is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND,
                            detail=f"No model row names the lens {body.slug!r}, so its gate cannot be judged")
    path_class = PathClass(body.path_class)
    try:
        try:
            block = await run_in_threadpool(jlens_gate.evaluate, row, ref, path_class, acknowledge=True,
                                            reason=body.reason, standing=jlens_overrides.standing)
        except jlens_gate.OverrideNeeded as need:
            if http_request.headers.get(AGENT_HEADER) is not None:
                raise await jlens_overrides.file_request(need, requested_by_of(http_request)) from None
            record = await run_in_threadpool(jlens_overrides.grant_operator, need)
            block = need.block.model_copy(update={"override": record})
            return OverrideGrantAnswer(status="granted", override=OverrideRecordAnswer(**record),
                                       gate=block.to_dict())
    except jlens_gate.JLensRefusal as refusal:
        raise refusal.to_http() from refusal
    except ModelNotAvailable as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT,
                            detail=f"The model's weights are not on disk, so the lens cannot be judged: {exc}") from exc
    response.status_code = status.HTTP_200_OK
    if block.override is not None:
        return OverrideGrantAnswer(status="standing", override=OverrideRecordAnswer(**block.override),
                                   gate=block.to_dict())
    return OverrideGrantAnswer(status="not_needed", gate=block.to_dict())


@router.post(
    "/overrides/{approval_id}/revoke",
    response_model=OverrideRecordAnswer,
    summary="Revoke a standing J-lens override (the operator at once; an agent's waits); stops new runs only",
    responses=_OVERRIDE_PENDING,
)
async def revoke_override(approval_id: str, body: OverrideRevokeRequest,
                          http_request: Request) -> OverrideRecordAnswer:
    from starlette.concurrency import run_in_threadpool

    from ....services import jlens_gate, jlens_overrides

    try:
        if http_request.headers.get(AGENT_HEADER) is not None:
            raise await jlens_overrides.file_revocation(approval_id, body.reason, requested_by_of(http_request))
        return OverrideRecordAnswer(**await run_in_threadpool(jlens_overrides.revoke_operator, approval_id,
                                                              body.reason))
    except jlens_gate.JLensRefusal as refusal:
        raise refusal.to_http() from refusal


@router.get(
    "/overrides",
    response_model=OverrideListAnswer,
    summary="Every J-lens override grant, newest first, with revoked_at and whether it stands",
)
async def list_overrides(slug: Optional[str] = None) -> OverrideListAnswer:
    from starlette.concurrency import run_in_threadpool

    from ....services import jlens_overrides

    rows = await run_in_threadpool(jlens_overrides.list_for, slug)
    return OverrideListAnswer(overrides=[OverrideRecordAnswer(**r) for r in rows])


class ReadoutResponse(BaseModel):
    """Non-streaming envelope: the meta message plus its token messages.

    CONTAINS a meta message rather than INHERITING one. Subclassing
    LensMetaMessage carried its `kind: "meta"` discriminator onto the envelope,
    so the response announced itself as a meta message while also carrying a
    `tokens` array — a client dispatching on `kind` would mis-handle it, in the
    one format this feature exists to conform to.

    A streaming transport (SSE/WebSocket) can be added later without changing
    the message shapes, which is the point of adopting the upstream format.
    """

    meta: LensMetaMessage
    tokens: List[LensTokenMessage]


# Validation is cached per (slug, mtime, size). Without this, EVERY Jacobian
# readout re-runs the suite — including the SEMANTIC check, which is itself a
# full readout — so each request paid for two readouts plus a revalidation. The
# key includes mtime and size so a replaced artifact is revalidated rather than
# served on a stale verdict.
_VALIDATION_CACHE: Dict[tuple, Any] = {}


def _validated_report(loaded: Any, artifact_id: Optional[str]):
    """Locate and validate the artifact for THIS model, or refuse.

    WEIGHT IDENTITY IS PART OF THE CHECK (BR-031, FPRD §3.4). The artifact slug
    is derived from the repo id, so an artifact fitted for a base model has a
    different slug from its instruction-tuned variant. Accepting an
    `artifact_id` that does not match this model's own slug would serve a lens
    fitted for DIFFERENT WEIGHTS — which produces a complete, plausible readout
    and is undetectable downstream. Checking the model NAME alone is what makes
    that mistake easy, so the comparison is on the slug the fit would produce.

    The SEMANTIC check runs here because it needs the loaded model; the two
    consumer-interop classes cannot run without a live external consumer and are
    reported NOT_RUN, which is why serving is gated on `serviceable` rather than
    `passed`.
    """
    from ....services.jlens_artifact_service import slug_for

    service = _service()
    expected = slug_for(loaded.name)
    # ENH-016 B5: `artifact_id` is a LENS ID, `<model-slug>` (the default) or `<model-slug>@<variant>`; the model part
    # must be this model's own slug, exactly as before.
    try:
        lens_key = _lens_key(loaded.name, artifact_id)
    except ValueError:
        raise ArtifactNotValidated(
            f"artifact {artifact_id!r} was not fitted for {loaded.name} "
            f"(expected slug {expected!r} or {expected}@<variant>). A lens fitted for different weights "
            "produces a complete, plausible readout that is wrong."
        ) from None

    ref = service.find(lens_key)
    if ref is None:
        raise FileNotFoundError(
            f"No J-lens artifact {artifact_id or expected!r} for {loaded.name}. The logit lens needs none; "
            "the Jacobian lens does — fit and validate one first."
        )

    stat = ref.lens_path.stat()
    # The inode is in the key since ENH-016 B5: `set_default` swaps two lens files between two ids by rename, and a
    # verdict cached for one id must not be served for the other file now under it.
    key = (ref.slug, stat.st_ino, stat.st_mtime_ns, stat.st_size, loaded.d_model, loaded.n_layers)
    cached = _VALIDATION_CACHE.get(key)
    if cached is not None:
        return cached

    # THE ARTIFACT IS THE AUTHORITY ON WHICH LAYERS IT HAS, not the model's
    # config. `range(loaded.n_layers)` demanded a full-stack fit, so every
    # PARTIAL fit failed STRUCTURAL with "missing layers [0..23]" and could
    # never be served — while the fit API, the MCP tool and the UI all accept a
    # layer subset. The product offered something it then refused to honour.
    #
    # Deriving the expectation from the payload does not weaken the check: a
    # matrix of the wrong shape, a non-square one, or a non-integer key still
    # fails, and reading out at a layer the artifact lacks is refused at read
    # time by the transport rather than papered over here.
    # HONOUR THE VERDICT RECORDED AT PUBLISH TIME, when it describes this exact
    # file. The fit validated the artifact with a fixture the caller chose for
    # the layers they fitted, and that verdict was being thrown away: this path
    # re-validated with its own hard-coded fixture, which targets mid-stack and
    # therefore asks a question a top-of-stack partial fit was never fitted to
    # answer. A published, semantically-valid artifact was refused for failing
    # a different test than the one it passed.
    #
    # `stored_report` returns None if the lens file changed since — a swapped
    # artifact is revalidated rather than served on a stale verdict.
    stored = service.stored_report(ref)
    if stored is not None:
        report = _StoredReport(stored)
        _VALIDATION_CACHE[key] = report
        return report

    payload = service._load_payload(ref)  # noqa: SLF001 - same package concern
    present = sorted(int(k) for k in payload) if isinstance(payload, dict) else []

    report = service.validate(
        ref,
        d_model=loaded.d_model,
        expected_layers=present or range(loaded.n_layers),
        n_vocab=loaded.n_vocab,
        semantic_result=_semantic_check(loaded, ref, present),
    )
    _VALIDATION_CACHE[key] = report
    return report


class _StoredReport:
    """A published verdict, presented with the same surface as a fresh one.

    Only the fields consumers actually read are reconstructed. Rebuilding a real
    ValidationReport would mean re-deriving `serviceable` from parsed enum
    strings, which is a second implementation of the rule that decides whether
    an artifact may be served — and two implementations of that rule is exactly
    how one of them ends up wrong.
    """

    def __init__(self, stored: Dict[str, Any]) -> None:
        self._stored = stored
        self.passed = bool(stored.get("passed"))
        self.serviceable = bool(stored.get("serviceable"))
        self.results = stored.get("results", [])

    def summary(self) -> str:
        return self._stored.get("summary", "recorded at publish time")

    def failing_detail(self) -> str:
        """Which classes failed, and why — so a refusal is actionable."""
        bad = [
            f"{r.get('check')}: {r.get('detail')}"
            for r in self.results
            if r.get("status") == "fail"
        ]
        return "; ".join(bad) or self.summary()


def _semantic_check(loaded: Any, ref: Any, present: Optional[Sequence[int]] = None):
    """The SEMANTIC acceptance gate on a committed artifact (ENH-016 B3): `jlens_pass_at_k.gate_check`.

    The lens's multihop pass@10 over the reference's vendored multihop set must be STRICTLY GREATER than the logit
    lens's over the same layers (the layers the artifact has). Structure can be perfect while content is absent — a
    shuffled or zero-initialised J is the right shape and passes every other local class — and such a lens recovers no
    more hidden intermediates than J = I does. The readout cases file's single case (spider by default; the model's own
    when the file has one, 051 FR-051.5a) is run and recorded as an INFORMATIONAL row only: one item refused good
    lenses, and no lens for Llama-3.1-8B surfaces it.
    """
    from ....services.jlens_pass_at_k import gate_check
    from ....services.jlens_readout_cases import semantic_case
    from ....services.jlens_readout_service import JacobianTransport, ReadoutService

    service = _service()
    payload = service._load_payload(ref)  # noqa: SLF001 - same package concern
    if payload is None:
        from ....services.jlens_validation import CheckClass, CheckResult, CheckStatus

        return CheckResult(
            CheckClass.SEMANTIC, CheckStatus.FAIL, "artifact did not deserialize"
        )

    jacobians = {int(k): v for k, v in payload.items()}
    readout = ReadoutService(
        model=loaded.model,
        tokenizer=loaded.tokenizer,
        structure=loaded.structure,
        unembedding=loaded.unembedding,
        model_name=loaded.name,
    )
    # Scales travel here too: a check run against an unscaled lens is not checking the artifact anyone will load.
    transport = JacobianTransport(jacobians, scales=service.layer_scales(ref))
    layers = sorted(present) if present else sorted(jacobians)
    case = semantic_case(getattr(loaded, "name", None))
    return gate_check(readout, transport, layers, informational_probe=case.probe())


class ReadoutAccepted(BaseModel):
    """A queued readout. The result arrives via the task, not this response.

    202, not 200: the readout has been ACCEPTED and not performed. Returning a
    body that looked like a readout would be the same lie the 501 refused to
    tell.
    """

    #: The gate the lens is in (050 FR-050.12): rung 0 stays open in every state and says which.
    gate: Optional[Dict[str, Any]] = None
    task_id: str
    model_id: str
    status: str = "queued"


@router.post(
    "/readout",
    response_model=ReadoutAccepted,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Queue a position x layer lens readout",
    dependencies=[require_consumed_approval("jlens_readout")],
    responses=gated_responses(ReadoutAccepted, status_code=status.HTTP_202_ACCEPTED),
)
async def readout(
    request: ReadoutRequest, db: AsyncSession = Depends(get_db)
) -> ReadoutAccepted:
    """Queue a readout and return its task id. Poll `/jlens/readout/{task_id}`.

    ASYNCHRONOUS BECAUSE IT MEASURABLY HAD TO BE. Bound synchronously, this
    endpoint 502'd at the ingress twice on a real model — 64.9s and 54.0s
    against nginx's 60s ceiling — because a J-space readout needs the whole
    model resident for its forward pass and loading it takes about a minute on
    CPU. Raising the proxy timeout would not bound it: readout cost is
    O(positions x layers x top_n) ON TOP of the load.

    Queueing also puts the readout in the process that can CACHE the loaded
    model across requests. A cache in the API process cannot help the worker
    and vice versa, so this is what makes the first-load cost payable once.

    Every other model-bound operation here already works this way.
    """
    from ....models.model import Model
    from ....workers.jlens_readout_tasks import compute_readout

    result = await db.execute(select(Model).where(Model.id == request.model_id))
    if result.scalar_one_or_none() is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No model with id {request.model_id!r}",
        )

    from ....workers import jlens_progress

    gpu_request = resolve_gpu_request(request.gpu, can_split=True)
    task = gpu_delay(compute_readout)(
        model_id=request.model_id,
        prompt=request.prompt,
        types=list(request.types),
        layers=request.layers,
        top_n=request.top_n,
        artifact_id=request.artifact_id,
        gpu_request=gpu_request,
        unload_after=request.unload_after,
    )
    # A ROW, SO THE CARD HAS SOMEWHERE TO BE RECORDED. The readout used to
    # capture on "any resident copy, else the CPU" and opened no row; it now
    # loads onto a GPU, and a job holding a card belongs in Active Operations.
    # `jlens_progress.READOUT` and the panel's label for it already existed.
    # `unload_after` rides beside `gpu`: a re-run that silently flipped it would
    # either strand a model on a card or pay a load the caller chose to avoid.
    jlens_progress.open_row(
        jlens_progress.READOUT,
        request.model_id,
        task.id,
        retry_params={"gpu": gpu_request, "unload_after": request.unload_after},
    )
    return ReadoutAccepted(task_id=task.id, model_id=request.model_id,
                           gate=await rung0_gate(db, request.model_id, request.artifact_id))


#: What a J-lens task returns, as Celery SUCCESS, when it did not build: `refuses_terminal_row` (`skipped`) and
#: `jlens_progress.owns_its_failure` (`cancelled`, or `failed` when its GPU lease was lost).
RETURNED_WITHOUT_BUILDING = ("skipped", "cancelled", "failed")


def returned_without_building(payload: Any) -> Optional[str]:
    """The poll's `error` text when a SUCCESS payload is such a return, else None. The poll answers it as `FAILURE`
    with that text: a terminal state every caller already ends on (the panel's `pollReadout` ends on SUCCESS or
    FAILURE only, and so do the MCP polls' documented states), never an empty result read as "found nothing", nor a
    500 (046-2 review round 1, finding 5; round 2, finding 2: a status of its own left the panel polling 10 min)."""
    if isinstance(payload, dict) and payload.get("status") in RETURNED_WITHOUT_BUILDING:
        why = payload.get("detail") or payload.get("reason")
        return f"the task returned without building: {payload['status']}" + (f" ({why})" if why else "")
    return None


class ReadoutResult(BaseModel):
    """A readout task's state, and its payload once ready.

    `readout` is null until the task succeeds. A caller that treats a pending
    task as an empty readout reproduces exactly the confusion this feature
    exists to prevent, so `status` is always present and always authoritative.
    """

    task_id: str
    status: str
    stage: Optional[str] = None
    readout: Optional[ReadoutResponse] = None
    error: Optional[str] = None
    #: Part C gap 8: `detail=summary` answers this instead of `readout` (null then): per position asked, per lens
    #: type, per layer, the top-k tokens and the requested tokens' ranks (`services.jlens_readout_views.summary`).
    summary: Optional[Dict[str, Any]] = None
    #: Part C gap 8: with `detail=full` and a page asked (`position_offset`/`position_limit`/`positions`), the page.
    page: Optional[Dict[str, Any]] = None


@router.get(
    "/readout/{task_id}",
    response_model=ReadoutResult,
    summary="Poll a queued readout",
)
async def readout_result(
    task_id: str,
    detail: Literal["full", "summary"] = Query(
        "full", description="full: the whole readout (the UI's view). summary: per layer the top-k tokens and the "
                            "requested tokens' ranks, for the positions asked (the last by default)"),
    top_k: int = Query(5, ge=1, le=100, description="summary: tokens kept per layer"),
    tokens: Optional[List[str]] = Query(None, description="summary: tokens whose rank to report at every layer"),
    positions: Optional[List[int]] = Query(
        None, description="Token positions (negative counts from the end). summary default: the last; full default: all"),
    position_offset: int = Query(0, ge=0, description="full: first position of the page"),
    position_limit: Optional[int] = Query(None, ge=1, description="full: positions in the page; omit for all"),
) -> ReadoutResult:
    """Report a readout task's state.

    A FAILED task reports its reason rather than an empty readout — the
    distinction the 501 was protecting and that survives here.

    Part C gap 8: a whole readout is 300-750 KB. `detail=summary` answers a compact view under `summary` (`readout`
    null); `detail=full` with `positions` / `position_offset` / `position_limit` answers one page under `readout`
    with its bounds under `page`. With no parameters the answer is the whole readout, as the panel reads it.
    """
    import asyncio

    from ....core.celery_app import celery_app

    def _read():
        async_result = celery_app.AsyncResult(task_id)
        return async_result.state, async_result.info

    state, info = await asyncio.to_thread(_read)

    if state == "SUCCESS":
        stopped = returned_without_building(info)
        if stopped is not None:
            return ReadoutResult(task_id=task_id, status="FAILURE", error=stopped)
        from ....services import jlens_readout_views

        if detail == "summary":
            return ReadoutResult(task_id=task_id, status=state, summary=jlens_readout_views.summary(
                info, top_k=top_k, tokens=tokens, positions=positions))
        if positions is not None or position_offset or position_limit is not None:
            paged, bounds = jlens_readout_views.page(info, positions=positions, offset=position_offset,
                                                     limit=position_limit)
            return ReadoutResult(task_id=task_id, status=state, readout=ReadoutResponse(**paged), page=bounds)
        return ReadoutResult(
            task_id=task_id, status=state, readout=ReadoutResponse(**info)
        )
    if state == "FAILURE":
        return ReadoutResult(task_id=task_id, status=state, error=str(info))
    return ReadoutResult(
        task_id=task_id,
        status=state,
        stage=(info or {}).get("stage") if isinstance(info, dict) else None,
    )


class ProbeAccepted(BaseModel):
    """Queued probe. Same two-step contract as the readout, for the same reason."""

    #: The gate the lens is in (050 FR-050.12): rung 0 stays open in every state and says which.
    gate: Optional[Dict[str, Any]] = None
    task_id: str
    model_id: str
    status: str = "queued"


class ProbeResult(BaseModel):
    """A polled probe. `scores` is null until `status` is SUCCESS."""

    task_id: str
    status: str
    stage: Optional[str] = None
    scores: Optional[List[ProbeScore]] = None
    #: Which mode produced these numbers. Probe and full-ranking scores can
    #: disagree, so an analysis that does not say which it used cannot be
    #: compared against one that does (BR-008).
    mode: Optional[str] = None
    lens_type: Optional[str] = None
    error: Optional[str] = None


@router.post(
    "/probe",
    response_model=ProbeAccepted,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Score named directions without ranking the vocabulary",
    dependencies=[require_consumed_approval("jlens_probe")],
    responses=gated_responses(ProbeAccepted, status_code=status.HTTP_202_ACCEPTED),
)
async def probe(
    request: ProbeRequest, db: AsyncSession = Depends(get_db)
) -> ProbeAccepted:
    """Probe mode (BR-008).

    Distinct from the full ranked readout: the two can disagree because ranking
    applies a data-dependent normalisation this does not, so which mode is
    canonical is RECORDED on the result rather than left to the caller.

    Queued rather than inline for the readout's measured reason — a real model
    takes about a minute to load, and nginx gives up at 60s.
    """
    from ....models.model import Model
    from ....workers.jlens_probe_tasks import compute_probe

    result = await db.execute(select(Model).where(Model.id == request.model_id))
    if result.scalar_one_or_none() is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No model with id {request.model_id!r}",
        )

    from ....workers import jlens_progress

    gpu_request = resolve_gpu_request(request.gpu, can_split=True)
    task = gpu_delay(compute_probe)(
        model_id=request.model_id,
        prompt=request.prompt,
        tokens=request.tokens,
        layers=request.layers,
        artifact_id=request.artifact_id,
        gpu_request=gpu_request,
    )
    # A ROW for the card, for the readout's reason.
    jlens_progress.open_row(
        jlens_progress.PROBE,
        request.model_id,
        task.id,
        retry_params={"gpu": gpu_request},
    )
    return ProbeAccepted(task_id=task.id, model_id=request.model_id,
                         gate=await rung0_gate(db, request.model_id, request.artifact_id))


@router.get(
    "/probe/{task_id}",
    response_model=ProbeResult,
    summary="Poll a queued probe",
)
async def probe_result(task_id: str) -> ProbeResult:
    """Poll a probe. A FAILURE carries its REASON, never an empty score list.

    An empty `scores` on a failed task is indistinguishable from a real probe
    that found nothing — the confusion this whole feature exists to prevent.
    """
    from celery.result import AsyncResult

    from ....core.celery_app import celery_app

    async_result = AsyncResult(task_id, app=celery_app)
    state = async_result.state

    if state == "SUCCESS":
        payload = async_result.result or {}
        stopped = returned_without_building(payload)
        if stopped is not None:
            return ProbeResult(task_id=task_id, status="FAILURE", error=stopped)
        return ProbeResult(
            task_id=task_id,
            status="SUCCESS",
            scores=[ProbeScore(**row) for row in payload.get("scores", [])],
            mode=payload.get("mode"),
            lens_type=payload.get("lens_type"),
        )
    if state == "FAILURE":
        return ProbeResult(
            task_id=task_id, status="FAILURE", error=str(async_result.info)
        )

    info = async_result.info if isinstance(async_result.info, dict) else {}
    return ProbeResult(task_id=task_id, status=state, stage=info.get("stage"))


class DecomposeAccepted(BaseModel):
    """Queued decomposition. Same two-step contract as the readout and the probe."""

    task_id: str
    model_id: str
    #: The seed the control will use — returned at SUBMIT, so a caller holds the one
    #: number that makes the result reproducible before it even exists (BR-009).
    control_seed: int
    status: str = "queued"


# ── ENH-016 055 FR-2 (D13; PD-055-9): the price check, FIRST in the route's dependencies ────────────────────────────


def require_within_budget(operation: Any) -> Any:
    """A route dependency that prices the request (`services/jlens_price_check.check_price`) and refuses
    `jlens_over_budget` or `jlens_unpriced` BEFORE the gate and the approval: a refused request queues nothing and
    spends no approval. Listed first in `/decompose` and `/template-lens`. A body that does not validate, or names no
    model row, is left to the handler's own 422/404."""
    from pydantic import ValidationError

    from ....core.approval_gate import read_json_body
    from ....services import jlens_price_check

    async def dependency(request: Request, db: AsyncSession = Depends(get_db)) -> None:
        from ....models.model import Model

        model_cls = {"decomposition": DecomposeRequest, "template_lens_build": TemplateLensRequest}[operation.value]
        raw = await read_json_body(request)
        if not isinstance(raw, dict):
            return
        try:
            body = model_cls(**raw).model_dump()  # I55-D3: the handler's own body model validates it
        except (ValidationError, TypeError):
            return
        row = (await db.execute(select(Model).where(Model.id == body["model_id"]))).scalar_one_or_none()
        if row is None:
            return
        try:
            request.state.jlens_price = jlens_price_check.check_price(operation, row, body)
        except jlens_price_check.JLensRefusal as refusal:
            raise refusal.to_http() from refusal

    dependency.is_require_within_budget = True  # type: ignore[attr-defined]
    dependency.jlens_operation = operation.value  # type: ignore[attr-defined]
    return Depends(dependency)


class DecomposeResult(BaseModel):
    """A polled decomposition. `decompositions` is null until `status` is SUCCESS."""

    task_id: str
    status: str
    stage: Optional[str] = None
    decompositions: Optional[List[Dict[str, Any]]] = None
    mode: Optional[str] = None
    lens_type: Optional[str] = None
    #: The gate the decomposition ran under (050 FR-050.10), as the worker stamped it. Without this field the
    #: response model filtered the worker's stamp out of every poll.
    gate: Optional[Dict[str, Any]] = None
    error: Optional[str] = None


@router.post(
    "/decompose",
    response_model=DecomposeAccepted,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Sparse decomposition of a residual into lens directions (gradient pursuit)",
    dependencies=[require_within_budget(_OP.DECOMPOSITION), require_jlens_gate(PathClass.DECOMPOSITION),
                  require_consumed_approval("jlens_decompose")],
    responses=gated_responses(DecomposeAccepted, status_code=status.HTTP_202_ACCEPTED),
)
async def decompose(
    request: DecomposeRequest, http_request: Request, db: AsyncSession = Depends(get_db)
) -> DecomposeAccepted:
    """Readout mode (c) (BR-008, 022 task 6.3): a sparse NON-NEGATIVE combination of at
    most `k` lens directions that reconstructs the residual, by gradient pursuit — NOT
    the top k by inner product, which on a correlated frame spends the budget on
    near-duplicates of one component.

    Every result carries its provenance (k, solver, parameters, iterations, convergence
    criterion, CONTROL SEED) and an explained-variance figure as an EXCESS over a
    size-matched random direction (BR-009). Queued, for the readout's measured reason.
    """
    import secrets

    from ....models.model import Model
    from ....workers import jlens_progress
    from ....workers.jlens_probe_tasks import compute_decomposition

    result = await db.execute(select(Model).where(Model.id == request.model_id))
    if result.scalar_one_or_none() is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No model with id {request.model_id!r}",
        )
    seed = request.control_seed if request.control_seed is not None else secrets.randbelow(2**31)
    gpu_request = resolve_gpu_request(request.gpu, can_split=True)
    task = gpu_delay(compute_decomposition)(
        model_id=request.model_id,
        prompt=request.prompt,
        layers=request.layers,
        positions=request.positions,
        k=request.k,
        max_iterations=request.max_iterations,
        control_seed=seed,
        artifact_id=request.artifact_id,
        gpu_request=gpu_request,
        gate_ticket=gate_of(http_request).ticket(),
    )
    jlens_progress.open_row(
        jlens_progress.DECOMPOSE,
        request.model_id,
        task.id,
        retry_params={"gpu": gpu_request},
    )
    return DecomposeAccepted(task_id=task.id, model_id=request.model_id, control_seed=seed)


@router.get(
    "/decompose/{task_id}",
    response_model=DecomposeResult,
    summary="Poll a queued decomposition",
)
async def decompose_result(task_id: str) -> DecomposeResult:
    """A FAILURE carries its reason, never an empty decomposition list."""
    from celery.result import AsyncResult

    from ....core.celery_app import celery_app

    async_result = AsyncResult(task_id, app=celery_app)
    state = async_result.state
    if state == "SUCCESS":
        payload = async_result.result or {}
        stopped = returned_without_building(payload)
        if stopped is not None:
            return DecomposeResult(task_id=task_id, status="FAILURE", error=stopped)
        return DecomposeResult(
            task_id=task_id,
            status="SUCCESS",
            decompositions=payload.get("decompositions", []),
            mode=payload.get("mode"),
            lens_type=payload.get("lens_type"),
            gate=payload.get("gate"),
        )
    if state == "FAILURE":
        return DecomposeResult(task_id=task_id, status="FAILURE", error=str(async_result.info))
    info = async_result.info if isinstance(async_result.info, dict) else {}
    return DecomposeResult(task_id=task_id, status=state, stage=info.get("stage"))


class TemplateLensRequest(BaseModel):
    """Template lens for multi-token concepts (BR-023, 027 task 4.3)."""

    model_id: str
    #: phrase -> contexts in which the phrase is the natural continuation.
    vocabulary: Dict[str, List[str]] = Field(..., min_length=1, max_length=32)
    baseline_contexts: List[str] = Field(..., min_length=8, max_length=512)
    layers: List[int] = Field(..., min_length=1, max_length=8)
    ridge: float = Field(0.1, gt=0, le=10)
    filter_words: List[str] = Field(default_factory=list, max_length=256)
    gpu: GpuRequestStr = Field(AUTO, description=GPU_REQUEST_DESCRIPTION)

    @model_validator(mode="after")
    def _bounded(self) -> "TemplateLensRequest":
        if len(self.vocabulary) * len(self.layers) > 64:
            raise ValueError(
                "phrases x layers > 64: every direction is a d_model vector in the result"
            )
        empty = [p for p, ctx in self.vocabulary.items() if not ctx]
        if empty:
            raise ValueError(f"phrases with no contexts: {empty}")
        if any(len(ctx) > 256 for ctx in self.vocabulary.values()):
            raise ValueError("at most 256 contexts per phrase")
        return self


class PriceCheckRequest(BaseModel):
    """A decomposition's or template-lens build's request body, priced without starting it (055 FR-2, FR-5)."""

    operation: Literal["decomposition", "template_lens_build"]
    request: Dict[str, Any] = Field(..., description="The body that would be sent to /decompose or /template-lens")


@router.post("/price-check", summary="Price a decomposition or template-lens build against its budget, starting nothing",
             responses={200: {"model": JL.PriceCheckAnswer, "description": "The price, the budget and the setting"}})
async def price_check(body: PriceCheckRequest, db: AsyncSession = Depends(get_db)) -> Dict[str, Any]:
    """`within_budget` with the price, the budget and the setting; a price over budget answers 200 with
    `within_budget: false` (the start route refuses it `jlens_over_budget`). `jlens_unpriced` when no price can be
    stated. Never queues anything."""
    from pydantic import ValidationError

    from ....models.model import Model
    from ....services import jlens_price_check
    from ....services.jlens_watchlist import OperationClass

    op = OperationClass(body.operation)
    model_cls = DecomposeRequest if op is OperationClass.DECOMPOSITION else TemplateLensRequest
    try:
        parsed = model_cls(**body.request).model_dump()
    except ValidationError as exc:
        raise HTTPException(status_code=422, detail=exc.errors(include_url=False, include_context=False))
    row = (await db.execute(select(Model).where(Model.id == parsed["model_id"]))).scalar_one_or_none()
    if row is None:
        raise HTTPException(status_code=404, detail=f"No model with id {parsed['model_id']!r}")
    try:
        price = jlens_price_check.check_price(op, row, parsed)
    except jlens_price_check.JLensRefusal as refusal:
        if refusal.code != "jlens_over_budget":
            raise refusal.to_http() from refusal
        return {**{k: v for k, v in refusal.details.items() if k != "model_id"}, "within_budget": False}
    return {**price.as_dict(), "within_budget": True}


class TemplateLensAccepted(BaseModel):
    #: The gate the lens is in (050 FR-050.12): rung 0 stays open in every state and says which.
    gate: Optional[Dict[str, Any]] = None
    task_id: str
    model_id: str
    status: str = "queued"


@router.post(
    "/template-lens",
    response_model=TemplateLensAccepted,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Build template-lens directions for multi-token phrases (forward passes only)",
    dependencies=[require_within_budget(_OP.TEMPLATE_LENS_BUILD), require_consumed_approval("build_jlens_template_lens")],
    responses=gated_responses(TemplateLensAccepted, status_code=status.HTTP_202_ACCEPTED),
)
async def template_lens(
    request: TemplateLensRequest, db: AsyncSession = Depends(get_db)
) -> TemplateLensAccepted:
    """BR-023: for each phrase, average the final-position residual over its contexts,
    mean-centre against the baseline, whiten by the regularised inverse covariance.
    Returns a task id; poll `/template-lens/{task_id}`. The result carries the source
    paper's three failure modes as `limitations`."""
    from ....models.model import Model
    from ....workers import jlens_progress
    from ....workers.jlens_probe_tasks import compute_template_lens

    result = await db.execute(select(Model).where(Model.id == request.model_id))
    if result.scalar_one_or_none() is None:
        raise HTTPException(status_code=404, detail=f"No model with id {request.model_id!r}")
    gpu_request = resolve_gpu_request(request.gpu, can_split=True)
    task = gpu_delay(compute_template_lens)(
        model_id=request.model_id,
        vocabulary=request.vocabulary,
        baseline_contexts=request.baseline_contexts,
        layers=request.layers,
        ridge=request.ridge,
        filter_words=request.filter_words,
        gpu_request=gpu_request,
    )
    jlens_progress.open_row(
        jlens_progress.TEMPLATE_LENS, request.model_id, task.id, retry_params={"gpu": gpu_request}
    )
    return TemplateLensAccepted(task_id=task.id, model_id=request.model_id,
                                gate=await rung0_gate(db, request.model_id))


@router.get("/template-lens/{task_id}", summary="Poll a template-lens build", responses={200: {"model": JL.TemplateLensPoll, "description": "The build's state, and its templates once done"}})
async def template_lens_result(task_id: str) -> Dict[str, Any]:
    from celery.result import AsyncResult

    from ....core.celery_app import celery_app

    async_result = AsyncResult(task_id, app=celery_app)
    state = async_result.state
    if state == "SUCCESS":
        return {"task_id": task_id, "status": "SUCCESS", **(async_result.result or {})}
    if state == "FAILURE":
        return {"task_id": task_id, "status": "FAILURE", "error": str(async_result.info)}
    info = async_result.info if isinstance(async_result.info, dict) else {}
    return {"task_id": task_id, "status": state, "stage": info.get("stage")}


# ── annotation, interventions, watchlists, replication ─────────────────────
#
# These four services were implemented, unit-tested and documented while NO
# user or agent could call any of them — the same shape as the 16 MCP tools
# this project once shipped registered with nothing. The reachability harness
# does not catch it, because a harness asserts the surfaces that EXIST.


class AnnotateRequest(GateOverrideFields):
    """Annotate one SAE feature's decoder direction (BR-012..015)."""

    #: All three are OPTIONAL and resolved from `feature_id` when omitted.
    #:
    #: The caller who wants this is looking at a FEATURE, and a feature knows
    #: its own SAE, that SAE's model and its layer. Demanding they be restated
    #: made the endpoint unusable from the one screen where features live —
    #: the modal has `training_id` and `neuron_index`, not these.
    model_id: Optional[str] = None
    sae_id: Optional[str] = None
    layer: Optional[int] = None
    #: A miWorkbench feature id (`feat_sae_<sae>_<index>`), or a bare index when
    #: sae_id is given explicitly.
    feature_id: str
    #: OPTIONAL now. Omit it and the server resolves this feature's decoder
    #: column from `sae_id`. A d_model vector is not something a browser can
    #: produce, so requiring it here is what kept this endpoint UI-less.
    direction: Optional[List[float]] = None
    label_tokens: List[str] = []
    top_k: int = 8
    #: WHICH weight surface (BR-015, 024 task 4.1): the DECODER direction (what the
    #: feature writes) or the ENCODER direction (what it reads). Separate readouts,
    #: because one readout of both hides the transformation the feature performs.
    surface: Literal["decoder", "encoder"] = "decoder"
    #: 055 route A: the J-lens to read through (a lens id, any case); omitted = the model's default lens. No usable
    #: lens is refused `jlens_sweep_no_lens`; an annotation never falls back to the logit lens.
    artifact_id: Optional[str] = Field(None, max_length=200)


class AnnotationResponse(BaseModel):
    feature_id: str
    surface: str = "decoder"
    layer: int
    lens_kurtosis: Optional[float]
    #: UNKNOWN when no band report exists for this model. That is a real
    #: answer, not a failure: without boundaries measured HERE there is no
    #: principled middle of the stack to classify against.
    workspace_class: str
    top_tokens: List[str]
    disagreement_score: Optional[float] = None
    has_disagreement: bool = False
    #: Rung 0. Carried so a caller cannot receive an annotation stripped of
    #: what it is (BR-019).
    evidence_rung: int = 0
    #: The gate this annotation ran under (050 FR-050.10): `{"applies": false, "reason": "no_lens"}` when no lens was
    #: used, else the block with its decision, state, identity check and any override.
    gate: Optional[Dict[str, Any]] = None
    #: 055: the lens id read through (always a J-lens) and whether it has a band report.
    lens_id: Optional[str] = None
    lens_type: str = "JACOBIAN_LENS"
    has_bands: Optional[bool] = None


@router.post(
    "/annotate",
    response_model=AnnotationResponse,
    summary="Annotate a weight-space direction through the lens",
    dependencies=[require_jlens_gate(PathClass.ANNOTATION)],
)
async def annotate(
    request: AnnotateRequest, http_request: Request, db: AsyncSession = Depends(get_db)
) -> AnnotationResponse:
    """Project a feature's decoder direction and describe it in J-space.

    TWO INDEPENDENT FIELDS (BR-012). The geometric field alone labels every
    MOTOR feature a workspace feature, because a motor direction is sharp too —
    so `workspace_class` is reported separately and is UNKNOWN without a band
    report rather than guessed.
    """
    import torch

    from ....models.model import Model
    from ....services.jlens_annotation import annotate_direction, label_disagreement

    # RESOLVE WHAT THE CALLER DID NOT RESTATE. A feature knows its own SAE,
    # that SAE's model and its layer; requiring all three made this endpoint
    # unusable from the screen where features actually live.
    sae_id, feature_index, model_id, layer = _resolve_feature_context(request)

    result = await db.execute(select(Model).where(Model.id == model_id))
    record = result.scalar_one_or_none()
    if record is None:
        raise HTTPException(status_code=404, detail=f"No model {model_id!r}")

    from ....services.jlens_annotation_store import (
        annotation_row,
        decode_tokens,
        label_words,
        unembedding_and_tokenizer,
        upsert_annotation,
    )

    # WEIGHTS ONLY (024 task 4.1/4.3, 2026-10-16). This called `load_for_readout`,
    # which instantiated the WHOLE model in the API process to take one matvec over
    # W_U. W_U and the tokenizer are read from the checkpoint, as the logit lens does.
    try:
        unembedding, tokenizer = unembedding_and_tokenizer(record)
    except ModelNotAvailable as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc))
    d_model = int(unembedding.shape[1])

    surface_rows = None
    if request.direction is not None:
        direction = torch.tensor(request.direction, dtype=torch.float32)
    else:
        # RESOLVED SERVER-SIDE from the SAE's weights, on the requested SURFACE. A
        # d_model vector is not something a browser can produce, so requiring one
        # here is what left this endpoint without any UI at all.
        surface_rows = _surface_rows(sae_id, request.surface)
        direction = _feature_direction(sae_id, feature_index, request.surface, rows=surface_rows)

    if direction.numel() != d_model:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"direction has {direction.numel()} entries but this model's "
                f"d_model is {d_model}"
            ),
        )

    # 055 route A: the J-lens the gate judged (`artifact_id`, else the default), never the logit lens.
    from ....services import jlens_gate as _jg, jlens_sweep_lens

    try:
        lens = jlens_sweep_lens.resolve(_service(), record, request.artifact_id, layer)
        transport = jlens_sweep_lens.transport_for(_service(), lens, layer)
    except _jg.JLensRefusal as refusal:
        raise refusal.to_http() from refusal
    band_report = jlens_sweep_lens.band_report_for(lens)
    # A.6's kappa gate, the sweep's rule: a null from THIS dictionary. A caller-supplied vector has no
    # dictionary to match, so it gets no gate (its class is depth-only, as before).
    kappa_threshold = None
    if band_report is not None and surface_rows is not None:
        from ....services.jlens_annotation import kappa_null_threshold

        with torch.no_grad():
            kappa_threshold = kappa_null_threshold(surface_rows, transport, unembedding, layer)["threshold"]
    annotation = annotate_direction(
        direction,
        transport,
        unembedding,
        layer=layer,
        feature_id=request.feature_id,
        # DECODED, NOT CONVERTED: `convert_ids_to_tokens` returns pieces (`Ġdog`)
        # that can never equal a label's words, so every labelled feature scored
        # near-maximal disagreement and the queue held the whole dictionary.
        decode=lambda ids: decode_tokens(tokenizer, ids),
        top_k=request.top_k,
        band_report=band_report,
        kappa_threshold=kappa_threshold,
    )

    score = None
    compared_label = None
    if request.label_tokens:
        score = label_disagreement(request.label_tokens, annotation.top_tokens)
        compared_label = " ".join(request.label_tokens)
    elif request.direction is None:
        # The feature's OWN label, when the caller did not supply one to compare.
        compared_label = _feature_label(sae_id, feature_index)
        words = label_words(compared_label)
        if words:
            score = label_disagreement(words, annotation.top_tokens)

    # PERSISTED (024 task 4.3): the disagreement queue is a query over these rows.
    # Only for a feature's own direction — an arbitrary caller-supplied vector is
    # not a feature and has no row to belong to.
    if request.direction is None:
        from ....core.database import get_sync_db

        with get_sync_db() as sync_db:
            upsert_annotation(sync_db, annotation_row(
                sae_id=sae_id,
                feature_index=int(feature_index),
                surface=request.surface,
                lens_type=transport.lens_type,
                annotation=annotation,
                compared_label=compared_label,
                score=score,
                transport=transport,
            ))
            sync_db.commit()

    return AnnotationResponse(
        feature_id=annotation.feature_id,
        surface=request.surface,
        layer=annotation.layer,
        lens_kurtosis=annotation.lens_kurtosis,
        workspace_class=annotation.workspace_class.value,
        top_tokens=annotation.top_tokens,
        disagreement_score=score,
        has_disagreement=bool(score is not None and score >= 0.8),
        gate=gate_of(http_request).to_dict(),
        lens_id=lens.lens_id,
        has_bands=band_report is not None,
    )


def _resolve_feature_context(request):
    """(sae_id, feature_index, model_id, layer) from whatever the caller gave.

    Explicit values always win — a caller who states them is answering for
    them. Anything omitted is derived from the feature row and its SAE, which
    is where those facts already live. Nothing is DEFAULTED: an unresolvable
    field is refused with what was missing, because annotating the wrong
    layer's direction produces a complete, plausible, wrong answer.
    """
    from ....core.database import get_sync_db
    from ....models.external_sae import ExternalSAE
    from ....models.feature import Feature

    sae_id = request.sae_id
    model_id = request.model_id
    layer = request.layer
    feature_index = request.feature_id

    needs_lookup = not (sae_id and model_id and layer is not None)
    if needs_lookup:
        with get_sync_db() as db:
            feature = db.query(Feature).filter(Feature.id == request.feature_id).first()
            if feature is None and needs_lookup and not sae_id:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=(
                        f"No feature {request.feature_id!r}. Pass sae_id, "
                        "model_id and layer explicitly, or a feature id this "
                        "installation knows."
                    ),
                )
            if feature is not None:
                feature_index = str(feature.neuron_index)
                sae_id = sae_id or feature.external_sae_id
            if sae_id:
                sae = db.query(ExternalSAE).filter(ExternalSAE.id == sae_id).first()
                if sae is not None:
                    model_id = model_id or sae.model_id
                    layer = layer if layer is not None else sae.layer

    missing = [
        name
        for name, value in (("sae_id", sae_id), ("model_id", model_id), ("layer", layer))
        if value is None
    ]
    if missing:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"could not resolve {missing} for feature {request.feature_id!r}. "
                "Annotating against the wrong layer's direction produces a "
                "complete, plausible, wrong answer, so it is refused rather "
                "than guessed."
            ),
        )
    return sae_id, feature_index, model_id, int(layer)


class AttentionReadoutRequest(BaseModel):
    """Attention Q/K/V/O readout per head (BR-015, 024 task 4.2)."""

    model_id: str
    layer: int = Field(..., ge=0)
    heads: Optional[List[int]] = Field(None, max_length=64)
    #: Projection names as the model calls them (`q_proj`, `o_proj`, ...); omitted = all.
    matrices: Optional[List[str]] = Field(None, max_length=8)
    components: int = Field(1, ge=1, le=3)
    top_k: int = Field(8, ge=1, le=64)


@router.post(
    "/attention-readout",
    summary="Read a layer's attention Q/K/V/O, per head, through the lens (weights only)",
    responses={200: {"model": JL.AttentionReadoutAnswer, "description": "Each head's Q/K/V/O as tokens"}},
)
async def attention_readout(
    request: AttentionReadoutRequest, db: AsyncSession = Depends(get_db)
) -> Dict[str, Any]:
    """BR-015: what each head reads with (Q/K/V) and writes (O), as tokens.

    WEIGHTS ONLY: the model is instantiated on the META device for its structure and
    each projection is read tensor by tensor from the checkpoint — no forward pass, no
    GPU. A singular vector has no sign, so both ends are returned. Rung 0.
    """
    import asyncio

    from transformers import AutoConfig

    from ....models.model import Model
    from ....services.analysis_service import resolve_snapshot_dir
    from ....services.jlens_annotation_store import decode_tokens, unembedding_and_tokenizer
    from ....services.jlens_attention_readout import readout
    from ....services.jlens_model_registry import locate_weights

    result = await db.execute(select(Model).where(Model.id == request.model_id))
    record = result.scalar_one_or_none()
    if record is None:
        raise HTTPException(status_code=404, detail=f"No model {request.model_id!r}")
    try:
        unembedding, tokenizer = unembedding_and_tokenizer(record)
        repo_id, resolved = locate_weights(record)
        snapshot = resolve_snapshot_dir(resolved, repo_id) if resolved is not None else None
        if snapshot is None:
            raise ModelNotAvailable(f"No local weights for {repo_id}")
        config = AutoConfig.from_pretrained(str(snapshot), local_files_only=True)
    except ModelNotAvailable as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc))

    def _run():
        return readout(
            config, Path(snapshot), unembedding, lambda ids: decode_tokens(tokenizer, ids),
            layer=request.layer, heads=request.heads, matrices=request.matrices,
            components=request.components, top_k=request.top_k,
        )

    try:
        answer = await asyncio.to_thread(_run)
    except (ValueError, KeyError) as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))
    # 050 FR-050.12: rung 0, open in every gate state, stamped with the state it ran in.
    return {**answer, "gate": await rung0_gate(db, request.model_id)}


class AnnotationSweepRequest(GateOverrideFields):
    """A bounded annotation sweep over one SAE (024 task 4.4)."""

    sae_id: str
    surface: Literal["decoder", "encoder"] = "decoder"
    offset: int = Field(0, ge=0)
    max_features: int = Field(1024, ge=1, le=4096, description="Bounded; a whole dictionary is several sweeps")
    top_k: int = Field(8, ge=1, le=64)
    #: 055 route A (2026-12-17): the J-lens to read through, a lens id from `GET /jlens/artifacts` (`<model-slug>` or
    #: `<model-slug>@<variant>`, any case). Omitted: the model's DEFAULT lens. No usable lens is refused
    #: `jlens_sweep_no_lens`; the sweep never falls back to the logit lens.
    artifact_id: Optional[str] = Field(None, max_length=200)


class AnnotationSweepAccepted(BaseModel):
    task_id: str
    sae_id: str
    status: str = "queued"
    #: 055: the lens id the sweep reads through (always a J-lens).
    lens_id: Optional[str] = None
    #: Always JACOBIAN_LENS: the sweep never reads the logit lens.
    lens_type: str = "JACOBIAN_LENS"
    #: 055: whether the lens has a band report; without one every `workspace_class` is `unknown`.
    has_bands: Optional[bool] = None


@router.post(
    "/annotation-sweeps",
    response_model=AnnotationSweepAccepted,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Queue a bounded J-space annotation sweep over one SAE's features",
    dependencies=[require_jlens_gate(PathClass.ANNOTATION, resolve=resolve_sae)],
)
async def start_annotation_sweep(request: AnnotationSweepRequest, http_request: Request) -> AnnotationSweepAccepted:
    """Annotate up to `max_features` features from `offset` on one surface (024 4.4).

    CPU only (no forward pass, no card). Persists each annotation, so the
    disagreement queue fills as it runs. Price it first with
    `/cost-estimate?operation=annotation_sweep`. Poll `/tasks/{task_id}` via the task
    queue, or read `GET /jlens/annotations`.
    """
    from ....core.database import get_sync_db
    from ....models.external_sae import ExternalSAE
    from ....models.model import Model
    from ....services import jlens_gate, jlens_sweep_lens
    from ....workers import jlens_progress
    from ....workers.jlens_annotation_tasks import sweep_annotations

    with get_sync_db() as db:
        sae = db.query(ExternalSAE).filter(ExternalSAE.id == request.sae_id).first()
        model_row = (db.query(Model).filter(Model.id == sae.model_id).first()
                     if sae is not None and getattr(sae, "model_id", None) else None)
        if model_row is not None:
            db.expunge(model_row)
        sae_layer = getattr(sae, "layer", None)
    if sae is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"No SAE {request.sae_id!r}")
    # 055 route A: the J-lens is resolved BEFORE the queue; none usable is a coded refusal, never the logit lens.
    lens = None
    if model_row is not None:
        try:
            lens = jlens_sweep_lens.resolve(_service(), model_row, request.artifact_id, sae_layer)
        except jlens_gate.JLensRefusal as refusal:
            raise refusal.to_http() from refusal
    gate = gate_of(http_request)
    task = sweep_annotations.delay(
        sae_id=request.sae_id,
        surface=request.surface,
        offset=request.offset,
        max_features=request.max_features,
        top_k=request.top_k,
        gate_ticket=gate.ticket(),
        artifact_id=lens.lens_id if lens is not None else None,
    )
    jlens_progress.open_row(jlens_progress.ANNOTATION_SWEEP, request.sae_id, task.id)
    return AnnotationSweepAccepted(
        task_id=task.id, sae_id=request.sae_id, lens_id=lens.lens_id if lens is not None else None,
        has_bands=(jlens_sweep_lens.band_report_for(lens) is not None) if lens is not None else None)


@router.get(
    "/annotations",
    summary="The label-disagreement queue: persisted J-space annotations, sortable",
    responses={200: {"model": JL.JLensAnnotationListAnswer, "description": "A page of the disagreement queue"}},
)
async def list_annotations(
    sae_id: str,
    surface: Optional[Literal["decoder", "encoder"]] = None,
    has_disagreement: Optional[bool] = None,
    sort: Literal["disagreement_desc", "disagreement_asc", "feature"] = "disagreement_desc",
    limit: int = Query(50, ge=1, le=500),
    offset: int = Query(0, ge=0),
    db: AsyncSession = Depends(get_db),
) -> Dict[str, Any]:
    """BR-013: a SORTABLE, FILTERABLE queue, not a flag. Resolves nothing — the lens is
    rung 0 and never overrules a label; this is where a reviewer starts."""
    from sqlalchemy import asc as sa_asc
    from sqlalchemy import desc as sa_desc
    from sqlalchemy import func as sa_func

    from ....core.database import get_sync_db
    from ....models.jlens_feature_annotation import JLensFeatureAnnotation as A

    with get_sync_db() as sdb:
        query = sdb.query(A).filter(A.sae_id == sae_id)
        if surface is not None:
            query = query.filter(A.surface == surface)
        if has_disagreement is not None:
            query = query.filter(A.has_disagreement == has_disagreement)
        total = query.with_entities(sa_func.count(A.id)).scalar() or 0
        if sort == "feature":
            query = query.order_by(sa_asc(A.feature_index), sa_asc(A.surface))
        elif sort == "disagreement_asc":
            query = query.order_by(sa_asc(A.disagreement_score).nulls_last(), sa_asc(A.feature_index))
        else:
            query = query.order_by(sa_desc(A.disagreement_score).nulls_last(), sa_asc(A.feature_index))
        rows = query.limit(limit).offset(offset).all()
        # 054 FR-5 (R5): every row carries the model's repository id, the lens binding with the shipped digest, both
        # score names, the existing label and labeler, the gate block and any imported judge verdicts.
        from ....models.external_sae import ExternalSAE
        from ....models.feature import Feature
        from ....models.jlens_records import JLensAnnotationVerdict
        from ....models.model import Model
        from ....services import jlens_publications
        from ....services.jlens_annotation_import import annotation_row_answer

        sae = db_sae = sdb.query(ExternalSAE).filter(ExternalSAE.id == sae_id).first()
        model = (sdb.query(Model).filter(Model.id == db_sae.model_id).first()
                 if db_sae is not None and getattr(db_sae, "model_id", None) else None)
        indices = sorted({r.feature_index for r in rows})
        features = {f.neuron_index: f for f in sdb.query(Feature).filter(
            Feature.external_sae_id == sae_id, Feature.neuron_index.in_(indices)).all()} if indices else {}
        verdicts: Dict[tuple, list] = {}
        if indices:
            for v in (sdb.query(JLensAnnotationVerdict)
                      .filter(JLensAnnotationVerdict.sae_id == sae_id,
                              JLensAnnotationVerdict.feature_index.in_(indices))
                      .order_by(JLensAnnotationVerdict.imported_at).all()):
                verdicts.setdefault((v.feature_index, v.surface, v.lens_type), []).append(v)
        slugs = sorted({r.lens_slug for r in rows if r.lens_slug})
        detached = list(rows)
    lens_info: Dict[str, Any] = {}
    for slug in slugs:
        ref = next((a for a in _service().list_artifacts() if a.slug == slug), None)
        publication = jlens_publications.latest(ref.directory) if ref is not None else None
        gate_block = (await gate_block_for(db, ref)).to_dict() if ref is not None else {
            "applies": True, "slug": slug, "decision": None, "state": "lens_missing"}
        lens_info[slug] = (publication, gate_block)
    items = []
    for r in detached:
        publication, gate_block = lens_info.get(r.lens_slug, (None, None)) if r.lens_slug else (None, None)
        items.append(annotation_row_answer(
            r, features.get(r.feature_index), model, sae, publication, gate_block or {},
            verdicts.get((r.feature_index, r.surface, r.lens_type), [])))
    return {"sae_id": sae_id, "total": total, "limit": limit, "offset": offset, "annotations": items}


def _feature_label(sae_id: str, feature_index: str) -> Optional[str]:
    """The feature's current label (its `name`), or None when it has none."""
    from ....core.database import get_sync_db
    from ....models.feature import Feature

    try:
        index = int(feature_index)
    except ValueError:
        return None
    with get_sync_db() as db:
        row = (
            db.query(Feature.name)
            .filter(Feature.external_sae_id == sae_id, Feature.neuron_index == index)
            .first()
        )
    return row[0] if row else None


def _surface_rows(sae_id: str, surface: str = "decoder"):
    """The SAE's `surface` as [d_sae, d_model] rows, one direction per row.

    Reuses `resolve_decoder_weight` — the same resolver steering and circuit
    intervention use — rather than reading the checkpoint again here. A second
    reader is a second chance to disagree about which matrix is the decoder,
    and the two would disagree silently: both produce a d_model vector.
    """
    from ....services.circuit_capture_service import _load_sae_sync
    from ....core.database import get_sync_db
    from ....models.external_sae import ExternalSAE
    from ....services.jlens_annotation_store import sae_surfaces

    with get_sync_db() as db:
        record = db.query(ExternalSAE).filter(ExternalSAE.id == sae_id).first()
        if record is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"No SAE with id {sae_id!r}",
            )
        sae = _load_sae_sync(record, "cpu")
    rows = sae_surfaces(sae)[surface]
    if rows is None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"SAE {sae_id!r} exposes no {surface} weight to annotate against",
        )
    return rows


def _feature_direction(sae_id: str, feature_id: str, surface: str = "decoder", rows=None):
    """One SAE feature's direction on `surface`, as a d_model vector (from `rows` when the caller has them)."""
    import torch

    if rows is None:
        rows = _surface_rows(sae_id, surface)
    w_dec = rows.T  # [d_model, d_sae], so the indexing below is unchanged
    try:
        index = int(feature_id)
    except ValueError:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"feature_id {feature_id!r} is not an index into this SAE",
        )
    if index < 0 or index >= w_dec.shape[1]:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"feature {index} is outside this SAE's {w_dec.shape[1]} features"
            ),
        )
    return w_dec[:, index].detach().to(torch.float32).cpu()


def _band_report_object(directory):
    """Adapt a stored band report to the shape `classify_behaviour` reads.

    Returns None when there is none, so the behavioural field stays UNKNOWN
    rather than being classified against boundaries that do not exist.
    """
    from ....services.jlens_band_service import load_band_report

    stored = load_band_report(directory)
    if stored is None or stored.get("boundaries") is None:
        return None

    class _Bands:
        boundaries = stored["boundaries"]

    return _Bands()


class WatchlistRequest(BaseModel):
    name: str
    artifact_ref: str
    scoring_definition: str
    concepts: List[Dict[str, Any]]
    control_set: List[str] = []
    #: 054 FR-3 (PD-054-4): true keeps the old validate-and-echo; false (default) also SAVES version 1.
    validate_only: bool = False
    layers: Optional[List[int]] = None
    window_aggregation: Literal["mean", "max"] = "mean"
    #: PD-054-9: where the concepts came from — {"kind": "typed_by_hand"} (default) or
    #: {"kind": "dataset_version", "version": ..., "row_ids": [...]}; calibration refuses rows that overlap it.
    concept_selection: Optional[Dict[str, Any]] = None


class WatchlistResponse(BaseModel):
    name: str
    artifact_ref: str
    scoring_definition: str
    concept_count: int
    #: The portable `mistudio.jspace-watchlist/v1` document (027 task 4.1) — the
    #: thing a runtime consumer imports. Null when `artifact_ref` names no committed
    #: artifact with a complete recipe, with the reason beside it: a threshold
    #: exported without the recipe it was measured under is not portable.
    document: Optional[Dict[str, Any]] = None
    document_unavailable_reason: Optional[str] = None
    #: 054 FR-3: the saved watchlist (id, latest version with `stale`), or null under `validate_only`.
    watchlist: Optional[Dict[str, Any]] = None


def _committed_artifact(service: "JLensArtifactService", ref: str):
    """A committed artifact by slug or by repository id, or None."""
    for candidate in service.list_artifacts():
        if candidate.slug == ref:
            return candidate
    return service.find(ref)


class InterventionRequest(GateOverrideFields):
    """Run one intervention AND its size-matched control (BR-016..018).

    There is no way to request an intervention WITHOUT a control. `control_seed`
    and `k` define it, and the result carries both outcomes plus their
    difference — an intervention that moves the output says nothing until
    compared with what a random direction of the same size does.
    """

    model_id: str
    prompt: str = Field(..., min_length=1, max_length=MAX_PROMPT_CHARS)
    #: MORE PROMPTS FOR THE SAME EXPERIMENT — one TRIAL each. The source paper
    #: reports a fraction of trials (50 two-hop prompts, 192 swap trials), never
    #: a single number from a single prompt. One trial produces a Wilson
    #: interval spanning almost the whole range, which is the honest rendering
    #: of one observation.
    #: BOUNDED PER ITEM, not only in count. `prompt` was capped at 8000 and
    #: `prompts` only at 512 entries of unlimited length, so 512 x 400 000
    #: characters passed validation from one unauthenticated POST — and the
    #: worker budgets against `prompt`, which it then discards whenever
    #: `prompts` is present. That is the whole single-GPU queue, for hours,
    #: behind which every fit and readout blocks.
    prompts: Optional[List[str]] = Field(
        None, max_length=512, description="One trial each; each capped like `prompt`."
    )
    #: REUSE A RUN'S PROMPTS (demo gap G3, 2026-12-19): the prompts kept with a credited run (`ir_…`), in their
    #: order, then `prompts` appended (512 in all). Unknown, or a run whose prompts were not kept: 404.
    prompts_from_record_key: Optional[str] = Field(
        None, pattern=r"^ir_[0-9a-f]{16}$",
        description="A credited run's record key (`ir_…`): run on its kept prompts, then `prompts` appended")
    #: The token whose RANK is scored in the model's output. Defaults to
    #: `direction_token`. A coordinate swap wants them different: push
    #: direction A, ask whether answer B arrives.
    target_token: Optional[str] = None
    #: CONSTRAINED, not free text. A typo — "aditive" from a script or an agent
    #: — used to pass the schema, return 202 with a task id, take a slot on the
    #: single-GPU queue behind a possible 45-minute fit, and fail before its
    #: first progress report. The enum makes the unknown case a 422 at the door.
    primitive: Literal[
        "additive", "projective_ablation", "coordinate_swap", "dynamic_topk_ablation"
    ] = Field(
        ...,
        description=(
            "additive | projective_ablation | coordinate_swap. A "
            "coordinate_swap needs TWO different tokens — `direction_token` is "
            "the coordinate to move and `target_token` the one to exchange it "
            "with; one token would run an additive steer under a swap's name. "
            "dynamic_topk_ablation is not implemented on this path: it needs "
            "the lens coordinates at the intervened site, which this "
            "measurement does not compute."
        ),
    )
    #: Omit to use the lens's WORKSPACE BAND (its band report's
    #: [workspace_start, motor_start), within the fitted layers). Required when
    #: no artifact is named or the lens has no band.
    layers: Optional[List[int]] = Field(None, min_length=1)
    #: A raw d_model vector. Usable from a script; NOT usable from a browser,
    #: which has no access to the unembedding or to SAE decoder weights — which
    #: is why `direction_token` exists and why this whole surface had no UI.
    direction: Optional[List[float]] = None
    #: Resolve the direction SERVER-SIDE from a token string: the direction is
    #: that token's unembedding row. This is what makes the intervention
    #: reachable from the readout panel, where tokens are the thing on screen.
    #: Supplying both is refused rather than silently preferring one.
    direction_token: Optional[str] = None
    strength: float = 1.0
    #: Control size. Size-matched to the intervention, never 0.
    k: int = Field(1, ge=1)
    #: Required in practice: a control nobody can reconstruct is not a control.
    control_seed: int = 0
    positions: Union[Literal["all", "prompt", "last"], List[int]] = Field(
        "all",
        description=(
            'Where the residual is perturbed: "all" (default, the paper\'s setting), '
            '"prompt" (positions of the caller\'s text, no special tokens), "last", '
            "or explicit indices (negative counts from the end). The SCORED "
            "position is always the last."
        ),
    )
    artifact_id: Optional[str] = None
    direction_basis: Optional[Literal["jacobian_pullback", "unembedding"]] = Field(
        None,
        description=(
            "jacobian_pullback: v = J_l^T u / ||J_l^T u|| per layer (the paper's lens "
            "vector; u = mean unembedding row over the token's pieces). unembedding: "
            "u / ||u||. Default: jacobian_pullback when artifact_id is named, else "
            "unembedding."
        ),
    )
    #: WHICH GPU runs the three forward passes per trial.
    gpu: GpuRequestStr = Field(AUTO, description=GPU_REQUEST_DESCRIPTION)
    #: PAIRED-RUN CLAMPING (BR-016, 025 task 2.3): these tokens' lens coordinates are
    #: HELD at their clean-pass values at every position of `clamp_layers` in the
    #: intervened and control arms. Both or neither.
    clamp_tokens: Optional[List[str]] = Field(None, max_length=32)
    clamp_layers: Optional[List[int]] = Field(None, max_length=64)

    @model_validator(mode="after")
    def _clamp_is_whole(self) -> "InterventionRequest":
        if bool(self.clamp_tokens) != bool(self.clamp_layers):
            raise ValueError(
                "clamp_tokens and clamp_layers go together: a clamp names WHICH "
                "coordinates are held and WHERE"
            )
        return self

    @model_validator(mode="after")
    def _swap_needs_two_tokens(self) -> "InterventionRequest":
        """Refuse a swap with one token HERE, not in the worker.

        The worker already refuses it — but it does so after this endpoint has
        returned 202 with a task id. The caller is told the request was
        accepted, the job takes a slot on a single-GPU queue, and the refusal
        arrives a minute later behind a poll. Whether two tokens were supplied
        is knowable at request time and needs no model, so the honest answer is
        a 400 before anything is queued.
        """
        if self.primitive == "coordinate_swap":
            if not self.target_token or self.target_token == self.direction_token:
                raise ValueError(
                    "coordinate_swap needs TWO different tokens: "
                    "`direction_token` is the coordinate to move and "
                    "`target_token` the one to exchange it with. One token "
                    "would run an additive steer under a swap's name."
                )
        if self.primitive == "dynamic_topk_ablation":
            raise ValueError(
                "dynamic_topk_ablation is not implemented for the forward-pass "
                "path: it needs the lens coordinates at the intervened site, "
                "which this measurement does not compute. Use additive, "
                "projective_ablation or coordinate_swap."
            )

        # EVERY TRIAL PROMPT BOUNDED LIKE `prompt`. The worker runs one forward
        # pass per trial per arm, so an unbounded list item is 3 x 512 passes
        # over a text nothing measured.
        for i, p in enumerate(self.prompts or []):
            if not p.strip():
                raise ValueError(f"prompts[{i}] is empty; a trial needs a prompt")
            if len(p) > MAX_PROMPT_CHARS:
                raise ValueError(
                    f"prompts[{i}] is {len(p)} characters; the limit is "
                    f"{MAX_PROMPT_CHARS}, the same bound `prompt` carries"
                )

        # LAYERS DISTINCT. The worker registers one forward hook per entry, and
        # each hook reads the ALREADY-PERTURBED hidden state — so [9, 9, 9] at
        # strength 1.0 applies 3.0 and records the recipe as strength 1.0 at
        # layer 9. Reproducing that recipe cannot reproduce the result.
        if self.direction_basis == "jacobian_pullback" and not self.artifact_id:
            raise ValueError(
                "direction_basis 'jacobian_pullback' needs a Jacobian lens: name "
                "artifact_id, or use direction_basis 'unembedding'"
            )
        if self.layers is None and not self.artifact_id:
            raise ValueError(
                "layers are required without artifact_id: the default is the "
                "lens's workspace band, and there is no lens to read it from"
            )
        if self.layers is not None and len(set(self.layers)) != len(self.layers):
            dupes = sorted({l for l in self.layers if self.layers.count(l) > 1})
            raise ValueError(
                f"layers {dupes} appear more than once. Each entry registers its "
                "own hook and each hook perturbs the output of the one before, "
                "so a repeat multiplies the strength while the recipe still "
                "reports the nominal value."
            )
        if self.layers is not None and len(self.layers) > MAX_INTERVENED_LAYERS:
            raise ValueError(
                f"{len(self.layers)} layers requested; the limit is "
                f"{MAX_INTERVENED_LAYERS}. Every layer is another hook on every "
                "forward pass of every trial and every arm."
            )

        # POSITIONS DISTINCT, for the same reason: the hook loops over them and
        # writes into the tensor it is reading.
        if isinstance(self.positions, list) and len(set(self.positions)) != len(
            self.positions
        ):
            raise ValueError(
                "positions repeat; each is perturbed in turn and a repeat "
                "perturbs an already-perturbed activation"
            )
        return self


class TokenCheckRequest(BaseModel):
    """Is this string a single token in THIS model's vocabulary?"""

    model_id: str
    #: Bounded: this exists to check a handful of hand-typed strings, not to
    #: tokenise a corpus. `/datasets/tokenize-preview` is the endpoint for that.
    tokens: List[str] = Field(..., min_length=1, max_length=32)


class TokenCheck(BaseModel):
    token: str
    #: The ids it encodes to. Present even when there is more than one, because
    #: seeing "[ 4874, 883 ]" is what makes "this is two tokens" concrete.
    ids: List[int]
    n_tokens: int
    #: Usable as a lens direction. A direction is `W_U[id]`, which is defined for
    #: exactly one id.
    usable: bool
    detail: str


def _name_pieces(tok, ids: List[int]) -> str:
    """The subwords a multi-piece string split into, for a human to read.

    NAMES, WITH THE IDS AS THE FLOOR. Seeing [' Jun', 'iper'] is what makes a
    multi-piece verdict actionable — it shows WHERE the split fell, which is
    usually one leading space away from being fixed.

    But this text goes straight to a user, and `decode` is the only call this
    endpoint makes that is not `encode`: a tokenizer that cannot decode renders
    its own repr into the sentence. Not hypothetical — it reached a test
    assertion as `2 tokens [<MagicMock name='mock.decode()' id=...>]`. Anything
    that is not a real string falls back to the ids, which are already on the
    response and cannot be wrong.
    """
    try:
        names = [tok.decode([i]) for i in ids]
    except Exception:  # noqa: BLE001 - a verdict must not fail on cosmetics
        return repr(ids)
    if not all(isinstance(x, str) for x in names):
        return repr(ids)
    return repr(names)


@router.post(
    "/token-check",
    response_model=List[TokenCheck],
    summary="Is a string a single token in this model's vocabulary?",
)
async def token_check(
    request: TokenCheckRequest, db: AsyncSession = Depends(get_db)
) -> List[TokenCheck]:
    """Resolve hand-typed tokens against the model's OWN tokenizer.

    WHY THIS EXISTS. A lens direction is an unembedding row, so ANY single token
    has one — including tokens the readout never surfaced, which are precisely
    the interesting swap targets ("does ' Rome' arrive if I put ' Paris' where
    it was?"). Restricting the UI to tokens already on screen was a limit the
    server never had.

    But whether a string is ONE token is a property of the model's vocabulary,
    not of the string: `' Rome'` is single on one model and two on another, and
    a leading space usually decides it. A split string is not refused — the
    worker steers along the MEAN of its pieces' rows and scores the FIRST piece
    — but that is weaker evidence than a single token, and the spaced form is
    usually single. Saying which case you are in is knowable here, from the
    tokenizer alone, without loading any weights, instead of after a 202 and a
    slot on a single-GPU queue that may be behind a 45-minute fit.

    `usable` therefore still means EXACTLY ONE TOKEN. It is not "will the run
    succeed" — a multi-piece string runs — it is "is this the strong form".
    """
    from ....models.model import Model
    from ....services.jlens_model_registry import tokenizer_for

    result = await db.execute(select(Model).where(Model.id == request.model_id))
    record = result.scalar_one_or_none()
    if record is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No model with id {request.model_id!r}",
        )

    try:
        tok = tokenizer_for(record)
    except ModelNotAvailable as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT, detail=str(exc)
        ) from exc
    except Exception as exc:  # noqa: BLE001 - a 500 tells the caller nothing
        # NEVER A BARE 500. This endpoint exists to save a caller a wasted GPU
        # slot; an opaque error here just moves the confusion earlier.
        logger.exception("Tokenizer check failed for %s", request.model_id)
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Could not read the vocabulary for {request.model_id}: {exc}",
        ) from exc

    out: List[TokenCheck] = []
    for raw in request.tokens:
        ids = tok.encode(raw, add_special_tokens=False)
        n = len(ids)
        if n == 1:
            detail = "One token — usable as a direction."
        elif n == 0:
            detail = "Encodes to nothing; there is no direction to act along."
        else:
            # MULTI-PIECE IS USABLE NOW, AND WEAKER. It used to be refused
            # outright, which excluded most of the interesting vocabulary: the
            # common case is an ORDINARY WORD the tokenizer splits into
            # subwords, not a phrase. The direction becomes the MEAN of the
            # pieces' rows and the score is the rank of the FIRST piece, which
            # is the only thing a next-token distribution can answer for.
            #
            # THE LEADING-SPACE HINT STILL COMES FIRST, because it is the cause
            # almost every time, it is invisible in a text box, and the spaced
            # form is usually a single token — strictly better evidence.
            alt = tok.encode(f" {raw.strip()}", add_special_tokens=False)
            detail = (
                f"{n} tokens {_name_pieces(tok, ids)} — usable: the direction is "
                "their MEAN and the score is the rank of the first piece alone, "
                "which is weaker than a single-token target."
                + (
                    f" Try ' {raw.strip()}' with a leading space — that is one"
                    " token, and a stronger measurement."
                    if len(alt) == 1
                    else ""
                )
            )
        out.append(
            TokenCheck(
                token=raw,
                ids=ids,
                n_tokens=n,
                # `usable` STILL MEANS "one token", which is what every existing
                # caller reads it as. A multi-piece string is now accepted by the
                # worker but is NOT equivalent evidence, so widening this flag
                # would have quietly told every caller the two are the same.
                usable=(n == 1),
                detail=detail,
            )
        )
    return out


def _queue_without_leaking_token(task: Any, **kwargs: Any) -> Any:
    """Queue a task whose kwargs include a credential.

    CELERY PUTS `kwargsrepr` IN THE MESSAGE HEADERS, and `task_send_sent_event`
    is on — so every `task-sent` event published to `celeryev` carries the
    rendered kwargs, readable by Flower, `celery events`, or any monitoring
    consumer attached to the broker. Verified: a HuggingFace token passed to
    `.delay()` appears in `message.headers` verbatim.

    `kwargsrepr` is what headers and events render; the BODY still carries the
    real values, so the worker is unaffected. Redacting it is the difference
    between a write credential sitting in a monitoring stream and not.
    """
    redacted = {
        k: ("***" if "token" in k else v) for k, v in kwargs.items()
    }
    # Through the GPU routing helper: `acquire` is a GPU task (its card queue in
    # per-card mode); `publish` is not, and keeps its static route.
    return dispatch_gpu_task(
        task, gpu_request=kwargs.get("gpu_request"), kwargs=kwargs, kwargsrepr=repr(redacted)
    )


class AcquirePreviewRequest(BaseModel):
    """Look before fetching. Read-only, and that is the point."""

    repo_id: str = Field(..., min_length=1, max_length=200)
    revision: Optional[str] = Field(None, max_length=100)
    #: Which model this would be attached to. Optional, and when given the
    #: response carries a per-file envelope verdict for THAT model's dimensions
    #: — which is what makes a generic any-repo flow usable rather than a guess.
    model_id: Optional[str] = None
    access_token: Optional[str] = Field(None, max_length=500)


class AcquireCandidate(BaseModel):
    path: str
    size_bytes: Optional[int] = None
    #: Beside a `config.yaml`, so weight identity can be CHECKED rather than
    #: asserted by the caller.
    has_config: bool = False
    has_convergence: bool = False
    #: None when no model was named. Otherwise whether this file's size is
    #: plausible for that model's dimensions — BR-006's guard, applied
    #: pre-flight and for free.
    fits_envelope: Optional[bool] = None
    envelope_detail: Optional[str] = None


class AcquirePreviewResponse(BaseModel):
    repo_id: str
    #: The RESOLVED commit. `main` moves, so an acquisition pinned to it is not
    #: a reproducible statement.
    revision: str
    candidates: List[AcquireCandidate]


@router.post(
    "/acquire/preview",
    response_model=AcquirePreviewResponse,
    summary="List downloadable lens candidates in a HuggingFace repo",
)
async def acquire_preview(
    request: AcquirePreviewRequest, http_request: Request, db: AsyncSession = Depends(get_db)
) -> AcquirePreviewResponse:
    """What is in this repo that could be a lens, and would it fit this model?

    POST RATHER THAN GET because it carries a token, and a token in a query
    string lands in access logs and browser history.

    It lists every `*.pt`/`*.safetensors`, not just conformant
    `*_jacobian_lens.pt` names: community repos publish `qwen3_8b_lens.pt` and
    `gemma2_9b_jlens.pt`, and filtering to the conformant name would make this
    useless for exactly the repos it exists to reach.
    """
    from ....core.hub_auth import hub_token, refuse_agent_hub_token
    from ....models.model import Model
    from ....services.jlens_acquire_service import (
        AcquisitionRefused,
        model_dims,
        preview_envelope_verdict,
        preview_repo,
    )
    from ....services.jlens_validation import CheckStatus, check_envelope

    hub_policy = hub_auth_for(http_request)
    refuse_agent_hub_token(hub_policy, access_token=request.access_token)
    dims = None
    if request.model_id:
        result = await db.execute(select(Model).where(Model.id == request.model_id))
        record = result.scalar_one_or_none()
        if record is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"No model with id {request.model_id!r}",
            )
        dims = model_dims(record)

    try:
        preview = preview_repo(
            request.repo_id,
            revision=request.revision,
            # 045 FR-18: False (anonymous) for an agent; today's resolution for the operator and `mcp`.
            token=hub_token(hub_policy, request.access_token),
        )
    except AcquisitionRefused as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT, detail=str(exc)
        ) from exc
    except Exception as exc:  # noqa: BLE001 - a bad repo id is a 404, not a 500
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Could not read {request.repo_id!r}: {exc}",
        ) from exc

    candidates: List[AcquireCandidate] = []
    for c in preview.candidates:
        fits: Optional[bool] = None
        detail: Optional[str] = None
        if dims and c.size_bytes:
            verdict = preview_envelope_verdict(c.size_bytes, dims)
            fits = verdict["fits"]
            detail = verdict["detail"]
        candidates.append(
            AcquireCandidate(
                path=c.path,
                size_bytes=c.size_bytes,
                has_config=c.has_config,
                has_convergence=c.has_convergence,
                fits_envelope=fits,
                envelope_detail=detail,
            )
        )
    return AcquirePreviewResponse(
        repo_id=preview.repo_id, revision=preview.revision, candidates=candidates
    )


class AcquireRequest(BaseModel):
    """Adopt one published lens for one local model."""

    model_id: str
    repo_id: str = Field(..., min_length=1, max_length=200)
    path_in_repo: str = Field(..., min_length=1, max_length=500)
    #: Pinned when given. When absent the preview resolves `main` to a sha and
    #: the worker uses THAT, so the acquisition is reproducible either way.
    revision: Optional[str] = Field(None, max_length=100)
    access_token: Optional[str] = Field(None, max_length=500)
    #: The incumbent covers layers this one does not. Refused by default.
    allow_coverage_loss: bool = False
    #: The incumbent is a stronger fit. Refused by default.
    allow_quality_regression: bool = False
    #: Overwrite an artifact already sitting in this model's staging directory.
    #: Refused by default — it may be completed work that a gate declined to
    #: publish, and the documented recovery is to re-run with a flag rather than
    #: to have it deleted underneath you.
    replace_staged: bool = False
    #: WHICH GPU loads the model for the SEMANTIC readout. Chosen after the
    #: download, so Auto judges the memory free when the load happens.
    gpu: GpuRequestStr = Field(AUTO, description=GPU_REQUEST_DESCRIPTION)
    #: ENH-016 B5: keep the result as a NEW lens of the model, `<model-slug>@<variant>`, beside its default lens,
    #: instead of replacing the default. The variant name is DERIVED from the source (D1, operator 2026-12-12; never
    #: typed): `<hf-owner>` for an acquisition, `fit-<YYYYMMDD>` for a fit, `merge-<YYYYMMDD>` for a merge, with `-2`,
    #: `-3`... when taken. The answer names it as `lens_id`.
    as_variant: bool = False
    #: 057 FR-057.26: the target block, used ONLY when the downloaded tensors do not decide it (recorded as
    #: `stated_by_operator`); a statement the tensors contradict is refused. Never defaulted.
    target_layer: Optional[Literal["final", "penultimate"]] = None


@router.post(
    "/acquire",
    response_model=BandTaskAccepted,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Download a published J-lens and validate it for a local model",
    dependencies=[require_consumed_approval("acquire_jlens_artifact")],
    responses=gated_responses(BandTaskAccepted, status_code=status.HTTP_202_ACCEPTED),
)
async def acquire_artifact(
    request: AcquireRequest, http_request: Request, db: AsyncSession = Depends(get_db)
) -> BandTaskAccepted:
    """Queue an acquisition, after refusing everything refusable from here.

    THREE SYNCHRONOUS REFUSALS, and they are the point of this endpoint rather
    than a nicety. Everything below is knowable without the GPU, and a request
    that gets a 202 takes a slot on the single-GPU queue — possibly behind a
    45-minute fit — before it can discover it was doomed. This project has a
    written doctrine about it after a production incident.
    """
    from ....models.model import Model
    from ....services.jlens_acquire_service import (
        MIN_FREE_DISK_BYTES,
        check_free_space,
        AcquisitionRefused,
    )
    from ....services.jlens_artifact_service import JLensArtifactService
    from ....services.jlens_model_registry import ModelNotAvailable, locate_weights
    from ....workers import jlens_progress
    from ....workers.jlens_acquire_tasks import acquire_jlens_artifact

    result = await db.execute(select(Model).where(Model.id == request.model_id))
    record = result.scalar_one_or_none()
    if record is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No model with id {request.model_id!r}",
        )

    # 1. THE WEIGHTS MUST BE HERE. A lens is unusable without them: the readout
    #    runs a real forward pass and needs the unembedding, and the validation
    #    this acquisition performs IS a readout. Discovering that after a
    #    265 MB download is the expensive way to learn it.
    repo_of_model = getattr(record, "repo_id", None) or ""
    try:
        locate_weights(record)
    except ModelNotAvailable as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT, detail=str(exc)
        ) from exc

    # 2. IT MUST FIT ON DISK. No download path in this project checked, and the
    #    data volume also holds every model, dataset and checkpoint.
    try:
        # THE CACHE VOLUME TOO. `jlens_artifacts_dir` lives inside `data_dir`,
        # so the original pair probed one filesystem twice — and after the
        # device-dedup that became a single probe of a single volume, while the
        # download lands in the HuggingFace cache FIRST.
        check_free_space(
            settings.jlens_artifacts_dir,
            settings.hf_cache_dir,
            needed_bytes=0,
        )
    except AcquisitionRefused as exc:
        raise HTTPException(
            status_code=status.HTTP_507_INSUFFICIENT_STORAGE, detail=str(exc)
        ) from exc

    # 3. STAGING MUST BE FREE. Verified on hardware: leftover debris from an
    #    interrupted fit refused this acquisition — correctly, it was a
    #    converged 549-prompt artifact — but only after the worker had already
    #    downloaded 265 MB, because `stage_from_file` runs after the fetch.
    #    Whether a conformant artifact is sitting in staging is a `stat` away.
    service = JLensArtifactService(settings.jlens_artifacts_dir)
    variant = _derived_variant(request.as_variant, "acquire", repo_of_model, upstream_repo=request.repo_id)
    if not request.replace_staged:
        staging = service.staging_dir(with_variant(repo_of_model, variant))
        if staging.is_dir() and service._ref_for(staging) is not None:  # noqa: SLF001
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=(
                    f"{staging.name} already holds a staged artifact for this "
                    "model. It may be completed work a gate refused; inspect it, "
                    "or pass replace_staged to overwrite it deliberately."
                ),
            )

    # 4. THE CARD MUST EXIST. Which one is free is judged by the worker when it
    #    loads, but a card this node does not have is knowable now.
    gpu_request = resolve_gpu_request(request.gpu, can_split=True)

    task = _queue_without_leaking_token(
        acquire_jlens_artifact,
        model_id=request.model_id,
        repo_id=request.repo_id,
        path_in_repo=request.path_in_repo,
        revision=request.revision,
        access_token=request.access_token,
        hub_auth=hub_auth_for(http_request),  # 045 FR-18: the policy rides in the message, never a token
        allow_coverage_loss=request.allow_coverage_loss,
        allow_quality_regression=request.allow_quality_regression,
        replace_staged=request.replace_staged,
        gpu_request=gpu_request,
        variant=variant,
        **({"target_layer": request.target_layer} if request.target_layer else {}),
    )
    # VISIBLE WHILE IT RUNS, like every other J-space task. Opened here rather
    # than in the worker so a job that never gets picked up still appears. The
    # GPU request rides in `retry_params`; the token never does.
    jlens_progress.open_row(
        jlens_progress.ACQUIRE,
        request.model_id,
        task.id,
        retry_params={"gpu": gpu_request},
    )
    return BandTaskAccepted(task_id=task.id, model_id=request.model_id,
                            lens_id=lens_dir_name(with_variant(repo_of_model, variant)))


class PublishRequest(GateOverrideFields):
    """Upload this model's published lens to a HuggingFace repo."""

    model_id: str
    target_repo: str = Field(..., min_length=3, max_length=200)
    #: REQUIRED IN PRACTICE. The read path may run anonymously; a write cannot,
    #: and the worker refuses rather than sending an empty credential.
    access_token: Optional[str] = Field(None, max_length=500)
    #: The corpus segment of the published path, per spec §2.1.
    #:
    #: CONSTRAINED, because it is interpolated into a repo path. `..` or a
    #: leading `/` places the artifact outside the conformance layout the whole
    #: feature rests on — the Hub accepts it, so the lens commits somewhere no
    #: consumer resolving `<model>/jlens/<dataset>/` will look, under a README
    #: describing a third location.
    dataset: str = Field(
        "mistudio",
        min_length=1,
        max_length=100,
        pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]*$",
    )
    create_repo: bool = False
    private: bool = False
    #: ENH-016 B5: which of the model's lenses to upload (a lens id); omitted: its default lens.
    lens_id: Optional[str] = Field(None, max_length=200)
    #: 057 FR-057.26: the target block, for a lens whose config does not record one (recorded as
    #: `stated_by_operator`). Without it such a lens is refused `recipe_field_missing`; never defaulted.
    target_layer: Optional[Literal["final", "penultimate"]] = None


@router.post(
    "/publish",
    response_model=BandTaskAccepted,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Publish a validated J-lens to HuggingFace",
    dependencies=[require_jlens_gate(PathClass.EXPORT_HF), require_consumed_approval("publish_jlens_artifact")],
    responses=gated_responses(BandTaskAccepted, status_code=status.HTTP_202_ACCEPTED),
)
async def publish_artifact_endpoint(
    request: PublishRequest, http_request: Request, db: AsyncSession = Depends(get_db)
) -> BandTaskAccepted:
    """Queue an upload, refusing here what is knowable here.

    A STAGED ARTIFACT IS NOT PUBLISHED AND IS NOT SHIPPED. Publishing to a third
    party is a stronger act than serving locally, and `find` returns only what
    has been committed — so this refuses before spending a task slot on a model
    whose lens was never validated.
    """
    from ....models.model import Model
    from ....services.jlens_acquire_service import AcquisitionRefused
    from ....services.huggingface_sae_service import resolve_hf_token
    from ....services.jlens_artifact_service import JLensArtifactService
    from ....workers import jlens_progress
    from ....services.probe_dataset_lifecycle import actor_of
    from ....workers.jlens_acquire_tasks import publish_jlens_artifact_task

    result = await db.execute(select(Model).where(Model.id == request.model_id))
    record = result.scalar_one_or_none()
    if record is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No model with id {request.model_id!r}",
        )
    repo_of_model = getattr(record, "repo_id", None)
    if not repo_of_model:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Model {request.model_id!r} has no repo_id",
        )

    service = JLensArtifactService(settings.jlens_artifacts_dir)
    ref = service.find(_lens_key_or_400(repo_of_model, request.lens_id))
    if ref is None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=(
                f"No published J-lens artifact {request.lens_id or ''} for {repo_of_model}. Fit or "
                "acquire one first; a staged artifact is not published."
            ),
        )
    if service.stored_report(ref) is None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=(
                "The artifact carries no validation verdict matching its current "
                "weights, so there is nothing to publish it on."
            ),
        )
    _require_target_layer(ref, request.target_layer)
    # AN EXPORT NEEDS A CHECKED IDENTITY (050 FR-050.21, FR-050.22): `require_jlens_gate(EXPORT_HF)` refused a stale
    # or unrecorded one before this handler ran; the task checks again.

    # A WRITE TOKEN IS KNOWABLE HERE. Deferring it to the worker spends a slot
    # on the single-GPU queue — possibly behind a 45-minute fit — to discover
    # something a sync function already answers, which is the doctrine this file
    # states 130 lines above.
    if not resolve_hf_token(request.access_token):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=(
                "Publishing needs a HuggingFace token with write access. None "
                "was supplied and none is configured."
            ),
        )

    task = _queue_without_leaking_token(
        publish_jlens_artifact_task,
        model_id=request.model_id,
        target_repo=request.target_repo,
        access_token=request.access_token,
        dataset=request.dataset,
        create_repo=request.create_repo,
        private=request.private,
        gate_ticket=gate_of(http_request).ticket(),
        published_by=actor_of(http_request),
        lens_id=request.lens_id,
    )
    jlens_progress.open_row(jlens_progress.PUBLISH, request.model_id, task.id)
    # Part C gap 9: name the lens being published, as acquire names the one it writes.
    return BandTaskAccepted(task_id=task.id, model_id=request.model_id, lens_id=ref.slug)


# ── ENH-016 051-B: the handoff export ─────────────────────────────────────────────────────────────────────────


def _handoff_readiness(ref: Any) -> Dict[str, Any]:
    """What an export of `ref` would meet now (the card and list_jlens_handoffs): publication and profile candidates."""
    from ....services import jlens_handoff_builder as hb, jlens_identity, jlens_publications

    lens_sha256 = jlens_identity.file_digest(ref.lens_path)
    latest = jlens_publications.latest(ref.directory)
    refusal_code = None
    try:
        hb.current_publication(ref.directory, lens_sha256)
    except hb.JLensRefusal as exc:
        refusal_code = exc.code
    try:
        from ....services import jlens_watchlist_store  # noqa: F401  (054)
        store = True
    except ImportError:
        store = False
    return {"lens_sha256": lens_sha256, "published": latest is not None, "publication_current": refusal_code is None,
            "publication": latest, "refusal": refusal_code,
            "profiles": hb.profile_candidates(_service().intervention_results(ref)), "watchlist_store": store}


@router.post(
    "/handoffs",
    response_model=JL.HandoffAccepted,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Export a lens, its watchlists and intervention profiles as a miServer handoff (051-B)",
    dependencies=[require_jlens_gate(PathClass.EXPORT_MISERVER), require_consumed_approval("export_jlens_handoff")],
    responses=gated_responses(JL.HandoffAccepted, status_code=status.HTTP_202_ACCEPTED),
)
async def export_handoff(request: HandoffExportRequest, http_request: Request,
                         db: AsyncSession = Depends(get_db)) -> JL.HandoffAccepted:
    """Queue a handoff export (GPU: directions and test vectors need the model). Refuses here what is knowable here,
    queuing nothing: the gate (dependency, first), a lens id that is not this model's, a lens never published or
    published as another file (`jlens_not_published`, `jlens_publication_stale`), an unknown record key
    (`jlens_profile_unknown`), a weak record without an acknowledgement (`jlens_profile_unvalidated`), a record with
    no profile form (`jlens_handoff_invalid`). The task checks them all again, and the watchlists' completeness."""
    from ....models.model import Model
    from ....services import jlens_handoff_builder as hb
    from ....services.probe_dataset_lifecycle import actor_of
    from ....workers import jlens_progress
    from ....workers.jlens_handoff_tasks import build_jlens_handoff_task, lens_by_id

    row = (await db.execute(select(Model).where(Model.id == request.model_id))).scalar_one_or_none()
    if row is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"No model with id {request.model_id!r}")
    block = gate_of(http_request)
    ref = lens_by_id(_service(), block.slug) if block.applies else None
    if ref is None or (request.lens_id and request.lens_id != ref.slug):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No committed lens {request.lens_id or 'by default'!r} for model {request.model_id!r}; "
                   "list_jlens_artifacts names the lenses (a lens id is <model-slug> or <model-slug>@<variant>)")
    from starlette.concurrency import run_in_threadpool

    def refuse_what_is_knowable() -> None:
        # Off the event loop: whole-file lens digests (see list_artifacts).
        from ....services import jlens_identity

        hb.current_publication(ref.directory, jlens_identity.file_digest(ref.lens_path), model_id=row.id)
        _handoff_recipe_or_refuse(ref)
        hb.select_profiles(_service().intervention_results(ref), request.profile_record_keys,
                           request.acknowledge_unvalidated)
        if request.watchlist_ids:
            hb.load_watchlists(request.watchlist_ids, _service())

    try:
        await run_in_threadpool(refuse_what_is_knowable)
    except hb.JLensRefusal as exc:
        raise exc.to_http() from exc
    gpu_request = resolve_gpu_request(request.gpu, can_split=True)
    task = gpu_delay(build_jlens_handoff_task)(
        model_id=row.id,
        lens_id=ref.slug,
        watchlist_ids=list(request.watchlist_ids),
        profile_record_keys=list(request.profile_record_keys),
        acknowledge_unvalidated=dict(request.acknowledge_unvalidated),
        positions_scope=dict(request.positions_scope),
        profile_names=dict(request.profile_names),
        test_vector_tolerance=request.test_vector_tolerance,
        gpu_request=gpu_request,
        gate_ticket=block.ticket(),
        requested_by=actor_of(http_request),
    )
    jlens_progress.open_row(jlens_progress.HANDOFF_EXPORT, row.id, task.id, retry_params={"gpu": gpu_request})
    return JL.HandoffAccepted(task_id=task.id, model_id=row.id, slug=ref.slug, queue="extraction")


@router.get(
    "/artifacts/{slug}/handoffs",
    response_model=JL.HandoffList,
    summary="A lens's stored handoffs (newest first, each re-validated and marked stale) and its export readiness",
)
async def list_handoffs_route(slug: str) -> JL.HandoffList:
    from ....services import jlens_handoff_builder as hb

    from starlette.concurrency import run_in_threadpool

    def read() -> JL.HandoffList:
        # Off the event loop: the readiness hashes the whole lens file (see list_artifacts).
        ref = _ref_by_slug(slug)
        readiness = _handoff_readiness(ref)
        return JL.HandoffList(slug=ref.slug,
                              handoffs=hb.list_handoffs(ref.directory, lens_sha256=readiness["lens_sha256"]),
                              readiness=readiness)

    return await run_in_threadpool(read)


@router.get(
    "/handoffs/{handoff_id}",
    response_model=JL.HandoffRead,
    summary="One stored handoff document, re-validated on read; a stale one is served marked, never as current",
)
def get_handoff_route(handoff_id: str) -> JL.HandoffRead:
    from ....services import jlens_handoff_builder as hb, jlens_identity

    if hb.HANDOFF_ID_RE.match(handoff_id):
        for ref in _service().list_artifacts():
            # Digest deferred: hashed only for the lens that holds the handoff, never every lens in the registry.
            read = hb.read_handoff(ref.directory, handoff_id,
                                   lens_sha256=lambda ref=ref: jlens_identity.file_digest(ref.lens_path))
            if read is not None:
                return JL.HandoffRead(**read, gate=read["document"].get("gate"))
    raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"No handoff {handoff_id!r}")


# ── BR-135 (1), (5): the raw exports a reader outside miWorkbench pins (miForge 027's watchlist score) ─────────────


from .wsp import refuse_agent_callers as _refuse_agent_callers  # noqa: E402  (the bundle-file rule)

_refuse_agent_callers_service_only = _refuse_agent_callers("operator_or_service_only")


def _current_handoff(handoff_id: str) -> Tuple[Any, Dict[str, Any]]:
    """The artifact and the stored handoff, refused unless it describes the lens as it is now: a stale handoff 409
    `jlens_handoff_stale`, one that breaks the contract 422 `jlens_handoff_invalid` (the send-to-miServer rule). A
    reader pins what it reads, so it must never pin a handoff miWorkbench itself would not send."""
    ref, read = _handoff_and_ref(handoff_id)
    if read["stale"]:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail={
            "code": "jlens_handoff_stale", "message": read["warning"], "stale_reasons": read["stale_reasons"],
            "next": [{"tool": "export_jlens_handoff", "args": {}, "why": "export a handoff of the lens as it is now"}]})
    if read["violations"]:
        first = read["violations"][0]
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail={
            "code": "jlens_handoff_invalid", "message": read["warning"], "rule": first.get("rule"),
            "violations": read["violations"]})
    return ref, read


@router.get(
    "/handoffs/{handoff_id}/document",
    dependencies=[Depends(_refuse_agent_callers_service_only)],
    summary="The stored handoff document itself (miworkbench-jlens-handoff-v1.json), for a reader that pins it",
)
def get_handoff_document_route(handoff_id: str) -> Response:
    """BR-135 (5): what miForge 027 reads as `handoff_route`: the document as stored, byte for byte, not the
    `{document, stale, ...}` read of `GET /handoffs/{id}`. `X-Content-SHA256` is the digest of the bytes served.
    Refused: unknown (404), stale (409 `jlens_handoff_stale`), invalid (422 `jlens_handoff_invalid`), and any agent
    caller (403 `operator_or_service_only`): an agent reads `GET /handoffs/{id}`."""
    import hashlib

    from ....services import jlens_handoff_builder as hb

    ref, _read = _current_handoff(handoff_id)
    body = (Path(ref.directory) / hb.HANDOFF_DIR / f"{handoff_id}.json").read_bytes()
    return Response(content=body, media_type="application/json",
                    headers={"X-Content-SHA256": hashlib.sha256(body).hexdigest()})


@router.get(
    "/handoffs/{handoff_id}/lens",
    dependencies=[Depends(_refuse_agent_callers_service_only)],
    summary="The lens file a stored handoff names, streamed, for a reader that pins it",
)
def get_handoff_lens_route(handoff_id: str):
    """BR-135 (1), (5): what miForge 027 reads as `lens_route`: the lens file of the artifact holding the handoff,
    whose SHA-256 the handoff names as `lens.lens_sha256` (`X-Content-SHA256` carries it; the reader hashes the bytes
    it got and compares). Refused as the document route is; a lens file that no longer has the digest the handoff
    names makes the handoff stale (`lens_changed`), so its bytes are never served under that handoff."""
    from fastapi.responses import FileResponse

    from ....services import jlens_identity

    ref, _read = _current_handoff(handoff_id)  # a changed lens file is `lens_changed`: refused 409 there
    digest = jlens_identity.file_digest(ref.lens_path)
    return FileResponse(ref.lens_path, media_type="application/octet-stream", filename=Path(ref.lens_path).name,
                        headers={"X-Content-SHA256": digest})


# ── Hub profiles (operator 2026-12-18): a handoff's profiles and watchlists published beside the lens ────────────


def _handoff_and_ref(handoff_id: str) -> Tuple[Any, Dict[str, Any]]:
    """The artifact holding a stored handoff and the handoff as read now (stale reasons included), or a 404."""
    from ....services import jlens_handoff_builder as hb, jlens_identity

    if hb.HANDOFF_ID_RE.match(handoff_id):
        for ref in _service().list_artifacts():
            # Digest deferred: hashed only for the lens that holds the handoff, never every lens in the registry.
            read = hb.read_handoff(ref.directory, handoff_id,
                                   lens_sha256=lambda ref=ref: jlens_identity.file_digest(ref.lens_path))
            if read is not None:
                return ref, read
    raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"No handoff {handoff_id!r}")


@router.post(
    "/handoffs/{handoff_id}/hub-documents",
    response_model=JL.HubDocumentsPublication,
    summary="Publish a handoff's intervention profiles (and optionally watchlists) to the Hub beside its lens",
    dependencies=[require_consumed_approval("publish_jlens_handoff_to_hub")],
    responses=gated_responses(JL.HubDocumentsPublication),
)
async def publish_hub_documents_route(handoff_id: str, request: HubDocumentsPublishRequest,
                                      http_request: Request) -> JL.HubDocumentsPublication:
    """Upload `profiles/<id>.json`, optionally `watchlists/<name>.json`, and `documents-index.json` (each file's
    SHA-256 and the shipped lens digest it binds) under the lens's published directory, in one Hub commit, and record
    the publication. Refused first: a stale handoff (`jlens_publication_stale`), nothing to publish
    (`jlens_hub_nothing_to_publish`), no token (`jlens_hub_token_missing`), and a Hub lens file that is absent or is
    not the bytes the handoff binds (`jlens_hub_lens_mismatch`). The token is never logged, stored or returned."""
    from starlette.concurrency import run_in_threadpool

    from ....services import jlens_hub_documents as hd
    from ....services.huggingface_sae_service import resolve_hf_token
    from ....services.jlens_gate import JLensRefusal
    from ....services.probe_dataset_lifecycle import actor_of

    ref, read = await run_in_threadpool(_handoff_and_ref, handoff_id)
    try:
        entry = await run_in_threadpool(
            lambda: hd.publish(ref.directory, read["document"], stale_reasons=read["stale_reasons"],
                               token=resolve_hf_token(request.access_token),
                               include_profiles=request.include_profiles,
                               include_watchlists=request.include_watchlists,
                               published_by=actor_of(http_request)))
    except JLensRefusal as exc:
        raise exc.to_http() from exc
    except HTTPException:
        raise
    except Exception as exc:  # noqa: BLE001 - a Hub failure; the class name only, never text that may echo a header
        logger.warning("Hub documents publish of %s failed: %s", handoff_id, type(exc).__name__)
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY,
                            detail=f"The Hub refused or failed the upload ({type(exc).__name__}); nothing was "
                                   "recorded. Check the token's write access to the repository and retry.") from None
    return JL.HubDocumentsPublication(**entry)


@router.get(
    "/handoffs/{handoff_id}/hub-documents",
    response_model=JL.HubDocumentsPublications,
    summary="A handoff's recorded Hub publications of its profiles and watchlists (oldest first)",
)
def list_hub_documents_route(handoff_id: str) -> JL.HubDocumentsPublications:
    from ....services import jlens_hub_documents as hd

    ref, _ = _handoff_and_ref(handoff_id)
    return JL.HubDocumentsPublications(handoff_id=handoff_id,
                                       publications=[JL.HubDocumentsPublication(**r)
                                                     for r in hd.list_for(ref.directory, handoff_id)])


@router.post(
    "/handoffs/{handoff_id}/send-to-miserver",
    response_model=JL.HandoffSendReport,
    summary="Import a stored handoff into miServer by its id: the lens, and on request its watchlists and profiles",
)
def send_handoff_route(handoff_id: str, request: HandoffSendRequest) -> JL.HandoffSendReport:
    """miWorkbench reads its own stored handoff and posts it to miServer's import routes (acceptance 2026-12-18, G1:
    the document is too large for an agent to relay; G2: the watchlists and profiles it carries come too when asked).
    One report per item. Refuses, sending nothing: an unknown handoff (404), a stale one (`jlens_handoff_stale`), one
    that breaks the contract as it reads now (`jlens_handoff_invalid`), miServer not connected
    (`miserver_not_configured`) or not answering (`miserver_unreachable`). Not gated: miServer's imports arm, mount
    and serve nothing."""
    from ....services import jlens_handoff_builder as hb, jlens_identity, miserver_jlens_send as send

    read = None
    names: Dict[str, str] = {}
    if hb.HANDOFF_ID_RE.match(handoff_id):
        for ref in _service().list_artifacts():
            # Digest deferred: hashed only for the lens that holds the handoff, never every lens in the registry.
            read = hb.read_handoff(ref.directory, handoff_id,
                                   lens_sha256=lambda ref=ref: jlens_identity.file_digest(ref.lens_path))
            if read is not None:
                names = hb.read_profile_names(ref.directory, handoff_id)
                break
    if read is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"No handoff {handoff_id!r}")
    if read["stale"]:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail={
            "code": "jlens_handoff_stale", "message": read["warning"], "stale_reasons": read["stale_reasons"],
            "next": [{"tool": "export_jlens_handoff", "args": {}, "why": "export a handoff of the lens as it is now"}]})
    if read["violations"]:
        first = read["violations"][0]
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail={
            "code": "jlens_handoff_invalid", "message": read["warning"], "rule": first.get("rule"),
            "violations": read["violations"]})
    try:
        report = send.send_handoff(read["document"], include_watchlists=request.include_watchlists,
                                   include_profiles=request.include_profiles, on_conflict=request.on_conflict,
                                   profile_scope=request.profile_scope, profile_names=names)
    except send.NotConfigured as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                            detail={"code": "miserver_not_configured", "message": str(exc)}) from exc
    except send.Unreachable as exc:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY,
                            detail={"code": "miserver_unreachable", "message": str(exc)}) from exc
    hint = send.lens_poll_hint(report)
    return JL.HandoffSendReport(**report, next=[hint] if hint else [])


@router.post(
    "/miserver-profiles/{profile_id}/scope",
    response_model=JL.MiServerProfileScope,
    summary="Set where an inactive miServer intervention profile acts: its block's output or its write matrices",
)
def set_miserver_profile_scope_route(profile_id: str, request: MiServerProfileScopeRequest) -> JL.MiServerProfileScope:
    """The UI's control for miServer's `POST /api/jlens/profiles/{id}/scope` (miServer v1.51; the MCP relay is
    `miserver_set_jlens_profile_scope`). miServer's refusals pass through with its code: `JLENS_PROFILE_ACTIVE` (409,
    deactivate it in miServer first), `JLENS_WRITE_SCOPE_UNSUPPORTED` (422), `JLENS_PROFILE_NOT_FOUND` (404). Also
    `miserver_not_configured` (503) and `miserver_unreachable` (502). Not gated: it changes nothing served."""
    from ....services import miserver_jlens_send as send

    try:
        answer = send.set_profile_scope(profile_id, request.scope)
    except send.NotConfigured as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                            detail={"code": "miserver_not_configured", "message": str(exc)}) from exc
    except send.Unreachable as exc:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY,
                            detail={"code": "miserver_unreachable", "message": str(exc)}) from exc
    except send.Refused as exc:
        err = exc.error
        passed = err.get("http_status") if err.get("http_status") in (404, 409, 422) else 502
        raise HTTPException(status_code=passed, detail={
            "code": "miserver_refused", "miserver_code": err.get("miserver_code"), "message": err.get("message"),
            "details": err.get("details")}) from exc
    return JL.MiServerProfileScope(**answer)


@router.patch(
    "/miserver-profiles/{profile_id}",
    response_model=JL.MiServerProfileRenamed,
    summary="Rename a miServer intervention profile",
)
def rename_miserver_profile_route(profile_id: str, request: MiServerProfileRenameRequest) -> JL.MiServerProfileRenamed:
    """The UI's control for miServer's `PATCH /api/jlens/profiles/{id}` `{name}` (demo gap G1, 2026-12-19; the MCP
    relay is `miserver_rename_jlens_profile`). miServer's refusals pass through with its code
    (`JLENS_PROFILE_NOT_FOUND` 404, its 422 for a bad name). Also `miserver_not_configured` (503) and
    `miserver_unreachable` (502). Not gated: a name changes nothing served."""
    from ....services import miserver_jlens_send as send

    try:
        answer = send.rename_profile(profile_id, request.name)
    except send.NotConfigured as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                            detail={"code": "miserver_not_configured", "message": str(exc)}) from exc
    except send.Unreachable as exc:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY,
                            detail={"code": "miserver_unreachable", "message": str(exc)}) from exc
    except send.Refused as exc:
        err = exc.error
        passed = err.get("http_status") if err.get("http_status") in (404, 409, 422) else 502
        raise HTTPException(status_code=passed, detail={
            "code": "miserver_refused", "miserver_code": err.get("miserver_code"), "message": err.get("message"),
            "details": err.get("details")}) from exc
    return JL.MiServerProfileRenamed(**answer)


def _intervention_prompts_of(request: "InterventionRequest") -> Optional[List[str]]:
    """The trial prompts: `prompts`, or a kept run's prompts with `prompts` appended (G3). Refuses before queueing."""
    if not request.prompts_from_record_key:
        return request.prompts
    kept = _service().intervention_prompts(request.prompts_from_record_key)
    if kept is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail={
            "code": "jlens_intervention_prompts_unknown",
            "message": f"No kept prompts for {request.prompts_from_record_key!r}: the run is unknown, was made before "
                       "prompts were kept, or its prompts were deleted.",
            "record_key": request.prompts_from_record_key})
    combined = [*kept["prompts"], *(request.prompts or [])]
    if len(combined) > 512:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail={
            "code": "jlens_too_many_prompts",
            "message": f"{len(kept['prompts'])} kept prompts plus {len(request.prompts or [])} more is {len(combined)}; "
                       "the most a run takes is 512.",
            "record_key": request.prompts_from_record_key})
    return combined


async def _refuse_unknown_kept_prompts_before_approval(http_request: Request) -> None:
    """G3: `prompts_from_record_key` naming no kept prompts (404) or too many in all (422) is refused BEFORE the
    approval gate, so the refusal neither files nor spends an approval. The handler checks again; a body this cannot
    read is left to the handler's own validation."""
    from ....core.approval_gate import read_json_body

    try:
        request = InterventionRequest.model_validate(await read_json_body(http_request) or {})
    except Exception:  # noqa: BLE001 - the handler refuses it in its own words
        return
    _intervention_prompts_of(request)


@router.get(
    "/interventions/{record_key}/prompts",
    response_model=JL.InterventionPromptsPage,
    summary="A credited intervention run's prompts and per-prompt results (ranks, top tokens, hits), paged",
)
def intervention_prompts_route(record_key: str, offset: int = Query(0, ge=0),
                               limit: int = Query(100, ge=1, le=512)) -> JL.InterventionPromptsPage:
    """Each prompt of a credited run (`ir_…`, as `get_jlens_interventions` and the handoff readiness name it), in run
    order: its text, each arm's rank of the target (0 = top-1; null = outside the 50 examined) and top-1 token, and the
    top-1 / top-5 hit flags the aggregate counts. Kept beside the lens, never in its published `interventions.json`.
    404 `jlens_intervention_prompts_unknown`: a run made before prompts were kept, a deleted one, or no such run.
    `stale` is true when the lens file changed since the run."""
    kept = _service().intervention_prompts(record_key)
    if kept is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail={
            "code": "jlens_intervention_prompts_unknown",
            "message": f"No kept prompts for {record_key!r}: the run is unknown, was made before prompts were kept, "
                       "or its prompts were deleted.", "record_key": record_key})
    prompts, rows = kept["prompts"], kept["rows"]
    page = []
    for i in range(offset, min(offset + limit, len(prompts))):
        row = dict(rows[i]) if i < len(rows) and isinstance(rows[i], dict) else {"index": i}
        row["index"] = i
        row["prompt"] = prompts[i]
        page.append(JL.InterventionPromptRow(**row))
    return JL.InterventionPromptsPage(record_key=record_key, slug=kept["slug"], lens_sha256=kept["lens_sha256"],
                                      stale=kept["stale"], n_prompts=len(prompts), offset=offset, limit=limit,
                                      rows=page)


@router.delete(
    "/interventions/{record_key}/prompts",
    response_model=JL.InterventionPromptsDeleted,
    summary="Delete a credited run's kept prompts (its record and figures stay)",
)
def delete_intervention_prompts_route(record_key: str) -> JL.InterventionPromptsDeleted:
    """Removes the prompt text and per-prompt rows kept with a run; the record in `interventions.json` (which never
    carried them) is untouched. 404 `jlens_intervention_prompts_unknown` when none are kept."""
    if not _service().delete_intervention_prompts(record_key):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail={
            "code": "jlens_intervention_prompts_unknown",
            "message": f"No kept prompts for {record_key!r}.", "record_key": record_key})
    return JL.InterventionPromptsDeleted(record_key=record_key, deleted=True)


@router.post(
    "/interventions",
    response_model=BandTaskAccepted,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Run a J-space intervention with its matched control (BR-018)",
    dependencies=[require_jlens_gate(PathClass.INTERVENTION), Depends(_refuse_unknown_kept_prompts_before_approval),
                  require_consumed_approval("run_jlens_intervention")],
    responses=gated_responses(BandTaskAccepted, status_code=status.HTTP_202_ACCEPTED),
)
async def run_intervention(
    request: InterventionRequest, http_request: Request, db: AsyncSession = Depends(get_db)
) -> BandTaskAccepted:
    """Queue an intervention. The control runs in the same task, always."""
    from ....models.model import Model
    from ....workers.jlens_intervention_tasks import run_intervention_task

    result = await db.execute(select(Model).where(Model.id == request.model_id))
    model_row = result.scalar_one_or_none()
    if model_row is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No model with id {request.model_id!r}",
        )

    if request.direction is not None and request.direction_token:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                "supply direction OR direction_token, not both — silently "
                "preferring one would run an intervention along a direction "
                "the caller did not choose"
            ),
        )

    # THE COVERAGE REFUSAL, WHERE IT IS FREE.
    #
    # Naming `artifact_id` credits that lens: the run appends an
    # `evidence_rung: 2` record to its `interventions.json`, the file that
    # travels to HuggingFace and into a serving runtime. The worker refuses
    # layers the artifact was never fitted at — but only after this route has
    # returned 202 and the job has taken a slot on a single-GPU queue that may
    # sit behind a 45-minute fit. Which layers a lens covers is on disk and
    # needs no model, so the honest answer is a 400 before anything is queued.
    #
    # THE WORKER KEEPS ITS CHECK. This one reads the artifact listing; that one
    # reads the transport actually built for the run. A caller reaching the
    # worker by another route must still be refused.
    if request.artifact_id:
        # RESOLVED THE WAY THE WORKER RESOLVES IT — by the MODEL's repo id, via
        # `service.find(loaded.name)`, not by treating the slug as a key into
        # every artifact on disk. A slug belonging to a DIFFERENT model would
        # otherwise be found here and its coverage used to compute a 400 about
        # layers, pre-empting `_validated_report`'s accurate "that artifact is
        # not fitted for this model".
        service = JLensArtifactService(settings.jlens_artifacts_dir)
        repo_id = getattr(model_row, "repo_id", None)
        # ENH-016 B5: the named lens id of THIS model (default or a variant); another model's id finds nothing here.
        try:
            ref = service.find(_lens_key(repo_id, request.artifact_id)) if repo_id else None
        except ValueError:
            ref = None
        # Only this model's own artifact is checked here. A mismatch is the
        # worker's to refuse, with the reason that actually applies.
        if ref is not None and ref.slug == request.artifact_id:
            # FROM config.yaml, NOT THE TENSORS. `_load_payload` does a full
            # `torch.load` of the Jacobian — ~276 MB for the artifacts on this
            # box and over a gigabyte for a full large-model fit — synchronously
            # inside an `async def`, which blocks the API event loop on every
            # Steer and Swap click. `fitted_layers` answers the same question
            # from the config file with the same empty-means-unknown semantics,
            # and is what `/jlens/artifacts` already uses.
            fitted = sorted(service.fitted_layers(ref))
            # EMPTY MEANS UNKNOWN, not "covers nothing". An artifact whose
            # payload will not deserialize is a different failure, and the
            # worker reports it with the right words.
            if request.layers is None:
                from ....services.jlens_band_service import load_band_report
                from ....services.jlens_intervention import default_layers_from_band

                band = default_layers_from_band(load_band_report(ref.directory))
                if fitted and band:
                    band = [l for l in band if l in set(fitted)]
                if not band:
                    raise HTTPException(
                        status_code=status.HTTP_400_BAD_REQUEST,
                        detail=(
                            f"layers are required: artifact {request.artifact_id!r} "
                            "has no workspace band within its fitted layers "
                            "(compute_jlens_band_report derives one). Name the layers."
                        ),
                    )
            elif fitted:
                uncovered = sorted(set(request.layers) - set(fitted))
                if uncovered:
                    raise HTTPException(
                        status_code=status.HTTP_400_BAD_REQUEST,
                        detail=(
                            f"layers {uncovered} are not fitted in artifact "
                            f"{request.artifact_id!r} (it covers {fitted}), so it "
                            "cannot be credited for an intervention there. Drop "
                            "artifact_id to run this as an exploratory "
                            "intervention, or choose layers the lens covers."
                        ),
                    )

    from ....workers import jlens_progress

    trial_prompts = _intervention_prompts_of(request)
    gpu_request = resolve_gpu_request(request.gpu, can_split=True)
    task = gpu_delay(run_intervention_task)(
        model_id=request.model_id,
        prompt=request.prompt,
        primitive=request.primitive,
        prompts=trial_prompts,
        target_token=request.target_token,
        layers=request.layers,
        direction=request.direction,
        direction_token=request.direction_token,
        strength=request.strength,
        k=request.k,
        control_seed=request.control_seed,
        positions=request.positions,
        artifact_id=request.artifact_id,
        direction_basis=request.direction_basis,
        gpu_request=gpu_request,
        clamp_tokens=request.clamp_tokens,
        clamp_layers=request.clamp_layers,
        gate_ticket=gate_of(http_request).ticket(),
    )
    jlens_progress.open_row(
        jlens_progress.INTERVENTION,
        request.model_id,
        task.id,
        retry_params={"gpu": gpu_request},
    )
    return BandTaskAccepted(task_id=task.id, model_id=request.model_id)


@router.post(
    "/watchlists",
    response_model=WatchlistResponse,
    summary="Author a watchlist for runtime handoff",
)
async def create_watchlist(request: WatchlistRequest) -> WatchlistResponse:
    """Validate and echo a watchlist definition (BR-025).

    A watchlist missing its scoring definition or its artifact reference is
    REFUSED here rather than exported and discovered later: a threshold applied
    to a differently computed score is a different detector, and the consumer
    has no way to notice.
    """
    from ....services.jlens_watchlist import WatchedConcept, Watchlist

    try:
        watchlist = Watchlist(
            name=request.name,
            concepts=[
                WatchedConcept(token=c["token"], threshold=float(c["threshold"]))
                for c in request.concepts
            ],
            scoring_definition=request.scoring_definition,
            artifact_ref=request.artifact_ref,
            control_set=request.control_set,
        )
    except (ValueError, KeyError) as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))

    from ....services.jspace_documents import (
        DocumentUnavailable,
        dump_document,
        read_config,
        recipe_from_config,
        watchlist_document,
    )

    document = None
    reason = None
    artifact = _committed_artifact(_service(), watchlist.artifact_ref)
    if artifact is None:
        reason = f"no committed J-lens artifact {watchlist.artifact_ref!r}"
    else:
        try:
            recipe = recipe_from_config(read_config(artifact.config_path))
            document = dump_document(watchlist_document(watchlist, recipe))
        except DocumentUnavailable as exc:
            reason = str(exc)

    saved = None
    if not request.validate_only:
        # 054 FR-3: persist version 1, bound to the lens's CURRENT digest (a later refit makes it read stale).
        from starlette.concurrency import run_in_threadpool

        from ....core.database import get_sync_db
        from ....services import jlens_watchlist_store as store

        ref, digest = store.current_lens(_service(), watchlist.artifact_ref)
        if ref is None:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail={
                "code": "jlens_artifact_unknown",
                "message": f"no committed J-lens artifact {watchlist.artifact_ref!r} to bind the watchlist to; "
                           "pass validate_only to check the definition alone"})
        try:
            concepts = store.validate_definition(
                name=request.name, lens_ref=ref.slug, scoring_definition=request.scoring_definition,
                concepts=request.concepts, control_set=request.control_set,
                window_aggregation=request.window_aggregation)
        except ValueError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))

        def write():
            with get_sync_db() as s:
                # 057 FR-057.31 (Q11): a multi-piece concept is stored with its caveat; scoring is unchanged.
                caveats = store.caveats_for_lens(s, ref, [c["token"] for c in concepts])
                row, _ = store.create(
                    s, name=request.name, lens_slug=ref.slug, lens_sha256=digest,
                    scoring_definition=request.scoring_definition, concepts=concepts,
                    control_set=request.control_set, layers=request.layers,
                    window_aggregation=request.window_aggregation, concept_selection=request.concept_selection,
                    warnings=caveats)
                s.commit()
                return store.watchlist_answer(s, row, _service(), with_versions=False)

        saved = await run_in_threadpool(write)

    return WatchlistResponse(
        name=watchlist.name,
        artifact_ref=watchlist.artifact_ref,
        scoring_definition=watchlist.scoring_definition,
        concept_count=len(watchlist.concepts),
        document=document,
        document_unavailable_reason=reason,
        watchlist=saved,
    )


def _handoff_recipe_or_refuse(ref: Any) -> None:
    """057 FR-057.26 at handoff: the document the handoff carries needs the recorded target and position fields; a
    config without one refuses `recipe_field_missing` (a `JLensRefusal`) before anything is queued."""
    from ....services.jspace_documents import RecipeFieldMissing, read_config, recipe_from_config, target_layer_of

    config = read_config(ref.config_path)
    try:
        target_layer_of(config)
        recipe_from_config(config)
    except RecipeFieldMissing as exc:
        raise exc.to_refusal() from exc
    except Exception:  # noqa: BLE001 - another unrecorded fact is the task's refusal, as it was
        return


def _require_target_layer(ref: Any, stated: Optional[str]) -> None:
    """057 FR-057.26 at publish: the lens config must record its target block, or the operator states it here (written
    to the config as `stated_by_operator`). Refused 409 `recipe_field_missing` otherwise; a statement that contradicts
    the recorded target is refused too. Never defaulted."""
    from ....services.jspace_documents import (
        DocumentUnavailable,
        RecipeFieldMissing,
        read_config,
        state_target_layer,
    )

    if read_config(ref.config_path).get("target_layer") is None and stated is None:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT,
                            detail=RecipeFieldMissing("target_layer").to_detail())
    if stated is not None:
        try:
            state_target_layer(ref.config_path, stated)
        except DocumentUnavailable as exc:
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc


def _document_refusal(exc: Exception) -> Any:
    """A document refusal's 409 detail: `{code: "recipe_field_missing", field, message}` for a config that lacks the
    target or a position field (057 FR-057.25/.26), the plain reason otherwise."""
    from ....services.jspace_documents import RecipeFieldMissing

    return exc.to_detail() if isinstance(exc, RecipeFieldMissing) else str(exc)


@router.get(
    "/artifacts/{slug}/document",
    summary="The artifact as a portable mistudio.jlens-artifact/v1 document (Track A)",
    responses={200: {"description": "The artifact as a mistudio.jlens-artifact/v1 document", "content": {"application/json": {"schema": {"$ref": JL.JSPACE_CONTRACTS_ID}}}}},
)
async def artifact_document_route(slug: str) -> Dict[str, Any]:
    """Describe a committed lens directory for a consumer that MOUNTS it (BR-022).

    Carries no weights — there is no ingestion API upstream, so a document that
    embedded the tensors would describe a transfer nobody performs. 409 when the
    artifact's own config lacks a fact the v1 document must state (an acquired lens
    that shipped no recipe); `GET .../document-v2` answers that lens as
    `jlens-artifact/v2`, each unknown fact named (Part C gap 4).
    """
    from ....services.jspace_documents import (
        DocumentUnavailable,
        artifact_document,
        dump_document,
    )

    service = _service()
    ref = _committed_artifact(service, slug)
    if ref is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"No artifact {slug!r}")
    try:
        return dump_document(artifact_document(service, ref))
    except DocumentUnavailable as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=_document_refusal(exc))


#: Part C gap 4 (2026-12-13): the published v2 kind for an artifact whose source does not state every recipe fact.
JLENS_ARTIFACT_V2_ID = "https://hitsai.net/schemas/jlens-artifact-v2.json"


@router.get(
    "/artifacts/{slug}/document-v2",
    summary="The artifact as a portable document, v1 when its recipe is complete, else jlens-artifact/v2 (Part C gap 4)",
    responses={200: {"description": "A mistudio.jlens-artifact/v1 document, or v2 naming the unrecorded facts",
                     "content": {"application/json": {"schema": {"anyOf": [
                         {"$ref": JL.JSPACE_CONTRACTS_ID}, {"$ref": JLENS_ARTIFACT_V2_ID}]}}}}},
)
async def artifact_document_v2_route(slug: str) -> Dict[str, Any]:
    """Describe a committed lens directory, never refusing over an unrecorded recipe fact.

    An artifact whose own config records every recipe fact answers the v1 document, exactly as `.../document`
    does. One whose source does not (an ACQUIRED lens whose publisher recorded no corpus or sequence length; the
    `.../document` route answers it 409) answers `mistudio.jlens-artifact/v2`: what the artifact's config and its
    publisher's config state, each unknown fact null and named in `recipe.unrecorded`, and `acquired_from` (repo,
    path, revision). 409 only when the config lacks the model or its dimensions, which are never unknown."""
    from ....services.jspace_documents import DocumentUnavailable, artifact_document, dump_document

    service = _service()
    ref = _committed_artifact(service, slug)
    if ref is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"No artifact {slug!r}")
    try:
        return dump_document(artifact_document(service, ref, allow_unrecorded=True))
    except DocumentUnavailable as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=_document_refusal(exc))


@router.post(
    "/documents/validate",
    summary="Validate a J-space interchange document by its versioned kind",
    responses={200: {"model": JL.JSpaceDocumentValidated, "description": "The document's kind and the document as read"}},
)
async def validate_document(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Read one of the four J-space kinds (027 task 4.1). Stores NOTHING.

    An unknown kind — including a newer version of a known one — is a 422, never
    read as the older version with fields missing (027 FTID pitfall 3).
    """
    from pydantic import ValidationError

    from ....schemas.jspace_contracts import KIND_JLENS_ARTIFACT_V2
    from ....services.jspace_documents import (
        UnknownDocumentKind,
        dump_document,
        parse_document,
    )

    # Train 3 fix A (2026-12-13): this route answers the four v1 kinds its answer contract lists. A v2 artifact
    # document has its own route, so it is refused here with a code naming it, never answered in a shape the contract
    # does not list.
    if isinstance(payload, dict) and payload.get("kind") == KIND_JLENS_ARTIFACT_V2:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail={"code": "jlens_document_wrong_route", "kind": KIND_JLENS_ARTIFACT_V2,
                    "route": "/api/v1/jlens/documents/validate-v2",
                    "message": f"{KIND_JLENS_ARTIFACT_V2} is validated by POST /jlens/documents/validate-v2 "
                               "(validate_jlens_document sends it there)"},
        )
    try:
        document = parse_document(payload)
    except UnknownDocumentKind as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc))
    except ValidationError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=exc.errors(include_url=False, include_input=False),
        )
    return {"kind": document.kind, "document": dump_document(document)}


@router.post(
    "/documents/validate-v2",
    summary="Validate a mistudio.jlens-artifact/v2 document (an acquired lens's, unrecorded facts named)",
    responses={200: {"model": JL.JLensArtifactV2Validated, "description": "The kind and the document as read"}},
)
async def validate_document_v2(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Read a `mistudio.jlens-artifact/v2` document (Part C gap 4; train 3 fix A). Stores NOTHING.

    Additive beside `POST /jlens/documents/validate`, which keeps the four v1 kinds. Any other kind is a 422 naming the
    route that reads it; a v2 document that breaks its schema is FastAPI's 422 list.
    """
    from pydantic import ValidationError

    from ....schemas.jspace_contracts import KIND_JLENS_ARTIFACT_V2, JLensArtifactDocumentV2
    from ....services.jspace_documents import dump_document

    kind = payload.get("kind") if isinstance(payload, dict) else None
    if kind != KIND_JLENS_ARTIFACT_V2:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail={"code": "jlens_document_wrong_route", "kind": kind if isinstance(kind, str) else None,
                    "route": "/api/v1/jlens/documents/validate",
                    "message": f"this route reads only {KIND_JLENS_ARTIFACT_V2}; other kinds go to "
                               "POST /jlens/documents/validate"},
        )
    try:
        document = JLensArtifactDocumentV2.model_validate(payload)
    except ValidationError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=exc.errors(include_url=False, include_input=False),
        )
    return {"kind": document.kind, "document": dump_document(document)}


class CostEstimateResponse(BaseModel):
    operation: str
    order_of_magnitude_seconds: float
    order_of_magnitude_peak_bytes: int
    basis: str
    is_estimate: bool = True
    #: A FIT's peaks in their two places (053 finding 1): the card (weights + backward workspace) and the host (the
    #: fp32 accumulators). Null for other operations.
    card_peak_bytes: Optional[int] = None
    host_peak_bytes: Optional[int] = None
    #: The CAPACITY PLAN for a fit when `model_id` is given (053 FR-3): one pass, layer groups (the fallback picked
    #: from the detected cards and host memory), does_not_fit (what `POST /jlens/fit` refuses), or unknown.
    plan: Optional[Dict[str, Any]] = None


@router.get(
    "/cost-estimate",
    response_model=CostEstimateResponse,
    summary="Estimate an operation's cost BEFORE committing to it",
)
async def cost_estimate(
    operation: str,
    d_model: int,
    n_layers: int,
    n_positions: int = 1,
    n_prompts: int = 1,
    weights_bytes: int = 0,
    n_vocab: int = 0,
    k: int = 8,
    n_features: int = 0,
    layers_to_target: int = 0,
    intermediate: int = 0,
    heads: int = 0,
    group_layers: int = 0,
    blocks_to_target: int = 0,
    model_id: Optional[str] = None,
    layers: Optional[List[int]] = Query(None),
    target_layer: Literal["final", "penultimate"] = "final",
    max_seq_len: int = Query(128, ge=2, le=32768),
    gpu: str = AUTO,
    db: AsyncSession = Depends(get_db),
    lens_type: Optional[Literal["jacobian", "logit", "template"]] = None,
) -> CostEstimateResponse:
    """Order-of-magnitude cost for one J-space operation class (BR-028).

    An unknown class is a 400 rather than a cheap default: a small number
    invites exactly the run it should warn about, and a caller cannot tell
    "cheap" from "unmeasured".

    PASS `weights_bytes` FOR A FIT. The resident model dominates a fit's peak —
    12.79 of 16.6 GiB on the one run that has been measured — and this endpoint
    cannot infer it from `d_model` alone. Omitted, the peak is everything EXCEPT
    the weights, and the returned `basis` says so. For a fit, `layers_to_target` (blocks from the first up to the
    deepest fitted), `intermediate`, `heads` and `n_vocab` give the backward workspace from the fitter's own bound and
    the depth term (050 FR-050.30); omitted, the flat cap and a depth factor of 1.0, said in `basis`. For a fit run as
    LAYER GROUPS (ENH-016 053), `group_layers` is the most layers per group: the peak is then one group's and the time
    the sum of the groups'. `blocks_to_target` (blocks from the FIRST fitted layer to the target) gives the depth term
    the time follows (053 2.6); with `model_id` it is derived from the model and `layers` when omitted. For a decomposition, `lens_type=jacobian` adds the atom-norm term (055 PD-055-2).

    THE CAPACITY PLAN (053 FR-3): with `model_id` (and optionally `layers`, `target_layer`, `max_seq_len`, `gpu`) a
    fit also answers `plan`, read against the cards and host memory detected NOW: the same plan `POST /jlens/fit`
    builds and refuses on (`jlens_fit_does_not_fit`).
    """
    from ....services.jlens_watchlist import OperationClass, estimate_cost

    try:
        op = OperationClass(operation)
    except ValueError:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"unknown operation {operation!r}. Known: "
                f"{[o.value for o in OperationClass]}"
            ),
        )

    record = None
    if model_id and op is OperationClass.ARTIFACT_CONSTRUCTION:
        record = await _model_row(db, model_id)
        if blocks_to_target <= 0:
            blocks_to_target = _blocks_to_target(record, layers, target_layer)
    try:
        est = estimate_cost(
            op,
            d_model=d_model,
            n_layers=n_layers,
            n_positions=n_positions,
            n_prompts=n_prompts,
            weights_bytes=weights_bytes,
            n_vocab=n_vocab,
            k=k,
            n_features=n_features,
            layers_to_target=layers_to_target,
            intermediate=intermediate,
            heads=heads,
            group_layers=group_layers,
            blocks_to_target=blocks_to_target,
            lens_type=lens_type,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))
    plan = None
    if record is not None:
        plan = (await _fit_plan(record, layers=layers, target_layer=target_layer, max_seq_len=max_seq_len,
                                gpu_request=resolve_gpu_request(gpu, can_split=False))).to_dict()
    return CostEstimateResponse(
        operation=est.operation.value,
        order_of_magnitude_seconds=est.order_of_magnitude_seconds,
        order_of_magnitude_peak_bytes=est.order_of_magnitude_peak_bytes,
        basis=est.basis,
        card_peak_bytes=est.card_peak_bytes,
        host_peak_bytes=est.host_peak_bytes,
        plan=plan,
    )


def _quoted_figures(plan: Any, request: "FitRequest", record: Any) -> Dict[str, Any]:
    """What the plan quoted for this fit, carried to the worker so the measurement row stores measured BESIDE quoted
    (053 FR-2)."""
    from ....services.jlens_watchlist import OperationClass, estimate_cost

    quoted: Dict[str, Any] = {"plan_mode": plan.mode, "card_peak_bytes": plan.card_peak_bytes,
                              "host_peak_bytes": plan.host_peak_bytes, "seconds": None}
    arch = getattr(record, "architecture_config", None)
    arch = arch if isinstance(arch, dict) else {}
    hidden = arch.get("hidden_size")
    if isinstance(hidden, int) and hidden > 0 and plan.layers:
        n_prompts = request.max_prompts or (len(request.prompts) if request.prompts else request.n_prompts)
        est = estimate_cost(OperationClass.ARTIFACT_CONSTRUCTION, d_model=hidden, n_layers=len(plan.layers),
                            n_positions=request.max_seq_len, n_prompts=n_prompts,
                            layers_to_target=max(plan.layers) + 1,
                            blocks_to_target=_blocks_to_target(record, plan.layers, request.target_layer))
        quoted["seconds"] = est.order_of_magnitude_seconds
    return quoted


def _blocks_to_target(record: Any, layers: Optional[List[int]], target_layer: str) -> int:
    """Blocks a fit's backward traverses: from the first fitted layer to the target (053 2.6), from the model's own
    layer count. 0 (no depth term) when the model records none."""
    arch = getattr(record, "architecture_config", None)
    n_blocks = arch.get("num_hidden_layers") if isinstance(arch, dict) else None
    if not isinstance(n_blocks, int) or n_blocks <= 0:
        return 0
    target = n_blocks if target_layer == "final" else n_blocks - 1
    first = min(layers) if layers else 0
    return max(1, target - first)


async def _fit_plan(record: Any, *, layers: Optional[List[int]], target_layer: str, max_seq_len: int,
                    gpu_request: str):
    """The capacity plan for a fit of this model (053 FR-3), off the event loop (it reads NVML and /proc)."""
    from starlette.concurrency import run_in_threadpool

    from ....services import jlens_fit_plan

    return await run_in_threadpool(
        jlens_fit_plan.plan_for_model, record, layers=layers, target_layer=target_layer, max_seq_len=max_seq_len,
        gpu_request=gpu_request,
    )


class EvalSetRef(BaseModel):
    """One evaluation set of a run: one of the reference's six names and the miWorkbench dataset that holds it, which
    must have been downloaded at a recorded commit (FR-050.27; 052 adds a miDataworks version)."""

    name: str = Field(..., description="One of the reference's six: multihop, multilingual, order_ops, poetry, typo, "
                                       "association")
    dataset_id: Optional[str] = Field(None, description="The miWorkbench dataset holding the set's rows (`prompt`, "
                                                        "`intermediates`), downloaded pinned. OMIT to use the vendored "
                                                        "copy (docs/schemas/jlens-eval-sets) at its pinned commit. "
                                                        "Refused when miDataworks is connected: name a version")
    #: 052 FR-052.8 (D31, D52): a miDataworks version whose split is marked `replication_eval` for this set, published
    #: and downloaded at its commit. Needs miDataworks; with it connected, a plain `dataset_id` is refused.
    version_id: Optional[str] = Field(None, min_length=1, max_length=255,
                                      description="A miDataworks `replication_eval` version for this set (needs "
                                                  "miDataworks)")

    @model_validator(mode="after")
    def _one_source(self):
        if self.dataset_id and self.version_id:
            raise ValueError("name the set's rows by `dataset_id` or `version_id`, not both")
        return self


class ReplicationRunRequest(BaseModel):
    """Start a replication run of one lens (050 FR-050.24 to .29). The reference commit is REQUIRED (FR-050.29): the
    reference is unmaintained, so a figure without the commit it follows cannot be compared to anything later."""

    slug: str = Field(..., min_length=1, description="The lens (artifact slug) to measure")
    sets: Optional[List[EvalSetRef]] = Field(None, min_length=1, max_length=6,
                                             description="The evaluation sets to run, each once. OMIT for all six, "
                                                         "vendored at their pinned commit")
    reference_commit: Optional[str] = Field(None, pattern=r"^[0-9a-f]{7,40}$",
                                            description="The reference implementation's commit (hex) whose formulas "
                                                        "the run follows. OMIT to use the vendored sets' commit")
    k_max: int = Field(100, ge=1, le=10000, description="pass@k is read for k = 1..k_max")
    gpu: GpuRequestStr = Field(AUTO, description=GPU_REQUEST_DESCRIPTION)
    #: 052 FR-052.9: run although an evaluation row is in the lens's fitting corpus (or the corpus cannot be checked).
    #: Needs `overlap_reason`; the overlap report records both.
    acknowledge_overlap: bool = Field(False, description="Run although evaluation rows overlap the fitting corpus, or "
                                                         "it cannot be checked; needs overlap_reason")
    overlap_reason: Optional[str] = Field(None, max_length=2000, description="Why the overlap is acceptable")

    @model_validator(mode="after")
    def _reason_with_acknowledgement(self):
        if self.acknowledge_overlap and not (self.overlap_reason or "").strip():
            raise ValueError("acknowledge_overlap needs a non-empty overlap_reason")
        return self


async def _resolve_version_sets(db: AsyncSession, refs: List["EvalSetRef"]) -> List[Dict[str, Any]]:
    """052 FR-052.8 (D52, PD-052-5): with miDataworks PRESENT every named set is a version (a plain dataset is refused
    `jlens_eval_set_needs_version`; the vendored copy, naming neither, stays allowed); ABSENT, a version is refused
    `midataworks_not_connected` and the pinned dataset path is 050's; UNREACHABLE refuses 502, never a fallback."""
    from ....services import jlens_gate, midataworks_reader
    from ....services.jlens_version_source import resolve_eval_set

    present = midataworks_reader.is_present()
    out = []
    for ref in refs:
        body = ref.model_dump()
        if ref.version_id:
            if not present:
                raise midataworks_reader.MidataworksUnavailable(
                    "midataworks_not_connected", 503,
                    f"The set {ref.name!r} names a miDataworks version, and miDataworks is not connected "
                    "(MIDATAWORKS_API_URL is not set). Name a downloaded dataset, or omit both for the vendored copy.",
                    {"set": ref.name, "version_id": ref.version_id}).to_refusal().to_http()
            try:
                body["resolved"] = await resolve_eval_set(db, ref.name, ref.version_id)
            except jlens_gate.JLensRefusal as refusal:
                raise refusal.to_http() from None
        elif ref.dataset_id and present:
            raise jlens_gate.JLensRefusal(
                422, "jlens_eval_set_needs_version",
                f"miDataworks is connected, so the set {ref.name!r} must be a miDataworks `replication_eval` version "
                "(its provenance and overlap are recorded there), not the plain dataset "
                f"{ref.dataset_id!r}. Import it in miDataworks and name the version, or omit both for the vendored "
                "copy.", {"set": ref.name, "dataset_id": ref.dataset_id, "field": "version_id"}).to_http()
        out.append(body)
    return out


async def _check_overlap(ref: Any, records: list, *, acknowledge: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """052 FR-052.9/.10: the local check (refuses `jlens_eval_overlap`), with miDataworks' block recorded when the lens
    was fitted from a version. Stored beside the lens; returns the report."""
    from starlette.concurrency import run_in_threadpool

    from ....services import jlens_overlap, jlens_overlap_run
    from ....services.jlens_identity import file_digest

    block = await jlens_overlap_run.midataworks_report_for(ref.directory, records)
    try:
        return await run_in_threadpool(lambda: jlens_overlap_run.run(
            slug=ref.slug, directory=ref.directory, lens_sha256=file_digest(ref.lens_path), records=records,
            acknowledge=acknowledge, midataworks_report=block))
    except jlens_overlap.JLensEvalOverlap as overlap:
        refusal = overlap.to_refusal()
        from ....services import jlens_next

        refusal.next = [jlens_next.next_run_overlap_check(ref.slug)]
        raise refusal.to_http() from None


def _replication_sets(request: "ReplicationRunRequest") -> List[EvalSetRef]:
    """The named sets, or all six vendored ones (ENH-016 B3) when none are named."""
    from ....services import jlens_eval_sets

    if request.sets:
        return list(request.sets)
    return [EvalSetRef(name=name) for name in jlens_eval_sets.set_names()]


def _pin_replication_sets(request: "ReplicationRunRequest", resolved: Optional[List[Dict[str, Any]]] = None) -> list:
    """The run's sets pinned (`jlens_replication.pin_sets`), or the refusal naming the set, as a `JLensRefusal`.
    `resolved` carries the sets with their miDataworks versions resolved (052); None pins the refs as given."""
    from ....core.database import get_sync_db
    from ....services import jlens_gate
    from ....services.jlens_replication import ReplicationRunRefused, pin_sets

    with get_sync_db() as session:
        try:
            return pin_sets(session, resolved if resolved is not None
                            else [ref.model_dump() for ref in _replication_sets(request)])
        except ReplicationRunRefused as refused:
            raise jlens_gate.JLensRefusal(refused.status, refused.code, refused.message, refused.facts) from None


def _vendored_commit() -> str:
    from ....services import jlens_eval_sets

    return jlens_eval_sets.commit()


async def _refuse_overlap_before_approval(http_request: Request, db: AsyncSession = Depends(get_db)) -> None:
    """052 debt (approval and acknowledgement): the overlap check runs BEFORE the approval gate, so a refused overlap
    neither files an approval (an agent's first call) nor spends one (an approved re-call). It stores nothing; the
    handler re-runs and stores the check. Anything this cannot read (a bad body, an unknown lens, an unpinned set) is
    left to the route's own refusals."""
    from starlette.concurrency import run_in_threadpool

    from ....core.approval_gate import read_json_body
    from ....services import jlens_overlap, jlens_overlap_run
    from ....services.jlens_identity import file_digest

    try:
        request = ReplicationRunRequest.model_validate(await read_json_body(http_request) or {})
        ref = _ref_by_slug(request.slug)
        records = await run_in_threadpool(_pin_replication_sets, request,
                                          await _resolve_version_sets(db, _replication_sets(request)))
    except Exception:  # the handler refuses these in its own words
        return
    acknowledge = ({"reason": request.overlap_reason, "by": requested_by_of(http_request) or "operator"}
                   if request.acknowledge_overlap else None)
    try:
        block = await jlens_overlap_run.midataworks_report_for(ref.directory, records)
        await run_in_threadpool(lambda: jlens_overlap_run.run(
            slug=ref.slug, directory=ref.directory, lens_sha256=file_digest(ref.lens_path), records=records,
            acknowledge=acknowledge, midataworks_report=block, save=False))
    except jlens_overlap.JLensEvalOverlap as overlap:
        from ....services import jlens_next

        refusal = overlap.to_refusal()
        refusal.next = [jlens_next.next_run_overlap_check(ref.slug)]
        raise refusal.to_http() from None
    except Exception:  # noqa: BLE001 - a set that cannot be read is the handler's to answer, not a 500 here
        return


@router.post(
    "/replication-runs",
    response_model=JL.ReplicationRunAccepted,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Start a replication run of one lens over the reference's evaluation sets (FR-050.24)",
    dependencies=[Depends(_refuse_overlap_before_approval), require_consumed_approval("start_jlens_replication_run")],
    responses=gated_responses(JL.ReplicationRunAccepted, status_code=status.HTTP_202_ACCEPTED),
)
async def start_replication_run(request: ReplicationRunRequest, http_request: Request,
                                db: AsyncSession = Depends(get_db)) -> JL.ReplicationRunAccepted:
    """Queue a replication run (GPU). Refuses, before queuing: an unknown lens or one no model row names, a set that is
    not one of the reference's six or is named twice, and a set whose dataset is missing or was downloaded without a
    recorded commit (FR-050.27, naming the set). A missing or malformed reference commit is a 422 (FR-050.29). The
    report is written whether its figures are favourable or not, and a failed set is recorded, not dropped.

    The refusals run AFTER the approval gate, as on every GPU route (045's gate tests: the gate answers first, the
    handler then refuses the body and the spent approval reads `failed`); an agent's approved re-call of an unpinned
    set is refused here and queues nothing. The one exception is the overlap refusal (052 debt): it also runs BEFORE
    the gate (`_refuse_overlap_before_approval`), so it neither files nor spends an approval."""
    from starlette.concurrency import run_in_threadpool

    from ....services import jlens_gate
    from ....workers import jlens_progress
    from ....workers.jlens_replication_tasks import run_replication_task

    ref = _ref_by_slug(request.slug)
    row = await _model_for_lens(db, ref)
    if row is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND,
                            detail=f"No model row names the lens {request.slug!r}, so it cannot be loaded to measure")
    gpu_request = resolve_gpu_request(request.gpu, can_split=True)
    resolved = await _resolve_version_sets(db, _replication_sets(request))
    try:
        records = await run_in_threadpool(_pin_replication_sets, request, resolved)
    except jlens_gate.JLensRefusal as refusal:
        raise refusal.to_http() from refusal
    sets = [r.to_dict() for r in records]
    # 052 FR-052.9: BEFORE the GPU is queued. An overlap (or an unchecked fitting corpus) refuses unless acknowledged.
    acknowledge = ({"reason": request.overlap_reason, "by": requested_by_of(http_request) or "operator"}
                   if request.acknowledge_overlap else None)
    overlap = await _check_overlap(ref, records, acknowledge=acknowledge)
    task = gpu_delay(run_replication_task)(
        slug=ref.slug,
        model_id=row.id,
        sets=sets,
        reference_commit=request.reference_commit or _vendored_commit(),
        k_max=request.k_max,
        gpu_request=gpu_request,
        overlap_check_id=overlap["id"],
        overlap_acknowledgement=overlap["acknowledged"],
    )
    jlens_progress.open_row(jlens_progress.REPLICATION, row.id, task.id, retry_params={"gpu": gpu_request})
    return JL.ReplicationRunAccepted(task_id=task.id, slug=ref.slug, model_id=row.id, sets=sets, queue="extraction",
                                     overlap_check_id=overlap["id"])


@router.get(
    "/midataworks/sets/{version_id}",
    response_model=JL.MidataworksJLensSet,
    summary="One miDataworks J-Lens set: marks with rows and band, overlap, caveats, publish commit (052 FR-052.15)",
)
async def get_midataworks_jlens_set(version_id: str) -> Dict[str, Any]:
    """Relays miDataworks' `GET /api/v1/jlens/sets/{version_id}` for the version picker's detail line. Absent: 503
    `midataworks_not_connected`; unreachable: 502; no such set: 404 `midataworks_not_found`."""
    from ....services import midataworks_reader

    try:
        answer = await midataworks_reader.get_jlens_set(version_id)
    except midataworks_reader.MidataworksUnavailable as exc:
        raise exc.to_refusal().to_http() from None
    if not isinstance(answer, dict) or "version_id" not in answer:
        raise HTTPException(status_code=502, detail={"code": "midataworks_unreachable",
                                                     "message": "miDataworks answered a J-Lens set in an unexpected "
                                                                "shape", "next": []})
    return answer


class OverlapCheckRequest(BaseModel):
    """052 FR-052.11: check a lens's fitting corpus against evaluation sets, without running anything."""

    slug: str = Field(..., min_length=1, description="The lens (artifact slug) whose fitting corpus to check")
    sets: Optional[List[EvalSetRef]] = Field(None, min_length=1, max_length=6,
                                             description="The evaluation sets, as a replication run names them. OMIT "
                                                         "for all six vendored")


@router.post(
    "/overlap-checks",
    response_model=JL.OverlapReport,
    summary="Check a lens's fitting corpus against evaluation sets for overlapping rows (052 FR-052.11)",
)
async def run_overlap_check(request: OverlapCheckRequest, db: AsyncSession = Depends(get_db)) -> Dict[str, Any]:
    """Compare the lens's fitting-row hashes with each set's normalised rows and STORE the report (CPU, no GPU, no
    approval). It reports a block (`blocked: true`) rather than refusing: a replication run refuses on the same
    finding unless acknowledged. Sets resolve as a replication run's do (miDataworks versions when it is connected)."""
    from starlette.concurrency import run_in_threadpool

    from ....services import jlens_gate, jlens_overlap_run
    from ....services.jlens_identity import file_digest

    ref = _ref_by_slug(request.slug)
    proxy = ReplicationRunRequest(slug=request.slug, sets=request.sets)
    resolved = await _resolve_version_sets(db, _replication_sets(proxy))
    try:
        records = await run_in_threadpool(_pin_replication_sets, proxy, resolved)
    except jlens_gate.JLensRefusal as refusal:
        raise refusal.to_http() from refusal
    block = await jlens_overlap_run.midataworks_report_for(ref.directory, records)
    return await run_in_threadpool(lambda: jlens_overlap_run.run(
        slug=ref.slug, directory=ref.directory, lens_sha256=file_digest(ref.lens_path), records=records,
        midataworks_report=block, refuse=False))


@router.get(
    "/artifacts/{slug}/overlap-checks",
    response_model=JL.OverlapReportList,
    summary="Every stored overlap check of a lens, newest first (052 FR-052.11)",
)
async def list_overlap_checks(slug: str) -> Dict[str, Any]:
    from ....services import jlens_overlap

    ref = _ref_by_slug(slug)
    return {"reports": jlens_overlap.list_reports(ref.directory)}


@router.get(
    "/midataworks/sets",
    response_model=JL.MidataworksJLensSets,
    summary="miDataworks' J-Lens sets for a model and kind, for the fit and replication pickers (052 FR-052.15)",
)
async def list_midataworks_jlens_sets(model_id: Optional[str] = Query(None, min_length=1),
                                      set_kind: Optional[str] = Query(None, min_length=1),
                                      page: int = Query(1, ge=1), limit: int = Query(50, ge=1, le=200),
                                      ) -> Dict[str, Any]:
    """Relays miDataworks' `GET /api/v1/jlens/sets`. Absent: 503 `midataworks_not_connected`; unreachable: 502. The
    UI shows the version option disabled with the reason on either."""
    from ....services import midataworks_reader

    try:
        answer = await midataworks_reader.list_jlens_sets(model_id, set_kind, page=page, limit=limit)
    except midataworks_reader.MidataworksUnavailable as exc:
        raise exc.to_refusal().to_http() from None
    if not isinstance(answer, dict) or not isinstance(answer.get("items"), list):
        raise HTTPException(status_code=502, detail={"code": "midataworks_unreachable",
                                                     "message": "miDataworks answered its J-Lens sets in an "
                                                                "unexpected shape", "next": []})
    return answer


@router.get(
    "/artifacts/{slug}/replication-reports",
    response_model=JL.ReplicationReportList,
    summary="Every replication report of a lens, newest first (FR-050.26)",
)
async def list_replication_reports(slug: str) -> JL.ReplicationReportList:
    """Every stored report of this lens, newest first, each whole; a pre-050 report last as `legacy-unbound`.
    Published whether favourable or not: there is no filter here (BR-001)."""
    from ....services.jlens_replication import list_reports

    ref = _ref_by_slug(slug)
    return JL.ReplicationReportList(reports=list_reports(ref.directory))


@router.get(
    "/reports/replication",
    # The served model is main's, unchanged: a stored NaN or infinity is answered as null through it, where
    # `response_model=None` answered a 500 (046-2 review round 1, finding 2). FR-046.8's nullable documentation is a
    # named root model: FastAPI merges the served `anyOf` beside its `$ref`, and the writer drops merged siblings.
    response_model=Optional[Dict[str, Any]],
    summary="A recorded replication report (BR-001): by id, else the newest",
    responses={200: {"model": JL.ReplicationReportOrNull,
                     "description": "The stored replication report (null when none)"}},
)
async def replication_report(slug: str, report_id: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """Return one stored replication report: `report_id`'s (050 FR-050.26), or with no id the newest stored report,
    else the pre-050 file (`legacy-unbound`), else null. An id this lens has no report under answers 404.

    Published whether favourable or not — there is no filter here, which is the
    structural half of BR-001.
    """
    from ....services.jlens_replication import LEGACY_REPORT_ID, list_reports, load_replication_report, load_report

    ref = next((a for a in _service().list_artifacts() if a.slug == slug), None)
    if ref is None:
        raise HTTPException(status_code=404, detail=f"No artifact {slug!r}")
    if report_id is None:
        reports = list_reports(ref.directory)
        return reports[0] if reports else None
    if report_id == LEGACY_REPORT_ID:
        legacy = load_replication_report(ref.directory)
        found = None if legacy is None else {**legacy, "report_id": LEGACY_REPORT_ID}
    else:
        found = load_report(ref.directory, report_id)
    if found is None:
        raise HTTPException(status_code=404, detail=f"The lens {slug!r} has no replication report {report_id!r}")
    return found



# ── ENH-016 B3: pass@k over the reference's six evaluation sets (vendored) ──────────────────────────────────────────


class PassAtKRunRequest(BaseModel):
    """Measure pass@1/5/10 (and the AUC) of one lens and the logit-lens baseline on the vendored evaluation sets."""

    slug: str = Field(..., min_length=1, description="The lens (artifact slug) to measure; a model row must name it")
    sets: Optional[List[str]] = Field(None, min_length=1, max_length=6,
                                      description="Vendored sets to measure (multihop, multilingual, order_ops, poetry, "
                                                  "typo, association); omit for all six")
    gpu: GpuRequestStr = Field(AUTO, description=GPU_REQUEST_DESCRIPTION)


@router.post(
    "/pass-at-k",
    response_model=JL.PassAtKAccepted,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Measure a lens's pass@k on the reference's six evaluation sets against the logit lens",
    dependencies=[require_consumed_approval("start_jlens_pass_at_k")],
    responses=gated_responses(JL.PassAtKAccepted, status_code=status.HTTP_202_ACCEPTED),
)
async def start_pass_at_k(request: PassAtKRunRequest, db: AsyncSession = Depends(get_db)) -> JL.PassAtKAccepted:
    """Queue a pass@k evaluation (GPU). Refuses, before queuing, an unknown lens, one no model row names, and a set name
    that is not vendored or is named twice. The report is stored beside the lens whatever its figures."""
    from ....services import jlens_eval_sets
    from ....workers import jlens_progress
    from ....workers.jlens_replication_tasks import run_pass_at_k_task

    ref = _ref_by_slug(request.slug)
    row = await _model_for_lens(db, ref)
    if row is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND,
                            detail=f"No model row names the lens {request.slug!r}, so it cannot be loaded to measure")
    known = jlens_eval_sets.set_names()
    sets = list(request.sets) if request.sets else known
    unknown = [s for s in sets if s not in known]
    if unknown or len(set(sets)) != len(sets):
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                            detail=f"sets must be distinct names from {known}; got {sets}")
    gpu_request = resolve_gpu_request(request.gpu, can_split=True)
    task = gpu_delay(run_pass_at_k_task)(slug=ref.slug, model_id=row.id, sets=sets, gpu_request=gpu_request)
    jlens_progress.open_row(jlens_progress.PASS_AT_K, row.id, task.id, retry_params={"gpu": gpu_request})
    return JL.PassAtKAccepted(task_id=task.id, slug=ref.slug, model_id=row.id, sets=sets,
                              eval_sets_commit=jlens_eval_sets.commit(), queue="extraction")


@router.get(
    "/artifacts/{slug}/pass-at-k",
    response_model=JL.PassAtKAnswer,
    summary="A lens's pass@k report (both lenses, per set) and its recorded acceptance gate",
)
def pass_at_k_report(slug: str) -> JL.PassAtKAnswer:
    """The stored pass@k report of THIS lens file (a report describing other weights is not shown), and the acceptance
    block of its validation.json. Either is null when absent, never a default."""
    from ....services.jlens_identity import file_digest
    from ....services.jlens_pass_at_k import load_report

    ref = _ref_by_slug(slug)
    service = _service()
    report = load_report(ref.directory, lens_sha256=file_digest(ref.lens_path))
    stored = service.stored_report(ref)
    acceptance = stored.get("acceptance") if isinstance(stored, dict) else None
    return JL.PassAtKAnswer(slug=ref.slug, report=report, acceptance=acceptance)


# ── ENH-016 053 FR-8: consumer checks against a live miServer (re-scoped against miServer B2) ──────────────────────


class ConsumerChecksRequest(BaseModel):
    gpu: GpuRequestStr = Field(AUTO, description=GPU_REQUEST_DESCRIPTION)


class ConsumerChecksAnswer(BaseModel):
    """`queued`: the GPU task runs CROSS_IMPLEMENTATION and ROUND_TRIP (poll `task_id`). `not_run`: miServer cannot run
    them now (absent, not holding these bytes, or not mounting them); `reason` and `next` say why, and both classes
    stay DEFERRED in `validation.json`."""

    status: Literal["queued", "not_run"]
    slug: str
    lens_sha256: str
    task_id: Optional[str] = None
    model_id: Optional[str] = None
    miserver_lens_id: Optional[str] = None
    reason: Optional[str] = None
    next: List[Dict[str, Any]] = Field(default_factory=list)
    results: Dict[str, str] = Field(default_factory=dict)


@router.post(
    "/artifacts/{slug}/consumer-checks",
    response_model=ConsumerChecksAnswer,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Run the consumer checks (CROSS_IMPLEMENTATION, ROUND_TRIP) of a lens against miServer's mounted copy",
    dependencies=[require_consumed_approval("run_jlens_consumer_checks")],
    responses=gated_responses(ConsumerChecksAnswer, status_code=status.HTTP_202_ACCEPTED),
)
async def run_consumer_checks(slug: str, request: Optional[ConsumerChecksRequest] = None,
                              db: AsyncSession = Depends(get_db)) -> ConsumerChecksAnswer:
    """miServer validates a lens AT MOUNT itself (B2: multihop pass@10 ACCEPTANCE and its own ROUND_TRIP). This runs
    what only miWorkbench can: its own readout of each case beside miServer's, compared top-5 per layer in both modes
    (CROSS_IMPLEMENTATION), and a ROUND_TRIP on what miServer served; the result rewrites those two classes in the
    lens's `validation.json` with miServer's version and its mount-time verdicts recorded beside. miServer is located
    FIRST, on the CPU: absent, without these bytes or not mounting them, the answer is `not_run` and nothing is
    queued."""
    from starlette.concurrency import run_in_threadpool

    from ....services import jlens_consumer_checks as checks
    from ....services.jlens_identity import file_digest
    from ....workers import jlens_progress
    from ....workers.jlens_consumer_check_tasks import run_jlens_consumer_checks_task

    ref = _ref_by_slug(slug)
    lens_sha256 = await run_in_threadpool(file_digest, ref.lens_path)
    located = await run_in_threadpool(checks.locate, lens_sha256)
    if located["status"] != "located":
        return ConsumerChecksAnswer(status="not_run", slug=slug, lens_sha256=lens_sha256, reason=located["reason"],
                                    next=located["next"], results=located["results"])
    row = await _model_for_lens(db, ref)
    if row is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND,
                            detail=f"No model row names the lens {slug!r}, so it cannot be loaded for our readout")
    gpu_request = resolve_gpu_request((request or ConsumerChecksRequest()).gpu, can_split=True)
    task = gpu_delay(run_jlens_consumer_checks_task)(slug=ref.slug, model_id=row.id, gpu_request=gpu_request)
    jlens_progress.open_row(jlens_progress.CONSUMER_CHECKS, row.id, task.id, retry_params={"gpu": gpu_request})
    return ConsumerChecksAnswer(status="queued", slug=slug, lens_sha256=lens_sha256, task_id=task.id, model_id=row.id,
                                miserver_lens_id=str(located["lens"].get("id")))


# ── ENH-016 055 FR-1: the fit-corpus character band (R6: miDataworks reads GET /jlens/corpus-bands) ────────────────


def _neutral_sample(rows: Any, field: str, n: int, seed: int) -> List[str]:
    """055's neutral sample: a deterministic stride from a seeded offset over non-blank texts, then (055 debt) filled
    from the rows off the stride in index order when blank rows on the stride left it short. A draw the stride already
    fills is unchanged, so recorded samples reproduce; fewer than `n` non-blank rows still comes back short."""
    total = len(rows)
    stride = max(1, total // max(n, 1))
    out: List[str] = []
    taken = set()
    idx = seed % stride
    while idx < total and len(out) < n:
        value = rows[idx].get(field)
        if isinstance(value, str) and value.strip():
            out.append(value)
        taken.add(idx)
        idx += stride
    idx = 0
    while idx < total and len(out) < n:
        if idx not in taken:
            value = rows[idx].get(field)
            if isinstance(value, str) and value.strip():
                out.append(value)
        idx += 1
    return out


async def _dataset_texts(db: AsyncSession, dataset_id: str, column: Optional[str], n: int, seed: int):
    """`n` texts from a registered dataset by a deterministic stride from a seeded offset (as the fit samples), and
    the source record (dataset, column, sample, digest). Refuses a dataset that cannot be read or yields fewer."""
    from datasets import load_from_disk
    from starlette.concurrency import run_in_threadpool

    from ....models.dataset import Dataset
    from ....services.jlens_steering_comparison import digest

    import uuid as _uuid

    try:  # the column is a UUID: a malformed id is no dataset (404), not a database error (500)
        key = _uuid.UUID(str(dataset_id))
    except ValueError:
        key = None
    dataset = None if key is None else (
        await db.execute(select(Dataset).where(Dataset.id == key))).scalar_one_or_none()
    if dataset is None:
        raise HTTPException(status_code=404, detail=f"No dataset with id {dataset_id!r}")
    if not dataset.raw_path or not os.path.isdir(dataset.raw_path):
        raise HTTPException(status_code=409, detail=f"Dataset {dataset.name!r} has no readable raw_path")

    def read():
        ds = load_from_disk(dataset.raw_path)
        if hasattr(ds, "keys"):
            ds = ds[list(ds.keys())[0]]
        field = column or ("text" if "text" in ds.column_names else ds.column_names[0])
        if field not in ds.column_names:
            raise HTTPException(status_code=422, detail=f"column {field!r} is not in {ds.column_names}")
        return _neutral_sample(ds, field, n, seed), field

    try:
        texts, field = await run_in_threadpool(read)
    except HTTPException:
        raise
    except Exception as exc:  # noqa: BLE001 - reported, never a 500
        raise HTTPException(status_code=409, detail=f"Could not read dataset {dataset.name!r}: {exc}") from exc
    if len(texts) < n:
        raise HTTPException(status_code=409, detail=(f"asked for {n} texts from {dataset.name!r} but it yielded "
                                                     f"{len(texts)}; lower the count"))
    return texts, {"dataset_id": dataset_id, "dataset_name": dataset.name, "column": field, "n": n,
                   "sample_seed": seed, "sha256": digest(texts)}


def _fit_band_default() -> List[int]:
    """The fit's own character band (`FitRequest.min_chars`, `max_chars` defaults), read from the model, not restated."""
    fields = FitRequest.model_fields
    return [int(fields["min_chars"].default), int(fields["max_chars"].default)]


class CorpusBandRequest(BaseModel):
    """Measure a target model's fit-corpus character band against a reference whose band is known (055 FR-1)."""

    reference_model_id: str = Field(..., description="miWorkbench model id of the reference (its tokenizer is read)")
    reference_band: Optional[List[int]] = Field(None, min_length=2, max_length=2,
                                                description="[low, high] characters known to suit the reference. "
                                                            "OMIT for the fit's own defaults (min_chars, max_chars)")
    target_model_id: str = Field(..., description="miWorkbench model id of the target")
    dataset_id: str = Field(..., description="The miWorkbench dataset whose texts both tokenizers read")
    column: Optional[str] = Field(None, description="The text column; omit for `text`, else the first column")
    n_texts: int = Field(500, ge=1, le=20000)
    sample_seed: int = Field(0, ge=0)


@router.post("/corpus-bands", status_code=status.HTTP_201_CREATED,
             summary="Measure a target model's fit-corpus character band (CPU, tokenizers only)",
             responses={201: {"model": JL.CorpusBand, "description": "The stored band"}})
async def measure_corpus_band(body: CorpusBandRequest, db: AsyncSession = Depends(get_db)) -> Dict[str, Any]:
    """Characters per token for the reference and the target tokenizer on the SAME texts; the target band is the
    reference band scaled by their ratio. No GPU, no approval. Refuses `jlens_corpus_band_revision_missing` when a
    tokenizer's resolved commit cannot be read (nothing is stored)."""
    from starlette.concurrency import run_in_threadpool

    from ....models.jlens_corpus_band import JLensCorpusBand
    from ....models.model import Model
    from ....services import jlens_corpus_band as cb
    from ....services.jlens_model_registry import tokenizer_for

    rows = {}
    for key, model_id in (("reference", body.reference_model_id), ("target", body.target_model_id)):
        row = (await db.execute(select(Model).where(Model.id == model_id))).scalar_one_or_none()
        if row is None:
            raise HTTPException(status_code=404, detail=f"No model with id {model_id!r}")
        rows[key] = row
    texts, source = await _dataset_texts(db, body.dataset_id, body.column, body.n_texts, body.sample_seed)
    band = body.reference_band or _fit_band_default()

    def measure():
        ref_tok, tgt_tok = tokenizer_for(rows["reference"]), tokenizer_for(rows["target"])
        m = cb.measure_band(ref_tok, (band[0], band[1]), tgt_tok, texts)
        return cb.build_row(
            reference_model=rows["reference"].repo_id or rows["reference"].name,
            reference_revision=cb.tokenizer_revision(rows["reference"], ref_tok),
            target_model=rows["target"].repo_id or rows["target"].name,
            target_revision=cb.tokenizer_revision(rows["target"], tgt_tok), measurement=m, source=source)

    try:
        fields = await run_in_threadpool(measure)
    except cb.JLensRefusal as refusal:
        raise refusal.to_http() from refusal
    except ModelNotAvailable as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    row = JLensCorpusBand(**fields)
    db.add(row)
    await db.commit()
    await db.refresh(row)
    return row.to_dict()


@router.get("/corpus-bands", response_model=JL.CorpusBandList,
            summary="Fit-corpus character bands, newest first (miDataworks reads this)")
async def list_corpus_bands(target_model: Optional[str] = Query(None, description="Hugging Face repository id"),
                            db: AsyncSession = Depends(get_db)) -> Dict[str, Any]:
    """`items` newest first; `target_model` filters to one target's bands. miDataworks 026 reads the latest band for
    its target here when miWorkbench is reachable (R6)."""
    from ....models.jlens_corpus_band import JLensCorpusBand

    q = select(JLensCorpusBand).order_by(JLensCorpusBand.created_at.desc())
    if target_model is not None:
        q = q.where(JLensCorpusBand.target_model == target_model)
    rows = (await db.execute(q)).scalars().all()
    return {"items": [r.to_dict() for r in rows]}


# ── ENH-016 055 FR-4: the J-lens against SAE steering comparison ──────────────────────────────────────────────────


class ComparisonConcept(BaseModel):
    token: str = Field(..., min_length=1, description="The concept token (scored on its first piece)")
    feature_index: int = Field(..., ge=0, description="The SAE feature whose decoder row is the SAE arm")


class SteeringComparisonRequest(BaseModel):
    """055 FR-4: three arms per concept (J-lens pullback, SAE decoder row, unembedding row), one hook, one layer, one
    grid in multiples of the mean residual norm, each arm against its norm-matched control."""

    model_id: str
    sae_id: str = Field(..., description="The SAE; its layer is the layer every arm is applied at")
    artifact_id: Optional[str] = Field(None, description="The Jacobian lens for the J-lens arm (its slug, or its lens "
                                                         "id). OMIT and the J-lens arm is missing, so no comparison "
                                                         "is stated")
    layer: Optional[int] = Field(None, ge=0, description="Must equal the SAE's layer; omit to use it")
    prompts: List[str] = Field(..., min_length=4, max_length=512,
                               description="Prompts whose next token is scored; four or more (below four no outcome "
                                           "separates)")
    neutral_dataset_id: str = Field(..., description="The dataset of neutral texts the CE increase is read on")
    neutral_column: Optional[str] = None
    n_neutral: int = Field(64, ge=1, le=4096)
    neutral_seed: int = Field(0, ge=0)
    concepts: List[ComparisonConcept] = Field(..., min_length=1, max_length=64)
    grid: List[float] = Field(..., min_length=1, max_length=32,
                              description="Strengths as multiples of the mean residual norm at the layer, each > 0")
    control_seed: int = Field(..., ge=0, description="Seed of the norm-matched random control direction")
    gpu: GpuRequestStr = Field(AUTO, description=GPU_REQUEST_DESCRIPTION)
    acknowledge_ungated: bool = False
    override_reason: Optional[str] = None


async def _refuse_unreadable_neutral_before_approval(http_request: Request,
                                                    db: AsyncSession = Depends(get_db)) -> None:
    """055 debt: the neutral dataset is read BEFORE the approval gate, so a dataset that is missing, unreadable or
    short neither files an approval (an agent's first call) nor spends one (an approved re-call). The handler reads it
    again for the record. A body that does not parse is left to the route's own 422."""
    from pydantic import ValidationError

    from ....core.approval_gate import read_json_body

    try:
        body = SteeringComparisonRequest.model_validate(await read_json_body(http_request) or {})
    except (ValidationError, ValueError):
        return
    await _dataset_texts(db, body.neutral_dataset_id, body.neutral_column, body.n_neutral, body.neutral_seed)


@router.post(
    "/steering-comparisons",
    status_code=status.HTTP_202_ACCEPTED,
    summary="Compare J-lens and SAE steering on one model (GPU, waits for the operator)",
    dependencies=[require_jlens_gate(PathClass.INTERVENTION), Depends(_refuse_unreadable_neutral_before_approval),
                  require_consumed_approval("run_jlens_steering_comparison")],
    responses=gated_responses(JL.SteeringComparisonAccepted, status_code=status.HTTP_202_ACCEPTED),
)
async def start_steering_comparison(body: SteeringComparisonRequest, http_request: Request,
                                    db: AsyncSession = Depends(get_db)) -> JL.SteeringComparisonAccepted:
    """Queue the comparison. Refuses before queuing: an unknown model or SAE, a layer other than the SAE's, an SAE of
    another model, a grid with a non-positive strength (`jlens_comparison_no_concepts`), and neutral texts that cannot
    be read."""
    import math

    from ....models.external_sae import ExternalSAE
    from ....models.jlens_steering_comparison import JLensSteeringComparison
    from ....models.model import Model
    from ....services.jlens_gate import JLensRefusal
    from ....services.jlens_steering_comparison import digest
    from ....workers import jlens_progress
    from ....workers.jlens_comparison_tasks import run_jlens_steering_comparison_task

    row = (await db.execute(select(Model).where(Model.id == body.model_id))).scalar_one_or_none()
    if row is None:
        raise HTTPException(status_code=404, detail=f"No model with id {body.model_id!r}")
    sae = (await db.execute(select(ExternalSAE).where(ExternalSAE.id == body.sae_id))).scalar_one_or_none()
    if sae is None:
        raise HTTPException(status_code=404, detail=f"No SAE {body.sae_id!r}")
    if sae.model_id and sae.model_id != body.model_id:
        raise HTTPException(status_code=409, detail=f"SAE {body.sae_id!r} belongs to model {sae.model_id!r}")
    if sae.layer is None:
        raise HTTPException(status_code=409, detail=f"SAE {body.sae_id!r} records no layer")
    layer = int(sae.layer) if body.layer is None else int(body.layer)
    if layer != int(sae.layer):
        raise HTTPException(status_code=409, detail=(f"every arm is applied at one layer: the SAE reads layer "
                                                     f"{sae.layer}, the request names {layer}"))
    if any((not math.isfinite(g)) or g <= 0 for g in body.grid):
        raise JLensRefusal(422, "jlens_comparison_no_concepts", "every grid strength must be positive and finite",
                           {"grid": body.grid}, next=[]).to_http()
    neutral, neutral_source = await _dataset_texts(db, body.neutral_dataset_id, body.neutral_column, body.n_neutral,
                                                   body.neutral_seed)
    grid = sorted(float(g) for g in body.grid)
    concepts = [c.model_dump() for c in body.concepts]
    record = JLensSteeringComparison(
        status="queued", model_id=body.model_id, lens_id=body.artifact_id, sae_id=body.sae_id, layer=layer, grid=grid,
        prompts_sha256=digest(body.prompts), neutral_sha256=neutral_source["sha256"], neutral_source=neutral_source,
        control_seed=body.control_seed, concepts=concepts)
    db.add(record)
    await db.commit()
    await db.refresh(record)
    gpu_request = resolve_gpu_request(body.gpu, can_split=True)
    gate = gate_of(http_request)
    record.gate = gate.to_dict()
    task = gpu_delay(run_jlens_steering_comparison_task)(
        comparison_id=record.id, model_id=body.model_id, sae_id=body.sae_id, layer=layer, prompts=list(body.prompts),
        neutral=neutral, concepts=concepts, grid=grid, control_seed=body.control_seed, artifact_id=body.artifact_id,
        gpu_request=gpu_request, gate_ticket=gate.ticket())
    record.task_id = task.id
    await db.commit()
    jlens_progress.open_row(jlens_progress.STEERING_COMPARISON, body.model_id, task.id,
                            retry_params={"gpu": gpu_request})
    return JL.SteeringComparisonAccepted(id=record.id, task_id=task.id, status="queued", model_id=body.model_id,
                                         lens_id=body.artifact_id, sae_id=body.sae_id, layer=layer, grid=grid,
                                         control_seed=body.control_seed, gate=gate.to_dict())


@router.get("/steering-comparisons", response_model=JL.SteeringComparisonList,
            summary="J-lens against SAE steering comparisons, newest first")
async def list_steering_comparisons(model_id: Optional[str] = None,
                                    db: AsyncSession = Depends(get_db)) -> Dict[str, Any]:
    from ....models.jlens_steering_comparison import JLensSteeringComparison

    q = select(JLensSteeringComparison).order_by(JLensSteeringComparison.created_at.desc())
    if model_id is not None:
        q = q.where(JLensSteeringComparison.model_id == model_id)
    return {"items": [r.to_dict() for r in (await db.execute(q)).scalars().all()]}


@router.get("/steering-comparisons/proposals", response_model=JL.SteeringComparisonProposals,
            summary="Propose (token, feature) concepts from the SAE's stored J-lens annotations")
async def steering_comparison_proposals(sae_id: str, layer: Optional[int] = None, limit: int = Query(20, ge=1, le=200),
                                        artifact_id: Optional[str] = Query(None, max_length=200),
                                        db: AsyncSession = Depends(get_db),
                                        min_score: Annotated[Optional[float], Query(ge=0.0, le=1.0)] = None,
                                        ) -> Dict[str, Any]:
    """Annotations of the SAE's DECODER surface through a Jacobian lens; each proposes its top token with the feature.
    Run `start_jlens_annotation_sweep` (surface decoder, with the lens) first. `artifact_id` (a lens id, any case) keeps
    only rows made with that lens. An empty answer carries `reason` (055: it answered `items: []` with no reason when
    every stored row came from the logit lens)."""
    from sqlalchemy import func as sa_func
    from starlette.concurrency import run_in_threadpool

    from ....models.external_sae import ExternalSAE
    from ....models.jlens_feature_annotation import JLensFeatureAnnotation as A
    from ....models.model import Model
    from ....services import jlens_next
    from ....services.jlens_model_registry import tokenizer_for
    from ....services.jlens_sweep_lens import normalise_lens_id

    lens_id = normalise_lens_id(artifact_id)
    sae = (await db.execute(select(ExternalSAE).where(ExternalSAE.id == sae_id))).scalar_one_or_none()
    q = (select(A).where(A.sae_id == sae_id, A.surface == "decoder", A.lens_type == "JACOBIAN_LENS")
         .order_by(A.feature_index))
    if layer is not None:
        q = q.where(A.layer == layer)
    if lens_id is not None:
        q = q.where(A.lens_slug == lens_id)
    stored = list((await db.execute(q)).scalars().all())
    annotations = [a for a in stored if a.top_tokens]
    counts: Dict[str, int] = {}
    for lens_type, n in (await db.execute(
            select(A.lens_type, sa_func.count(A.id)).where(A.sae_id == sae_id, A.surface == "decoder")
            .group_by(A.lens_type))).all():
        counts[str(lens_type)] = int(n)
    tok = None
    model = None
    if sae is not None and sae.model_id:
        model = (await db.execute(select(Model).where(Model.id == sae.model_id))).scalar_one_or_none()
    if model is not None and annotations:
        try:
            tok = await run_in_threadpool(tokenizer_for, model)
        except ModelNotAvailable:
            tok = None
    # 055 (operator 2026-12-17): rank by evidence that exists without bands (services/jlens_concept_ranking.py).
    from ....services import jlens_concept_ranking
    from ....services.jlens_annotation_store import label_words

    logit_tops: Dict[int, Any] = {}
    if annotations:
        lq = select(A.feature_index, A.top_tokens).where(
            A.sae_id == sae_id, A.surface == "decoder", A.lens_type == "LOGIT_LENS",
            A.feature_index.in_([int(a.feature_index) for a in annotations]))
        logit_tops = {int(i): t for i, t in (await db.execute(lq)).all() if t}

    def _single(token: str) -> Optional[bool]:
        return None if tok is None else len(tok.encode(token, add_special_tokens=False)) == 1

    ranked = jlens_concept_ranking.rank(annotations, logit_tops=logit_tops, single_token=_single,
                                        label_words=label_words)
    items = [i for i in ranked["items"] if min_score is None or i["score"] >= min_score][:limit]
    reason = None
    if not items and annotations:
        reason = {"kind": "below_min_score",
                  "message": f"{len(annotations)} proposals exist; none scores at least {min_score}.",
                  "next": [], "counts": counts}
    elif not items:
        sweep = jlens_next._call(
            "start_jlens_annotation_sweep", {"sae_id": sae_id, "surface": "decoder", "artifact_id": lens_id},
            "Annotate the SAE's decoder surface through a Jacobian lens; the proposals are read from those rows.")
        if sae is None:
            reason = {"kind": "sae_unknown", "message": f"No SAE {sae_id!r}.", "next": []}
        elif stored:
            reason = {"kind": "no_top_tokens", "message": "The matching Jacobian-lens rows carry no top tokens.",
                      "next": [sweep]}
        elif counts.get("JACOBIAN_LENS", 0) and (layer is not None or lens_id is not None):
            reason = {"kind": "no_rows_for_filter",
                      "message": "Jacobian-lens decoder rows exist, but none at this layer or with this lens.",
                      "next": [sweep]}
        elif counts.get("LOGIT_LENS", 0):
            reason = {"kind": "logit_lens_only",
                      "message": f"The SAE's {counts['LOGIT_LENS']} stored decoder annotations were made through the "
                                 "logit lens; proposals need Jacobian-lens annotations.",
                      "next": [sweep]}
        else:
            reason = {"kind": "no_annotations", "message": "No decoder annotations are stored for this SAE.",
                      "next": [sweep]}
        reason["counts"] = counts
    # 055: `workspace_class` is `unknown` on every row without a band report; say so beside the proposals.
    classes = {str(getattr(a, "workspace_class", None) or "") for a in stored}
    all_unknown = bool(stored) and classes <= {"unknown", "UNKNOWN", ""}
    return {"sae_id": sae_id, "layer": layer, "artifact_id": lens_id, "items": items, "reason": reason,
            "workspace_class_all_unknown": all_unknown, "ranking": ranked["ranking"],
            "candidates": len(annotations), "min_score": min_score}


@router.get("/steering-comparisons/{comparison_id}", response_model=JL.SteeringComparisonRecord,
            summary="One J-lens against SAE steering comparison")
async def get_steering_comparison(comparison_id: str, db: AsyncSession = Depends(get_db)) -> Dict[str, Any]:
    from ....models.jlens_steering_comparison import JLensSteeringComparison

    row = (await db.execute(select(JLensSteeringComparison)
                            .where(JLensSteeringComparison.id == comparison_id))).scalar_one_or_none()
    if row is None:
        raise HTTPException(status_code=404, detail=f"No steering comparison {comparison_id!r}")
    return row.to_dict()
