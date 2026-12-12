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
from typing import Any, Dict, List, Literal, Optional, Sequence

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response, status
from pydantic import BaseModel, Field, model_validator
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
    ProbeRequest,
    ProbeScore,
    ReadoutRequest,
)
from ....services.jlens_artifact_service import (
    ArtifactConflict,
    ArtifactNotValidated,
    JLensArtifactService,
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
    ref = service.find(loaded.name)
    check = jlens_identity.check_loaded(loaded, ref)
    warning = jlens_gate.refuse_stale(
        check, slug=getattr(ref, "slug", loaded.name), model_id=getattr(loaded, "model_id", None))
    if warning:
        logger.info("J-lens %s for %s uses a lens whose identity is %s", use, loaded.name, check.result)
    jacobians = service.load_for_readout(loaded.name, report=report)
    scales = service.layer_scales(ref) if ref is not None else {}
    transport = JacobianTransport(jacobians, scales=scales)
    transport.identity_check = check.result
    transport.identity_warning = warning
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
    service = _service()
    refs = service.list_artifacts()
    blocks = {ref.slug: (await gate_block_for(db, ref)).to_dict() for ref in refs}
    return [
        ArtifactSummary(
            slug=ref.slug,
            directory=str(ref.directory),
            lens_file=ref.lens_path.name,
            size_bytes=ref.size_bytes,
            has_config=ref.config_path is not None,
            layers=service.fitted_layers(ref),
            degenerate_layers=service.degenerate_layers(ref),
            target_layer=service.target_layer(ref),
            intervention_records=len(service.intervention_results(ref)),
            gate=blocks[ref.slug],
        )
        for ref in refs
    ]


@router.post(
    "/artifacts/{slug}/validate",
    response_model=ValidationResponse,
    summary="Run the artifact validation suite (BR-030)",
)
async def validate_artifact(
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
    records: List[Dict[str, Any]] = history_form()


@router.get(
    "/artifacts/{slug}/interventions",
    response_model=InterventionRecordsResponse,
    summary="Intervention results recorded beside this lens",
)
async def intervention_records(slug: str) -> InterventionRecordsResponse:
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
    service = _service()
    ref = next((a for a in service.list_artifacts() if a.slug == slug), None)
    if ref is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No conformant J-lens artifact directory named {slug!r}",
        )
    return InterventionRecordsResponse(
        slug=slug,
        lens_sha256=service._lens_digest(ref.lens_path),  # noqa: SLF001
        records=service.intervention_results(ref),
    )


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
    #: Supply the corpus inline, OR name a registered dataset below. Exactly one.
    prompts: Optional[List[str]] = None
    #: A registered miWorkbench dataset to sample the fitting corpus from.
    dataset_id: Optional[str] = None
    #: How many documents to sample when `dataset_id` is used.
    n_prompts: int = Field(1200, ge=100, le=20000)
    #: Truncate each document to this many characters. The reference recipe
    #: passes max_chars 2000 with max_seq_len 128, so the model sees ~128 tokens
    #: regardless; 550 chars is about that and keeps the sample honest about
    #: what the model actually read.
    max_chars: int = Field(550, ge=50, le=8000)
    #: Documents shorter than this are skipped — a near-empty prompt linearises
    #: around almost no context and drags the mean J toward the null input.
    min_chars: int = Field(400, ge=0, le=8000)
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
    #: Relative Frobenius change in the accumulated J below which the fit is
    #: considered settled, sustained across consecutive shards.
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
    target_layer: Literal["final", "penultimate"] = "penultimate"
    #: WHICH GPU. A fit used to take `"cuda"`, the current device — index 0,
    #: which on this node is the 12 GB card whatever else was free.
    gpu: GpuRequestStr = Field(AUTO, description=GPU_REQUEST_DESCRIPTION)
    #: ENH-016 053 (operator, 2026-12-10): keep this fit as a LAYER-GROUP PART under this label instead of publishing
    #: it. Fit each group of `layers` with its own label, the same corpus and recipe, then merge the parts
    #: (`POST /jlens/parts/merge`). A model whose full-layer fit does not fit one card is fitted this way.
    part_label: Optional[str] = Field(None, pattern=r"^[a-z0-9][a-z0-9._-]{0,63}$")
    #: Overwrite a part already kept under `part_label`. Off by default: a part is completed GPU work.
    replace_part: bool = False

    @model_validator(mode="after")
    def _exactly_one_corpus_source(self):
        """Neither is a server-chosen corpus; both is an ambiguous recipe."""
        if bool(self.prompts) == bool(self.dataset_id):
            raise ValueError(
                "supply exactly one of `prompts` (inline corpus) or "
                "`dataset_id` (name a registered dataset). Supplying neither "
                "would make the server pick a corpus, which BR-007 forbids; "
                "supplying both leaves the recipe ambiguous about which one "
                "the artifact was fitted on."
            )
        return self


class FitAccepted(BaseModel):
    task_id: str
    model_id: str
    queue: str


async def _sample_dataset_prompts(db: AsyncSession, request: "FitRequest"):
    """Draw a reproducible fitting corpus from a registered dataset.

    Returns (prompts, corpus_name). The name records everything needed to
    re-derive the sample, which inline prompts cannot express.

    Sampling is a DETERMINISTIC STRIDE from a seeded offset, not `random`:
    the artifact records the seed, so the same request must reproduce the same
    corpus on any machine and after any library upgrade.
    """
    from datasets import load_from_disk

    from ....models.dataset import Dataset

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
    if hasattr(ds, "keys"):
        ds = ds[list(ds.keys())[0]]
    field = "text" if "text" in ds.column_names else ds.column_names[0]

    total = len(ds)
    stride = max(1, total // max(request.n_prompts, 1))
    prompts: List[str] = []
    idx = request.sample_seed % max(stride, 1)
    while idx < total and len(prompts) < request.n_prompts:
        text_value = (ds[idx].get(field) or "").strip()
        if len(text_value) >= request.min_chars:
            prompts.append(text_value[: request.max_chars])
        idx += stride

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
    return prompts, name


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

    # A KEPT PART IS REFUSED BEFORE THE GPU RUNS, not after hours of it (review 2026-12-11).
    if request.part_label and not request.replace_part:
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

    prompts = request.prompts
    corpus_name = request.corpus_name
    if request.dataset_id:
        prompts, resolved_name = await _sample_dataset_prompts(db, request)
        # Only fill a corpus name the caller did not give. Overwriting theirs
        # would put a name in the recipe they never chose.
        if corpus_name in (None, "", "unspecified"):
            corpus_name = resolved_name

    from ....workers import jlens_progress

    task = gpu_delay(fit_jlens_artifact)(
        model_id=request.model_id,
        prompts=prompts,
        layers=request.layers,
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
    )
    # VISIBLE WHILE IT RUNS. A 45-minute fit used to burn the GPU with nothing
    # in the product saying so — the panel's fit card only knew about a fit the
    # same browser tab had started. The resolved GPU request rides in
    # `retry_params`, so a re-run lands on the card this one was asked for.
    jlens_progress.open_row(
        jlens_progress.FIT, request.model_id, task.id, retry_params={"gpu": gpu_request}
    )
    return FitAccepted(task_id=task.id, model_id=request.model_id, queue="extraction")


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


class FitPartList(BaseModel):
    model_id: str
    parts: List[FitPart]


class MergePartsRequest(BaseModel):
    """Merge layer-group parts of ONE model into one artifact, on the CPU (ENH-016 053)."""

    model_id: str
    #: The part labels to merge (at least two); omit to merge every part kept for the model.
    parts: Optional[List[str]] = Field(None, min_length=2, max_length=256)
    #: Overwrite a fit already in the model's staging directory. Off by default: it may be completed work a gate
    #: refused.
    replace_staged: bool = False


class MergePartsAnswer(BaseModel):
    model_id: str
    slug: str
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


@router.get(
    "/parts",
    response_model=FitPartList,
    summary="List the layer-group fit parts kept for a model",
)
async def list_fit_parts(model_id: str, db: AsyncSession = Depends(get_db)) -> FitPartList:
    """Every layer-group part kept for the model (fits started with `part_label`), with its layers, lens SHA-256,
    corpus, prompt count and when it was written. Empty when none are kept."""
    from starlette.concurrency import run_in_threadpool

    from ....services.jlens_merge import list_parts

    row = await _model_row(db, model_id)
    parts = await run_in_threadpool(list_parts, _service(), row.repo_id)
    return FitPartList(model_id=model_id, parts=[FitPart(**p.to_dict()) for p in parts])


@router.post(
    "/parts/merge",
    response_model=MergePartsAnswer,
    summary="Merge a model's layer-group fit parts into one staged artifact (CPU)",
)
async def merge_fit_parts(request: MergePartsRequest, db: AsyncSession = Depends(get_db)) -> MergePartsAnswer:
    """Combine J-lens parts fitted on DISJOINT layer groups of the same model into one artifact, on the CPU.

    Refused (409, naming the field) when the parts disagree on the weights identity, `d_model`, the target layer,
    freeze_qk or freeze_norms, the library versions, the corpus, the convergence threshold or the dtype, or overlap
    in layers. The merged artifact records each part's provenance (`merged_from`: lens SHA-256, corpus, prompts,
    when written), gets a fresh lens SHA-256, and passes NAMING, STRUCTURAL and ENVELOPE before it is staged. It is
    STAGED, not served: publish it with `POST /jlens/artifacts/revalidate` (the SEMANTIC check needs the model), and
    record its own gate; the parts' gates do not carry over.
    """
    from starlette.concurrency import run_in_threadpool

    from ....services import jlens_gate
    from ....services.jlens_merge import MergeInvalid, MergeMismatch, MergeRefused, list_parts, merge_parts
    from ....workers.jlens_fit_tasks import _validation_block

    row = await _model_row(db, request.model_id)
    service = _service()
    labels = request.parts
    if labels is None:
        labels = [p.label for p in await run_in_threadpool(list_parts, service, row.repo_id)]
    try:
        outcome = await run_in_threadpool(
            lambda: merge_parts(service, row.repo_id, labels, replace_staged=request.replace_staged)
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
        model_id=request.model_id,
        slug=outcome.ref.slug,
        staged=True,
        layers=outcome.layers,
        lens_sha256=outcome.lens_sha256,
        gate_state="none",
        parts=[FitPart(**p.to_dict()) for p in outcome.parts],
        validation=_validation_block(outcome.report),
        detail=(
            f"Merged {len(outcome.parts)} parts ({len(outcome.layers)} layers) into the staging directory. Nothing "
            "serves it yet: publish it with revalidate_jlens_artifact (a semantic_probe is needed), then record its "
            "gate."
        ),
    )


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


class RevalidateAccepted(BaseModel):
    task_id: str
    model_id: str
    slug: str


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
    staging = service.staging_dir(repo_of_model)
    ref = service._ref_for(staging) if staging.is_dir() else None  # noqa: SLF001
    if ref is None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=(
                f"No staged J-lens artifact for {repo_of_model}. A "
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
        task_id=task.id, model_id=request.model_id, slug=ref.slug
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
    bound: Optional[Dict[str, Any]] = None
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
    prompts: List[str] = Field(..., min_length=1)
    control_seed: int
    layers: Optional[List[int]] = None
    #: Use the fitted lens dictionary when one exists. Effective dimensionality
    #: is a property of that dictionary; for the logit lens it is the identity,
    #: whose effective dimensionality says nothing and is recorded ABSENT.
    use_artifact: bool = True
    #: WHICH GPU runs the profiling forward passes.
    gpu: GpuRequestStr = Field(AUTO, description=GPU_REQUEST_DESCRIPTION)


class BandTaskAccepted(BaseModel):
    task_id: str
    model_id: str
    queue: str = "extraction"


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
    from ....models.model import Model
    from ....workers.jlens_band_tasks import compute_band_report_task

    result = await db.execute(select(Model).where(Model.id == request.model_id))
    model_row = result.scalar_one_or_none()
    if model_row is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No model with id {request.model_id!r}",
        )
    # A STALE LENS IS REFUSED BEFORE THE QUEUE (050 FR-050.21) when the report would profile through it; an
    # unrecorded identity runs and the report stores `not_checked` with its warning (FR-050.22). Weights not on
    # disk are the worker's to refuse, as before.
    repo_of_model = getattr(model_row, "repo_id", None)
    ref = _service().find(repo_of_model) if request.use_artifact and repo_of_model else None
    if ref is not None:
        from ....services import jlens_gate, jlens_identity

        try:
            identity_check = jlens_identity.check(model_row, ref)
        except ModelNotAvailable:
            identity_check = None
        if identity_check is not None:
            try:
                jlens_gate.refuse_stale(identity_check, slug=ref.slug, model_id=request.model_id)
            except jlens_gate.JLensRefusal as refusal:
                raise refusal.to_http() from refusal

    from ....workers import jlens_progress

    gpu_request = resolve_gpu_request(request.gpu, can_split=True)
    task = gpu_delay(compute_band_report_task)(
        model_id=request.model_id,
        prompts=request.prompts,
        control_seed=request.control_seed,
        layers=request.layers,
        use_artifact=request.use_artifact,
        gpu_request=gpu_request,
    )
    jlens_progress.open_row(
        jlens_progress.BAND_REPORT,
        request.model_id,
        task.id,
        retry_params={"gpu": gpu_request},
    )
    return BandTaskAccepted(task_id=task.id, model_id=request.model_id)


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


async def _bind_gate_request(request: GateRequest, db: AsyncSession) -> None:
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
    ref = _service().find(model.repo_id)
    if ref is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No J-lens artifact directory for {model.repo_id}",
        )
    decision = decision_for(request.claim_set_replicated, request.larger_scale_indicated)
    try:
        jlens_gate.bind_gate(ref, model_id=request.model_id, decision=decision,
                             report_id=request.replication_report_id,
                             identity_check=jlens_identity.check(model, ref))
    except ModelNotAvailable as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    except jlens_gate.JLensRefusal as refusal:
        raise refusal.to_http() from refusal


async def _queue_gate_record(request: GateRequest, http_request: Request) -> BandTaskAccepted:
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
    await _bind_gate_request(request, db)
    return await _queue_gate_record(request, http_request)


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
    await _bind_gate_request(request, db)
    return await _queue_gate_record(request, http_request)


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
    )


async def _model_for_lens(db: AsyncSession, ref: Any) -> Any:
    """The model row a lens belongs to: the one whose repo id makes the lens's slug (`slug_for`). None when no row
    does (a lens acquired for a model not registered here)."""
    from ....models.model import Model
    from ....services.jlens_artifact_service import slug_for

    rows = (await db.execute(select(Model).where(Model.repo_id.is_not(None)))).scalars().all()
    return next((r for r in rows if slug_for(r.repo_id) == ref.slug), None)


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


async def rung0_gate(db: AsyncSession, model_id: str) -> Dict[str, Any]:
    """The stamp a rung-0 answer carries (FR-050.12, D19): the model's lens's gate block, exactly as the gate route
    and the artifact listing show it. Rung-0 routes stay open in every state; the stamp says what state they ran in.
    A model with no lens is stamped `no_lens`."""
    from ....models.model import Model

    row = (await db.execute(select(Model).where(Model.id == model_id))).scalar_one_or_none()
    repo_id = getattr(row, "repo_id", None) or getattr(row, "name", None)
    ref = _service().find(repo_id) if repo_id else None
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
    if artifact_id and artifact_id != expected:
        raise ArtifactNotValidated(
            f"artifact {artifact_id!r} was not fitted for {loaded.name} "
            f"(expected slug {expected!r}). A lens fitted for different weights "
            "produces a complete, plausible readout that is wrong."
        )

    ref = service.find(loaded.name)
    if ref is None:
        raise FileNotFoundError(
            f"No J-lens artifact for {loaded.name}. The logit lens needs none; "
            "the Jacobian lens does — fit and validate one first."
        )

    stat = ref.lens_path.stat()
    key = (ref.slug, stat.st_mtime_ns, stat.st_size, loaded.d_model, loaded.n_layers)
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
    """Does the artifact recover a known UNSPOKEN intermediate?

    Structure can be perfect while content is absent — a shuffled or
    zero-initialised J is the right shape and the right size and passes every
    other local class. The fixture's answer deliberately appears in neither the
    prompt nor the output, because a token present in the prompt is recoverable
    by an artifact that encodes nothing.
    """
    from ....services.jlens_readout_service import JacobianTransport, ReadoutService
    from ....services.jlens_validation import check_semantic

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
    # Built ONCE. JacobianTransport casts every matrix to the compute dtype in
    # its constructor — deliberately, so `apply` does not copy a d_model^2
    # matrix per call — and constructing it inside the closure moved that cost
    # back to per-invocation, over the whole artifact.
    # Scales travel here too: the SEMANTIC check reads out through this
    # transport, and a check run against an unscaled lens is not checking the
    # artifact anyone else will load.
    scales = service.layer_scales(ref)
    transport = JacobianTransport(jacobians, scales=scales)

    def top_at(prompt: str, at_layers, top_k: int):
        """Top-k at the last position for every requested layer, in ONE pass.

        `stream` captures residuals once and reads each requested layer off
        them, so passing the whole scan here costs one forward pass rather than
        one per layer.
        """
        ordered = list(at_layers)
        last = None
        for message in readout.stream(
            prompt, [transport], layers=ordered, top_n=top_k
        ):
            if isinstance(message, LensTokenMessage):
                last = message
        if last is None:
            # An empty stream is a FAILED semantic check, not a NameError and
            # not an empty pass — the distinction this feature exists for.
            raise ValueError("readout produced no token messages")
        rows = last.results[0].top_tokens
        # Indexed by POSITION IN THE REQUESTED LIST, not by absolute layer.
        return {layer: rows[i] for i, layer in enumerate(ordered) if i < len(rows)}

    # SCAN THE LAYERS THE ARTIFACT ACTUALLY HAS. This used to probe "about two
    # thirds of the way up", with a comment insisting that was not a band
    # constant. It was one: it asserts where in the stack an unspoken
    # intermediate must live, which is exactly the kind of imported boundary
    # BR-002 exists to forbid. It cost a converged LFM2 artifact, whose L9
    # readout was the right concept field with the token elsewhere.
    #
    # The scan is weaker than a single layer, so it carries a matched control:
    # the same token must NOT surface for an unrelated prompt.
    layers = sorted(present) if present else []

    # THE CASE COMES FROM THE PUBLISHED READOUT CASES FILE (051 FR-051.5a): the artifact's model's own case when
    # the file has one, else the default. miServer runs the same case for the same model.
    from ....services.jlens_readout_cases import semantic_case

    case = semantic_case(getattr(loaded, "name", None))
    return check_semantic(
        top_at,
        prompt=case.prompt,
        layers=layers,
        expected_intermediate=case.expected_intermediate,
        control_prompt=case.control_prompt,
    )


# The SEMANTIC case (prompt, unspoken intermediate, matched control) lives in docs/schemas/jlens-readout-cases.json
# (051 FR-051.5a): the intermediate appears in NEITHER the prompt nor the control, so recovering it cannot be
# explained by the artifact encoding nothing, and surfacing it for the control too says nothing about the artifact.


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
                           gate=await rung0_gate(db, request.model_id))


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


@router.get(
    "/readout/{task_id}",
    response_model=ReadoutResult,
    summary="Poll a queued readout",
)
async def readout_result(task_id: str) -> ReadoutResult:
    """Report a readout task's state.

    A FAILED task reports its reason rather than an empty readout — the
    distinction the 501 was protecting and that survives here.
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
    return ProbeAccepted(task_id=task.id, model_id=request.model_id, gate=await rung0_gate(db, request.model_id))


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
    dependencies=[require_jlens_gate(PathClass.DECOMPOSITION), require_consumed_approval("jlens_decompose")],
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
    dependencies=[require_consumed_approval("build_jlens_template_lens")],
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
    from ....services.jlens_band_service import load_band_report
    from ....services.jlens_readout_service import IdentityTransport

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

    if request.direction is not None:
        direction = torch.tensor(request.direction, dtype=torch.float32)
    else:
        # RESOLVED SERVER-SIDE from the SAE's weights, on the requested SURFACE. A
        # d_model vector is not something a browser can produce, so requiring one
        # here is what left this endpoint without any UI at all.
        direction = _feature_direction(sae_id, feature_index, request.surface)

    if direction.numel() != d_model:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"direction has {direction.numel()} entries but this model's "
                f"d_model is {d_model}"
            ),
        )

    ref = _service().find(record.repo_id or record.name)
    band_report = _band_report_object(ref.directory) if ref else None

    transport = IdentityTransport()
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


class AnnotationSweepAccepted(BaseModel):
    task_id: str
    sae_id: str
    status: str = "queued"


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
    from ....workers import jlens_progress
    from ....workers.jlens_annotation_tasks import sweep_annotations

    with get_sync_db() as db:
        sae = db.query(ExternalSAE).filter(ExternalSAE.id == request.sae_id).first()
    if sae is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"No SAE {request.sae_id!r}")
    task = sweep_annotations.delay(
        sae_id=request.sae_id,
        surface=request.surface,
        offset=request.offset,
        max_features=request.max_features,
        top_k=request.top_k,
        gate_ticket=gate_of(http_request).ticket(),
    )
    jlens_progress.open_row(jlens_progress.ANNOTATION_SWEEP, request.sae_id, task.id)
    return AnnotationSweepAccepted(task_id=task.id, sae_id=request.sae_id)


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
) -> Dict[str, Any]:
    """BR-013: a SORTABLE, FILTERABLE queue, not a flag. Resolves nothing — the lens is
    rung 0 and never overrules a label; this is where a reviewer starts."""
    from sqlalchemy import asc as sa_asc
    from sqlalchemy import desc as sa_desc
    from sqlalchemy import func as sa_func

    from ....core.database import get_sync_db
    from ....models.jlens_feature_annotation import JLensFeatureAnnotation as A

    with get_sync_db() as db:
        query = db.query(A).filter(A.sae_id == sae_id)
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
        items = [
            {
                "feature_index": r.feature_index,
                "surface": r.surface,
                "lens_type": r.lens_type,
                "layer": r.layer,
                "lens_kurtosis": r.lens_kurtosis,
                "workspace_class": r.workspace_class,
                "top_tokens": r.top_tokens,
                "compared_label": r.compared_label,
                "disagreement_score": r.disagreement_score,
                "has_disagreement": r.has_disagreement,
                "evidence_rung": r.evidence_rung,
                "updated_at": r.updated_at.isoformat() if r.updated_at else None,
            }
            for r in rows
        ]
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


def _feature_direction(sae_id: str, feature_id: str, surface: str = "decoder"):
    """One SAE feature's direction on `surface`, as a d_model vector.

    Reuses `resolve_decoder_weight` — the same resolver steering and circuit
    intervention use — rather than reading the checkpoint again here. A second
    reader is a second chance to disagree about which matrix is the decoder,
    and the two would disagree silently: both produce a d_model vector.
    """
    import torch

    from ....services.circuit_capture_service import _load_sae_sync
    from ....core.database import get_sync_db
    from ....models.external_sae import ExternalSAE

    with get_sync_db() as db:
        record = db.query(ExternalSAE).filter(ExternalSAE.id == sae_id).first()
        if record is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"No SAE with id {sae_id!r}",
            )
        sae = _load_sae_sync(record, "cpu")

    from ....services.jlens_annotation_store import sae_surfaces

    rows = sae_surfaces(sae)[surface]  # [d_sae, d_model], one direction per row
    if rows is None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"SAE {sae_id!r} exposes no {surface} weight to annotate against",
        )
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
    layers: List[int] = Field(..., min_length=1)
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
    positions: Optional[List[int]] = None
    artifact_id: Optional[str] = None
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
        if len(set(self.layers)) != len(self.layers):
            dupes = sorted({l for l in self.layers if self.layers.count(l) > 1})
            raise ValueError(
                f"layers {dupes} appear more than once. Each entry registers its "
                "own hook and each hook perturbs the output of the one before, "
                "so a repeat multiplies the strength while the recipe still "
                "reports the nominal value."
            )
        if len(self.layers) > MAX_INTERVENED_LAYERS:
            raise ValueError(
                f"{len(self.layers)} layers requested; the limit is "
                f"{MAX_INTERVENED_LAYERS}. Every layer is another hook on every "
                "forward pass of every trial and every arm."
            )

        # POSITIONS DISTINCT, for the same reason: the hook loops over them and
        # writes into the tensor it is reading.
        if self.positions is not None and len(set(self.positions)) != len(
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
    if not request.replace_staged:
        staging = service.staging_dir(repo_of_model)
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
    return BandTaskAccepted(task_id=task.id, model_id=request.model_id)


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
    ref = service.find(repo_of_model)
    if ref is None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=(
                f"No published J-lens artifact for {repo_of_model}. Fit or "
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
    )
    jlens_progress.open_row(jlens_progress.PUBLISH, request.model_id, task.id)
    return BandTaskAccepted(task_id=task.id, model_id=request.model_id)


@router.post(
    "/interventions",
    response_model=BandTaskAccepted,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Run a J-space intervention with its matched control (BR-018)",
    dependencies=[require_jlens_gate(PathClass.INTERVENTION), require_consumed_approval("run_jlens_intervention")],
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
        ref = service.find(repo_id) if repo_id else None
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
            if fitted:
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

    gpu_request = resolve_gpu_request(request.gpu, can_split=True)
    task = gpu_delay(run_intervention_task)(
        model_id=request.model_id,
        prompt=request.prompt,
        primitive=request.primitive,
        prompts=request.prompts,
        target_token=request.target_token,
        layers=request.layers,
        direction=request.direction,
        direction_token=request.direction_token,
        strength=request.strength,
        k=request.k,
        control_seed=request.control_seed,
        positions=request.positions,
        artifact_id=request.artifact_id,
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

    return WatchlistResponse(
        name=watchlist.name,
        artifact_ref=watchlist.artifact_ref,
        scoring_definition=watchlist.scoring_definition,
        concept_count=len(watchlist.concepts),
        document=document,
        document_unavailable_reason=reason,
    )


@router.get(
    "/artifacts/{slug}/document",
    summary="The artifact as a portable mistudio.jlens-artifact/v1 document (Track A)",
    responses={200: {"description": "The artifact as a mistudio.jlens-artifact/v1 document", "content": {"application/json": {"schema": {"$ref": JL.JSPACE_CONTRACTS_ID}}}}},
)
async def artifact_document_route(slug: str) -> Dict[str, Any]:
    """Describe a committed lens directory for a consumer that MOUNTS it (BR-022).

    Carries no weights — there is no ingestion API upstream, so a document that
    embedded the tensors would describe a transfer nobody performs. 409 when the
    artifact's own config lacks a fact the document must state (an acquired lens
    that shipped no recipe): refusing beats inventing provenance.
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
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc))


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

    from ....services.jspace_documents import (
        UnknownDocumentKind,
        dump_document,
        parse_document,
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


class CostEstimateResponse(BaseModel):
    operation: str
    order_of_magnitude_seconds: float
    order_of_magnitude_peak_bytes: int
    basis: str
    is_estimate: bool = True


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
    the sum of the groups'.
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
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))
    return CostEstimateResponse(
        operation=est.operation.value,
        order_of_magnitude_seconds=est.order_of_magnitude_seconds,
        order_of_magnitude_peak_bytes=est.order_of_magnitude_peak_bytes,
        basis=est.basis,
    )


class EvalSetRef(BaseModel):
    """One evaluation set of a run: one of the reference's six names and the miWorkbench dataset that holds it, which
    must have been downloaded at a recorded commit (FR-050.27; 052 adds a miDataworks version)."""

    name: str = Field(..., description="One of the reference's six: multihop, multilingual, order_ops, poetry, typo, "
                                       "association")
    dataset_id: str = Field(..., description="The miWorkbench dataset holding the set's rows (`prompt`, "
                                             "`intermediates`), downloaded pinned")


class ReplicationRunRequest(BaseModel):
    """Start a replication run of one lens (050 FR-050.24 to .29). The reference commit is REQUIRED (FR-050.29): the
    reference is unmaintained, so a figure without the commit it follows cannot be compared to anything later."""

    slug: str = Field(..., min_length=1, description="The lens (artifact slug) to measure")
    sets: List[EvalSetRef] = Field(..., min_length=1, max_length=6, description="The evaluation sets to run, each once")
    reference_commit: str = Field(..., pattern=r"^[0-9a-f]{7,40}$",
                                  description="The reference implementation's commit (hex) whose formulas the run "
                                              "follows")
    k_max: int = Field(100, ge=1, le=10000, description="pass@k is read for k = 1..k_max")
    gpu: GpuRequestStr = Field(AUTO, description=GPU_REQUEST_DESCRIPTION)


def _pin_replication_sets(request: "ReplicationRunRequest") -> list:
    """The run's sets pinned (`jlens_replication.pin_sets`), or the refusal naming the set, as a `JLensRefusal`."""
    from ....core.database import get_sync_db
    from ....services import jlens_gate
    from ....services.jlens_replication import ReplicationRunRefused, pin_sets

    with get_sync_db() as session:
        try:
            return pin_sets(session, [ref.model_dump() for ref in request.sets])
        except ReplicationRunRefused as refused:
            raise jlens_gate.JLensRefusal(refused.status, refused.code, refused.message, refused.facts) from None


@router.post(
    "/replication-runs",
    response_model=JL.ReplicationRunAccepted,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Start a replication run of one lens over the reference's evaluation sets (FR-050.24)",
    dependencies=[require_consumed_approval("start_jlens_replication_run")],
    responses=gated_responses(JL.ReplicationRunAccepted, status_code=status.HTTP_202_ACCEPTED),
)
async def start_replication_run(request: ReplicationRunRequest,
                                db: AsyncSession = Depends(get_db)) -> JL.ReplicationRunAccepted:
    """Queue a replication run (GPU). Refuses, before queuing: an unknown lens or one no model row names, a set that is
    not one of the reference's six or is named twice, and a set whose dataset is missing or was downloaded without a
    recorded commit (FR-050.27, naming the set). A missing or malformed reference commit is a 422 (FR-050.29). The
    report is written whether its figures are favourable or not, and a failed set is recorded, not dropped.

    The refusals run AFTER the approval gate, as on every GPU route (045's gate tests: the gate answers first, the
    handler then refuses the body and the spent approval reads `failed`); an agent's approved re-call of an unpinned
    set is refused here and queues nothing."""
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
    try:
        records = await run_in_threadpool(_pin_replication_sets, request)
    except jlens_gate.JLensRefusal as refusal:
        raise refusal.to_http() from refusal
    sets = [r.to_dict() for r in records]
    task = gpu_delay(run_replication_task)(
        slug=ref.slug,
        model_id=row.id,
        sets=sets,
        reference_commit=request.reference_commit,
        k_max=request.k_max,
        gpu_request=gpu_request,
    )
    jlens_progress.open_row(jlens_progress.REPLICATION, row.id, task.id, retry_params={"gpu": gpu_request})
    return JL.ReplicationRunAccepted(task_id=task.id, slug=ref.slug, model_id=row.id, sets=sets, queue="extraction")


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

