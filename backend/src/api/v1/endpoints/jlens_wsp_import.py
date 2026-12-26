"""056 FR-3: import a miForge-repaired J-Lens as a NEW lens (`POST /jlens/wsp/candidates/import`).

Its own router module (beside `jlens.py`, the export's routes and 044's `wsp.py`), mounted in `api/v1/router.py`. The
route runs every check of `services/jlens_wsp_import.check_lens` first and refuses `{code, message}`; the import
itself (SEMANTIC and the band rows need the model) runs on a card, and the task repeats every check. An agent needs an
approved `import_jlens_wsp_candidate` request, which this route spends (the operator decides; same first-call /
re-call shape as `import_wsp_candidate`). The UI's call is the operator's own.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field, model_validator
from sqlalchemy.ext.asyncio import AsyncSession
from starlette.concurrency import run_in_threadpool

from ....core.approval_gate import AGENT_HEADER, gated_responses
from ....core.deps import get_db
from ....schemas import workbench_answers as WA
from ....schemas.gpu import AUTO, GPU_REQUEST_DESCRIPTION, GpuRequestStr
from ..gpu_request import resolve_gpu_request
from .wsp import ImportAcknowledgement, _session, approval_gated
from .wsp_experiments import verdict_documents

router = APIRouter(prefix="/jlens/wsp", tags=["jlens", "wsp"])

APPROVAL_ACTION = "import_jlens_wsp_candidate"


class LensCandidateImportRequest(BaseModel):
    """JSON, never multipart, so the app's 1 MiB body cap bounds it (as 044's import)."""

    model_config = ConfigDict(extra="forbid")

    #: Both documents, or neither with `experiment_id` (the UI's import of a J-Lens experiment, 2026-12-23).
    run_document: Optional[Dict[str, Any]] = None
    patch_manifest: Optional[Dict[str, Any]] = None
    #: Inline only for a patch that fits the app's 1 MiB body. A dense lens layer does not (d_model² values: 64 MiB
    #: at 4096 in float32, 256 MiB at 8192), so name `candidate_id` instead: the route and the worker fetch
    #: `edit.npz` from miForge's patch-file route and check it against the manifest's `arrays_sha256`.
    edit_npz_b64: Optional[str] = Field(None, min_length=1, max_length=1_048_576)
    candidate_id: Optional[str] = Field(None, pattern=r"^wspc_[0-9a-f]{12}$", description=(
        "miForge's candidate id: its `edit.npz` is fetched from miForge rather than carried in this body"))
    experiment_id: Optional[str] = Field(None, pattern=r"^wsx_[0-9a-f]{12}$", description=(
        "A verdicted J-Lens experiment (wsx_…): the route reads the verdict it evaluated from miForge (the run "
        "document snapshot stored with that verdict, the patch manifest; `edit.npz` by its candidate id), as the "
        "probe's experiment import does. Give it instead of run_document, patch_manifest and the arrays"))
    band_prompts: List[str] = Field(min_length=1, max_length=512, description=(
        "The prompts the edited layers' band rows are re-measured on (the full path: every layer's). Use the parent "
        "report's corpus: carried rows and re-measured rows are then measured alike"))
    control_seed: Optional[int] = Field(None, ge=0, description="Defaults to the parent band report's seed")
    acknowledgement: Optional[ImportAcknowledgement] = None
    gpu: GpuRequestStr = Field(AUTO, description=GPU_REQUEST_DESCRIPTION)

    @model_validator(mode="after")
    def _one_arrays_source(self) -> "LensCandidateImportRequest":
        if self.experiment_id is not None:
            if any(v is not None for v in (self.run_document, self.patch_manifest, self.edit_npz_b64,
                                           self.candidate_id)):
                raise ValueError("experiment_id names the documents itself: give none of run_document, "
                                 "patch_manifest, edit_npz_b64 or candidate_id beside it")
            return self
        if self.run_document is None or self.patch_manifest is None:
            raise ValueError("give run_document and patch_manifest, or experiment_id")
        if (self.edit_npz_b64 is None) == (self.candidate_id is None):
            raise ValueError("give exactly one of edit_npz_b64 (a patch under 1 MiB) or candidate_id (fetched)")
        return self


def _lens_experiment(experiment_id: str) -> Any:
    """The experiment, detached: verdicted, with a candidate, on a J-Lens bundle (404 / 409 otherwise)."""
    from ....models.wsp import WspBundle, WspExperiment

    db = _session()
    try:
        row = db.query(WspExperiment).filter(WspExperiment.id == experiment_id).one_or_none()
        if row is None:
            raise HTTPException(status_code=404, detail={"code": "experiment_not_found", "message": experiment_id})
        if row.status != "verdicted" or not row.verdict_id or not (row.run or {}).get("candidate_id"):
            raise HTTPException(status_code=409, detail={
                "code": "experiment_not_verdicted",
                "message": f"experiment {row.id} is {row.status}; only a verdicted candidate is imported"})
        bundle = db.query(WspBundle).filter(WspBundle.id == row.bundle_id).one_or_none() if row.bundle_id else None
        if bundle is None or not bundle.lens_slug:
            raise HTTPException(status_code=409, detail={
                "code": "experiment_not_jlens",
                "message": f"experiment {row.id} is not on a J-Lens bundle; import a probe's experiment with "
                           "POST /wsp/experiments/{id}/import"})
        from ....models.task_queue import TaskQueue

        earlier = (row.import_acknowledgement or {}).get("task_id")
        task = db.query(TaskQueue).filter(TaskQueue.task_id == earlier).one_or_none() if earlier else None
        if task is not None and task.status in ("queued", "running"):
            raise HTTPException(status_code=409, detail={
                "code": "experiment_import_in_progress", "task_id": earlier,
                "message": f"experiment {row.id}'s import {earlier} is {task.status}; wait for it"})
        db.expunge(row)
        return row
    finally:
        db.close()


def _record_lens_import(experiment_id: str, acknowledgement: Any, task_id: str) -> None:
    """The import's task on the experiment, so its read shows the import's state (`jobs.import`) while it runs and
    after, and a second import is refused while it is queued or running."""
    from ....models.wsp import WspExperiment

    db = _session()
    try:
        db.query(WspExperiment).filter(WspExperiment.id == experiment_id).update(
            {"import_acknowledgement": {"acknowledgement": acknowledgement, "task_id": task_id}},
            synchronize_session=False)
        db.commit()
    finally:
        db.close()


@router.post("/candidates/import", status_code=202, dependencies=[approval_gated(APPROVAL_ACTION)],
             responses=gated_responses(WA.JLensWspCandidateImporting, status_code=202))
async def import_lens_candidate(body: LensCandidateImportRequest, http_request: Request,
                                db: AsyncSession = Depends(get_db)) -> Dict[str, Any]:
    """Import a verdicted miForge J-Lens repair as a NEW lens under a derived id; the parent lens is never changed.
    Partial re-gate when the parent records a weights identity, the repair names it, and every unedited layer is
    bit-identical (the bundle's hash list); otherwise the full gate, each reason named. Refuses `{code, message}`
    before anything is queued (044's document and verdict codes; `jlens_wsp_bundle_unknown`,
    `jlens_wsp_parent_changed`, `jlens_wsp_derived_id_taken`, `jlens_wsp_model_missing`)."""
    from ....core.approval_payload import APPROVAL_REQUEST_HEADER
    from ....services import jlens_wsp_import, wsp_import
    from ....services.miforge_wsp_client import Refused as ForgeRefused
    from ....services.miforge_wsp_client import Unavailable
    from ....services.gpu_dispatch import gpu_delay
    from ....workers import jlens_progress
    from ....workers.jlens_wsp_import_tasks import import_jlens_wsp_candidate_task
    from .jlens import _model_for_lens, _service

    acknowledgement = body.acknowledgement.model_dump() if body.acknowledgement else None
    experiment_id = body.experiment_id
    if experiment_id is not None:
        experiment = await run_in_threadpool(_lens_experiment, body.experiment_id)
        document, manifest, _ = await verdict_documents(experiment, with_arrays=False)
        body = body.model_copy(update={"experiment_id": None, "run_document": document, "patch_manifest": manifest,
                                       "candidate_id": experiment.run["candidate_id"]})

    def _work():
        arrays = (wsp_import.decode_arrays(body.edit_npz_b64) if body.candidate_id is None
                  else jlens_wsp_import.candidate_arrays(body.candidate_id, body.run_document))
        session = _session()
        try:
            return jlens_wsp_import.check_lens(session, _service(), run_document=body.run_document,
                                               patch_manifest=body.patch_manifest, edit_npz=arrays,
                                               acknowledgement=acknowledgement)
        finally:
            session.rollback()
            session.close()

    try:
        checked = await run_in_threadpool(_work)
    except wsp_import.ImportRefused as refused:
        raise HTTPException(status_code=refused.status, detail=refused.detail()) from None
    except (Unavailable, ForgeRefused) as down:
        reason = down.reason if isinstance(down, Unavailable) else f"miForge refused edit.npz: {down}"
        raise HTTPException(status_code=503, detail={"code": "miforge_unavailable", "unavailable": "miforge",
                                                     "reason": reason, "message": reason}) from None
    row = await _model_for_lens(db, checked.parent)
    if row is None:
        refused = wsp_import.ImportRefused(
            "jlens_wsp_model_missing", f"no model registered here is the model of {checked.parent.slug!r}; the "
                                       "import loads it to validate the repaired lens", slug=checked.parent.slug)
        raise HTTPException(status_code=refused.status, detail=refused.detail())
    agent = http_request.headers.get(AGENT_HEADER)
    gpu_request = resolve_gpu_request(body.gpu, can_split=True)
    task = gpu_delay(import_jlens_wsp_candidate_task)(
        model_id=row.id, run_document=body.run_document, patch_manifest=body.patch_manifest,
        edit_npz_b64=body.edit_npz_b64, candidate_id=body.candidate_id, band_prompts=list(body.band_prompts), acknowledgement=acknowledgement,
        control_seed=body.control_seed, gpu_request=gpu_request,
        decided_by="operator" if agent is None else f"operator (approved for agent:{agent})",
        approval_id=http_request.headers.get(APPROVAL_REQUEST_HEADER), experiment_id=experiment_id)
    jlens_progress.open_row(jlens_progress.JLENS_WSP_IMPORT, row.id, task.id, retry_params={"gpu": gpu_request})
    if experiment_id is not None:
        await run_in_threadpool(_record_lens_import, experiment_id, acknowledgement, task.id)
    return {"task_id": task.id, "status": "importing", "model_id": row.id, "parent_slug": checked.parent.slug,
            "derived_slug": checked.derived_slug, "gate_path": checked.path,
            "full_gate_reasons": checked.full_reasons, "edited_layers": checked.edited_layers,
            **checked.candidate_facts(), "experiment_id": experiment_id}
