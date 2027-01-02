"""056 (ENH-016) J-Lens WSP export routes (FR-1, FR-2; tasks 1.3, 2.2; FTDD §6), prefix `/jlens`.

* `POST /jlens/artifacts/{slug}/wsp-bundles` builds a `jlens_layers` bundle of the named layers, or a
  `jlens_watchlist` bundle of a 054 watchlist version (`watchlist_version_id`), on a card. GPU work, so it spends a
  `build_jlens_wsp_bundle` approval (the REST gate: the operator runs it, another agent files one, the MCP pod's
  plain post is exempt as the pass@k run's).
* `POST /jlens/wsp-bundles/{bundle_id}/heldout-capture` captures a ready bundle's held-out sets for the scorer
  (`capture_jlens_wsp_heldout`, the same gate).
* `GET /jlens/artifacts/{slug}/wsp-bundles` lists a lens's bundles WITHOUT file names (any caller).

miForge reads a lens bundle through the WSP routes every bundle uses: `GET /wsp/bundles/{id}` (the manifest) and
`GET /wsp/bundles/{id}/files/{name}` (each listed file), which serve lens bundles as they serve probe bundles.
"""
from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy.ext.asyncio import AsyncSession
from starlette.concurrency import run_in_threadpool

from ....core.approval_gate import gated_responses, require_consumed_approval
from ....core.deps import get_db
from ....schemas.gpu import AUTO, GPU_REQUEST_DESCRIPTION, GpuRequestStr
from ....services.gpu_dispatch import gpu_delay
from ..gpu_request import resolve_gpu_request

router = APIRouter(prefix="/jlens", tags=["jlens"])

BUILD_ACTION = "build_jlens_wsp_bundle"
CAPTURE_ACTION = "capture_jlens_wsp_heldout"
#: The refit baseline IS a fit (053's task), so it spends the fit's approval class (operator 2026-12-20).
REFIT_ACTION = "fit_jlens_artifact"


class JlensWspBundleRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    layers: List[int] = Field(..., min_length=1, max_length=256,
                              description="0-based model layers to bundle (lens_layer.<n>), each fitted by the lens")
    watchlist_version_id: Optional[str] = Field(
        None, max_length=36, description="A 054 watchlist version of this lens: builds a jlens_watchlist bundle")
    calibration_source: Optional[Dict[str, Any]] = Field(
        None, description="REQUIRED with watchlist_version_id: the version's calibration rows, named as its "
                          "calibration named them ({kind: inline, rows} | {kind: dataset, dataset_id, split} | "
                          "{kind: midataworks, version_id}). The thresholds are re-cut on them in the bundle's units "
                          "(a token's largest d.h over layers) at the version's per-concept target; the rows must be "
                          "the record's (their row-id digest is compared)")
    heldout_sets: Optional[List[str]] = Field(
        None, min_length=1, max_length=32,
        description="The evaluation sets the bundle holds out (its heldout_ref, which capture_jlens_wsp_heldout "
                    "captures). Omit for the default: multihop, multilingual, poetry_heldout. A practice set "
                    "(association, order_ops, poetry, typo) or an unknown name is refused 422 before anything is "
                    "queued; the answer lists the choices")
    gpu: GpuRequestStr = Field(AUTO, description=GPU_REQUEST_DESCRIPTION)


class JlensWspCaptureRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    gpu: GpuRequestStr = Field(AUTO, description=GPU_REQUEST_DESCRIPTION)


class JlensWspRefitRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    n_prompts: Optional[int] = Field(
        None, ge=100, le=20000, description="The corpus budget: prompts the refit draws from the default fit corpus. "
                                            "Default: as many as the lens was fitted on (its file's n_prompts)")
    corpus_offset: int = Field(0, ge=0, description="Where the draw starts in the default corpus stream")
    gpu: GpuRequestStr = Field(AUTO, description=GPU_REQUEST_DESCRIPTION)


class JlensWspRefitQueued(BaseModel):
    """The refit is queued on 053's fit task with the bundle directory as its output target: poll `task_id`."""

    bundle_id: str
    status: Literal["fitting"]
    task_id: str
    slug: str
    layers: List[int]
    n_prompts: int


class JlensWspQueued(BaseModel):
    """The GPU task is queued: poll `task_id` (get_task_status), then read the bundle's summary."""

    bundle_id: str
    bundle_kind: Literal["jlens_layers", "jlens_watchlist"]
    status: Literal["building", "capturing"]
    task_id: str
    slug: str
    layers: List[int]


class JlensWspBundleSummary(BaseModel):
    bundle_id: str
    bundle_kind: str
    status: str
    error: Optional[str] = None
    bundle_sha256: Optional[str] = None
    layers: Optional[List[int]] = None
    watchlist_version_id: Optional[str] = None
    heldout_sets: Optional[List[str]] = Field(None, description="The evaluation sets the bundle holds out, as its "
                                                                "manifest's heldout_ref names them")
    heldout_capture: Optional[str] = Field(None, description="`ready` once the held-out sets are captured")
    refit_baseline: Optional[str] = Field(None, description="`ready` once baseline:refit is fitted (jlens_layers)")
    created_at: Optional[str] = None


class JlensWspBundleList(BaseModel):
    slug: str
    bundles: List[JlensWspBundleSummary]


def _session():
    from ....core.database import SyncSessionLocal

    return SyncSessionLocal()


def _heldout_names(manifest: Dict[str, Any]) -> Optional[List[str]]:
    """The evaluation sets a built bundle holds out, read from its own manifest (the watchlist calibration set, a
    labelled set the build adds, is not an evaluation set and is left out)."""
    from ....services.jlens_wsp_export import CALIBRATION_SET

    sets = (manifest.get("heldout_ref") or {}).get("sets")
    if sets is None:
        return None
    return [str(e["name"]).removeprefix("jlens-") for e in sets if e.get("name") != CALIBRATION_SET]


def summary(bundle: Any) -> Dict[str, Any]:
    from ....services.jlens_wsp_score import REFIT_SEAL
    from ....workers.jlens_wsp_tasks import HELDOUT_SEAL

    manifest = bundle.manifest or {}
    return {"bundle_id": bundle.id, "bundle_kind": bundle.bundle_kind, "status": bundle.status, "error": bundle.error,
            "bundle_sha256": bundle.bundle_sha256, "layers": (manifest.get("identity") or {}).get("layers"),
            "watchlist_version_id": bundle.watchlist_version_id,
            "heldout_sets": _heldout_names(manifest),
            "heldout_capture": ((bundle.capture_seals or {}).get(HELDOUT_SEAL) or {}).get("status"),
            "refit_baseline": ((bundle.capture_seals or {}).get(REFIT_SEAL) or {}).get("status"),
            "created_at": bundle.created_at.isoformat() if bundle.created_at else None}


def _calibration_rows(version_id: str, source: Optional[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """The watchlist version's calibration rows, read from `source` and checked against the calibration record's
    row-id digest (refused before anything is queued). Only the columns the re-cut reads travel to the task."""
    from ....models.jlens_records import JLensWatchlistCalibration, JLensWatchlistVersion
    from ....services.jlens_row_sources import SourceRefused, read_rows, row_ids_sha256
    from .jlens_records import CALIBRATION_KINDS

    if not source:
        raise HTTPException(status_code=422, detail={
            "code": "watchlist_calibration_rows_required",
            "message": "a jlens_watchlist bundle re-cuts the version's thresholds in the bundle's units on its "
                       "calibration rows: name them in calibration_source"})
    session = _session()
    try:
        version = session.query(JLensWatchlistVersion).filter(JLensWatchlistVersion.id == version_id).first()
        record = (session.query(JLensWatchlistCalibration)
                  .filter(JLensWatchlistCalibration.id == version.calibration_id).first()
                  if version is not None and version.calibration_id else None)
        if version is None:
            raise HTTPException(status_code=404, detail={"code": "watchlist_version_not_found", "message": version_id})
        if record is None:
            raise HTTPException(status_code=409, detail={"code": "watchlist_not_calibrated",
                                                         "message": f"version {version_id} has no calibration"})
        want = (record.leakage_check or {}).get("row_ids_sha256")
    finally:
        session.close()
    try:
        rows = read_rows(source, set_kinds=CALIBRATION_KINDS)
    except SourceRefused as exc:
        raise HTTPException(status_code=exc.status or 422, detail=exc.detail()) from exc
    if not want or row_ids_sha256(r.get("row_id") for r in rows) != want:
        raise HTTPException(status_code=409, detail={
            "code": "watchlist_calibration_rows_mismatch",
            "message": f"the rows named are not calibration {record.id}'s (row-id digest differs)"})
    return [{k: r.get(k) for k in ("row_id", "text", "split_role", "label", "concept")} for r in rows]


@router.post("/artifacts/{slug}/wsp-bundles", response_model=JlensWspQueued, status_code=status.HTTP_202_ACCEPTED,
             summary="Build a J-Lens WSP bundle (jlens_layers, or jlens_watchlist for a watchlist version)",
             dependencies=[require_consumed_approval(BUILD_ACTION)],
             responses=gated_responses(JlensWspQueued, status_code=status.HTTP_202_ACCEPTED))
async def build_jlens_wsp_bundle(slug: str, body: JlensWspBundleRequest,
                                 db: AsyncSession = Depends(get_db)) -> JlensWspQueued:
    """Refused before anything is queued: 404 an unknown lens or no model row for it; 422 `heldout_sets_unknown` /
    `heldout_set_is_practice` (a held-out choice outside `heldout_choices()`); 422 `lens_layers_not_fitted`
    (a layer the lens did not fit); 404 `watchlist_version_not_found` / 422 `watchlist_of_another_lens`."""
    from ....models.wsp import WspBundle
    from ....workers import jlens_progress
    from ....workers.jlens_wsp_tasks import build_jlens_wsp_bundle_task
    from .jlens import _model_for_lens, _ref_by_slug, _service

    ref = _ref_by_slug(slug)
    layers = sorted(set(int(l) for l in body.layers))
    fitted = await run_in_threadpool(_service().fitted_layers, ref)
    missing = [l for l in layers if fitted and l not in fitted]
    if missing:
        raise HTTPException(status_code=422, detail={"code": "lens_layers_not_fitted",
                                                     "message": f"the lens fitted no matrix at layer(s) {missing}"})
    row = await _model_for_lens(db, ref)
    if row is None:
        raise HTTPException(status_code=404, detail={"code": "model_not_found",
                                                     "message": f"No model row names the lens {slug!r}"})
    kind = "jlens_watchlist" if body.watchlist_version_id else "jlens_layers"
    from ....services.jlens_wsp_export import ExportRefused, resolve_heldout_sets

    try:
        heldout_sets = (list(resolve_heldout_sets(body.heldout_sets)) if body.heldout_sets is not None else None)
    except ExportRefused as exc:
        raise HTTPException(status_code=exc.status, detail=exc.detail()) from exc

    def _create() -> str:
        session = _session()
        try:
            if body.watchlist_version_id:
                from ....models.jlens_records import JLensWatchlistVersion

                version = session.query(JLensWatchlistVersion).filter(
                    JLensWatchlistVersion.id == body.watchlist_version_id).first()
                if version is None:
                    raise HTTPException(status_code=404, detail={"code": "watchlist_version_not_found",
                                                                 "message": body.watchlist_version_id})
                if version.lens_slug != ref.slug:
                    raise HTTPException(status_code=422, detail={
                        "code": "watchlist_of_another_lens",
                        "message": f"version {version.id} was built on lens {version.lens_slug}, not {ref.slug}"})
            bundle = WspBundle(probe_id=None, lens_slug=ref.slug, model_id=row.id, bundle_kind=kind,
                               watchlist_version_id=body.watchlist_version_id, status="building")
            session.add(bundle)
            session.commit()
            return bundle.id
        finally:
            session.close()

    calibration_rows = (await run_in_threadpool(_calibration_rows, body.watchlist_version_id,
                                                body.calibration_source)
                        if body.watchlist_version_id else None)
    bundle_id = await run_in_threadpool(_create)
    gpu_request = resolve_gpu_request(body.gpu, can_split=True)
    extra: Dict[str, Any] = {"calibration_rows": calibration_rows} if calibration_rows is not None else {}
    if heldout_sets is not None:
        extra["heldout_sets"] = heldout_sets  # omitted for the default, so a default build's task call is unchanged
    task = gpu_delay(build_jlens_wsp_bundle_task)(bundle_id=bundle_id, layers=layers, gpu_request=gpu_request,
                                                  **extra)
    jlens_progress.open_row(jlens_progress.WSP_JLENS_BUNDLE, row.id, task.id, retry_params={"gpu": gpu_request})
    return JlensWspQueued(bundle_id=bundle_id, bundle_kind=kind, status="building", task_id=task.id, slug=ref.slug,
                          layers=layers)


@router.post("/wsp-bundles/{bundle_id}/heldout-capture", response_model=JlensWspQueued,
             status_code=status.HTTP_202_ACCEPTED,
             summary="Capture a J-Lens WSP bundle's held-out sets for the scorer (GPU)",
             dependencies=[require_consumed_approval(CAPTURE_ACTION)],
             responses=gated_responses(JlensWspQueued, status_code=status.HTTP_202_ACCEPTED))
async def capture_jlens_wsp_heldout(bundle_id: str, body: Optional[JlensWspCaptureRequest] = None) -> JlensWspQueued:
    """404 `bundle_not_found` (no J-Lens bundle has the id); 409 `bundle_not_ready` until the build is ready."""
    from ....models.wsp import WspBundle
    from ....workers import jlens_progress
    from ....workers.jlens_wsp_tasks import capture_jlens_wsp_heldout_task

    def _read() -> Dict[str, Any]:
        session = _session()
        try:
            bundle = session.query(WspBundle).filter(WspBundle.id == bundle_id).first()
            if bundle is None or bundle.lens_slug is None:
                raise HTTPException(status_code=404, detail={"code": "bundle_not_found", "message": bundle_id})
            if bundle.status != "ready":
                raise HTTPException(status_code=409, detail={"code": "bundle_not_ready", "message": bundle.status})
            return {"kind": bundle.bundle_kind, "slug": bundle.lens_slug, "model_id": bundle.model_id,
                    "layers": list((bundle.manifest or {}).get("identity", {}).get("layers") or [])}
        finally:
            session.close()

    found = await run_in_threadpool(_read)
    gpu_request = resolve_gpu_request((body or JlensWspCaptureRequest()).gpu, can_split=True)
    task = gpu_delay(capture_jlens_wsp_heldout_task)(bundle_id=bundle_id, gpu_request=gpu_request)
    jlens_progress.open_row(jlens_progress.WSP_JLENS_HELDOUT, found["model_id"], task.id,
                            retry_params={"gpu": gpu_request})
    return JlensWspQueued(bundle_id=bundle_id, bundle_kind=found["kind"], status="capturing", task_id=task.id,
                          slug=found["slug"], layers=found["layers"])


def _lens_prompt_count(slug: str) -> Optional[int]:
    """The lens file's recorded `n_prompts` (weights-only load), or None when it records none."""
    import torch

    from .jlens import _ref_by_slug

    try:
        raw = torch.load(_ref_by_slug(slug).lens_path, map_location="cpu", weights_only=True)
    except Exception:  # noqa: BLE001 - the caller names the budget instead
        return None
    value = raw.get("n_prompts") if isinstance(raw, dict) else None
    return int(value) if isinstance(value, int) and value > 0 else None


@router.post("/wsp-bundles/{bundle_id}/refit-baseline", response_model=JlensWspRefitQueued,
             status_code=status.HTTP_202_ACCEPTED,
             summary="Fit a jlens_layers bundle's refit baseline (053's fit, into the bundle directory; GPU)",
             dependencies=[require_consumed_approval(REFIT_ACTION)],
             responses=gated_responses(JlensWspRefitQueued, status_code=status.HTTP_202_ACCEPTED))
async def fit_jlens_wsp_baseline(bundle_id: str,
                                 body: Optional[JlensWspRefitRequest] = None) -> JlensWspRefitQueued:
    """A fresh fit of the bundle's layers on the same corpus budget (FTDD §4), run by 053's fit task with the bundle
    directory as its output target: never staged, published or kept as a part. Spends a `fit_jlens_artifact`
    approval. 404 `bundle_not_found`; 409 `bundle_not_ready`; 422 `bundle_kind_unsupported` (a watchlist bundle's
    baselines are computed by the scorer)."""
    from ....models.wsp import WspBundle
    from ....workers import jlens_progress
    from ....workers.jlens_fit_tasks import fit_jlens_artifact
    from .jlens import FitRequest

    body = body or JlensWspRefitRequest()

    def _read() -> Dict[str, Any]:
        session = _session()
        try:
            bundle = session.query(WspBundle).filter(WspBundle.id == bundle_id).first()
            if bundle is None or bundle.lens_slug is None:
                raise HTTPException(status_code=404, detail={"code": "bundle_not_found", "message": bundle_id})
            if bundle.bundle_kind != "jlens_layers":
                raise HTTPException(status_code=422, detail={
                    "code": "bundle_kind_unsupported",
                    "message": "only a jlens_layers bundle has a refit baseline; a watchlist's baselines "
                               "(threshold_recut, diff_of_means) are computed by the scorer"})
            if bundle.status != "ready":
                raise HTTPException(status_code=409, detail={"code": "bundle_not_ready", "message": bundle.status})
            return {"slug": bundle.lens_slug, "model_id": bundle.model_id,
                    "layers": [int(l) for l in (bundle.manifest or {}).get("identity", {}).get("layers") or []]}
        finally:
            session.close()

    found = await run_in_threadpool(_read)
    n_prompts = body.n_prompts or await run_in_threadpool(_lens_prompt_count, found["slug"]) or 1000
    gpu_request = resolve_gpu_request(body.gpu, can_split=False)
    # THE FIT'S OWN DEFAULT CORPUS AND RECIPE (FitRequest's defaults), only the budget and the layers named here.
    fit = FitRequest(model_id=found["model_id"], layers=found["layers"], n_prompts=int(n_prompts),
                     corpus_offset=int(body.corpus_offset))
    corpus_source = fit.default_corpus_source()
    task = gpu_delay(fit_jlens_artifact)(
        model_id=found["model_id"], prompts=[], layers=found["layers"], gpu_request=gpu_request,
        corpus_source=corpus_source, corpus_record={"kind": "hf", **corpus_source},
        corpus_construction=fit.effective_construction(), wsp_baseline_bundle_id=bundle_id)
    jlens_progress.open_row(jlens_progress.WSP_JLENS_REFIT, found["model_id"], task.id,
                            retry_params={"gpu": gpu_request})
    return JlensWspRefitQueued(bundle_id=bundle_id, status="fitting", task_id=task.id, slug=found["slug"],
                               layers=found["layers"], n_prompts=int(n_prompts))


@router.get("/artifacts/{slug}/wsp-bundles", response_model=JlensWspBundleList,
            summary="A lens's J-Lens WSP bundles, newest first (no file names)")
async def list_jlens_wsp_bundles(slug: str) -> JlensWspBundleList:
    from ....models.wsp import WspBundle

    def _work() -> List[Dict[str, Any]]:
        session = _session()
        try:
            rows = (session.query(WspBundle).filter(WspBundle.lens_slug == slug)
                    .order_by(WspBundle.created_at.desc()).all())
            return [summary(b) for b in rows]
        finally:
            session.close()

    return JlensWspBundleList(slug=slug, bundles=await run_in_threadpool(_work))
