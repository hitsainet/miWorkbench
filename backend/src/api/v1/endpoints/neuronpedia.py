"""
Neuronpedia Export API endpoints.

This module defines REST API endpoints for Neuronpedia export operations including:
- Starting export jobs
- Checking export job status
- Downloading export archives
- Computing dashboard data on-demand
"""

import logging
import uuid
from pathlib import Path
from typing import Optional, List

from fastapi import APIRouter, Depends, HTTPException, BackgroundTasks, Query
from fastapi.responses import FileResponse
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, desc

from ..gpu_request import resolve_gpu_request
from ....core.database import get_db
from ....core.config import settings
from ....core.runtime_settings import effective
from ....services.sae_hook_support import UnsupportedSae
from ....models.neuronpedia_export import NeuronpediaExportJob, ExportStatus
from ....schemas.neuronpedia import (
    NeuronpediaExportRequest,
    NeuronpediaExportJobResponse,
    NeuronpediaExportJobStatus,
    NeuronpediaExportJobListResponse,
    ComputeDashboardDataRequest,
    ComputeDashboardDataResponse,
    FeatureDashboardDataResponse,
    LOGIT_LENS_GPU_DESCRIPTION,
)
from ....schemas.gpu import AUTO, GPU_REQUEST_PATTERN
from ....services.gpu_placement import GpuPlacementError
from ....services.neuronpedia_export_service import (
    get_neuronpedia_export_service,
    ExportConfig,
)
from ....workers.neuronpedia_tasks import compute_dashboard_data_task
from ....services.neuronpedia_local_service import (
    get_neuronpedia_local_push_service,
    LocalPushConfig,
)
from ....core.clock import utc_now
from ....core.approval_gate import require_consumed_approval  # 045 FR-13: the REST approval gate
from ....core.approval_gate import EVERY_AGENT, gated_responses  # ENH-014 PW3a (Q-C1 (a))
from ....schemas import parity_answers as PA  # ENH-014 PW3a: documentation-only answers (FR-3.0.5)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/neuronpedia", tags=["Neuronpedia"])


@router.post("/export", response_model=NeuronpediaExportJobResponse,
             dependencies=[require_consumed_approval("neuronpedia_export", exempt_agents=EVERY_AGENT)],
             responses=gated_responses(NeuronpediaExportJobResponse))
async def start_export(
    request: NeuronpediaExportRequest,
    background_tasks: BackgroundTasks,
    db: AsyncSession = Depends(get_db),
):
    """
    Start a new Neuronpedia export job.

    Creates a background job that:
    1. Computes missing dashboard data (logit lens, histograms, top tokens)
    2. Generates Neuronpedia JSON files
    3. Creates SAELens-compatible format
    4. Packages everything into a ZIP archive

    Returns a job_id for status polling.
    """
    service = get_neuronpedia_export_service()

    # Before the job row exists: an unknown card is a 400, not a failed export.
    # So is "all" when the export includes the logit lens, which runs on one
    # card: `logit_lens_device` would refuse it only after the job was created.
    gpu_request = resolve_gpu_request(request.gpu, can_split=not request.config.include_logit_lens)

    try:
        # Convert request config to ExportConfig
        config = ExportConfig(
            feature_selection=request.config.feature_selection,
            feature_indices=request.config.feature_indices,
            include_logit_lens=request.config.include_logit_lens,
            include_histograms=request.config.include_histograms,
            include_top_tokens=request.config.include_top_tokens,
            logit_lens_k=request.config.logit_lens_k,
            histogram_bins=request.config.histogram_bins,
            top_tokens_k=request.config.top_tokens_k,
            include_saelens_format=request.config.include_saelens_format,
            include_explanations=request.config.include_explanations,
            gpu=gpu_request,
        )

        job_id = await service.start_export(db, request.sae_id, config)

        # Start background task
        background_tasks.add_task(
            _execute_export_task,
            job_id=job_id,
        )

        return NeuronpediaExportJobResponse(
            job_id=job_id,
            status="pending",
            message="Export job started. Poll /neuronpedia/export/{job_id} for status.",
        )

    except UnsupportedSae as e:
        # An MLP or attention SAE: the export would label it resid_post (review R1-A, A5).
        # An SAE recording no layer: the export would publish it as layer 0 (R3-B, R3B-11).
        raise HTTPException(422, str(e))
    except ValueError as e:
        raise HTTPException(400, str(e))
    except Exception as e:
        logger.exception(f"Error starting export: {e}")
        raise HTTPException(500, f"Failed to start export: {str(e)}")


async def _execute_export_task(job_id: str):
    """Background task to execute export."""
    from src.core.database import AsyncSessionLocal

    async with AsyncSessionLocal() as db:
        try:
            service = get_neuronpedia_export_service()
            await service.execute_export(db, job_id)
        except Exception as e:
            logger.exception(f"Export job {job_id} failed: {e}")


@router.get("/export/{job_id}", response_model=NeuronpediaExportJobStatus)
async def get_export_status(
    job_id: str,
    db: AsyncSession = Depends(get_db),
):
    """
    Get status of an export job.

    Returns current progress, stage, and results when complete.
    """
    service = get_neuronpedia_export_service()

    try:
        status = await service.get_job_status(db, job_id)

        # Add download URL if completed
        if status["status"] == "completed" and status["output_path"]:
            status["download_url"] = f"/api/v1/neuronpedia/export/{job_id}/download"

        return NeuronpediaExportJobStatus(**status)

    except ValueError as e:
        raise HTTPException(404, str(e))
    except Exception as e:
        logger.exception(f"Error getting export status: {e}")
        raise HTTPException(500, str(e))


@router.get("/export/{job_id}/download")
async def download_export(
    job_id: str,
    db: AsyncSession = Depends(get_db),
):
    """
    Download completed export archive.

    Returns the ZIP archive file for completed exports.
    """
    job = await db.get(NeuronpediaExportJob, job_id)
    if not job:
        raise HTTPException(404, f"Export job not found: {job_id}")

    if job.status != ExportStatus.COMPLETED.value:
        raise HTTPException(400, f"Export not completed: {job.status}")

    if not job.output_path:
        raise HTTPException(500, "Export completed but no output file found")

    output_path = settings.resolve_data_path(job.output_path)
    if not output_path.exists():
        raise HTTPException(404, "Export file not found")

    return FileResponse(
        path=output_path,
        filename=output_path.name,
        media_type="application/zip",
    )


def _known_job_id(job_id: str) -> str:
    """ENH-014 PW3a (found by the covered-route case): the job id column is a UUID, and a non-UUID id reached the
    database and answered 500. An id that cannot name a job is the route's own 404."""
    try:
        uuid.UUID(str(job_id))
    except ValueError:
        raise HTTPException(404, f"Export job not found: {job_id}")
    return job_id


@router.post("/export/{job_id}/cancel", responses={200: {"model": PA.Message, "description": "What the cancel did"}})
async def cancel_export(
    job_id: str,
    db: AsyncSession = Depends(get_db),
):
    """
    Cancel an in-progress export job.
    """
    service = get_neuronpedia_export_service()
    _known_job_id(job_id)

    try:
        cancelled = await service.cancel_export(db, job_id)
        if cancelled:
            return {"message": f"Export job {job_id} cancelled"}
        else:
            return {"message": f"Export job {job_id} could not be cancelled (already completed or failed)"}

    except ValueError as e:
        raise HTTPException(404, str(e))


@router.delete("/export/{job_id}", responses={200: {"model": PA.Message, "description": "The export, deleted"}})
async def delete_export(
    job_id: str,
    db: AsyncSession = Depends(get_db),
):
    """
    Delete an export job and its archive.
    """
    job = await db.get(NeuronpediaExportJob, _known_job_id(job_id))
    if not job:
        raise HTTPException(404, f"Export job not found: {job_id}")

    # Delete archive file if exists
    if job.output_path:
        try:
            output_path = settings.resolve_deletable_path(job.output_path)
        except ValueError as e:
            logger.error(f"Refusing to delete export output_path: {e}")
            raise HTTPException(
                status_code=400,
                detail="Stored output_path is not a valid deletion target",
            )
        if output_path.exists():
            output_path.unlink()

    # Delete job record
    await db.delete(job)
    await db.commit()

    return {"message": f"Export job {job_id} deleted"}


@router.get("/exports", response_model=NeuronpediaExportJobListResponse)
async def list_exports(
    sae_id: Optional[str] = None,
    status: Optional[str] = None,
    skip: int = 0,
    limit: int = 50,
    db: AsyncSession = Depends(get_db),
):
    """
    List export jobs with optional filters.
    """
    stmt = select(NeuronpediaExportJob)

    if sae_id:
        stmt = stmt.where(NeuronpediaExportJob.sae_id == sae_id)

    if status:
        stmt = stmt.where(NeuronpediaExportJob.status == status)

    stmt = stmt.order_by(desc(NeuronpediaExportJob.created_at))

    # Get total count
    from sqlalchemy import func
    count_stmt = select(func.count()).select_from(stmt.subquery())
    result = await db.execute(count_stmt)
    total = result.scalar()

    # Get paginated results
    stmt = stmt.offset(skip).limit(limit)
    result = await db.execute(stmt)
    jobs = result.scalars().all()

    job_statuses = []
    for job in jobs:
        status_dict = {
            "id": str(job.id),
            "sae_id": job.sae_id,
            "status": job.status,
            "progress": job.progress,
            "current_stage": job.current_stage,
            "feature_count": job.feature_count,
            "created_at": job.created_at,
            "started_at": job.started_at,
            "completed_at": job.completed_at,
            "output_path": job.output_path,
            "file_size_bytes": job.file_size_bytes,
            "error_message": job.error_message,
        }
        if job.status == ExportStatus.COMPLETED.value and job.output_path:
            status_dict["download_url"] = f"/api/v1/neuronpedia/export/{job.id}/download"
        job_statuses.append(NeuronpediaExportJobStatus(**status_dict))

    return NeuronpediaExportJobListResponse(
        jobs=job_statuses,
        total=total,
    )


# ============================================================================
# Dashboard Data Computation Endpoints
# ============================================================================

@router.post("/compute-dashboard-data", response_model=ComputeDashboardDataResponse,
             dependencies=[require_consumed_approval("compute_dashboard_data", exempt_agents=EVERY_AGENT)],
             responses=gated_responses(ComputeDashboardDataResponse))
async def compute_dashboard_data(
    request: ComputeDashboardDataRequest,
    background_tasks: BackgroundTasks,
    db: AsyncSession = Depends(get_db),
):
    """
    Compute dashboard data for features on-demand.

    This computes logit lens, histograms, and top tokens for the specified
    features without creating a full export archive. Useful for populating
    dashboard data before export.
    """
    # For large feature sets, dispatch a Celery task and return immediately.
    # For small sets (< 500 features), compute synchronously for low latency.
    LARGE_FEATURE_THRESHOLD = 500
    feature_count = len(request.feature_indices) if request.feature_indices is not None else LARGE_FEATURE_THRESHOLD + 1

    # Before either path starts any work: an unknown card is a 400. So is "all"
    # when the logit lens is asked for: the lens runs on one card, and its
    # worker would refuse "all" only once it started.
    gpu_request = resolve_gpu_request(request.gpu, can_split=not request.include_logit_lens)

    if feature_count > LARGE_FEATURE_THRESHOLD:
        task = compute_dashboard_data_task.delay(
            sae_id=request.sae_id,
            feature_indices=request.feature_indices,
            include_logit_lens=request.include_logit_lens,
            include_histograms=request.include_histograms,
            include_top_tokens=request.include_top_tokens,
            force_recompute=request.force_recompute,
            gpu_request=gpu_request,
        )
        return ComputeDashboardDataResponse(
            job_id=task.id,
            features_computed=0,
            status="queued",
            message=f"Dashboard data computation queued for {feature_count} features (job: {task.id})",
        )

    from ....services.logit_lens_service import get_logit_lens_service, logit_lens_lease
    from ....services.histogram_service import get_histogram_service
    from ....services.token_aggregator_service import get_token_aggregator_service

    computed = 0

    # THIS RUNS IN THE API PROCESS. The card is resolved and passed as a device;
    # it is never made current, because the current CUDA device is shared by
    # every request this process serves. Resolved outside the try so a card that
    # cannot be used is a 409 with its reason, not a generic 500.
    #
    # MULTI-GPU PHASE 3 (review round 1, R1-5): in per-card mode the card is
    # LEASED for the lens, like any job's, and a synchronous request waits for
    # none — a card another job holds is a 409 at once.
    lens_device = None
    lens_lease = None
    if request.include_logit_lens:
        lens_lease = logit_lens_lease(gpu_request, kind="dashboard_logit_lens_api", wait_timeout_s=0.0)
        try:
            lens_device = await lens_lease.__aenter__()
        except GpuPlacementError as exc:
            raise HTTPException(409, str(exc)) from exc

    try:
        if request.include_logit_lens:
            try:
                service = get_logit_lens_service()
                results = await service.compute_logit_lens_for_sae(
                    db,
                    request.sae_id,
                    request.feature_indices,
                    force_recompute=request.force_recompute,
                    device=lens_device,
                )
                await service.save_logit_lens_results(db, request.sae_id, results)
            finally:
                await lens_lease.__aexit__(None, None, None)
            computed += len(results)

        if request.include_histograms:
            service = get_histogram_service()
            results = await service.compute_histograms_for_sae(
                db,
                request.sae_id,
                force_recompute=request.force_recompute,
            )
            await service.save_histogram_results(db, request.sae_id, results)
            computed = max(computed, len(results))

        if request.include_top_tokens:
            service = get_token_aggregator_service()
            results = await service.aggregate_tokens_for_sae(
                db,
                request.sae_id,
                force_recompute=request.force_recompute,
            )
            await service.save_token_aggregation_results(db, request.sae_id, results)
            computed = max(computed, len(results))

        return ComputeDashboardDataResponse(
            features_computed=computed,
            status="completed",
            message=f"Computed dashboard data for {computed} features",
        )

    except Exception as e:
        logger.exception(f"Error computing dashboard data: {e}")
        raise HTTPException(500, str(e))


# ============================================================================
# Local Neuronpedia Push Endpoints
# ============================================================================

@router.post("/push-local",
             dependencies=[require_consumed_approval("push_to_neuronpedia_local", exempt_agents=EVERY_AGENT)],
             responses={200: {"model": PA.NeuronpediaPushStarted, "description": "The push, started"},
                        **gated_responses(PA.NeuronpediaPushStarted)})
async def push_to_local_neuronpedia(
    sae_id: str,
    include_activations: bool = True,
    include_explanations: bool = True,
    max_activations_per_feature: int = 20,
    feature_indices: Optional[List[int]] = None,
    visibility: str = "PUBLIC",
    compute_dashboard_data: bool = True,
    logit_lens_k: int = 20,
    gpu: str = Query(
        AUTO, max_length=64, pattern=GPU_REQUEST_PATTERN,
        description=LOGIT_LENS_GPU_DESCRIPTION,
    ),
    db: AsyncSession = Depends(get_db),
):
    """
    Push SAE features directly to a local Neuronpedia instance.

    This endpoint starts an async Celery task that writes directly to the
    local Neuronpedia PostgreSQL database, creating Model, SourceSet, Source,
    Neuron, Activation, and Explanation records.

    Returns a push_job_id immediately. Progress updates are sent via WebSocket
    on channel: neuronpedia/push/{push_job_id}

    Requires NEURONPEDIA_LOCAL_DB_URL to be configured in settings.

    Args:
        sae_id: ID of the ExternalSAE to push
        include_activations: Include feature activation examples
        include_explanations: Include feature explanations/labels
        max_activations_per_feature: Max activation examples per feature
        feature_indices: Optional list of specific feature indices to push
        visibility: 'PUBLIC' (discoverable) or 'UNLISTED' (direct link only)
        compute_dashboard_data: Compute logit lens and histogram data before push
        logit_lens_k: Top-k tokens for logit lens computation

    Returns:
        push_job_id for WebSocket subscription and status polling
    """
    from datetime import datetime
    from ....workers.neuronpedia_push_tasks import push_to_neuronpedia_local_task

    if not settings.neuronpedia_local_db_url:
        raise HTTPException(
            503,
            "Local Neuronpedia not configured. Set NEURONPEDIA_LOCAL_DB_URL in settings."
        )

    # Validate visibility
    if visibility not in ("PUBLIC", "UNLISTED"):
        raise HTTPException(400, "visibility must be 'PUBLIC' or 'UNLISTED'")

    # Before the tracking row exists: an unknown card is a 400. So is "all" when
    # the push computes dashboard data: its logit lens runs on one card.
    gpu_request = resolve_gpu_request(gpu.strip(), can_split=not compute_dashboard_data)

    # Verify SAE exists
    from ....models.external_sae import ExternalSAE
    sae = await db.get(ExternalSAE, sae_id)
    if not sae:
        raise HTTPException(404, f"SAE not found: {sae_id}")

    # The push names its source by layer and writes neurons ON CONFLICT (model, layer,
    # index) DO UPDATE: an MLP SAE would overwrite the residual SAE of the same layer,
    # labelled residual (review R1-A, A5).
    from ....services.sae_hook_support import non_residual_hook_reason

    hook_reason = non_residual_hook_reason(sae.hook_type, "The local Neuronpedia push")
    if hook_reason:
        raise HTTPException(422, hook_reason)

    # The push NAMES its source by layer ("14-res-16k") and upserts neurons ON CONFLICT
    # (model, layer, index). An SAE recording no layer was published as layer 0, on top of
    # whatever really is layer 0 (review R3-B, R3B-11).
    from ....services.sae_hook_support import unrecorded_layer_reason

    layer_reason = unrecorded_layer_reason(sae.layer, "The local Neuronpedia push", sae_id)
    if layer_reason:
        raise HTTPException(422, layer_reason)

    # Generate a unique push job ID
    timestamp = utc_now().strftime("%Y%m%d_%H%M%S")
    push_job_id = f"push_{sae_id}_{timestamp}"

    try:
        # Insert a tracking row so Active Operations monitor can see this job
        from ....models.neuronpedia_push import NeuronpediaPushJob, NeuronpediaPushStatus
        db.add(
            NeuronpediaPushJob(
                id=push_job_id,
                sae_id=sae_id,
                status=NeuronpediaPushStatus.QUEUED.value,
                progress=0,
                features_pushed=0,
                total_features=sae.n_features or 0,
            )
        )
        await db.commit()

        # Start the Celery task asynchronously
        task = push_to_neuronpedia_local_task.delay(
            push_job_id=push_job_id,
            sae_id=sae_id,
            include_activations=include_activations,
            include_explanations=include_explanations,
            max_activations_per_feature=max_activations_per_feature,
            visibility=visibility,
            compute_dashboard_data=compute_dashboard_data,
            logit_lens_k=logit_lens_k,
            gpu_request=gpu_request,
        )

        return {
            "push_job_id": push_job_id,
            "task_id": task.id,
            "sae_id": sae_id,
            "status": "started",
            "message": f"Push started. Subscribe to WebSocket channel: neuronpedia/push/{push_job_id}",
            "websocket_channel": f"neuronpedia/push/{push_job_id}",
        }

    except Exception as e:
        logger.exception(f"Error starting push to local Neuronpedia: {e}")
        raise HTTPException(500, str(e))


@router.get("/push-local/{push_job_id}")
async def get_push_status(
    push_job_id: str,
    db: AsyncSession = Depends(get_db),
):
    """
    Get status of a push job by polling (alternative to WebSocket).

    Returns current progress from the database, useful as a fallback
    when WebSocket subscription misses events.
    """
    from sqlalchemy import text

    result = await db.execute(
        text("""
            SELECT np.id, np.sae_id, np.status, np.progress,
                   np.features_pushed, np.total_features,
                   np.error_message, np.created_at, np.updated_at,
                   es.name as sae_name
            FROM neuronpedia_pushes np
            LEFT JOIN external_saes es ON es.id = np.sae_id
            WHERE np.id = :push_job_id
        """),
        {"push_job_id": push_job_id},
    )
    row = result.first()

    if not row:
        return {
            "push_job_id": push_job_id,
            "status": "not_found",
            "progress": 0,
        }

    return {
        "push_job_id": row.id,
        "sae_id": row.sae_id,
        "sae_name": row.sae_name,
        "status": row.status,
        "progress": float(row.progress) if row.progress else 0,
        "features_pushed": row.features_pushed,
        "total_features": row.total_features,
        "error_message": row.error_message,
        "created_at": row.created_at.isoformat() if row.created_at else None,
        "updated_at": row.updated_at.isoformat() if row.updated_at else None,
        "websocket_channel": f"neuronpedia/push/{push_job_id}",
    }


@router.get("/push-local")
async def list_active_push_jobs(
    db: AsyncSession = Depends(get_db),
):
    """
    List all active (non-completed) push jobs.

    Used by the frontend on page load to restore push job state after a browser refresh.
    """
    from sqlalchemy import text

    result = await db.execute(
        text("""
            SELECT np.id, np.sae_id, np.status, np.progress,
                   np.features_pushed, np.total_features,
                   np.error_message, np.created_at, np.updated_at,
                   es.name as sae_name
            FROM neuronpedia_pushes np
            LEFT JOIN external_saes es ON es.id = np.sae_id
            WHERE np.status IN ('queued', 'pushing', 'preparing')
            ORDER BY np.created_at DESC
        """)
    )
    rows = result.fetchall()

    return {
        "jobs": [
            {
                "push_job_id": row.id,
                "sae_id": row.sae_id,
                "sae_name": row.sae_name,
                "status": row.status,
                "progress": float(row.progress) if row.progress else 0,
                "features_pushed": row.features_pushed,
                "total_features": row.total_features,
                "error_message": row.error_message,
                "created_at": row.created_at.isoformat() if row.created_at else None,
                "updated_at": row.updated_at.isoformat() if row.updated_at else None,
                "websocket_channel": f"neuronpedia/push/{row.id}",
            }
            for row in rows
        ]
    }


@router.get("/local-status")
async def get_local_neuronpedia_status():
    """
    Check if local Neuronpedia is configured and accessible.

    Returns configuration status and connectivity information.
    """
    status = {
        "configured": bool(settings.neuronpedia_local_db_url),
        "db_url_set": bool(settings.neuronpedia_local_db_url),
        "public_url": effective().neuronpedia_local_url,
        "connected": False,
        "error": None,
    }

    if settings.neuronpedia_local_db_url:
        try:
            service = get_neuronpedia_local_push_service()
            client = await service._get_client()
            # Test connection
            async with client._pool.acquire() as conn:
                await conn.fetchval("SELECT 1")
            status["connected"] = True
        except Exception:
            # The driver's message names the host, port and user of the Neuronpedia
            # database. Log it; return a generic reason (CodeQL py/stack-trace-exposure #28).
            logger.exception("Local Neuronpedia connectivity check failed")
            status["error"] = "Cannot connect to the local Neuronpedia database; see the backend log"

    return status
