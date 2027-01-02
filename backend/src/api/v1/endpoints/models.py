"""
Model API endpoints.

This module contains all FastAPI routes for model management operations.
"""

import asyncio
import logging
from typing import Optional

from fastapi import Request, APIRouter, Depends, HTTPException, Query
from sqlalchemy.ext.asyncio import AsyncSession

logger = logging.getLogger(__name__)

from ....schemas import workbench_answers as WA  # 046 FTASKS 8.10: documented answers (decorators only)
from ....core.approval_gate import gated_responses, require_consumed_approval  # 045 FR-13: the REST approval gate
from ....core.approval_gate import EVERY_AGENT  # ENH-014 PW3a (Q-C1 (a)): gates every agent, the MCP pod included
from ....schemas import parity_answers as PA  # ENH-014 PW3a: documentation-only answers (FR-3.0.5)
from ....core.deps import get_db
from ..gpu_request import resolve_gpu_request
from ....models.model import ModelStatus, QuantizationFormat
from ....services.gpu_dispatch import gpu_delay
from ....services.artifact_dtype import describe_dtype
from ....models.activation_extraction import ActivationExtraction, ExtractionStatus
from ....schemas.model import (
    ModelPatchRequest,
    ModelUpdate,
    ModelResponse,
    ModelListResponse,
    ModelDownloadRequest,
    ModelRedownloadRequest,
    ModelRedownloadResponse,
    ActivationExtractionRequest,
    ExtractionCancelResponse,
    ExtractionRetryRequest,
    ExtractionRetryResponse,
    ExtractionDeleteRequest,
    ExtractionDeleteResponse,
)
from ....services.model_service import ModelService
from ....services.extraction_db_service import ExtractionDatabaseService
from starlette.concurrency import run_in_threadpool

from ....core.cancellation import request_cancel
from ....core.database import get_sync_db
from ..gpu_request import resolve_gpu_request
from ....services.gpu_placement import AUTO
from ....workers.model_tasks import download_and_load_model, extract_activations, delete_model_files
from ....core.hub_auth import hub_auth_for  # 045 FR-18
from ....core.celery_app import celery_app
from sqlalchemy import select, exists

router = APIRouter(prefix="/models", tags=["models"])



def _refuse_unserved_extraction_model(model) -> None:
    """422 for a Q2 row, before any extraction row exists (operator decision 2026-10-04).

    miWorkbench would load it as bitsandbytes fp4 while miServer serves it unquantized, so activations
    extracted from it — and every SAE trained on them — would describe a model nothing serves.
    The worker refuses too (`ActivationService._load_model`); this is the early answer.
    """
    from ....services.served_quantization import unserved_quantization_reason

    reason = unserved_quantization_reason(getattr(model, "quantization", None), getattr(model, "id", ""))
    if reason:
        raise HTTPException(status_code=422, detail=reason)

@router.post("/download", response_model=ModelResponse, status_code=202,
             dependencies=[require_consumed_approval("download_model")],
             responses=gated_responses(ModelResponse, status_code=202))
async def download_model(
    request: ModelDownloadRequest,
    http_request: Request,
    db: AsyncSession = Depends(get_db)
):
    """
    Download a model from HuggingFace.

    This endpoint creates a model record and queues the download.
    The actual download happens asynchronously via Celery.

    Args:
        request: Download request with repo_id, quantization, and optional access_token
        db: Database session

    Returns:
        Created model with status 'downloading'

    Raises:
        HTTPException: If model with same name already exists or validation fails
    """
    # Extract model name from repo_id
    model_name = request.repo_id.split("/")[-1]

    # Check if model with this name already exists
    existing = await ModelService.get_model_by_name(db, model_name)
    if existing:
        raise HTTPException(
            status_code=409,
            detail=f"Model '{model_name}' already exists with ID {existing.id}"
        )

    # Before the row exists: an unknown card is a 400 naming the real ones.
    gpu_request = resolve_gpu_request(request.gpu, can_split=True)

    try:
        # Initiate model download (creates DB record)
        model = await ModelService.initiate_model_download(db, request)

        # Queue download job with Celery. The GPU request travels with the task;
        # the model row has no column for it.
        task = download_and_load_model.delay(
            model_id=model.id,
            repo_id=request.repo_id,
            quantization=request.quantization.value,
            access_token=request.access_token,
            hub_auth=hub_auth_for(http_request),  # 045 FR-18: an agent's download is anonymous
            trust_remote_code=request.trust_remote_code,
            gpu_request=gpu_request,
        )

        # Persist the task id so a cancel can revoke the running download
        model.celery_task_id = task.id
        await db.commit()
        await db.refresh(model)

        return model

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail="Failed to initiate model download"
        )


@router.post("/{model_id}/redownload", response_model=ModelRedownloadResponse, status_code=202,
             dependencies=[require_consumed_approval("redownload_model", exempt_agents=EVERY_AGENT)],
             responses=gated_responses(ModelRedownloadResponse, status_code=202))
async def redownload_model(
    model_id: str,
    request: ModelRedownloadRequest,
    http_request: Request,
    db: AsyncSession = Depends(get_db)
):
    """
    Re-download a model with different quantization.

    This endpoint allows changing a model's quantization without losing references
    from trainings and tokenizations. It:
    1. Deletes existing model files from disk
    2. Updates the model record with new quantization and DOWNLOADING status
    3. Queues a new download job with the requested quantization

    Args:
        model_id: Model ID to re-download
        request: Re-download request with new quantization
        db: Database session

    Returns:
        Re-download confirmation with old/new quantization

    Raises:
        HTTPException: If model not found, not ready, or already downloading
    """
    import shutil
    from pathlib import Path

    # Get model
    model = await ModelService.get_model(db, model_id)

    if not model:
        raise HTTPException(
            status_code=404,
            detail=f"Model '{model_id}' not found"
        )

    # Check if model is in a re-downloadable state (must be READY or ERROR)
    if model.status not in [ModelStatus.READY, ModelStatus.ERROR]:
        raise HTTPException(
            status_code=400,
            detail=f"Model '{model_id}' cannot be re-downloaded (status: {model.status.value}). "
                   f"Only models with status READY or ERROR can be re-downloaded."
        )

    # Must have repo_id to re-download
    if not model.repo_id:
        raise HTTPException(
            status_code=400,
            detail=f"Model '{model_id}' cannot be re-downloaded: no repo_id stored"
        )

    # BEFORE the existing files are deleted below: an unknown card must not cost
    # the user the model they already had.
    gpu_request = resolve_gpu_request(request.gpu, can_split=True)

    old_quantization = model.quantization.value
    new_quantization = request.quantization.value

    try:
        from ....core.config import settings

        # Delete existing model files (resolve Docker-style /data/ paths for native mode)
        # MIS-E2E-071 — resolve_deletable_path refuses the trusted roots and
        # their top-level category directories, which resolve_data_path returns
        # verbatim. Requantize is reachable unauthenticated, so a crafted
        # file_path made this endpoint an arbitrary-deletion primitive.
        for attr in ("file_path", "quantized_path"):
            stored = getattr(model, attr, None)
            if not stored:
                continue
            try:
                target = settings.resolve_deletable_path(stored)
            except ValueError as e:
                logger.error(f"Refusing to delete {attr} for model {model_id}: {e}")
                raise HTTPException(
                    status_code=400,
                    detail=f"Stored {attr} is not a valid deletion target",
                )
            if target.exists():
                logger.info(f"Deleting existing model files ({attr}): {target}")
                # Off the loop: a model's weights are many GB.
                await asyncio.to_thread(shutil.rmtree, target)

        # Update model record
        from ....models.model import Model

        # Direct database update for status and quantization
        model.status = ModelStatus.DOWNLOADING
        model.quantization = request.quantization
        model.progress = 0.0
        model.error_message = None

        # Queue download job with Celery
        task = download_and_load_model.delay(
            model_id=model.id,
            repo_id=model.repo_id,
            quantization=new_quantization,
            access_token=request.access_token,
            hub_auth=hub_auth_for(http_request),  # 045 FR-18
            trust_remote_code=request.trust_remote_code,
            gpu_request=gpu_request,
        )

        # Persist the task id so a cancel can revoke the running download
        model.celery_task_id = task.id
        await db.commit()
        await db.refresh(model)

        logger.info(
            f"Initiated re-download for model {model_id}: "
            f"{old_quantization} -> {new_quantization}"
        )

        return ModelRedownloadResponse(
            model_id=model_id,
            repo_id=model.repo_id,
            old_quantization=old_quantization,
            new_quantization=new_quantization,
            status="downloading",
            message=f"Re-downloading model with {new_quantization} quantization"
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.exception(f"Failed to initiate re-download for model {model_id}")
        raise HTTPException(
            status_code=500,
            detail="Failed to initiate model re-download"
        )


@router.get("", response_model=ModelListResponse)
async def list_models(
    page: int = Query(1, ge=1, description="Page number"),
    limit: int = Query(50, ge=1, le=100, description="Items per page"),
    search: Optional[str] = Query(None, description="Search query for name"),
    architecture: Optional[str] = Query(None, description="Filter by architecture"),
    quantization: Optional[QuantizationFormat] = Query(None, description="Filter by quantization"),
    status: Optional[ModelStatus] = Query(None, description="Filter by status"),
    sort_by: str = Query("created_at", description="Sort by field"),
    order: str = Query("desc", pattern="^(asc|desc)$", description="Sort order"),
    db: AsyncSession = Depends(get_db)
):
    """
    List models with filtering, pagination, and sorting.

    Args:
        page: Page number (1-indexed)
        limit: Items per page
        search: Search query for name
        architecture: Filter by architecture type (llama, gpt2, phi, etc.)
        quantization: Filter by quantization format
        status: Filter by status
        sort_by: Column to sort by
        order: Sort order (asc or desc)
        db: Database session

    Returns:
        Paginated list of models with metadata
    """
    skip = (page - 1) * limit

    models, total = await ModelService.list_models(
        db=db,
        skip=skip,
        limit=limit,
        search=search,
        architecture=architecture,
        quantization=quantization,
        status=status,
        sort_by=sort_by,
        order=order
    )

    # Add extraction status to each model
    # Check if model has any completed activation extractions
    for model in models:
        has_completed = await db.execute(
            select(exists().where(
                ActivationExtraction.model_id == model.id,
                ActivationExtraction.status == ExtractionStatus.COMPLETED.value
            ))
        )
        # Add as dynamic attribute for Pydantic serialization
        model.has_completed_extractions = has_completed.scalar()

    total_pages = (total + limit - 1) // limit if total > 0 else 0
    has_next = page < total_pages
    has_prev = page > 1

    return ModelListResponse(
        data=models,
        pagination={
            "page": page,
            "limit": limit,
            "total": total,
            "total_pages": total_pages,
            "has_next": has_next,
            "has_prev": has_prev
        }
    )


@router.get("/local-cache/list", response_model=dict)
async def list_local_models(db: AsyncSession = Depends(get_db)):
    """
    List models downloaded through the application.

    Returns models from the database that have been successfully downloaded
    and are available for local LLM labeling.

    Returns:
        dict with 'models' list containing model names
    """
    try:
        # Query database for downloaded models
        from ....models.model import Model

        result = await db.execute(
            select(Model.name)
            .where(Model.status == ModelStatus.READY.value)
            .order_by(Model.name)
        )

        model_names = [row[0] for row in result.fetchall()]

        return {"models": model_names}

    except Exception:
        logger.exception("Error listing local models")
        return {"models": [], "error": "Failed to list local models"}


@router.get("/{model_id}", response_model=ModelResponse)
async def get_model(
    model_id: str,
    db: AsyncSession = Depends(get_db)
):
    """
    Get a model by ID.

    Args:
        model_id: Model ID (string format: m_{uuid})
        db: Database session

    Returns:
        Model details

    Raises:
        HTTPException: If model not found
    """
    model = await ModelService.get_model(db, model_id)

    if not model:
        raise HTTPException(
            status_code=404,
            detail=f"Model '{model_id}' not found"
        )

    # Add extraction status
    has_completed = await db.execute(
        select(exists().where(
            ActivationExtraction.model_id == model.id,
            ActivationExtraction.status == ExtractionStatus.COMPLETED.value
        ))
    )
    model.has_completed_extractions = has_completed.scalar()
    from ....services.jlens_identity import model_revision

    model.revision, model.revision_unrecorded = model_revision(model)

    return model


@router.get("/{model_id}/architecture",
            responses={200: {"model": WA.ModelArchitectureAnswer, "description": "The model's architecture"}})
async def get_model_architecture(
    model_id: str,
    db: AsyncSession = Depends(get_db)
):
    """
    Get detailed architecture information for a model.

    Args:
        model_id: Model ID (string format: m_{uuid})
        db: Database session

    Returns:
        Detailed architecture configuration and metadata

    Raises:
        HTTPException: If model not found or not ready
    """
    arch_info = await ModelService.get_model_architecture_info(db, model_id)

    if not arch_info:
        raise HTTPException(
            status_code=404,
            detail=f"Model '{model_id}' not found"
        )

    # Check if model is ready (architecture info only available after loading)
    model = await ModelService.get_model(db, model_id)
    if model and model.status not in (ModelStatus.READY, ModelStatus.QUANTIZING):
        raise HTTPException(
            status_code=400,
            detail=f"Model '{model_id}' is not ready yet (status: {model.status.value})"
        )

    return arch_info


@router.patch("/{model_id}", response_model=ModelResponse)
async def update_model(
    model_id: str,
    # MIS-E2E-106: the narrow request model. `ModelUpdate` keeps status,
    # progress, the discovered architecture fields and the two path columns
    # because the download and quantization workers write them.
    patch: ModelPatchRequest,
    db: AsyncSession = Depends(get_db)
):
    """
    Update a model.

    Args:
        model_id: Model ID (string format: m_{uuid})
        patch: The user-editable fields
        db: Database session

    Returns:
        Updated model

    Raises:
        HTTPException: If model not found
    """
    updates = ModelUpdate(**patch.model_dump(exclude_unset=True))
    model = await ModelService.update_model(db, model_id, updates)

    if not model:
        raise HTTPException(
            status_code=404,
            detail=f"Model '{model_id}' not found"
        )

    return model


@router.delete("/{model_id}", status_code=204)
async def delete_model(
    model_id: str,
    cascade_tokenizations: bool = Query(
        False,
        description=(
            "Also delete this model's tokenization rows. They cascade whether "
            "you ask or not, so without this the delete is REFUSED when any "
            "exist. To change quantization, use Re-download on the same model "
            "id instead — that keeps the tokenizations."
        ),
    ),
    db: AsyncSession = Depends(get_db)
):
    """
    Delete a model and queue file cleanup task.

    This endpoint deletes the model record from the database and queues
    a background task to remove associated files from disk.

    ⚠ `dataset_tokenizations.model_id` is `ON DELETE CASCADE`, so deleting a
    model silently removes its tokenization rows while their Arrow directories
    remain on disk. That cost five rows for 81 GB of data once already, with no
    database backup newer than 2025-12. The delete is therefore refused (409)
    when tokenizations exist unless `cascade_tokenizations=true`.

    Args:
        model_id: Model ID (string format: m_{uuid})
        cascade_tokenizations: opt in to deleting the tokenization rows too
        db: Database session

    Raises:
        HTTPException: 404 if model not found; 409 if it is in use by a training,
            or if tokenizations exist and the cascade was not requested
    """
    try:
        result = await ModelService.delete_model(
            db, model_id, cascade_tokenizations=cascade_tokenizations
        )
    except ValueError as e:
        # Model is referenced by a training (ON DELETE RESTRICT) → 409 Conflict
        raise HTTPException(status_code=409, detail=str(e))

    if not result:
        raise HTTPException(
            status_code=404,
            detail=f"Model '{model_id}' not found"
        )

    # Queue background file cleanup task
    try:
        delete_model_files.delay(
            model_id=result["model_id"],
            file_path=result.get("file_path"),
            quantized_path=result.get("quantized_path")
        )
        logger.info(f"Queued file cleanup for model {model_id}")
    except Exception as e:
        # Log error but don't fail the deletion
        # (database record is already deleted)
        logger.exception(f"Failed to queue file cleanup for model {model_id}")


@router.post("/{model_id}/estimate-extraction", status_code=200,
             responses={200: {"model": PA.ExtractionEstimate, "description": "The estimate"}})
async def estimate_extraction_resources(
    model_id: str,
    request: ActivationExtractionRequest,
    db: AsyncSession = Depends(get_db)
):
    """
    Estimate resource requirements for an activation extraction job.

    This endpoint calculates GPU memory, disk space, and processing time
    estimates for a proposed extraction configuration without actually
    starting the extraction.

    Args:
        model_id: Model ID (string format: m_{uuid})
        request: Extraction configuration (dataset_id, layers, hook_types, etc.)
        db: Database session

    Returns:
        Resource estimates including:
        - GPU memory required (MB/GB)
        - Disk space required (MB/GB)
        - Estimated processing time
        - Warnings if resources are excessive

    Raises:
        HTTPException: If model not found or dataset not found
    """
    from ....utils.resource_estimation import estimate_extraction_resources
    from ....services.dataset_service import DatasetService

    # Verify model exists
    model = await ModelService.get_model(db, model_id)
    if not model:
        raise HTTPException(
            status_code=404,
            detail=f"Model '{model_id}' not found"
        )

    # Get dataset info
    dataset = await DatasetService.get_dataset(db, request.dataset_id)
    if not dataset:
        raise HTTPException(
            status_code=404,
            detail=f"Dataset '{request.dataset_id}' not found"
        )

    # Get tokenization for this dataset and model to get avg_seq_length
    from ....models.dataset_tokenization import DatasetTokenization
    from sqlalchemy import select

    result = await db.execute(
        select(DatasetTokenization).where(
            DatasetTokenization.dataset_id == request.dataset_id,
            DatasetTokenization.model_id == model_id
        )
    )
    tokenization = result.scalar_one_or_none()

    # Get avg_seq_length from tokenization, or use default
    avg_seq_length = 512  # Default
    if tokenization and tokenization.avg_seq_length:
        avg_seq_length = tokenization.avg_seq_length

    # Build model config. Sized at the ROW's quantization, which is what extraction now loads
    # (`ml/native_dtype.py`: FP32 at float32, every other row 16-bit or bnb). This used to say
    # "always FP16" because the loader hardcoded float16 — true then, and an FP32 row was
    # extracted at a precision its own row did not name.
    model_config = {
        "hidden_size": model.architecture_config.get("hidden_size") if model.architecture_config else 768,
        "num_layers": model.architecture_config.get("num_hidden_layers") or model.architecture_config.get("num_layers") if model.architecture_config else 12,
        "params_count": model.params_count,
        "quantization": getattr(model.quantization, "value", model.quantization) or "FP16",
    }

    # Build extraction config
    extraction_config = {
        "layer_indices": request.layer_indices,
        "hook_types": request.hook_types,
        "batch_size": request.batch_size or 8,
        "max_samples": request.max_samples
    }

    # Build dataset config
    dataset_config = {
        "avg_sequence_length": avg_seq_length
    }

    # Calculate estimates
    estimates = estimate_extraction_resources(
        model_config=model_config,
        extraction_config=extraction_config,
        dataset_config=dataset_config
    )

    return {
        "model_id": model_id,
        "dataset_id": request.dataset_id,
        "estimates": estimates
    }


@router.post("/{model_id}/extract-activations", status_code=202,
             dependencies=[require_consumed_approval("extract_activations", exempt_agents=EVERY_AGENT)],
             responses=gated_responses(PA.ActivationExtractionQueued, status_code=202))
async def extract_model_activations(
    model_id: str,
    request: ActivationExtractionRequest,
    db: AsyncSession = Depends(get_db)
):
    """
    Extract activations from a model using a tokenized dataset.

    This endpoint queues an activation extraction job via Celery.
    The actual extraction happens asynchronously.

    Args:
        model_id: Model ID (string format: m_{uuid})
        request: Extraction configuration (dataset_id, layers, hook_types, etc.)
        db: Database session

    Returns:
        Job information with job_id for tracking

    Raises:
        HTTPException: If model not found or not ready
    """
    # Verify model exists and is ready
    model = await ModelService.get_model(db, model_id)

    if not model:
        raise HTTPException(
            status_code=404,
            detail=f"Model '{model_id}' not found"
        )

    if model.status != ModelStatus.READY:
        raise HTTPException(
            status_code=400,
            detail=f"Model '{model_id}' is not ready (status: {model.status.value})"
        )
    _refuse_unserved_extraction_model(model)

    # WHICH CARD, RESOLVED BEFORE ANYTHING EXISTS. "auto" stays "auto" and is
    # judged against live free memory when the job starts; a named card becomes
    # its UUID now, while it still means the card the user was shown. An unknown
    # card is a 400 here — outside the try below, whose handler would turn it
    # into a 500 — so no row is written and nothing is queued.
    #
    # The frontend has sent `gpu` since eb8c920f. This endpoint read `gpu_id`,
    # found none, and ran every extraction on index 0 — the 3080 Ti since the
    # second card was added.
    gpu_request = resolve_gpu_request(request.gpu, can_split=True)

    try:
        # THE ID IS AUTHORITATIVE, NOT A GUESS.
        #
        # This generated the id from `datetime.now()` and then did NOT pass it
        # to the task, which generated its own from a second `datetime.now()`.
        # The comment "same format as in extract_activations task" is the whole
        # defect: the two agree only when both calls land inside the same
        # second. Observed straddling one on 2026-09-05 — the endpoint returned
        # `..._185140` and the row was created as `..._185141`.
        #
        # Three consequences, all silent:
        #   * the client holds an id that does not exist
        #   * the "starting" WebSocket event is emitted on a channel nothing
        #     will ever publish to, so the UI never sees the job begin
        #   * CANCEL KEYS ON THIS ID, so an operator cancelling with the id
        #     they were handed gets a 404 and the extraction runs on — the
        #     exact shape of failure the cancellation work exists to remove
        #
        # The task already takes `extraction_id` and only invents one when it
        # is None (it is passed on retries), so handing it over is the whole
        # fix.
        import datetime
        extraction_id = f"ext_{model_id}_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}"

        # THE ROW FIRST, THEN THE TASK.
        #
        # Handing the id over (above) met a guard added two weeks earlier: the
        # task refuses any id that has no row, on the stated assumption that
        # "the row is created by the API before dispatch". Nothing created it.
        # From 2026-09-05 every extraction started here returned 202 and was
        # refused within a second — and since the refusal had no row to mark
        # failed either, the UI showed nothing at all.
        with get_sync_db() as sync_db:
            task = ExtractionDatabaseService.create_row_then_dispatch(
                sync_db,
                dispatch=lambda: gpu_delay(extract_activations)(
                    model_id=model_id,
                    dataset_id=request.dataset_id,
                    layer_indices=request.layer_indices,
                    hook_types=request.hook_types,
                    max_samples=request.max_samples,
                    batch_size=request.batch_size or 8,
                    micro_batch_size=request.micro_batch_size,
                    # Without these the old 512 cap is removed with NO replacement
                    # control: an 8192 tokenization runs at micro-batch 1 with no
                    # way to intervene.
                    max_seq_length=request.max_seq_length,
                    micro_batch_token_budget=request.micro_batch_token_budget,
                    gpu_request=gpu_request,
                    extraction_id=extraction_id,
                ),
                extraction_id=extraction_id,
                model_id=model_id,
                dataset_id=request.dataset_id,
                layer_indices=request.layer_indices,
                hook_types=request.hook_types,
                max_samples=request.max_samples,
                batch_size=request.batch_size or 8,
                micro_batch_size=request.micro_batch_size,
                gpu_request=gpu_request,
            )

        # Emit immediate progress update to show job has started
        from ....workers.websocket_emitter import emit_extraction_progress
        emit_extraction_progress(
            model_id=model_id,
            extraction_id=extraction_id,
            progress=0,
            status="starting",
            message="Extraction job queued, waiting for worker..."
        )

        return {
            "job_id": task.id,
            "model_id": model_id,
            "dataset_id": request.dataset_id,
            "extraction_id": extraction_id,
            "status": "queued",
            "message": "Activation extraction job queued successfully"
        }

    except Exception as e:
        from sqlalchemy.exc import IntegrityError

        if isinstance(e, IntegrityError):
            # The id is second-granular, so two starts for one model inside the
            # same second name the same row. The second is refused rather than
            # silently sharing the first one's id.
            raise HTTPException(
                status_code=409,
                detail=(
                    f"An extraction for model '{model_id}' was started in the same "
                    f"second. Start it again."
                ),
            )
        logger.exception("Failed to queue extraction job")
        raise HTTPException(
            status_code=500,
            detail="Failed to queue extraction job"
        )


@router.delete("/{model_id}/cancel", status_code=200,
               responses={200: {"model": WA.ModelDownloadCancelled, "description": "The download, cancelled"}})
async def cancel_model_download(
    model_id: str,
    http_request: Request,
    db: AsyncSession = Depends(get_db)
):
    """
    Cancel an in-progress model download.

    This endpoint cancels the download task, cleans up partial files,
    and updates the model status to ERROR with "Cancelled by user".

    Args:
        model_id: Model ID (string format: m_{uuid})
        db: Database session

    Returns:
        Cancellation status

    Raises:
        HTTPException: If model not found or not in cancellable state
    """
    from ....services.probe_dataset_lifecycle import cancel_reason_of as lifecycle_cancel_reason
    from ....workers.model_tasks import cancel_download

    # Verify model exists
    model = await ModelService.get_model(db, model_id)

    if not model:
        raise HTTPException(
            status_code=404,
            detail=f"Model '{model_id}' not found"
        )

    # Check if model is in a cancellable state
    if model.status not in [ModelStatus.DOWNLOADING, ModelStatus.LOADING, ModelStatus.QUANTIZING]:
        raise HTTPException(
            status_code=400,
            detail=f"Model '{model_id}' cannot be cancelled (status: {model.status.value})"
        )

    try:
        # Call cancel_download task (runs synchronously for immediate response).
        # Pass the stored Celery task id so the running download is actually
        # revoked (not just cleaned up after it finishes).
        result = cancel_download(
            model_id=model_id, task_id=model.celery_task_id,
            reason=lifecycle_cancel_reason(http_request, "Cancelled by user"),
        )

        if "error" in result:
            raise HTTPException(
                status_code=500,
                detail=result["error"]
            )

        return {
            "model_id": model_id,
            "status": "cancelled",
            "message": "Download cancelled successfully"
        }

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail="Failed to cancel download"
        )


@router.get("/{model_id}/extractions/active")
async def get_active_extraction(
    model_id: str,
    db: AsyncSession = Depends(get_db)
):
    """
    Get the currently active extraction for a model.

    This endpoint returns the active extraction (if any) with its current progress,
    allowing the frontend to restore extraction state after page refresh.

    Args:
        model_id: Model ID (string format: m_{uuid})
        db: Database session

    Returns:
        Active extraction details with progress, or 404 if no active extraction

    Raises:
        HTTPException: If model not found or no active extraction
    """
    # Verify model exists
    model = await ModelService.get_model(db, model_id)
    if not model:
        raise HTTPException(
            status_code=404,
            detail=f"Model '{model_id}' not found"
        )

    # Query database for active extraction
    with get_sync_db() as sync_db:
        active_extraction = ExtractionDatabaseService.get_active_extraction_for_model(
            sync_db, model_id
        )

    if not active_extraction:
        # Return null instead of 404 to avoid console spam
        # The frontend expects this when no extraction is active
        return {"data": None}

    # Return extraction details
    return {
        "data": {
            "extraction_id": active_extraction.id,
            "model_id": active_extraction.model_id,
            "dataset_id": active_extraction.dataset_id,
            "celery_task_id": active_extraction.celery_task_id,
            "status": active_extraction.status.value,
            # Which step of an EXTRACTING job is running: extracting, merging
            # or statistics. Without it a reload shows "Extracting N/N" for
            # the whole merge and statistics.
            "phase": active_extraction.phase,
            "progress": active_extraction.progress,
            "samples_processed": active_extraction.samples_processed,
            "max_samples": active_extraction.max_samples,
            "layer_indices": active_extraction.layer_indices,
            "hook_types": active_extraction.hook_types,
            "batch_size": active_extraction.batch_size,
            "gpu_request": active_extraction.gpu_request,
            "gpu_uuid": active_extraction.gpu_uuid,
            "created_at": active_extraction.created_at.isoformat(),
            "updated_at": active_extraction.updated_at.isoformat(),
            "error_message": active_extraction.error_message
        }
    }


@router.get("/{model_id}/extractions")
async def list_model_extractions(
    model_id: str,
    db: AsyncSession = Depends(get_db)
):
    """
    List all activation extractions for a model.

    This endpoint returns all extractions (completed and in-progress) with their
    metadata and statistics, combining database records with filesystem data.

    Args:
        model_id: Model ID (string format: m_{uuid})
        db: Database session

    Returns:
        List of extraction records with statistics

    Raises:
        HTTPException: If model not found
    """
    from ....services.activation_service import ActivationService

    # Verify model exists
    model = await ModelService.get_model(db, model_id)
    if not model:
        raise HTTPException(
            status_code=404,
            detail=f"Model '{model_id}' not found"
        )

    # Get database records for all extractions (including in-progress)
    with get_sync_db() as sync_db:
        db_extractions = ExtractionDatabaseService.list_extractions_for_model(
            sync_db, model_id, limit=50
        )

    # Get filesystem-based extractions (completed extractions with metadata.json)
    activation_service = ActivationService()
    fs_extractions = activation_service.list_extractions()

    # Filter filesystem extractions for this model
    fs_extractions = [
        ext for ext in fs_extractions
        if ext.get("model_id") == model_id
    ]

    # Create a merged list:
    # - Database records provide authoritative status and progress
    # - Filesystem records provide full statistics and metadata
    extraction_map = {}

    # First, add all database records
    for db_ext in db_extractions:
        extraction_map[db_ext.id] = {
            "extraction_id": db_ext.id,
            "model_id": db_ext.model_id,
            "dataset_id": db_ext.dataset_id,
            "status": db_ext.status.value,
            "phase": db_ext.phase,
            "progress": db_ext.progress,
            "samples_processed": db_ext.samples_processed,
            "max_samples": db_ext.max_samples,
            "batch_size": db_ext.batch_size,
            "gpu_request": db_ext.gpu_request,
            "gpu_uuid": db_ext.gpu_uuid,
            "layer_indices": db_ext.layer_indices,
            "hook_types": db_ext.hook_types,
            "created_at": db_ext.created_at.isoformat(),
            "completed_at": db_ext.completed_at.isoformat() if db_ext.completed_at else None,
            "error_message": db_ext.error_message,
            "statistics": db_ext.statistics if db_ext.statistics else {},
            "saved_files": db_ext.saved_files if db_ext.saved_files else [],
            # The precision the model ran at: recorded, or labelled as inferred — never written.
            "model_dtype": describe_dtype(db_ext.model_dtype, "extraction", db_ext.created_at),
        }

    # Then, merge in filesystem data (for completed extractions)
    for fs_ext in fs_extractions:
        ext_id = fs_ext.get("extraction_id")
        if ext_id in extraction_map:
            # Update with full statistics and metadata from filesystem
            extraction_map[ext_id].update({
                "num_samples_processed": fs_ext.get("num_samples_processed"),
                "statistics": fs_ext.get("statistics", {}),
                "saved_files": fs_ext.get("saved_files", []),
                "dataset_path": fs_ext.get("dataset_path"),
                "architecture": fs_ext.get("architecture"),
                "quantization": fs_ext.get("quantization")
            })
        else:
            # Filesystem-only extraction (old extraction without database record)
            # Resolve dataset_id from dataset_path by matching against known datasets
            resolved_dataset_id = None
            fs_dataset_path = fs_ext.get("dataset_path", "")
            if fs_dataset_path:
                with get_sync_db() as sync_db:
                    from sqlalchemy import text
                    ds_rows = sync_db.execute(
                        text("SELECT id, raw_path FROM datasets WHERE raw_path IS NOT NULL")
                    ).fetchall()
                    for ds_row in ds_rows:
                        if fs_dataset_path.startswith(ds_row[1]):
                            resolved_dataset_id = ds_row[0]
                            break

            extraction_map[ext_id] = {
                "extraction_id": ext_id,
                "model_id": model_id,
                "dataset_id": resolved_dataset_id,
                "status": "completed",  # Must be completed if metadata.json exists
                "phase": None,
                "progress": 100.0,
                "created_at": fs_ext.get("created_at"),
                "num_samples_processed": fs_ext.get("num_samples_processed"),
                "layer_indices": fs_ext.get("layer_indices", []),
                "hook_types": fs_ext.get("hook_types", []),
                "max_samples": fs_ext.get("max_samples"),
                "statistics": fs_ext.get("statistics", {}),
                "saved_files": fs_ext.get("saved_files", []),
                "dataset_path": fs_ext.get("dataset_path"),
                "architecture": fs_ext.get("architecture"),
                "quantization": fs_ext.get("quantization"),
                "model_dtype": describe_dtype(
                    fs_ext.get("model_dtype"), "extraction", fs_ext.get("created_at")
                ),
            }

    # Convert to list and sort by created_at descending (newest first)
    extractions = list(extraction_map.values())
    extractions.sort(
        key=lambda x: x.get("created_at", ""),
        reverse=True
    )

    # Check deletion eligibility for each extraction
    # Query trainings table to find which extractions are in use
    with get_sync_db() as sync_db:
        from ....models.training import Training

        # Get all extraction IDs
        extraction_ids = [ext["extraction_id"] for ext in extractions]

        # Query trainings that reference these extractions
        trainings_using_extractions = sync_db.query(
            Training.extraction_id,
            Training.id,
            Training.status
        ).filter(
            Training.extraction_id.in_(extraction_ids)
        ).all()

        # Build a map: extraction_id -> list of training info
        extraction_usage_map = {}
        for training in trainings_using_extractions:
            if training.extraction_id not in extraction_usage_map:
                extraction_usage_map[training.extraction_id] = []
            extraction_usage_map[training.extraction_id].append({
                "training_id": training.id,
                "status": training.status
            })

        # Add deletion eligibility to each extraction
        for extraction in extractions:
            ext_id = extraction["extraction_id"]
            used_by_trainings = extraction_usage_map.get(ext_id, [])
            extraction["can_delete"] = len(used_by_trainings) == 0
            extraction["used_by_trainings"] = used_by_trainings

    return {
        "model_id": model_id,
        "model_name": model.name,
        "extractions": extractions,
        "count": len(extractions)
    }


@router.post("/{model_id}/extractions/{extraction_id}/cancel", response_model=ExtractionCancelResponse)
async def cancel_extraction(
    model_id: str,
    extraction_id: str,
    db: AsyncSession = Depends(get_db)
):
    """
    Cancel an in-progress activation extraction.

    This endpoint cancels the extraction Celery task, updates the database
    record to CANCELLED status, and emits a WebSocket event.

    Args:
        model_id: Model ID (string format: m_{uuid})
        extraction_id: Extraction ID (string format: ext_m_{uuid}_{timestamp})
        db: Database session

    Returns:
        Cancellation confirmation with extraction_id and status

    Raises:
        HTTPException: If model or extraction not found, or extraction not cancellable
    """
    # Verify model exists
    model = await ModelService.get_model(db, model_id)
    if not model:
        raise HTTPException(
            status_code=404,
            detail=f"Model '{model_id}' not found"
        )

    # Get extraction from database
    with get_sync_db() as sync_db:
        extraction = sync_db.query(ActivationExtraction).filter(
            ActivationExtraction.id == extraction_id,
            ActivationExtraction.model_id == model_id
        ).first()

        if not extraction:
            raise HTTPException(
                status_code=404,
                detail=f"Extraction '{extraction_id}' not found for model '{model_id}'"
            )

        # Check if extraction is in a cancellable state
        if extraction.status not in [
            ExtractionStatus.QUEUED,
            ExtractionStatus.LOADING,
            ExtractionStatus.EXTRACTING,
            ExtractionStatus.SAVING
        ]:
            raise HTTPException(
                status_code=400,
                detail=f"Extraction '{extraction_id}' cannot be cancelled (status: {extraction.status.value})"
            )

        # ASK THE TASK TO STOP; DO NOT PRETEND TO STOP IT.
        #
        # This endpoint used to `revoke(terminate=True, signal='SIGTERM')` and
        # then report success. The extraction worker is `--pool=solo -c 1`
        # (CUDA and fork do not mix), and `terminate` signals a POOL CHILD —
        # solo has none. A solo worker executing a task is not reading the
        # control queue either, so the revoke was never even delivered. It
        # returned cleanly, the row said CANCELLED, a "cancelled" WebSocket
        # event went out, and the GPU kept running for hours. That was the
        # worst lie in the system.
        #
        # `request_cancel` writes the flag the task polls, and issues a plain
        # `revoke()` (no terminate) centrally for the one case it genuinely
        # handles: a task that has not started never will.
        # OFF-THREAD. `request_cancel` is synchronous — a query, a commit and a
        # `celery_app.control.revoke()` broadcast — and this is an async route,
        # so calling it inline blocks the event loop for every other request.
        # Every other new cancel route uses run_in_threadpool; these two were
        # the inconsistency.
        outcome = await run_in_threadpool(
            request_cancel,
            "activation_extraction",
            extraction_id,
            reason="Extraction cancelled by user",
            celery_task_id=extraction.celery_task_id,
            db=sync_db,
        )

        # Capture progress before the session closes (avoid detached-instance access)
        extraction_progress = extraction.progress

        logger.info(
            "Cancellation requested for extraction %s (model %s): %s",
            extraction_id, model_id, outcome.detail,
        )

    # Emit WebSocket event
    try:
        from ....workers.websocket_emitter import emit_extraction_progress
        emit_extraction_progress(
            model_id=model_id,
            extraction_id=extraction_id,
            progress=extraction_progress,
            status="cancelled",
            # The row IS cancelled — that part was always true. What was false
            # was the implication that the GPU had stopped. Say which.
            message=outcome.detail,
        )
    except Exception as e:
        logger.exception("Failed to emit cancellation event")
        # Don't fail the request - the request itself was recorded

    return ExtractionCancelResponse(
        extraction_id=extraction_id,
        status="cancelled",
        message=outcome.detail,
    )


@router.post("/{model_id}/extractions/{extraction_id}/retry", response_model=ExtractionRetryResponse,
             dependencies=[require_consumed_approval("retry_extraction", exempt_agents=EVERY_AGENT)],
             responses=gated_responses(ExtractionRetryResponse))
async def retry_extraction(
    model_id: str,
    extraction_id: str,
    request: ExtractionRetryRequest,
    db: AsyncSession = Depends(get_db)
):
    """
    Retry a failed or cancelled extraction with optional parameter overrides.

    This endpoint creates a new extraction job based on the parameters of an
    existing extraction, with optional overrides for batch_size and max_samples.

    Args:
        model_id: Model ID (string format: m_{uuid})
        extraction_id: Original extraction ID (string format: ext_m_{uuid}_{timestamp})
        request: Optional parameter overrides (batch_size, max_samples)
        db: Database session

    Returns:
        Retry confirmation with new extraction_id and job_id

    Raises:
        HTTPException: If model or extraction not found, or model not ready
    """
    # Verify model exists and is ready
    model = await ModelService.get_model(db, model_id)
    if not model:
        raise HTTPException(
            status_code=404,
            detail=f"Model '{model_id}' not found"
        )

    if model.status != ModelStatus.READY:
        raise HTTPException(
            status_code=400,
            detail=f"Model '{model_id}' is not ready (status: {model.status.value})"
        )
    _refuse_unserved_extraction_model(model)

    # Get original extraction from database
    with get_sync_db() as sync_db:
        from ....models.activation_extraction import ActivationExtraction
        original_extraction = sync_db.query(ActivationExtraction).filter(
            ActivationExtraction.id == extraction_id,
            ActivationExtraction.model_id == model_id
        ).first()

        if not original_extraction:
            raise HTTPException(
                status_code=404,
                detail=f"Extraction '{extraction_id}' not found for model '{model_id}'"
            )

    # Copy parameters from original extraction, applying overrides
    batch_size = request.batch_size if request.batch_size is not None else original_extraction.batch_size
    micro_batch_size = request.micro_batch_size if request.micro_batch_size is not None else original_extraction.micro_batch_size
    max_samples = request.max_samples if request.max_samples is not None else original_extraction.max_samples

    # THE RETRY RUNS WHERE THE ORIGINAL ASKED TO RUN. This read the legacy
    # `gpu_id` index, which names a different card once another is added. The
    # stored request is re-resolved rather than copied so a named card that has
    # since left the node is a 400 now, not a failure in the worker later — and
    # outside the try below, whose handler would make it a 500. A NULL request
    # on a row from before requests were recorded means auto.
    gpu_request = resolve_gpu_request(original_extraction.gpu_request or AUTO, can_split=True)

    try:
        # Generate new extraction ID
        import datetime
        new_extraction_id = f"ext_{model_id}_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}"

        # Row first, then the task — the task refuses an id with no row. See
        # ExtractionDatabaseService.create_row_then_dispatch.
        with get_sync_db() as sync_db:
            task = ExtractionDatabaseService.create_row_then_dispatch(
                sync_db,
                dispatch=lambda: gpu_delay(extract_activations)(
                    model_id=model_id,
                    dataset_id=original_extraction.dataset_id,
                    layer_indices=original_extraction.layer_indices,
                    hook_types=original_extraction.hook_types,
                    max_samples=max_samples,
                    batch_size=batch_size,
                    micro_batch_size=micro_batch_size,
                    max_seq_length=getattr(request, "max_seq_length", None),
                    micro_batch_token_budget=getattr(request, "micro_batch_token_budget", None),
                    # The id was generated, logged, returned to the caller, and
                    # used for the WebSocket channel — and never passed, so the
                    # worker minted its own. The client then watched a channel
                    # nothing published to, and the response named a row that
                    # does not exist.
                    extraction_id=new_extraction_id,
                    gpu_request=gpu_request,
                ),
                extraction_id=new_extraction_id,
                model_id=model_id,
                dataset_id=original_extraction.dataset_id,
                layer_indices=original_extraction.layer_indices,
                hook_types=original_extraction.hook_types,
                max_samples=max_samples,
                batch_size=batch_size,
                micro_batch_size=micro_batch_size,
                gpu_request=gpu_request,
                original_extraction_id=extraction_id,
            )

        logger.info(
            f"Queued retry extraction {new_extraction_id} for model {model_id} "
            f"(original: {extraction_id}, batch_size: {batch_size}, max_samples: {max_samples})"
        )

        # Emit immediate progress update to show job has started
        from ....workers.websocket_emitter import emit_extraction_progress
        emit_extraction_progress(
            model_id=model_id,
            extraction_id=new_extraction_id,
            progress=0,
            status="starting",
            message=f"Retry extraction queued (retry of {extraction_id})"
        )

        return ExtractionRetryResponse(
            original_extraction_id=extraction_id,
            new_extraction_id=new_extraction_id,
            job_id=task.id,
            status="queued",
            message="Extraction retry queued successfully"
        )

    except Exception as e:
        logger.exception("Failed to queue retry extraction")
        raise HTTPException(
            status_code=500,
            detail="Failed to queue extraction retry"
        )


@router.delete("/{model_id}/extractions", response_model=ExtractionDeleteResponse,
               dependencies=[require_consumed_approval("delete_activation_extractions", exempt_agents=EVERY_AGENT)],
               responses=gated_responses(ExtractionDeleteResponse))
async def delete_extractions(
    model_id: str,
    request: ExtractionDeleteRequest,
    db: AsyncSession = Depends(get_db)
):
    """
    Delete multiple activation extractions for a model.

    This endpoint deletes extraction records from the database and removes
    the associated files from the filesystem. It performs batch deletion
    and reports success/failure for each extraction.

    Args:
        model_id: Model ID (string format: m_{uuid})
        request: List of extraction IDs to delete
        db: Database session

    Returns:
        Deletion summary with counts of successful and failed deletions

    Raises:
        HTTPException: If model not found
    """
    from ....services.activation_service import ActivationService
    from ....models.activation_extraction import ActivationExtraction

    # Verify model exists
    model = await ModelService.get_model(db, model_id)
    if not model:
        raise HTTPException(
            status_code=404,
            detail=f"Model '{model_id}' not found"
        )

    activation_service = ActivationService()
    deleted_ids = []
    failed_ids = []
    errors = {}

    # Process each extraction ID
    for extraction_id in request.extraction_ids:
        try:
            # Delete from database
            with get_sync_db() as sync_db:
                extraction = sync_db.query(ActivationExtraction).filter(
                    ActivationExtraction.id == extraction_id,
                    ActivationExtraction.model_id == model_id
                ).first()

                if not extraction:
                    # SCOPE THE FILESYSTEM DELETE TO A ROW WE ACTUALLY OWN
                    # (MIS-E2E-070). The rmtree used to sit OUTSIDE this guard,
                    # so an id belonging to no extraction — or to a different
                    # model — still reached the filesystem with the raw request
                    # string, and `deleted_ids.append` ran regardless, so the
                    # endpoint reported success.
                    logger.warning(
                        "extraction %s does not belong to model %s (or does not "
                        "exist) — not deleting anything for it",
                        extraction_id, model_id,
                    )
                    failed_ids.append(extraction_id)
                    errors[extraction_id] = "not found for this model"
                    continue

                # A LIVE EXTRACTION IS TOLD TO STOP BEFORE ITS ROW GOES.
                #
                # Deleting used to remove the row and the files and tell the
                # worker nothing: on 2026-09-12 it computed statistics for 20
                # more minutes over 390 GB of unlinked files (not freed until
                # the process exited), and every queued job waited behind it.
                # The worker's checker treats the vanished row as a cancel
                # (missing_row="cancelled"); this call additionally revokes a
                # task that has not started yet, so it never runs at all.
                if extraction.status in (
                    ExtractionStatus.QUEUED,
                    ExtractionStatus.LOADING,
                    ExtractionStatus.EXTRACTING,
                    ExtractionStatus.SAVING,
                ):
                    outcome = request_cancel(
                        "activation_extraction",
                        extraction_id,
                        reason="Extraction deleted by user",
                        celery_task_id=extraction.celery_task_id,
                        db=sync_db,
                    )
                    logger.info(
                        "Extraction %s was live (%s) when deleted: %s",
                        extraction_id, extraction.status.value, outcome.detail,
                    )

                sync_db.delete(extraction)
                sync_db.commit()
                logger.info(f"Deleted extraction record from database: {extraction_id}")

            # Filesystem delete, only for an id that resolved to a real row.
            try:
                activation_service.delete_extraction(extraction_id)
                logger.info(f"Deleted extraction files from filesystem: {extraction_id}")
            except Exception as fs_error:
                # The DB row is already gone, so this is not fatal to the
                # request — but it IS reported now rather than only logged.
                logger.warning(f"Failed to delete extraction files for {extraction_id}: {fs_error}")
                errors[extraction_id] = f"row deleted, files not: {fs_error}"

            deleted_ids.append(extraction_id)

        except Exception as e:
            logger.exception(f"Failed to delete extraction {extraction_id}")
            failed_ids.append(extraction_id)
            errors[extraction_id] = str(e)

    deleted_count = len(deleted_ids)
    failed_count = len(failed_ids)

    # Generate message
    if failed_count == 0:
        message = f"Successfully deleted {deleted_count} extraction(s)"
    elif deleted_count == 0:
        message = f"Failed to delete all {failed_count} extraction(s)"
    else:
        message = f"Deleted {deleted_count} extraction(s), failed {failed_count}"

    logger.info(
        f"Batch deletion for model {model_id}: "
        f"deleted={deleted_count}, failed={failed_count}"
    )

    return ExtractionDeleteResponse(
        model_id=model_id,
        deleted_count=deleted_count,
        failed_count=failed_count,
        deleted_ids=deleted_ids,
        failed_ids=failed_ids,
        errors=errors,
        message=message
    )


@router.get("/tasks/{task_id}")
async def get_task_status(task_id: str):
    """
    Get Celery task status by task ID.

    This endpoint provides direct access to Celery task state for debugging.
    In most cases, clients should use GET /models/{model_id} instead,
    which provides model status with progress and error information.

    Args:
        task_id: Celery task ID (returned from POST /models/download)

    Returns:
        Task status information including state, result, and metadata
    """
    from celery.result import AsyncResult

    task_result = AsyncResult(task_id, app=celery_app)

    from ....workers.task_heartbeat import (
        STALE_AFTER_SECONDS,
        looks_orphaned,
        seconds_since_beat,
    )

    state = task_result.state
    info = task_result.info

    # A TASK WHOSE WORKER DIED USED TO READ AS PROGRESS FOREVER.
    #
    # Celery keeps whatever the task last reported, and nothing writes a
    # terminal state when a worker vanishes — a pod roll, an OOM kill, a node
    # drain. A band report killed by a deploy kept reading as "profiling" for
    # forty minutes and three status checks called it healthy.
    #
    # Reported as ORPHANED rather than FAILURE: the task may well have done
    # real work before it died, and claiming it failed asserts something this
    # check did not observe. What it observed is that the task stopped saying
    # anything.
    orphaned = looks_orphaned(state, info)
    if orphaned:
        state = "ORPHANED"

    response = {
        "task_id": task_id,
        "state": state,
        "ready": task_result.ready() or orphaned,
        "successful": task_result.successful() if task_result.ready() else None,
        "failed": task_result.failed() if task_result.ready() else None,
        "seconds_since_heartbeat": seconds_since_beat(info),
    }
    if orphaned:
        response["error"] = (
            f"the worker running this task stopped reporting more than "
            f"{STALE_AFTER_SECONDS // 60} minutes ago and is presumed gone "
            "(a deploy, an eviction or a crash). Any work it completed was not "
            "saved. Re-run it."
        )

    # Add result if task is ready
    if task_result.ready():
        if task_result.successful():
            response["result"] = task_result.result
        elif task_result.failed():
            response["error"] = str(task_result.info)

    # Add task info if available
    if task_result.info:
        response["info"] = task_result.info

    return response
