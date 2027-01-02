"""
Enhanced per-feature labeling endpoints.

POST /features/{feature_id}/label/enhanced   — start a two-pass labeling job
GET  /features/{feature_id}/label/enhanced/latest — get the most recent job for this feature
"""

import logging
from datetime import datetime, timezone

from typing import List, Optional

from fastapi import APIRouter, Request, Depends, HTTPException, status
from pydantic import BaseModel, Field
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select

from src.core.deps import get_db
from src.models.feature import Feature
from src.models.enhanced_labeling_job import EnhancedLabelingJob, EnhancedLabelingStatus
from src.schemas.enhanced_labeling import EnhancedLabelingJobResponse
from src.services.app_setting_service import AppSettingService
from ....core.approval_gate import gated_responses, require_consumed_approval  # 045 FR-13: the REST approval gate
from ....core.approval_gate import EVERY_AGENT  # ENH-014 PW3a (Q-C1 (a)): gates every agent, the MCP pod included
from ....schemas import parity_answers as PA  # ENH-014 PW3a: documentation-only answers (FR-3.0.5)

logger = logging.getLogger(__name__)

router = APIRouter()

_METHOD_SETTING_KEY = "enhanced_labeling_method"  # "openai" | "openai_compatible"
_ENDPOINT_SETTING_KEY = "openai_compatible_endpoint"
_MODEL_SETTING_KEY = "openai_compatible_model"
_OPENAI_MODEL_SETTING_KEY = "enhanced_labeling_openai_model"
# 045 FR-19: the key is read only through `services/provider_keys` (no setting-key constant here).
_WORKERS_SETTING_KEY = "enhanced_labeling_max_workers"
_EXAMPLES_TOTAL = 20  # fixed for now; could become a setting later
_OPENAI_ENDPOINT = "https://api.openai.com/v1"


@router.post(
    "/features/{feature_id}/label/enhanced",
    response_model=EnhancedLabelingJobResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Start an enhanced two-pass labeling job for a single feature",
    tags=["enhanced-labeling"],
    dependencies=[require_consumed_approval("run_enhanced_labeling")],
    responses=gated_responses(EnhancedLabelingJobResponse, status_code=status.HTTP_201_CREATED),
)
async def start_enhanced_labeling(
    feature_id: str,
    db: AsyncSession = Depends(get_db),
) -> EnhancedLabelingJobResponse:
    """
    Queue a two-pass enhanced labeling job for the given feature.

    Uses the openai_compatible_endpoint and openai_compatible_model settings
    already configured in the Settings panel. Returns immediately with the
    new job record; subscribe to the WebSocket channel
    `enhanced_labeling/{job_id}` for live progress.

    If a job is already queued or running for this feature, returns it
    (HTTP 200) rather than creating a duplicate.
    """
    # Verify feature exists and lock its row for the duration of this transaction.
    # The row lock serialises concurrent start requests for the same feature so
    # two rapid clicks can't both pass the duplicate-active check and create two
    # jobs (the check + insert below is otherwise a race).
    result = await db.execute(
        select(Feature).where(Feature.id == feature_id).with_for_update()
    )
    feature = result.scalar_one_or_none()
    if not feature:
        raise HTTPException(status_code=404, detail=f"Feature {feature_id} not found")

    # Check for an already-active job (now serialised by the feature-row lock)
    active_result = await db.execute(
        select(EnhancedLabelingJob)
        .where(
            EnhancedLabelingJob.feature_id == feature_id,
            EnhancedLabelingJob.status.in_(
                [EnhancedLabelingStatus.QUEUED.value, EnhancedLabelingStatus.RUNNING.value]
            ),
        )
        .order_by(EnhancedLabelingJob.created_at.desc())
        .limit(1)
    )
    existing = active_result.scalar_one_or_none()
    if existing:
        return EnhancedLabelingJobResponse.model_validate(existing)

    cfg = await _resolve_labeling_config(db)
    job = await _queue_job(db, feature, cfg)
    logger.info("Queued enhanced labeling job %s for feature %s", job.id, feature_id)
    return EnhancedLabelingJobResponse.model_validate(job)


@router.get(
    "/features/{feature_id}/label/enhanced/latest",
    response_model=EnhancedLabelingJobResponse | None,
    summary="Get the most recent enhanced labeling job for a feature",
    tags=["enhanced-labeling"],
)
async def get_latest_enhanced_labeling_job(
    feature_id: str,
    db: AsyncSession = Depends(get_db),
) -> EnhancedLabelingJobResponse | None:
    """
    Return the most recently created enhanced labeling job for this feature,
    or null if none exists. Used by the modal on open to restore in-progress state.
    """
    result = await db.execute(
        select(EnhancedLabelingJob)
        .where(EnhancedLabelingJob.feature_id == feature_id)
        .order_by(EnhancedLabelingJob.created_at.desc())
        .limit(1)
    )
    job = result.scalar_one_or_none()
    if not job:
        return None
    return EnhancedLabelingJobResponse.model_validate(job)


@router.post(
    "/enhanced-labeling/{job_id}/cancel",
    summary="Stop a running enhanced labeling job",
    tags=["enhanced-labeling"],
    responses={200: {"model": PA.EnhancedLabelingCancelled, "description": "The job, cancelled"}},  # ENH-014 PW3a
)
async def cancel_enhanced_labeling(
    job_id: str,
    http_request: Request,
    db: AsyncSession = Depends(get_db),
):
    """Stop a two-pass enhanced labeling job at its next example.

    STARTABLE AND NOT STOPPABLE UNTIL NOW. Pass 1 fans out one LLM call per
    example and pass 2 synthesises them; on a slow endpoint that is minutes of
    billed calls with no way to reach it. The worker is `--pool=solo -c 1`, so
    the job also blocked every other queue for its whole duration.
    """
    from starlette.concurrency import run_in_threadpool
    from sqlalchemy import select

    from ....core.cancellation import request_cancel
    from ....models.enhanced_labeling_job import EnhancedLabelingJob
    from ....services.probe_dataset_lifecycle import cancel_reason_of

    reason = cancel_reason_of(http_request)
    result = await db.execute(
        select(EnhancedLabelingJob).where(EnhancedLabelingJob.id == job_id)
    )
    job = result.scalar_one_or_none()
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found")

    outcome = await run_in_threadpool(
        request_cancel, "enhanced_labeling", job_id,
        reason=reason, celery_task_id=job.celery_task_id,
    )
    if not outcome.requested:
        raise HTTPException(status_code=409, detail=outcome.detail)
    return {"id": job_id, "status": "cancelled", "message": outcome.detail}


#: Most features one batch request may queue. Each is a two-pass job of ~21 LLM calls;
#: 200 is a long afternoon on a local endpoint, and a whole extraction is many batches.
MAX_BATCH_FEATURES = 200


class EnhancedLabelingBatchRequest(BaseModel):
    """Exactly one of `feature_ids` or `starred_only`."""

    feature_ids: Optional[List[str]] = Field(None, max_length=MAX_BATCH_FEATURES)
    #: Every feature in this extraction starred BY HAND (yellow) — not one already in
    #: flight (purple) or done (aqua), which the star colours exist to protect.
    starred_only: bool = False


class EnhancedLabelingBatchResponse(BaseModel):
    extraction_id: str
    queued: List[str] = []
    already_active: List[str] = []
    skipped: List[dict] = []
    considered: int = 0


@router.post(
    "/extractions/{extraction_id}/label/enhanced/batch",
    response_model=EnhancedLabelingBatchResponse,
    summary="Queue enhanced labeling for a subset of one extraction's features",
    tags=["enhanced-labeling"],
    dependencies=[require_consumed_approval("run_enhanced_labeling_batch", exempt_agents=EVERY_AGENT)],
    responses=gated_responses(EnhancedLabelingBatchResponse),  # ENH-014 PW3a: covered now
)
async def start_enhanced_labeling_batch(
    extraction_id: str,
    body: EnhancedLabelingBatchRequest,
    db: AsyncSession = Depends(get_db),
) -> EnhancedLabelingBatchResponse:
    """Batch enhanced labeling (004 Future: "run enhanced labeling across a filtered
    subset of features"). Bounded at MAX_BATCH_FEATURES. A feature already in flight is
    reported in `already_active`, never queued twice; a feature that is not in this
    extraction is reported in `skipped`, never silently dropped.
    """
    if bool(body.feature_ids) == bool(body.starred_only):
        raise HTTPException(
            status_code=422,
            detail="pass exactly one of `feature_ids` or `starred_only: true`",
        )
    cfg = await _resolve_labeling_config(db)

    query = select(Feature).where(Feature.extraction_job_id == extraction_id)
    if body.feature_ids:
        query = query.where(Feature.id.in_(body.feature_ids))
    else:
        query = query.where(Feature.is_favorite.is_(True), Feature.star_color == "yellow")
    query = query.order_by(Feature.neuron_index).limit(MAX_BATCH_FEATURES + 1)
    features = list((await db.execute(query.with_for_update())).scalars().all())
    response = EnhancedLabelingBatchResponse(extraction_id=extraction_id)
    if len(features) > MAX_BATCH_FEATURES:
        raise HTTPException(
            status_code=422,
            detail=(
                f"more than {MAX_BATCH_FEATURES} features match; star fewer or pass "
                "`feature_ids` in batches"
            ),
        )
    found = {f.id for f in features}
    for missing in (body.feature_ids or []):
        if missing not in found:
            response.skipped.append({"feature_id": missing, "reason": "not in this extraction"})
    response.considered = len(features) + len(response.skipped)

    active_rows = await db.execute(
        select(EnhancedLabelingJob.feature_id).where(
            EnhancedLabelingJob.feature_id.in_(list(found) or [""]),
            EnhancedLabelingJob.status.in_(
                [EnhancedLabelingStatus.QUEUED.value, EnhancedLabelingStatus.RUNNING.value]
            ),
        )
    )
    active = {row[0] for row in active_rows.all()}
    for feature in features:
        if feature.id in active:
            response.already_active.append(feature.id)
            continue
        job = await _queue_job(db, feature, cfg)
        response.queued.append(job.id)
    logger.info(
        "Enhanced labeling batch on %s: %d queued, %d already active, %d skipped",
        extraction_id, len(response.queued), len(response.already_active), len(response.skipped),
    )
    return response


async def _resolve_labeling_config(db: AsyncSession) -> dict:
    """Method, endpoint, model and workers from Settings, refused with the fix when unset.

    Shared by the single-feature and the batch routes, so the two can never disagree
    about which endpoint a job talks to.
    """
    # Resolve method + endpoint/model based on settings
    method = (
        await AppSettingService.get_decrypted_value(db, _METHOD_SETTING_KEY)
        or "openai_compatible"
    )

    if method == "openai":
        # Real OpenAI API — model from dedicated setting, key from API Keys tab
        model = await AppSettingService.get_decrypted_value(db, _OPENAI_MODEL_SETTING_KEY)
        # 045 FR-19 (A39): the stored key only when it is bound to the OpenAI base URL; a key saved for another
        # host is `422 key_not_for_this_host` before anything is queued.
        from ....services.provider_keys import KeyNotForThisHost, http_refusal, require_provider_key_async

        try:
            api_key = await require_provider_key_async(_OPENAI_ENDPOINT, db)
        except KeyNotForThisHost as exc:
            raise http_refusal(exc) from exc
        if not model:
            raise HTTPException(
                status_code=400,
                detail=(
                    "enhanced_labeling_openai_model must be configured in "
                    "Settings → Labeling → Enhanced Labeling when method is 'openai'."
                ),
            )
        if not api_key:
            raise HTTPException(
                status_code=400,
                detail=(
                    "openai_api_key must be configured in Settings → API Keys "
                    "when enhanced labeling method is 'openai'."
                ),
            )
        endpoint = _OPENAI_ENDPOINT
    elif method == "openai_compatible":
        endpoint = await AppSettingService.get_decrypted_value(db, _ENDPOINT_SETTING_KEY)
        model = await AppSettingService.get_decrypted_value(db, _MODEL_SETTING_KEY)
        if not endpoint or not model:
            raise HTTPException(
                status_code=400,
                detail=(
                    "openai_compatible_endpoint and openai_compatible_model must be configured "
                    "in Settings → Endpoints before using enhanced labeling."
                ),
            )
    else:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown enhanced_labeling_method: {method!r}",
        )

    raw_workers = await AppSettingService.get_decrypted_value(db, _WORKERS_SETTING_KEY)
    workers = int(raw_workers) if raw_workers else 8
    return {"method": method, "endpoint": endpoint, "model": model, "workers": workers}


async def _queue_job(db: AsyncSession, feature: Feature, cfg: dict) -> EnhancedLabelingJob:
    """Create the job row, mark the feature in flight, commit, then dispatch."""
    import uuid

    ts_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
    # A short random suffix: a batch creates many jobs inside one millisecond, and
    # neuron indices repeat across extractions.
    job_id = f"elj_{feature.neuron_index}_{ts_ms}_{uuid.uuid4().hex[:6]}"
    job = EnhancedLabelingJob(
        id=job_id,
        feature_id=feature.id,
        status=EnhancedLabelingStatus.QUEUED.value,
        method=cfg["method"],
        endpoint=cfg["endpoint"],
        model=cfg["model"],
        workers=cfg["workers"],
        examples_total=_EXAMPLES_TOTAL,
    )
    db.add(job)
    # Mark feature purple immediately so it's visible in the starred filter
    feature.is_favorite = True
    feature.star_color = "purple"
    await db.flush()
    # Commit the job row first so the Celery worker can find it
    await db.commit()
    await db.refresh(job)

    from src.workers.enhanced_labeling_tasks import enhanced_label_feature_task

    celery_result = enhanced_label_feature_task.delay(job.id)
    job.celery_task_id = celery_result.id
    await db.commit()
    await db.refresh(job)
    return job
