"""
Feature discovery API endpoints.

Provides REST API for feature extraction, search, and management.
"""

import logging
from typing import List, Optional, Literal
from fastapi import APIRouter, Depends, HTTPException, Request, status, Query, Response
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, func

from src.core.deps import get_db
from src.services.extraction_service import ExtractionService
from src.models.feature import Feature
from src.workers.extraction_tasks import delete_extraction_task
from src.services.feature_service import FeatureService, ProtectedLabelError
from src.services.analysis_service import AnalysisService
from src.schemas.extraction import (
    ExtractionConfigRequest,
    ExtractionStatusResponse,
    ExtractionListResponse
)
from src.schemas.feature import (
    FeatureSearchRequest,
    FeatureListResponse,
    FeatureDetailResponse,
    FeatureResponse,
    FeatureUpdateRequest,
    FeatureActivationExample,
    LogitLensResponse,
    CorrelationsResponse,
    AblationResponse,
    NLPAnalysisRequest,
    NLPAnalysisStatusResponse,
    NLPAnalysisResultResponse,
    NLPResetRequest,
    NLPControlResponse
)
from src.workers.nlp_analysis_tasks import (
    analyze_features_nlp_task,
    analyze_single_feature_nlp_task
)
from src.models.feature_analysis_cache import FeatureAnalysisCache, AnalysisType
from ....schemas import workbench_answers as WA  # 046 FTASKS 8.9: documented answers (decorators only)
from ....core.approval_gate import require_consumed_approval  # 045 FR-13: the REST approval gate
from ....core.approval_gate import EVERY_AGENT, gated_responses  # ENH-014 PW3a (Q-C1 (a))
from ....schemas.answer_fields import PendingApprovalAnswer  # ENH-014 D10 (train W-ENH014b): the gate's pending 202
from ....schemas import parity_answers as PA  # ENH-014 PW3a, PW3b: documentation-only answers (FR-3.0.5)
from ....core.hub_auth import hub_auth_for  # 045 FR-18 (A42): an agent reads the Hub anonymously


logger = logging.getLogger(__name__)

router = APIRouter()


@router.get(
    "/extractions",
    response_model=ExtractionListResponse,
    summary="List all extraction jobs"
)
async def list_extractions(
    status_filter: Optional[str] = Query(None, description="Comma-separated list of statuses to filter by"),
    limit: int = Query(50, ge=1, le=100, description="Maximum number of results"),
    offset: int = Query(0, ge=0, description="Number of results to skip"),
    db: AsyncSession = Depends(get_db)
):
    """
    Get a paginated list of all extraction jobs.

    Args:
        status_filter: Optional comma-separated list of statuses (e.g., "queued,extracting")
        limit: Maximum number of results to return (1-100)
        offset: Number of results to skip for pagination

    Returns:
        ExtractionListResponse with list of extraction jobs and metadata
    """
    extraction_service = ExtractionService(db)

    # Parse status filter
    status_list = None
    if status_filter:
        status_list = [s.strip() for s in status_filter.split(",")]

    # Get extractions
    extractions_list, total = await extraction_service.list_extractions(
        status_filter=status_list,
        limit=limit,
        offset=offset
    )

    return ExtractionListResponse(
        data=[ExtractionStatusResponse(**e) for e in extractions_list],
        meta={
            "total": total,
            "limit": limit,
            "offset": offset
        }
    )


@router.get(
    "/extractions/{extraction_id}",
    response_model=ExtractionStatusResponse,
    summary="Get one extraction job"
)
async def get_extraction(
    extraction_id: str,
    db: AsyncSession = Depends(get_db)
):
    """One extraction job's detail: SAE, status, feature counts, config.

    This route did not exist. `docs/mcp-contract.md` advertised it, and the MCP
    tool `get_extraction_summary` called it — so every agent invocation got a
    405 from the DELETE-only path below. Found by sweeping every `client.get/
    post/...` call in the MCP tools against the served OpenAPI schema; it was
    the only one, and `test_mcp_tools_call_real_routes.py` now keeps it so.
    """
    extraction_service = ExtractionService(db)
    extraction = await extraction_service.get_extraction(extraction_id)
    if not extraction:
        raise HTTPException(
            status_code=404,
            detail=f"Extraction job {extraction_id} not found"
        )
    return ExtractionStatusResponse(**extraction)


@router.delete(
    "/extractions/{extraction_id}",
    summary="Delete extraction job",
    # 046 FR-046.9: the route answers no JSON: a 204 (a small extraction, deleted at once) or a 202 with a plain-text
    # note and no content type (a large one, queued). Both are declared; the endpoint returns its own `Response`.
    status_code=204,
    # ENH-014 D14 (PW3a's D10, the route half of W-7's MCP-layer gate; re-applied in train W-ENH014b under
    # ENH014-D10-ROW3, "newly covered with its gate"): every agent but the MCP pod waits for the operator here; the
    # pod's `delete_extraction` tool files, consumes and only then deletes (`mcp_server/unrecoverable.py`). The 202 is
    # then the gate's pending answer (JSON) or the route's own queued note (text/plain); the 204 is unchanged.
    dependencies=[require_consumed_approval("delete_extraction")],
    responses={202: {"model": PendingApprovalAnswer,
                     "description": "Deletion queued (a large extraction): a plain-text note; or, for an agent's call, "
                                    "waiting for the operator",
                     "content": {"text/plain": {"schema": {"type": "string"}}}},
               204: {"description": "Deleted at once (a small extraction): no content"}},
)
async def delete_extraction(
    extraction_id: str,
    db: AsyncSession = Depends(get_db)
):
    """
    Delete an extraction job and all associated features.

    For large extractions (>5000 features), deletion is performed in the background
    and returns 202 Accepted. For smaller extractions, deletion is synchronous
    and returns 204 No Content.

    Args:
        extraction_id: ID of the extraction job

    Raises:
        404: Extraction job not found
        409: Cannot delete active extraction (must cancel first)

    Returns:
        204 No Content for sync deletion (small extractions)
        202 Accepted for async deletion (large extractions)
    """
    extraction_service = ExtractionService(db)

    try:
        # Count features to determine if we need background deletion
        result = await db.execute(
            select(func.count(Feature.id)).where(Feature.extraction_job_id == extraction_id)
        )
        feature_count = result.scalar() or 0

        # Use background deletion for large extractions (>5000 features)
        if feature_count > 5000:
            logger.info(f"Large extraction ({feature_count} features) - using background deletion")

            # Queue background deletion task
            delete_extraction_task.delay(extraction_id)

            # Return 202 Accepted to indicate async processing
            return Response(
                content=f"Deletion queued for extraction with {feature_count} features",
                status_code=status.HTTP_202_ACCEPTED
            )
        else:
            logger.info(f"Small extraction ({feature_count} features) - using sync deletion")

            # Perform synchronous deletion for small extractions
            await extraction_service.delete_extraction(extraction_id)

            # Return 204 No Content for successful sync deletion
            return Response(status_code=status.HTTP_204_NO_CONTENT)

    except ValueError as e:
        error_message = str(e)
        if "not found" in error_message:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=error_message
            )
        else:
            # Must be active extraction
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=error_message
            )


@router.get(
    "/trainings/{training_id}/features",
    response_model=FeatureListResponse,
    summary="List and search features"
)
async def list_features(
    training_id: str,
    search: str = Query(None, max_length=500, description="Full-text search query"),
    sort_by: str = Query("activation_freq", pattern="^(activation_freq|max_activation|feature_id|name|category)$"),
    sort_order: str = Query("desc", pattern="^(asc|desc)$"),
    # Declared here because FastAPI silently DROPS query params a signature does
    # not name. The MCP tool has always sent `category`; without this parameter
    # it vanished and the response came back unfiltered but indistinguishable
    # from a filtered one.
    category: str = Query(None, max_length=100, description="Filter by label category (exact, case-insensitive)"),
    is_favorite: bool = Query(None, description="Filter by favorite status"),
    limit: int = Query(50, ge=1, le=500, description="Page size"),
    offset: int = Query(0, ge=0, description="Page offset"),
    db: AsyncSession = Depends(get_db)
):
    """
    List and search features for a training with filtering, sorting, and pagination.

    Args:
        training_id: ID of the training
        search: Full-text search query on feature name and description
        sort_by: Sort field (activation_freq, max_activation, feature_id)
        sort_order: Sort order (asc, desc)
        is_favorite: Filter by favorite status (None = all)
        limit: Maximum number of results (1-500)
        offset: Number of results to skip

    Returns:
        FeatureListResponse with features, pagination info, and statistics
    """
    feature_service = FeatureService(db)

    # Build search params
    search_params = FeatureSearchRequest(
        search=search,
        category=category,
        sort_by=sort_by,
        sort_order=sort_order,
        is_favorite=is_favorite,
        limit=limit,
        offset=offset
    )

    return await feature_service.list_features(training_id, search_params)


@router.get(
    "/extractions/{extraction_id}/features",
    response_model=FeatureListResponse,
    summary="List and search features for an extraction"
)
async def list_extraction_features(
    extraction_id: str,
    search: str = Query(None, max_length=500, description="Full-text search query"),
    sort_by: str = Query("activation_freq", pattern="^(activation_freq|max_activation|feature_id|name|category|jlens_disagreement)$"),
    sort_order: str = Query("desc", pattern="^(asc|desc)$"),
    # Declared here because FastAPI silently DROPS query params a signature does
    # not name. The MCP tool has always sent `category`; without this parameter
    # it vanished and the response came back unfiltered but indistinguishable
    # from a filtered one.
    category: str = Query(None, max_length=100, description="Filter by label category (exact, case-insensitive)"),
    is_favorite: bool = Query(None, description="Filter by favorite status"),
    limit: int = Query(50, ge=1, le=500, description="Page size"),
    offset: int = Query(0, ge=0, description="Page offset"),
    min_activation_freq: float = Query(None, ge=0, le=100, description="Minimum activation frequency (0-100)"),
    max_activation_freq: float = Query(None, ge=0, le=100, description="Maximum activation frequency (0-100)"),
    min_max_activation: float = Query(None, ge=0, description="Minimum max activation value"),
    max_max_activation: float = Query(None, ge=0, description="Maximum max activation value"),
    jlens_disagreement: bool = Query(None, description="J-space label-disagreement queue: only features whose decoder readout disagrees with their label (024 task 4.3)"),
    db: AsyncSession = Depends(get_db)
):
    """
    List and search features for a specific extraction job with filtering, sorting, and pagination.

    Args:
        extraction_id: ID of the extraction job
        search: Full-text search query on feature name and description
        sort_by: Sort field (activation_freq, max_activation, feature_id)
        sort_order: Sort order (asc, desc)
        is_favorite: Filter by favorite status (None = all)
        limit: Maximum number of results (1-500)
        offset: Number of results to skip
        min_activation_freq: Minimum activation frequency filter (0-100)
        max_activation_freq: Maximum activation frequency filter (0-100)
        min_max_activation: Minimum max activation value filter
        max_max_activation: Maximum max activation value filter

    Returns:
        FeatureListResponse with features, pagination info, and statistics
    """
    feature_service = FeatureService(db)

    # Build search params
    search_params = FeatureSearchRequest(
        search=search,
        category=category,
        sort_by=sort_by,
        sort_order=sort_order,
        is_favorite=is_favorite,
        limit=limit,
        offset=offset,
        min_activation_freq=min_activation_freq,
        max_activation_freq=max_activation_freq,
        min_max_activation=min_max_activation,
        max_max_activation=max_max_activation,
        jlens_disagreement=jlens_disagreement,
    )

    return await feature_service.list_features_by_extraction(extraction_id, search_params)


@router.get(
    "/features/{feature_id}",
    response_model=FeatureDetailResponse,
    summary="Get feature details"
)
async def get_feature_detail(
    feature_id: str,
    db: AsyncSession = Depends(get_db)
):
    """
    Get detailed information about a feature.

    Args:
        feature_id: ID of the feature

    Returns:
        FeatureDetailResponse with all feature metadata and computed fields

    Raises:
        404: Feature not found
    """
    feature_service = FeatureService(db)

    feature_detail = await feature_service.get_feature_detail(feature_id)

    if not feature_detail:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Feature {feature_id} not found"
        )

    feature_detail.steering_scale = await _steering_scale_of(db, feature_id)
    return feature_detail


async def _steering_scale_of(db: AsyncSession, feature_id: str) -> Optional[dict]:
    """057 FR-057.44: the feature's steering scale (`services/steering_scale.py`)."""
    from sqlalchemy import select as _select

    from ....models.feature import Feature as _Feature
    from ....services.steering_scale import feature_steering_scale

    row = (await db.execute(_select(_Feature).where(_Feature.id == feature_id))).scalar_one_or_none()
    return None if row is None else await feature_steering_scale(db, row)


@router.get(
    "/trainings/{training_id}/features/by-index/{feature_idx}",
    responses={200: {"model": WA.FeatureIdAnswer, "description": "The feature's id"}},
    response_model=dict,
    summary="Lookup feature ID by index"
)
async def get_feature_id_by_index(
    training_id: str,
    feature_idx: int,
    db: AsyncSession = Depends(get_db)
):
    """
    Look up feature ID by training_id and feature index (neuron_index).

    This endpoint is used when a feature was added by manual index input
    and we need to fetch its database feature_id for viewing details.

    Args:
        training_id: ID of the training
        feature_idx: Feature index (neuron_index) in the SAE

    Returns:
        {"feature_id": "..."} if found, {"feature_id": null} if not found
    """
    feature_service = FeatureService(db)

    feature_id = await feature_service.get_feature_by_index(training_id, feature_idx)

    return {"feature_id": feature_id,
            "steering_scale": await _steering_scale_of(db, feature_id) if feature_id else None}


@router.get(
    "/saes/{sae_id}/features/by-index/{feature_idx}",
    responses={200: {"model": WA.FeatureIdAnswer, "description": "The feature's id"}},
    response_model=dict,
    summary="Lookup feature ID by SAE ID and index"
)
async def get_feature_id_by_sae_and_index(
    sae_id: str,
    feature_idx: int,
    db: AsyncSession = Depends(get_db)
):
    """
    Look up feature ID by external_sae_id and feature index.

    Used for features from external/downloaded SAEs where training_id is null.
    An SAE extracted more than once answers with its newest extraction's row.
    """
    feature_id = await FeatureService(db).get_feature_by_sae_index(sae_id, feature_idx)
    return {"feature_id": feature_id,
            "steering_scale": await _steering_scale_of(db, feature_id) if feature_id else None}


@router.patch(
    "/features/{feature_id}",
    response_model=FeatureResponse,
    summary="Update feature metadata"
)
async def update_feature(
    feature_id: str,
    updates: FeatureUpdateRequest,
    db: AsyncSession = Depends(get_db)
):
    """
    Update feature metadata (name, description, notes).

    Args:
        feature_id: ID of the feature to update
        updates: Fields to update

    Returns:
        Updated FeatureResponse

    Raises:
        404: Feature not found
    """
    feature_service = FeatureService(db)

    try:
        updated_feature = await feature_service.update_feature(feature_id, updates)
    except ProtectedLabelError:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={
                "code": "PROTECTED_LABEL",
                "message": "Feature has a protected (aqua) enhanced label.",
                "hint": "Pass override_protected=true to modify it.",
            },
        )

    if not updated_feature:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Feature {feature_id} not found"
        )

    return updated_feature


@router.post(
    "/features/{feature_id}/star",
    response_model=dict,
    summary="Set star color for a feature",
    responses={200: {"model": PA.FeatureStarAnswer, "description": "The stored star after the change"}},
)
async def set_star_color(
    feature_id: str,
    star_color: Optional[Literal["yellow", "purple", "aqua"]] = Query(None, description="Star color: 'yellow', 'purple', 'aqua', or null to unstar"),
    db: AsyncSession = Depends(get_db)
):
    """
    Set the star color for a feature.

    - 'yellow': manually starred
    - 'purple': enhanced labeling in flight
    - 'aqua': enhanced labeling completed (permanent — never downgraded by yellow)
    - null: unstar the feature

    Aqua is only ever set by enhanced labeling completion and is never
    downgraded to yellow by manual starring.
    """
    feature_service = FeatureService(db)
    result = await feature_service.set_star_color(feature_id, star_color)
    if result is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Feature {feature_id} not found")
    return result


@router.get(
    "/features/{feature_id}/examples",
    response_model=List[FeatureActivationExample],
    summary="Get max-activating examples"
)
async def get_feature_examples(
    feature_id: str,
    limit: int = Query(100, ge=10, le=1000, description="Number of examples to return"),
    db: AsyncSession = Depends(get_db)
):
    """
    Get max-activating examples for a feature.

    Args:
        feature_id: ID of the feature
        limit: Maximum number of examples to return (10-1000)

    Returns:
        List of FeatureActivationExample with tokens and activations
    """
    feature_service = FeatureService(db)

    examples = await feature_service.get_feature_examples(feature_id, limit)

    return examples


@router.get(
    "/features/{feature_id}/token-analysis",
    summary="Get token analysis for feature",
    responses={200: {"model": WA.TokenAnalysisAnswer, "description": "The feature's token statistics"}},
)
async def get_token_analysis(
    feature_id: str,
    apply_filters: bool = Query(True, description="Master switch for all filtering"),
    filter_special: bool = Query(True, description="Filter special tokens (<s>, </s>, etc.)"),
    filter_single_char: bool = Query(True, description="Filter single character tokens"),
    filter_punctuation: bool = Query(True, description="Filter pure punctuation"),
    filter_numbers: bool = Query(True, description="Filter pure numeric tokens"),
    filter_fragments: bool = Query(True, description="Filter word fragments (BPE subwords)"),
    filter_stop_words: bool = Query(False, description="Filter common stop words (the, and, is, etc.)"),
    db: AsyncSession = Depends(get_db)
):
    """
    Get token analysis for a feature's activation examples with granular filter control.

    Analyzes all tokens from the feature's max-activating examples,
    applies filtering to remove junk tokens based on selected categories,
    and returns statistics and a ranked token list.

    Args:
        feature_id: ID of the feature
        apply_filters: Master switch for all filtering (default: True)
        filter_special: Filter special tokens (<s>, </s>, <pad>, <unk>, etc.)
        filter_single_char: Filter single character tokens
        filter_punctuation: Filter pure punctuation tokens
        filter_numbers: Filter pure numeric tokens
        filter_fragments: Filter word fragments (BPE subwords like "tion", "ing")
        filter_stop_words: Filter common stop words (a, the, and, is, it, etc.)

    Returns:
        Dictionary with:
        - summary: Statistics (total_examples, original_token_count, filtered_token_count,
                  junk_removed, total_token_occurrences, filtered_token_occurrences,
                  diversity_percent, filter_stats per category)
        - tokens: List of tokens with rank, token, count, and percentage

    Raises:
        404: Feature not found

    Example:
        # Filter everything except stop words
        GET /features/feat_123/token-analysis?filter_stop_words=false

        # Only filter special tokens and punctuation
        GET /features/feat_123/token-analysis?filter_single_char=false&filter_numbers=false&filter_fragments=false
    """
    feature_service = FeatureService(db)

    analysis = await feature_service.get_feature_token_analysis(
        feature_id,
        apply_filters=apply_filters,
        filter_special=filter_special,
        filter_single_char=filter_single_char,
        filter_punctuation=filter_punctuation,
        filter_numbers=filter_numbers,
        filter_fragments=filter_fragments,
        filter_stop_words=filter_stop_words
    )

    if not analysis:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Feature {feature_id} not found"
        )

    return analysis


@router.get(
    "/features/{feature_id}/logit-lens",
    response_model=LogitLensResponse,
    summary="Get logit lens analysis"
)
async def get_logit_lens(
    feature_id: str,
    request: Request,
    db: AsyncSession = Depends(get_db)
):
    """
    Get logit lens analysis for a feature.

    Analyzes what the feature contributes to the model's output predictions
    by passing a synthetic activation through the SAE decoder and model head.

    Returns top predicted tokens and an interpretation of the feature's role.

    Args:
        feature_id: ID of the feature

    Returns:
        LogitLensResponse with top tokens, probabilities, and interpretation

    Raises:
        404: Feature not found
        500: Analysis computation error
    """
    analysis_service = AnalysisService(db)

    try:
        # 045 FR-18 (A42): an agent other than the MCP pod reads only what is on disk (409 model_files_not_on_disk).
        result = await analysis_service.calculate_logit_lens(feature_id, hub_auth=hub_auth_for(request))
    except HTTPException:
        raise
    except Exception as exc:
        # THIS ENDPOINT DOES NOT RETURN 500. Ever.
        #
        # Logit lens is one optional tab in a feature modal. When it cannot be
        # computed the honest outcome is "here is why", not a stack trace
        # rendered as "HTTP error! status: 500" over the whole panel — which is
        # what a gemma-4 SAE showed for every feature, because the unembedding
        # lookup knew only two flat key names and gemma-4 nests its text tower.
        #
        # The reason travels in `interpretation`, which the view already renders
        # prominently, and `top_tokens` is empty so the token list simply does
        # not appear. No schema change, no frontend change.
        #
        # Still logged at ERROR: the user should not see a 500, but the operator
        # must still see the failure. Silence here would trade one bad outcome
        # for a worse one.
        # Local import: this module has no top-level `datetime`, only a
        # function-scoped one further down. Without this the handler that exists
        # to prevent a 500 would itself raise NameError and produce one.
        from datetime import datetime, timezone

        logger.error(
            "Logit lens unavailable for %s: %s", feature_id, exc, exc_info=True
        )
        return LogitLensResponse(
            top_tokens=[],
            probabilities=[],
            interpretation=(
                f"Logit lens is unavailable for this feature: {exc}"
            ),
            computed_at=datetime.now(timezone.utc),
        )

    if not result:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Feature {feature_id} not found"
        )

    return result


@router.get(
    "/features/{feature_id}/correlations",
    response_model=CorrelationsResponse,
    summary="Get feature correlations"
)
async def get_correlations(
    feature_id: str,
    db: AsyncSession = Depends(get_db)
):
    """
    Get correlation analysis for a feature.

    Finds features with similar activation patterns by computing
    Pearson correlation coefficients on activation vectors.

    Returns up to 10 features with correlation > 0.5.

    Args:
        feature_id: ID of the feature

    Returns:
        CorrelationsResponse with list of correlated features

    Raises:
        404: Feature not found
        500: Analysis computation error
    """
    analysis_service = AnalysisService(db)

    result = await analysis_service.calculate_correlations(feature_id)

    if not result:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Feature {feature_id} not found"
        )

    return result


@router.get(
    "/features/{feature_id}/ablation",
    response_model=AblationResponse,
    summary="Get ablation analysis"
)
async def get_ablation(
    feature_id: str,
    db: AsyncSession = Depends(get_db)
):
    """
    Get ablation analysis for a feature.

    Measures the feature's importance by comparing model performance
    with the feature active vs. ablated (set to zero).

    Returns perplexity delta and normalized impact score (0-1).

    Args:
        feature_id: ID of the feature

    Returns:
        AblationResponse with perplexity metrics and impact score

    Raises:
        404: Feature not found
        500: Analysis computation error
    """
    analysis_service = AnalysisService(db)

    try:
        result = await analysis_service.calculate_ablation(feature_id)
    except ValueError as e:
        # A feature with too few stored activations (fewer than 10) cannot be estimated: a refusal the caller can act
        # on, not an unhandled 500 (found by the 046 P8 route cases, 2026-11-26).
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(e))

    if not result:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Feature {feature_id} not found"
        )

    return result


@router.post(
    "/analysis/cleanup",
    status_code=status.HTTP_200_OK,
    summary="Clean up GPU memory from analysis operations",
    responses={200: {"model": PA.AnalysisGpuCleanup, "description": "What the cleanup freed"}},  # ENH-014 PW3a
)
async def cleanup_analysis_gpu():
    """
    Clean up GPU memory used by analysis operations (logit lens, etc.).

    Call this endpoint when closing the feature detail modal to free
    GPU memory that may still be allocated from model loading.

    Returns:
        Dict with cleanup status and memory freed
    """
    import torch
    import gc

    result = {
        "cleaned": False,
        "vram_before_gb": 0.0,
        "vram_after_gb": 0.0,
        "vram_freed_gb": 0.0,
    }

    try:
        if torch.cuda.is_available():
            # EVERY CARD THIS PROCESS HOLDS MEMORY ON, NOT THE CURRENT DEVICE.
            #
            # This read and synchronized the current device, which in the API
            # process is index 0 — the 3080 Ti since 2026-09-13, whichever card
            # the analysis model was actually loaded onto. A card this process
            # never allocated on is skipped: synchronizing it would CREATE a
            # CUDA context there, hundreds of MB taken from a card another job
            # may be using.
            devices = [
                index for index in range(torch.cuda.device_count())
                if torch.cuda.memory_reserved(index) > 0
            ] if torch.cuda.is_initialized() else []

            # RESERVED, NOT ALLOCATED. Reserved is what the card (and NVML, and
            # every placement decision) sees this process holding; allocated
            # leaves out the allocator's cache, so a release that returned that
            # cache to the driver read "freed 0.0" (2026-12-26, 6.3 GB held).
            def _held_gb() -> float:
                return sum(torch.cuda.memory_reserved(index) for index in devices) / (1024**3)

            # Get memory before cleanup
            result["vram_before_gb"] = round(_held_gb(), 2)

            # DROP THE IDLE MODEL CACHES FIRST. A J-lens readout leaves its model
            # resident (`unload_after=False`) and the logit lens keeps every model
            # it loaded; both register a releaser with gpu_placement, which only
            # job placement ran — never this process, so this endpoint emptied the
            # allocator cache around models still referenced and freed nothing.
            from ....services.gpu_placement import release_idle_gpu_memory

            release_idle_gpu_memory()

            # Force garbage collection first
            gc.collect()

            # Clear the cache and wait for each card this process uses
            for index in devices:
                with torch.cuda.device(index):
                    torch.cuda.empty_cache()
                    torch.cuda.synchronize(index)

            # Get memory after cleanup
            result["vram_after_gb"] = round(_held_gb(), 2)
            result["vram_freed_gb"] = round(
                result["vram_before_gb"] - result["vram_after_gb"], 2
            )
            result["cleaned"] = True

            logger.info(
                f"Analysis GPU cleanup: freed {result['vram_freed_gb']} GB "
                f"({result['vram_before_gb']} -> {result['vram_after_gb']} GB)"
            )
        else:
            result["message"] = "CUDA not available"

    except Exception:
        # Logged in full here; the response says only that it failed. An exception's
        # text can carry paths and driver internals (CodeQL py/stack-trace-exposure #27).
        logger.exception("Error during analysis GPU cleanup")
        result["error"] = "GPU cleanup failed; see the backend log"

    return result


# =============================================================================
# NLP Analysis Endpoints
# =============================================================================


@router.post(
    "/extractions/{extraction_id}/analyze-nlp",
    response_model=NLPAnalysisStatusResponse,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Trigger NLP analysis for extraction",
    dependencies=[require_consumed_approval("trigger_nlp_analysis", exempt_agents=EVERY_AGENT)],
    responses=gated_responses(NLPAnalysisStatusResponse, status_code=202),  # ENH-014 PW3a: covered now
)
async def trigger_nlp_analysis(
    extraction_id: str,
    request: NLPAnalysisRequest = NLPAnalysisRequest(),
    db: AsyncSession = Depends(get_db)
):
    """
    Trigger NLP analysis for all features in an extraction job.

    This queues a background Celery task to compute NLP analysis (POS tagging,
    NER, context patterns, semantic clusters) for each feature's activation
    examples. Results are cached in the feature_analysis_cache table.

    Progress can be monitored via WebSocket channel: `nlp_analysis/{extraction_id}`

    Args:
        extraction_id: ID of the extraction job
        request: Optional configuration (feature_ids to analyze, batch_size)

    Returns:
        NLPAnalysisStatusResponse with task_id for tracking

    Raises:
        404: Extraction job not found
    """
    from src.models.extraction_job import ExtractionJob

    # Verify extraction exists
    result = await db.execute(
        select(ExtractionJob).where(ExtractionJob.id == extraction_id)
    )
    extraction = result.scalar_one_or_none()

    if not extraction:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Extraction job {extraction_id} not found"
        )

    # Queue the Celery task
    task = analyze_features_nlp_task.delay(
        extraction_job_id=extraction_id,
        feature_ids=request.feature_ids,
        batch_size=request.batch_size,
        force_reprocess=request.force_reprocess
    )

    mode = "restart from scratch" if request.force_reprocess else "resume/start"
    return NLPAnalysisStatusResponse(
        task_id=task.id,
        extraction_job_id=extraction_id,
        status="queued",
        message=f"NLP analysis queued ({mode}) for extraction {extraction_id}"
    )


@router.post(
    "/extractions/{extraction_id}/cancel-nlp",
    response_model=NLPControlResponse,
    status_code=status.HTTP_200_OK,
    summary="Cancel NLP analysis for extraction"
)
async def cancel_nlp_analysis(
    extraction_id: str,
    db: AsyncSession = Depends(get_db)
):
    """
    Cancel an in-progress NLP analysis job.

    Sets the nlp_status to 'cancelled', preserving any progress already made.
    Features that have already been analyzed will retain their NLP analysis.
    The task will detect the cancellation on its next batch check and exit cleanly.

    Args:
        extraction_id: ID of the extraction job

    Returns:
        NLPControlResponse with cancellation status

    Raises:
        404: Extraction job not found
        400: NLP analysis is not currently running
    """
    from src.models.extraction_job import ExtractionJob

    # Get extraction job
    result = await db.execute(
        select(ExtractionJob).where(ExtractionJob.id == extraction_id)
    )
    extraction = result.scalar_one_or_none()

    if not extraction:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Extraction job {extraction_id} not found"
        )

    # Store previous status
    previous_status = extraction.nlp_status
    previous_progress = extraction.nlp_progress

    # Only allow cancellation if currently processing
    if previous_status != "processing":
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Cannot cancel NLP analysis: status is '{previous_status}', not 'processing'"
        )

    # Update status to cancelled
    extraction.nlp_status = "cancelled"
    extraction.nlp_error_message = "Cancelled by user"
    await db.commit()

    logger.info(f"NLP analysis cancelled for extraction {extraction_id} at {previous_progress:.1%} progress")

    return NLPControlResponse(
        extraction_job_id=extraction_id,
        action="cancelled",
        previous_status=previous_status,
        previous_progress=previous_progress,
        message=f"NLP analysis cancelled. Progress preserved at {previous_progress:.1%} ({extraction.nlp_processed_count} features processed)"
    )


@router.post(
    "/extractions/{extraction_id}/reset-nlp",
    response_model=NLPControlResponse,
    status_code=status.HTTP_200_OK,
    summary="Reset NLP analysis status for extraction"
)
async def reset_nlp_analysis(
    extraction_id: str,
    request: NLPResetRequest = NLPResetRequest(),
    db: AsyncSession = Depends(get_db)
):
    """
    Reset the NLP analysis status for an extraction job.

    This allows re-running NLP analysis from scratch or resuming from where it left off.

    If clear_feature_analysis=False (default):
        - Resets nlp_status to null (ready to restart)
        - Preserves NLP analysis already computed on individual features
        - Re-running analyze-nlp will RESUME (skip already processed features)

    If clear_feature_analysis=True:
        - Resets nlp_status to null
        - Clears NLP analysis from all features (start from scratch)
        - Re-running analyze-nlp will process ALL features

    Args:
        extraction_id: ID of the extraction job
        request: Reset options (clear_feature_analysis flag)

    Returns:
        NLPControlResponse with reset status

    Raises:
        404: Extraction job not found
        400: Cannot reset while NLP analysis is actively processing
    """
    from src.models.extraction_job import ExtractionJob

    # Get extraction job
    result = await db.execute(
        select(ExtractionJob).where(ExtractionJob.id == extraction_id)
    )
    extraction = result.scalar_one_or_none()

    if not extraction:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Extraction job {extraction_id} not found"
        )

    # Store previous status
    previous_status = extraction.nlp_status
    previous_progress = extraction.nlp_progress

    # Don't allow reset while actively processing (use cancel first)
    if previous_status == "processing":
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Cannot reset while NLP analysis is processing. Use cancel-nlp first."
        )

    features_affected = 0

    # Optionally clear feature-level NLP analysis
    if request.clear_feature_analysis:
        # Update all features for this extraction to clear NLP analysis
        from sqlalchemy import update
        stmt = (
            update(Feature)
            .where(Feature.extraction_job_id == extraction_id)
            .values(nlp_analysis=None, nlp_processed_at=None)
        )
        result = await db.execute(stmt)
        features_affected = result.rowcount

    # Reset extraction job NLP status
    extraction.nlp_status = None
    extraction.nlp_progress = None
    extraction.nlp_processed_count = None
    extraction.nlp_error_message = None
    await db.commit()

    action_detail = "with feature analysis cleared" if request.clear_feature_analysis else "preserving feature analysis"
    logger.info(f"NLP analysis reset for extraction {extraction_id} {action_detail}")

    return NLPControlResponse(
        extraction_job_id=extraction_id,
        action="reset",
        previous_status=previous_status,
        previous_progress=previous_progress,
        features_affected=features_affected if request.clear_feature_analysis else None,
        message=f"NLP analysis status reset {action_detail}. Ready to restart."
    )


@router.post(
    "/features/{feature_id}/analyze-nlp",
    response_model=NLPAnalysisStatusResponse,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Trigger NLP analysis for single feature"
)
async def trigger_single_feature_nlp_analysis(
    feature_id: str,
    db: AsyncSession = Depends(get_db)
):
    """
    Trigger NLP analysis for a single feature.

    Queues a background task to compute NLP analysis for one feature.
    Useful for re-computing analysis or analyzing newly added features.

    Args:
        feature_id: ID of the feature

    Returns:
        NLPAnalysisStatusResponse with task_id for tracking

    Raises:
        404: Feature not found
    """
    # Verify feature exists
    result = await db.execute(
        select(Feature).where(Feature.id == feature_id)
    )
    feature = result.scalar_one_or_none()

    if not feature:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Feature {feature_id} not found"
        )

    # Queue the Celery task
    task = analyze_single_feature_nlp_task.delay(feature_id=feature_id)

    return NLPAnalysisStatusResponse(
        task_id=task.id,
        extraction_job_id=feature.extraction_job_id,
        status="queued",
        message=f"NLP analysis queued for feature {feature_id}"
    )


@router.get(
    "/features/{feature_id}/nlp-analysis",
    response_model=Optional[NLPAnalysisResultResponse],
    summary="Get cached NLP analysis"
)
async def get_nlp_analysis(
    feature_id: str,
    db: AsyncSession = Depends(get_db)
):
    """
    Get cached NLP analysis for a feature.

    Returns the pre-computed NLP analysis if available and not expired.
    Analysis includes POS tagging, NER, context patterns, semantic clusters,
    and a formatted summary suitable for LLM prompt inclusion.

    Args:
        feature_id: ID of the feature

    Returns:
        NLPAnalysisResultResponse if cached, null if not available

    Raises:
        404: Feature not found
    """
    from datetime import datetime, timezone

    # Verify feature exists
    result = await db.execute(
        select(Feature).where(Feature.id == feature_id)
    )
    feature = result.scalar_one_or_none()

    if not feature:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Feature {feature_id} not found"
        )

    # Check for cached analysis
    result = await db.execute(
        select(FeatureAnalysisCache).where(
            FeatureAnalysisCache.feature_id == feature_id,
            FeatureAnalysisCache.analysis_type == AnalysisType.NLP_ANALYSIS,
            FeatureAnalysisCache.expires_at > datetime.now(timezone.utc)
        )
    )
    cache_entry = result.scalar_one_or_none()

    if not cache_entry:
        return None

    # Return the cached result
    analysis_data = cache_entry.result
    return NLPAnalysisResultResponse(
        feature_id=feature_id,
        prime_token_analysis=analysis_data.get("prime_token_analysis", {}),
        context_patterns=analysis_data.get("context_patterns", {}),
        activation_stats=analysis_data.get("activation_stats", {}),
        semantic_clusters=analysis_data.get("semantic_clusters", []),
        summary_for_prompt=analysis_data.get("summary_for_prompt", ""),
        computed_at=cache_entry.computed_at
    )
