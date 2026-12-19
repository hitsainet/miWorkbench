"""
Pydantic schemas for feature discovery and analysis.

This module defines request and response schemas for feature search,
filtering, and detailed feature information.
"""

from datetime import datetime
from typing import Optional, List, Dict, Any, Literal
from pydantic import BaseModel, Field, field_validator, ConfigDict, computed_field


class FeatureSearchRequest(BaseModel):
    """
    Request schema for feature search and filtering.

    Validates search parameters including full-text search, sorting, and pagination.
    """
    model_config = ConfigDict(from_attributes=True)

    search: Optional[str] = Field(
        default=None,
        max_length=500,
        description="Full-text search query on feature name and description"
    )
    category: Optional[str] = Field(
        default=None,
        max_length=100,
        description=(
            "Filter to one label category (semantic, structural, language, "
            "uninterpretable, ...). Case-insensitive exact match."
        )
    )
    sort_by: Literal[
        "activation_freq", "max_activation", "feature_id", "name", "category", "jlens_disagreement"
    ] = Field(
        default="activation_freq",
        description=(
            "Sort field: activation frequency, max activation, feature ID, name (label), "
            "category, or jlens_disagreement (the J-space label-disagreement score of the "
            "feature's DECODER readout; unannotated features last)"
        )
    )
    #: The disagreement QUEUE as a filter over the existing feature list (024 task 4.3,
    #: BR-013): True = only features whose persisted decoder readout disagrees with
    #: their label. None = no filter. Resolves nothing — the lens is rung 0.
    jlens_disagreement: Optional[bool] = Field(
        default=None,
        description="Only features whose J-space decoder readout disagrees with their label",
    )
    sort_order: Literal["asc", "desc"] = Field(
        default="desc",
        description="Sort order: ascending or descending"
    )
    is_favorite: Optional[bool] = Field(
        default=None,
        description="Filter by favorite status (None = all, True = favorites only, False = non-favorites)"
    )
    limit: int = Field(
        default=50,
        ge=1,
        le=500,
        description="Maximum number of results to return (1-500)"
    )
    offset: int = Field(
        default=0,
        ge=0,
        description="Number of results to skip for pagination"
    )

    # Range filters for activation frequency (0-100 percentage)
    min_activation_freq: Optional[float] = Field(
        default=None,
        ge=0,
        le=100,
        description="Minimum activation frequency filter (0-100)"
    )
    max_activation_freq: Optional[float] = Field(
        default=None,
        ge=0,
        le=100,
        description="Maximum activation frequency filter (0-100)"
    )

    # Range filters for max activation value
    min_max_activation: Optional[float] = Field(
        default=None,
        ge=0,
        description="Minimum max activation value filter"
    )
    max_max_activation: Optional[float] = Field(
        default=None,
        ge=0,
        description="Maximum max activation value filter"
    )

    @field_validator("search")
    @classmethod
    def sanitize_search_query(cls, v: Optional[str]) -> Optional[str]:
        """
        Sanitize search query to prevent SQL injection.

        Removes potentially dangerous characters while preserving
        useful search functionality.
        """
        if v is None:
            return None

        # Strip leading/trailing whitespace
        v = v.strip()

        # Return None if empty after stripping
        if not v:
            return None

        # Remove SQL injection patterns (queries will use parameterized ts_query)
        # This is a defense-in-depth measure; parameterized queries are the primary defense
        dangerous_chars = ["'", '"', ";", "--", "/*", "*/", "\\"]
        for char in dangerous_chars:
            v = v.replace(char, "")

        return v if v else None


class FeatureActivationExample(BaseModel):
    """
    Single max-activating example for a feature.

    Supports both legacy (simple token list) and enhanced (context window) formats.
    Enhanced format includes prefix/prime/suffix breakdown with positions.
    """
    model_config = ConfigDict(from_attributes=True)

    # Legacy format (always present for backward compatibility)
    tokens: List[str]
    activations: List[float]
    max_activation: float
    sample_index: int

    # Enhanced context window format (optional, present in new extractions)
    prefix_tokens: Optional[List[str]] = None
    prime_token: Optional[str] = None
    suffix_tokens: Optional[List[str]] = None
    prime_activation_index: Optional[int] = None
    token_positions: Optional[List[int]] = None


class FeatureResponse(BaseModel):
    """
    Response schema for a single feature.

    Contains all feature metadata, statistics, and user annotations.
    """
    model_config = ConfigDict(from_attributes=True)

    id: str
    training_id: Optional[str] = None  # Nullable for external SAE extractions
    extraction_job_id: str
    neuron_index: int
    category: Optional[str] = None
    name: str
    description: Optional[str] = None
    label_source: str
    activation_frequency: float
    #: The same quantity counted BEFORE the junk-token filter. NULL on every
    #: extraction that predates the measurement — those runs genuinely did not
    #: take it, and a default would claim otherwise. Exposed because the ratio
    #: of the two IS the measurement: how much the filter distorts what we
    #: believe about each feature.
    activation_frequency_true: Optional[float] = None
    activation_count_true: Optional[int] = None
    #: DEPRECATED name, kept so existing API consumers do not break. The value
    #: is ACTIVATION CONSISTENCY — see `activation_consistency` below — and it
    #: is not a measure of interpretability: it scores similarity of activation
    #: SHAPE across examples and never inspects which tokens fire, so it pays
    #: MOST for degenerate evidence (r = -0.50 against distinct prime tokens;
    #: 98.8% of single-token features cleared the old "interpretable" bar).
    interpretability_score: float = Field(
        ..., description="Deprecated alias of activation_consistency. Not an interpretability measure."
    )
    max_activation: float
    mean_activation: Optional[float] = None
    is_favorite: bool
    star_color: Optional[str] = None
    notes: Optional[str] = None
    created_at: datetime
    updated_at: datetime

    # NLP Analysis (pre-computed, stored in database)
    nlp_analysis: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Pre-computed NLP analysis results (token analysis, POS, n-grams, clusters)"
    )
    nlp_processed_at: Optional[datetime] = Field(
        default=None,
        description="When NLP analysis was computed"
    )

    # Optional: include one example for preview in list view
    example_context: Optional[FeatureActivationExample] = None

    @computed_field  # type: ignore[prop-decorator]
    @property
    def activation_consistency(self) -> float:
        """How similar the feature's activation SHAPE is across its top examples.

        0.7 x pairwise cosine of binarised activation patterns + 0.3 x a
        sparsity band. It says nothing about whether the feature is
        interpretable, and it is highest for evidence that repeats one token.
        """
        return self.interpretability_score


class FeatureStatistics(BaseModel):
    """Aggregate statistics for a collection of features."""
    model_config = ConfigDict(from_attributes=True)

    total_features: int
    avg_activation_frequency: float


class FeatureListResponse(BaseModel):
    """
    Response schema for paginated feature list.

    Contains features, pagination metadata, and aggregate statistics.
    """
    model_config = ConfigDict(from_attributes=True)

    features: List[FeatureResponse]
    total: int
    limit: int
    offset: int
    statistics: FeatureStatistics


class FeatureDetailResponse(BaseModel):
    """
    Response schema for detailed feature information.

    Extends FeatureResponse with computed statistics and active sample count.
    """
    model_config = ConfigDict(from_attributes=True)

    #: 057 FR-057.44: {decoder_norm, residual_norm_reference, residual_norm_layer, residual_norm_source,
    #: n_positions}. The reference is mean |h| at the SAE's hook over the positions its extraction encoded;
    #: an extraction made before 057 answers null with residual_norm_source "not_recorded".
    steering_scale: Optional[Dict[str, Any]] = None

    id: str
    training_id: Optional[str] = None  # Nullable for external SAE extractions
    extraction_job_id: str
    neuron_index: int
    category: Optional[str] = None
    name: str
    description: Optional[str] = None
    label_source: str
    activation_frequency: float
    #: The same quantity counted BEFORE the junk-token filter. NULL on every
    #: extraction that predates the measurement — those runs genuinely did not
    #: take it, and a default would claim otherwise. Exposed because the ratio
    #: of the two IS the measurement: how much the filter distorts what we
    #: believe about each feature.
    activation_frequency_true: Optional[float] = None
    activation_count_true: Optional[int] = None
    #: DEPRECATED name, kept so existing API consumers do not break. The value
    #: is ACTIVATION CONSISTENCY — see `activation_consistency` below — and it
    #: is not a measure of interpretability: it scores similarity of activation
    #: SHAPE across examples and never inspects which tokens fire, so it pays
    #: MOST for degenerate evidence (r = -0.50 against distinct prime tokens;
    #: 98.8% of single-token features cleared the old "interpretable" bar).
    interpretability_score: float = Field(
        ..., description="Deprecated alias of activation_consistency. Not an interpretability measure."
    )
    max_activation: float
    mean_activation: Optional[float] = None
    is_favorite: bool
    star_color: Optional[str] = None
    notes: Optional[str] = None
    created_at: datetime
    updated_at: datetime

    # NLP Analysis (pre-computed, stored in database)
    nlp_analysis: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Pre-computed NLP analysis results (token analysis, POS, n-grams, clusters)"
    )
    nlp_processed_at: Optional[datetime] = Field(
        default=None,
        description="When NLP analysis was computed"
    )

    # Computed fields
    active_samples: int = Field(
        description="Number of samples where feature activates (computed from activation_frequency)"
    )


class FeatureUpdateRequest(BaseModel):
    """Request schema for updating feature metadata."""
    model_config = ConfigDict(from_attributes=True)

    name: Optional[str] = Field(default=None, max_length=500)
    category: Optional[str] = Field(default=None, max_length=255)
    description: Optional[str] = Field(default=None)
    notes: Optional[str] = Field(default=None)
    # `star_color` LEFT this model (ENH-014 PW3 Q-E1 (a)): it was accepted and applied nowhere, so a PATCH carrying it
    # answered 200 and changed nothing. The star is set by POST /features/{id}/star (`set_feature_star`), which also
    # keeps `is_favorite` in step; the model does not forbid extra keys, so such a PATCH is still ignored.
    # Feature 010: agent provenance + protected-label override.
    # Only 'user' and 'mcp_agent' may be set by callers; other values are service-set.
    label_source: Optional[Literal["user", "mcp_agent"]] = Field(
        default=None, description="Provenance of this edit (user | mcp_agent)"
    )
    override_protected: bool = Field(
        default=False,
        description="Required to edit name/category/description of an aqua-starred (protected) feature",
    )


class LogitLensResponse(BaseModel):
    """Response schema for logit lens analysis."""
    model_config = ConfigDict(from_attributes=True)

    top_tokens: List[str]
    probabilities: List[float]
    interpretation: str
    computed_at: datetime


class CorrelatedFeature(BaseModel):
    """Single correlated feature."""
    model_config = ConfigDict(from_attributes=True)

    feature_id: str
    feature_name: str
    correlation: float
    #: The number the product calls this feature everywhere else ("Feature #13").
    #:
    #: The row used to show `feature_id` alone — `feat_sae_20260223_131023_01619`
    #: — which is an internal key the user has never seen and cannot match to
    #: anything on screen. The index was already in hand here and thrown away.
    neuron_index: Optional[int] = None


class CorrelationsResponse(BaseModel):
    """Response schema for feature correlations analysis.

    NOTE (017 remediation): correlations are computed over a DETERMINISTIC
    subsample (`sampled=true` when the training has more features than
    `sample_size`), not the full feature set — disclosed so results are
    understood as a bounded, reproducible sample rather than exhaustive.
    """
    model_config = ConfigDict(from_attributes=True)

    correlated_features: List[CorrelatedFeature]
    computed_at: datetime
    sampled: bool = False
    sample_size: Optional[int] = None


class AblationResponse(BaseModel):
    """Response schema for ablation analysis.

    NOTE (017 remediation): `method` discloses that this is a STATISTICAL
    ESTIMATE from activation frequency/magnitude/consistency — NOT a model
    forward pass. Real causal ablation lives in the circuit validation tier
    (Feature 017, rung 2). Never present this as causal evidence.
    """
    model_config = ConfigDict(from_attributes=True)

    perplexity_delta: float
    impact_score: float
    baseline_perplexity: float
    ablated_perplexity: float
    computed_at: datetime
    method: str = "statistical_estimate"


class NLPAnalysisRequest(BaseModel):
    """Request schema for triggering NLP analysis."""
    model_config = ConfigDict(from_attributes=True)

    feature_ids: Optional[List[str]] = Field(
        default=None,
        description="Specific feature IDs to analyze. If not provided, analyzes all features."
    )
    batch_size: int = Field(
        default=100,
        ge=10,
        le=500,
        description="Number of features to process in each batch"
    )
    force_reprocess: bool = Field(
        default=False,
        description="If true, reprocess all features even if they already have NLP analysis"
    )


class NLPResetRequest(BaseModel):
    """Request schema for resetting NLP analysis."""
    model_config = ConfigDict(from_attributes=True)

    clear_feature_analysis: bool = Field(
        default=False,
        description="If true, also clear NLP analysis from individual features (start fresh)"
    )


class NLPControlResponse(BaseModel):
    """Response schema for NLP control operations (cancel/reset)."""
    model_config = ConfigDict(from_attributes=True)

    extraction_job_id: str = Field(description="ID of the extraction job")
    action: str = Field(description="Action performed: cancelled, reset")
    previous_status: Optional[str] = Field(description="Previous NLP status before action")
    previous_progress: Optional[float] = Field(description="Previous progress (0-1) before action")
    features_affected: Optional[int] = Field(
        default=None,
        description="Number of features affected (for reset with clear_feature_analysis)"
    )
    message: str = Field(description="Human-readable status message")


class NLPAnalysisStatusResponse(BaseModel):
    """Response schema for NLP analysis task status."""
    model_config = ConfigDict(from_attributes=True)

    task_id: str = Field(description="Celery task ID for tracking progress")
    extraction_job_id: str = Field(description="ID of the extraction job being analyzed")
    status: str = Field(description="Task status: queued, processing, completed, failed")
    message: str = Field(description="Human-readable status message")


class NLPAnalysisResultResponse(BaseModel):
    """Response schema for completed NLP analysis."""
    model_config = ConfigDict(from_attributes=True)

    feature_id: str
    prime_token_analysis: Dict[str, Any] = Field(description="POS tags, NER entities, frequency stats")
    context_patterns: Dict[str, Any] = Field(description="N-grams and pattern analysis")
    activation_stats: Dict[str, Any] = Field(description="Activation value statistics")
    semantic_clusters: List[Dict[str, Any]] = Field(description="Clustered example groups")
    summary_for_prompt: str = Field(description="Formatted summary for LLM prompt inclusion")
    computed_at: datetime

    @computed_field  # type: ignore[prop-decorator]
    @property
    def activation_consistency(self) -> float:
        """How similar the feature's activation SHAPE is across its top examples.

        0.7 x pairwise cosine of binarised activation patterns + 0.3 x a
        sparsity band. It says nothing about whether the feature is
        interpretable, and it is highest for evidence that repeats one token.
        """
        return self.interpretability_score


