"""
Pydantic schemas for SAE management API endpoints.

These schemas define the structure for request/response validation
and serialization for SAE download, upload, and management operations.
"""

from datetime import datetime
from typing import Optional, Dict, Any, List

from pydantic import BaseModel, Field, field_validator, model_validator

from ..models.external_sae import SAESource, SAEStatus, SAEFormat


# ============================================================================
# Base Schemas
# ============================================================================

class SAEBase(BaseModel):
    """Base schema with common SAE fields."""

    name: str = Field(..., min_length=1, max_length=255, description="Display name for the SAE")
    description: Optional[str] = Field(None, max_length=2000, description="Optional description")


# ============================================================================
# HuggingFace Preview/Download Schemas
# ============================================================================

class HFRepoPreviewRequest(BaseModel):
    """Schema for previewing a HuggingFace SAE repository."""

    repo_id: str = Field(..., min_length=1, max_length=500, description="HuggingFace repository ID (e.g., 'google/gemma-scope-2b-pt-res')")
    access_token: Optional[str] = Field(None, description="HuggingFace access token for private repos")

    @field_validator("repo_id")
    @classmethod
    def validate_repo_id(cls, v: str) -> str:
        """Validate HuggingFace repository ID format."""
        if "/" not in v:
            raise ValueError("repo_id must be in format 'username/repo-name'")
        return v


class HFFileInfo(BaseModel):
    """Information about a file in a HuggingFace repository."""

    filepath: str = Field(..., description="File path within repository")
    size_bytes: Optional[int] = Field(None, description="File size in bytes")
    is_sae: bool = Field(False, description="Whether this appears to be an SAE file")
    layer: Optional[int] = Field(None, description="Layer number extracted from filepath (e.g., layer_1 -> 1)")
    sae_format: Optional[str] = Field(None, description="A published layout this file belongs to (dictionary_learning, goodfire), converted on import")
    architecture: Optional[str] = Field(None, description="The published SAE's own class (e.g. BatchTopKSAE)")
    n_features: Optional[int] = Field(None, description="Dictionary size (d_sae), when the files say")
    d_in: Optional[int] = Field(None, description="Input width (the model's hidden size), when the files say")
    k: Optional[int] = Field(None, description="The training k of a top-k SAE, when the files say")
    model_name: Optional[str] = Field(None, description="The model the SAE was trained on, as its files name it")
    hook_point: Optional[str] = Field(None, description="The hook the SAE reads (e.g. blocks.19.hook_resid_post)")
    import_blocker: Optional[str] = Field(None, description="Why importing this SAE would be refused; None when it can be imported")


class HFRepoPreviewResponse(BaseModel):
    """Schema for HuggingFace repository preview response."""

    repo_id: str = Field(..., description="Repository ID")
    repo_type: str = Field("model", description="Repository type (model, dataset, space)")
    description: Optional[str] = Field(None, description="Repository description")
    files: List[HFFileInfo] = Field(..., description="List of files in repository")
    sae_files: List[HFFileInfo] = Field(default_factory=list, description="List of detected SAE files")
    sae_paths: List[str] = Field(..., description="Detected SAE file paths")
    model_name: Optional[str] = Field(None, description="Detected target model name")
    total_size_bytes: Optional[int] = Field(None, description="Total repository size")


class SAEDownloadRequest(BaseModel):
    """Schema for downloading an SAE from HuggingFace."""

    repo_id: str = Field(..., min_length=1, max_length=500, description="HuggingFace repository ID")
    filepath: str = Field(..., min_length=1, max_length=1000, description="Path to SAE within repository")
    name: Optional[str] = Field(None, max_length=255, description="Display name (defaults to repo/path)")
    description: Optional[str] = Field(None, max_length=2000, description="Optional description")
    revision: Optional[str] = Field(None, max_length=255, description="Git revision/branch (defaults to main)")
    access_token: Optional[str] = Field(None, description="HuggingFace access token for private repos")
    model_name: Optional[str] = Field(None, max_length=255, description="Target model name for compatibility checking")
    model_id: Optional[str] = Field(None, max_length=255, description="ID of local model to link for steering (from Models panel)")

    @field_validator("repo_id")
    @classmethod
    def validate_repo_id(cls, v: str) -> str:
        """Validate HuggingFace repository ID format."""
        if "/" not in v:
            raise ValueError("repo_id must be in format 'username/repo-name'")
        return v


# ============================================================================
# SAE Upload Schemas
# ============================================================================

class SAEUploadRequest(BaseModel):
    """Schema for uploading an SAE to HuggingFace."""

    sae_id: str = Field(..., description="Local SAE ID to upload")
    repo_id: str = Field(..., min_length=1, max_length=500, description="Target HuggingFace repository ID")
    filepath: str = Field(..., min_length=1, max_length=1000, description="Path within repository to upload to")
    access_token: Optional[str] = Field(
        None,
        description=(
            "HuggingFace token with write permissions. Optional: when omitted, the stored "
            "(Settings → API Keys) or environment token is used, the same way the preview "
            "and download routes already resolve theirs."
        ),
    )
    create_repo: bool = Field(False, description="Create repository if it doesn't exist")
    private: bool = Field(False, description="Make repository private (only if creating)")
    commit_message: Optional[str] = Field("Upload SAE", max_length=500, description="Commit message")

    @field_validator("repo_id")
    @classmethod
    def validate_repo_id(cls, v: str) -> str:
        """Validate HuggingFace repository ID format."""
        if "/" not in v:
            raise ValueError("repo_id must be in format 'username/repo-name'")
        return v


class SAEUploadResponse(BaseModel):
    """Schema for SAE upload response."""

    sae_id: str = Field(..., description="Local SAE ID that was uploaded")
    repo_id: str = Field(..., description="HuggingFace repository ID")
    filepath: str = Field(..., description="Path within repository")
    url: str = Field(..., description="URL to uploaded SAE")
    commit_hash: Optional[str] = Field(None, description="Git commit hash")


# ============================================================================
# Local SAE Import Schemas
# ============================================================================

class SAEImportFromTrainingRequest(BaseModel):
    """Schema for importing SAE(s) from a completed training job.

    For multi-layer/multi-hook trainings, can import:
    - All SAEs: import_all=True (default)
    - Specific SAEs: import_all=False with layers and/or hook_types specified
    """

    training_id: str = Field(..., description="Training job ID to import from")
    name: Optional[str] = Field(None, max_length=255, description="Display name; when several SAEs are imported each gets its (L<layer>-<hook>) suffix unless the name already ends with it. Omitted: each SAE's at-a-glance name")
    description: Optional[str] = Field(None, max_length=2000, description="Optional description")
    import_all: bool = Field(True, description="Import all available SAEs (default: True)")
    layers: Optional[List[int]] = Field(None, description="Specific layers to import (if import_all=False)")
    hook_types: Optional[List[str]] = Field(None, description="Specific hook types to import (if import_all=False)")


class SAEImportFromFileRequest(BaseModel):
    """Schema for importing an SAE from local file."""

    file_path: str = Field(..., min_length=1, max_length=1000, description="Local path to SAE file")
    name: Optional[str] = Field(None, min_length=1, max_length=255, description="Display name (defaults to the at-a-glance name built from the SAE's fields)")
    description: Optional[str] = Field(None, max_length=2000, description="Optional description")
    format: SAEFormat = Field(SAEFormat.COMMUNITY_STANDARD, description="SAE file format")
    model_name: Optional[str] = Field(None, max_length=255, description="Target model name")
    layer: Optional[int] = Field(None, ge=0, description="Target layer")


# ============================================================================
# Available SAEs from Training Schemas
# ============================================================================

class AvailableSAEInfo(BaseModel):
    """Info about an available SAE in a training checkpoint."""

    layer: int = Field(..., description="Layer index")
    hook_type: str = Field(..., description="Hook type (e.g., 'hook_resid_pre')")
    path: str = Field(..., description="Path within checkpoint directory")
    size_bytes: Optional[int] = Field(None, description="SAE file size in bytes")


class ImportedSAEInfo(BaseModel):
    """Info about an already-imported SAE from a training."""

    layer: int = Field(..., description="Layer index")
    hook_type: str = Field(..., description="Hook type (e.g., 'hook_resid_pre')")
    sae_id: str = Field(..., description="ID of the imported SAE in the repository")
    sae_name: str = Field(..., description="Name of the imported SAE")
    imported_at: Optional[str] = Field(None, description="When the SAE was imported")


class TrainingAvailableSAEsResponse(BaseModel):
    """Response listing available SAEs in a completed training."""

    training_id: str = Field(..., description="Training ID")
    available_saes: List[AvailableSAEInfo] = Field(..., description="Available SAEs for import")
    imported_saes: List[ImportedSAEInfo] = Field(default_factory=list, description="Already imported SAEs")
    total_count: int = Field(..., description="Total SAE count (available + imported)")


# ============================================================================
# SAE Response Schemas
# ============================================================================

class SAEResponse(SAEBase):
    """Schema for SAE response."""

    id: str = Field(..., description="Unique SAE identifier")
    source: SAESource = Field(..., description="Source type (huggingface, local, trained)")
    status: SAEStatus = Field(..., description="Current status")

    # HuggingFace source info
    hf_repo_id: Optional[str] = Field(None, description="HuggingFace repository ID")
    hf_filepath: Optional[str] = Field(None, description="Path within HF repository")
    hf_revision: Optional[str] = Field(None, description="Git revision")

    # Training source info
    training_id: Optional[str] = Field(None, description="Source training job ID")

    # Model compatibility
    model_name: Optional[str] = Field(None, description="Target model name")
    model_id: Optional[str] = Field(None, description="Linked model ID")

    # SAE architecture info
    layer: Optional[int] = Field(None, description="Target layer")
    hook_type: Optional[str] = Field(None, description="Hook type (e.g., hook_resid_pre, hook_mlp_out)")
    n_features: Optional[int] = Field(None, description="Number of features (latent dim)")
    d_model: Optional[int] = Field(None, description="Model dimension")
    architecture: Optional[str] = Field(None, description="SAE architecture type")

    # Format and storage
    format: SAEFormat = Field(..., description="SAE file format")
    local_path: Optional[str] = Field(None, description="Local storage path")
    file_size_bytes: Optional[int] = Field(None, description="File size in bytes")

    # Progress and status
    progress: float = Field(0.0, description="Download/upload progress (0-100)")
    error_message: Optional[str] = Field(None, description="Error message if status is ERROR")

    # Metadata
    sae_metadata: Dict[str, Any] = Field(default_factory=dict, description="Additional metadata")

    #: services/sae_naming.py's name for this row, offered by "use suggested name" (UI) and
    #: manage_sae rename with use_suggested_name (MCP). Built from the row's fields alone.
    suggested_name: Optional[str] = Field(None, description="The at-a-glance name built from this SAE's own fields (model · layer site · architecture · width · source)")

    # Timestamps
    created_at: datetime = Field(..., description="Record creation timestamp")
    updated_at: datetime = Field(..., description="Record last update timestamp")
    downloaded_at: Optional[datetime] = Field(None, description="Download completion timestamp")

    model_config = {
        "from_attributes": True,
    }


    @model_validator(mode="wrap")
    @classmethod
    def _with_suggested_name(cls, value: Any, handler: Any) -> "SAEResponse":
        built = handler(value)
        if built.suggested_name is None:
            from ..services.sae_naming import default_sae_name

            built.suggested_name = default_sae_name(built, model_repo_id=_loaded_model_repo(value)) or None
        return built


def _loaded_model_repo(value: Any) -> Optional[str]:
    """The linked model's repo id when the ORM row already holds it; never triggers a lazy load."""
    try:
        from sqlalchemy import inspect as sa_inspect
        from sqlalchemy.orm.base import NO_VALUE

        state = sa_inspect(value, raiseerr=False)
        if state is None or "model" not in state.attrs.keys():
            return None
        model = state.attrs.model.loaded_value
        return None if model is NO_VALUE or model is None else getattr(model, "repo_id", None)
    except Exception:
        return None


class SAEUpdateRequest(BaseModel):
    """PATCH /saes/{id}: rename an SAE or change its description."""

    model_config = {"extra": "forbid"}

    name: Optional[str] = Field(None, min_length=1, max_length=255, description="New display name")
    description: Optional[str] = Field(None, max_length=2000, description="New description ('' clears it)")
    use_suggested_name: bool = Field(False, description="Set the name to the SAE's suggested_name (refused with a name)")

    @field_validator("name")
    @classmethod
    def _name_not_blank(cls, value: Optional[str]) -> Optional[str]:
        """A name of only spaces would show as a blank card (review 2026-12-14): refuse it, trim the rest."""
        if value is None:
            return None
        if not value.strip():
            raise ValueError("name must not be blank")
        return value.strip()


class SAEListResponse(BaseModel):
    """Schema for paginated list of SAEs."""

    data: List[SAEResponse] = Field(..., description="List of SAEs")
    pagination: Dict[str, Any] = Field(..., description="Pagination metadata")


class SAEImportFromTrainingResponse(BaseModel):
    """Response schema for importing SAEs from training."""

    imported_count: int = Field(..., description="Number of SAEs imported")
    sae_ids: List[str] = Field(..., description="List of created SAE IDs")
    saes: List[SAEResponse] = Field(..., description="List of created SAE objects")
    training_id: str = Field(..., description="Source training ID")
    message: str = Field(..., description="Summary message")


class SAEDownloadProgressResponse(BaseModel):
    """Schema for SAE download progress update."""

    sae_id: str = Field(..., description="SAE ID")
    status: SAEStatus = Field(..., description="Current status")
    progress: float = Field(..., description="Download progress (0-100)")
    bytes_downloaded: Optional[int] = Field(None, description="Bytes downloaded so far")
    total_bytes: Optional[int] = Field(None, description="Total bytes to download")
    speed_bytes_per_sec: Optional[int] = Field(None, description="Download speed")


# ============================================================================
# SAE Feature Browser Schemas (for Steering integration)
# ============================================================================

class SAEFeatureSummary(BaseModel):
    """Summary of a single SAE feature for the feature browser."""

    feature_idx: int = Field(..., description="Feature index")
    layer: int = Field(..., description="Layer this feature is from")
    label: Optional[str] = Field(None, description="Feature label from labeling")
    activation_count: Optional[int] = Field(None, description="Number of activations")
    mean_activation: Optional[float] = Field(None, description="Mean activation value")
    max_activation: Optional[float] = Field(None, description="Maximum activation value")
    activation_frequency: Optional[float] = Field(None, description="Fraction of tokens where the feature is active (Feature 011: powers steering auto-baseline)")
    top_tokens: List[str] = Field(default_factory=list, description="Top activating tokens")
    neuronpedia_url: Optional[str] = Field(None, description="Neuronpedia link if available")
    feature_id: Optional[str] = Field(None, description="Database feature ID if extracted")


class SAEFeatureBrowserResponse(BaseModel):
    """Schema for browsing features in an SAE."""

    sae_id: str = Field(..., description="SAE ID")
    n_features: int = Field(..., description="Total number of features")
    features: List[SAEFeatureSummary] = Field(..., description="List of feature summaries")
    pagination: Dict[str, Any] = Field(..., description="Pagination metadata")


