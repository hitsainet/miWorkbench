"""
Pydantic schemas for Dataset API endpoints.

These schemas define the structure for request/response validation
and serialization for all dataset-related API operations.
"""

from datetime import datetime
from typing import Optional, Dict, Any, List, Union, Literal
from uuid import UUID

from pydantic import BaseModel, Field, field_validator, field_serializer, ValidationError

from src.api.answers_code_sets import code_set

from ..models.dataset import DatasetStatus
from .metadata import DatasetMetadata


class DatasetBase(BaseModel):
    """Base schema with common dataset fields."""

    name: str = Field(..., min_length=1, max_length=255, description="Dataset name")
    source: str = Field(..., min_length=1, max_length=50, description="Source type: HuggingFace, Local, or Custom")


class DatasetCreate(DatasetBase):
    """Schema for creating a new dataset."""

    hf_repo_id: Optional[str] = Field(None, max_length=255, description="HuggingFace repository ID")
    raw_path: Optional[str] = Field(None, max_length=512, description="Path to raw dataset files")
    metadata: Optional[Dict[str, Any]] = Field(default_factory=dict, description="Additional metadata")

    # Tokenization filter configuration
    tokenization_filter_enabled: bool = Field(False, description="Enable sample filtering during tokenization")
    tokenization_filter_mode: Literal["minimal", "conservative"] = Field("conservative", description="Filter mode: minimal or conservative")
    tokenization_junk_ratio_threshold: float = Field(0.7, ge=0.0, le=1.0, description="Junk ratio threshold (0.0-1.0)")


class DatasetPatchRequest(BaseModel):
    """The user-editable subset of a dataset — the PATCH body.

    See the MIS-E2E-106 note below. `DatasetUpdate` is the INTERNAL shape and
    keeps `status`, `progress`, `raw_path`, `num_samples`, `size_bytes` and
    `metadata`, because the download and tokenization paths legitimately write
    them through it. None of those belongs in a request body:

      * `status` defeats the in-flight guards and the lifecycle,
      * `progress` / `num_samples` / `size_bytes` falsify the record,
      * `raw_path` was an arbitrary-deletion primitive (MIS-E2E-071),
      * `metadata` carries `task_id`, so overwriting it orphans the running job.

    `extra="forbid"` so a caller learns their field was rejected instead of
    having it silently dropped.
    """

    model_config = {"extra": "forbid"}

    name: Optional[str] = Field(None, min_length=1, max_length=255)
    tokenization_filter_enabled: Optional[bool] = Field(
        None, description="Enable sample filtering during tokenization"
    )
    tokenization_filter_mode: Optional[
        Literal["minimal", "conservative", "standard", "aggressive", "strict"]
    ] = Field(None, description="Filter mode")
    tokenization_junk_ratio_threshold: Optional[float] = Field(
        None, ge=0.0, le=1.0, description="Junk ratio threshold (0.0-1.0)"
    )


class DatasetUpdate(BaseModel):
    """Schema for updating an existing dataset."""

    name: Optional[str] = Field(None, min_length=1, max_length=255)
    status: Optional[str] = Field(None, pattern="^(downloading|processing|ready|error)$")
    progress: Optional[float] = Field(None, ge=0, le=100)
    error_message: Optional[str] = None
    raw_path: Optional[str] = Field(None, max_length=512)
    num_samples: Optional[int] = Field(None, ge=0)
    size_bytes: Optional[int] = Field(None, ge=0)
    metadata: Optional[Union[DatasetMetadata, Dict[str, Any]]] = Field(
        None,
        description="Dataset metadata (validated structure or raw dict for backwards compatibility)"
    )
    tokenization_filter_enabled: Optional[bool] = Field(None, description="Enable sample filtering during tokenization")
    tokenization_filter_mode: Optional[Literal["minimal", "conservative", "standard", "aggressive", "strict"]] = Field(None, description="Filter mode: minimal, conservative, standard, aggressive, or strict")
    tokenization_junk_ratio_threshold: Optional[float] = Field(None, ge=0.0, le=1.0, description="Junk ratio threshold (0.0-1.0)")

    @field_validator("metadata", mode="before")
    @classmethod
    def validate_metadata(cls, v):
        """
        Validate metadata structure if provided.

        Attempts to validate against DatasetMetadata schema for structured validation.
        Falls back to raw dict for backwards compatibility with existing data.
        """
        if v is None:
            return None

        # If already a DatasetMetadata instance, return as-is
        if isinstance(v, DatasetMetadata):
            return v

        # If it's a dict, check if it looks like structured metadata
        if isinstance(v, dict):
            # Check if dict has any of the expected metadata top-level keys
            expected_keys = {"schema", "tokenization", "download"}
            has_expected_structure = any(key in v for key in expected_keys)

            if has_expected_structure:
                # Try to validate structured metadata
                try:
                    validated = DatasetMetadata(**v)
                    return validated.model_dump(by_alias=True)  # Return as dict with aliases
                except ValidationError as e:
                    # For backwards compatibility, allow raw dicts
                    # Log validation errors for debugging but don't fail
                    import logging
                    logger = logging.getLogger(__name__)
                    logger.warning(
                        f"Metadata validation failed, storing as raw dict: {e.error_count()} errors. "
                        f"First error: {e.errors()[0] if e.errors() else 'unknown'}"
                    )
                    return v
            else:
                # Unstructured metadata (no expected keys) - keep as raw dict
                return v

        return v


class DatasetResponse(DatasetBase):
    """Schema for dataset response."""

    id: UUID = Field(..., description="Unique dataset identifier")
    hf_repo_id: Optional[str] = Field(None, description="HuggingFace repository ID")
    status: str = Field(..., description="Current processing status")
    progress: Optional[float] = Field(None, description="Download/processing progress (0-100)")
    error_message: Optional[str] = Field(None, description="Error message if status is ERROR")
    raw_path: Optional[str] = Field(None, description="Path to raw dataset files")
    revision: Optional[str] = Field(
        None,
        description=(
            "Hugging Face commit (40 hex characters) the files were downloaded at. "
            "null = revision not recorded (downloaded before pinning existed); never 'latest'."
        ),
    )
    num_samples: Optional[int] = Field(None, description="Total number of samples in raw dataset")
    size_bytes: Optional[int] = Field(None, description="Total size in bytes")
    metadata: Dict[str, Any] = Field(
        default_factory=dict,
        description="Additional metadata",
        validation_alias="extra_metadata"  # Read from extra_metadata attribute
    )
    created_at: datetime = Field(..., description="Record creation timestamp")
    updated_at: datetime = Field(..., description="Record last update timestamp")

    # Tokenization filter configuration
    tokenization_filter_enabled: bool = Field(False, description="Enable sample filtering during tokenization")
    tokenization_filter_mode: str = Field("conservative", description="Filter mode: minimal or conservative")
    tokenization_junk_ratio_threshold: float = Field(0.7, description="Junk ratio threshold (0.0-1.0)")

    # Relationship - tokenizations for this dataset
    tokenizations: Optional[list['DatasetTokenizationResponse']] = Field(None, description="List of tokenizations for this dataset")

    @field_serializer('status')
    def serialize_status(self, status: DatasetStatus | str, _info) -> str:
        """Serialize status enum to lowercase value for frontend compatibility."""
        if isinstance(status, DatasetStatus):
            return status.value  # Returns "downloading" for frontend enum
        return str(status).lower() if status else status

    model_config = {
        "from_attributes": True,  # Enable ORM mode for SQLAlchemy models
        "populate_by_name": True,  # Allow populating by field name or alias
    }


class DatasetListResponse(BaseModel):
    """Schema for paginated list of datasets."""

    data: list[DatasetResponse] = Field(..., description="List of datasets")
    pagination: Dict[str, Any] = Field(..., description="Pagination metadata")


class DatasetDownloadRequest(BaseModel):
    """Schema for HuggingFace dataset download request."""

    repo_id: str = Field(..., min_length=1, description="HuggingFace repository ID (e.g., 'roneneldan/TinyStories')")
    access_token: Optional[str] = Field(None, description="HuggingFace access token for gated datasets")
    split: Optional[str] = Field(None, description="Dataset split to download (e.g., 'train', 'validation', 'test')")
    config: Optional[str] = Field(None, description="Dataset configuration name (e.g., 'en', 'zh') for datasets with multiple configs")
    #: Feature 035 (XR-3, FR-1). miDataworks probes for THIS property name in miWorkbench's served
    #: OpenAPI (`DatasetDownloadRequest.properties.revision`) — renaming it silently turns its
    #: pinned send off. Pinned by `test_dataworks_provenance_names.py`.
    revision: Optional[str] = Field(
        None,
        description=(
            "Hub ref: commit, branch or tag; resolved to a commit before anything is created. "
            "Empty = the default branch's current head, which is resolved and recorded too."
        ),
        max_length=255,
    )

    @field_validator("revision", mode="before")
    @classmethod
    def blank_revision_is_none(cls, v: Any) -> Any:
        """A form that submits an empty field means "no ref", not a ref named ''."""
        if isinstance(v, str) and not v.strip():
            return None
        return v.strip() if isinstance(v, str) else v

    @field_validator("repo_id")
    @classmethod
    def validate_repo_id(cls, v: str) -> str:
        """Validate HuggingFace repository ID format."""
        if "/" not in v:
            raise ValueError("repo_id must be in format 'username/dataset-name'")
        return v


class DatasetTokenizeRequest(BaseModel):
    """Schema for dataset tokenization request."""

    model_id: str = Field(..., min_length=1, description="Model ID whose tokenizer will be used for tokenization")
    max_length: int = Field(2048, ge=1, le=8192, description="Maximum sequence length in tokens")
    stride: int = Field(0, ge=0, description="Sliding window stride for long sequences (0 = no overlap)")
    padding: Literal["max_length", "longest", "do_not_pad"] = Field(
        "max_length",
        description="Padding strategy: 'max_length' pads to max_length, 'longest' pads to longest in batch, 'do_not_pad' disables padding"
    )
    truncation: Literal["longest_first", "only_first", "only_second", "do_not_truncate"] = Field(
        "longest_first",
        description="Truncation strategy: 'longest_first' truncates longest sequence first, 'only_first' truncates only first sequence, 'only_second' truncates only second sequence, 'do_not_truncate' disables truncation"
    )
    add_special_tokens: bool = Field(
        True,
        description="Add special tokens (BOS, EOS, PAD, etc.) - Recommended for most models"
    )
    return_attention_mask: bool = Field(
        True,
        description="Return attention mask - Set to False to save memory if model doesn't use attention masks"
    )
    enable_cleaning: bool = Field(
        False,
        description=(
            "Rewrite text before tokenizing: strip HTML tags and URLs, collapse "
            "interior runs of spaces, cap repeated punctuation. OFF by default: "
            "SAE training data should be the text the model actually reads. "
            "Measured 2026-09-12 with it on, stored OpenWebText and OpenHermes "
            "tokenizations held no newline tokens at all (0 of 614,400 sampled), "
            "chat turn markers were stripped, and code lost its line breaks and "
            "indentation. Leave it off for code and chat."
        ),
    )
    tokenization_filter_enabled: bool = Field(
        False,
        description="Enable sample filtering during tokenization (Stage 1 filtering) - Filters out low-quality samples based on junk ratio threshold"
    )
    tokenization_filter_mode: Literal["minimal", "conservative", "standard", "aggressive", "strict"] = Field(
        "conservative",
        description="Filter mode: 'minimal' (only control chars), 'conservative' (+ whitespace), 'standard' (+ punctuation), 'aggressive' (+ short tokens), 'strict' (+ ALL punctuation)"
    )
    tokenization_junk_ratio_threshold: float = Field(
        0.7,
        ge=0.0,
        le=1.0,
        description="Junk ratio threshold for filtering samples (0.0-1.0). Samples with junk ratio above this threshold are filtered out. Higher values = more permissive."
    )
    remove_all_punctuation: bool = Field(
        False,
        description="Remove ALL punctuation characters from tokens (overrides filter_mode setting)"
    )
    custom_filter_chars: Optional[str] = Field(
        None,
        max_length=255,
        description="Custom characters to filter from tokens (e.g., '~@#$%')"
    )
    text_column: Optional[str] = Field(
        None,
        max_length=255,
        description=(
            "Column to read text from. Omit to auto-detect. Auto-detection falls "
            "back to the first text-like column, which is how Bloomberg was "
            "tokenized on 'Headline' (mean 17 tokens) while 'Article' (mean 464) "
            "went unused."
        ),
    )
    chat_format: Literal["auto", "chat_template", "plain", "none"] = Field(
        "auto",
        description=(
            "How to render conversation columns. 'chat_template' uses the "
            "tokenizer's own template so the SAE sees the model's real turn "
            "delimiters; 'plain' concatenates content with no role markers; "
            "'auto' picks the template when the tokenizer has one. Do NOT wrap "
            "raw web text in a chat template."
        ),
    )
    pack_sequences: bool = Field(
        False,
        description=(
            "Concatenate documents into full max_length blocks instead of padding "
            "each one. For short-document corpora this is the difference between "
            "~3% and ~99% real-token occupancy."
        ),
    )
    shuffle: bool = Field(
        True,
        description=(
            "Permute the packed blocks before writing them. ON by default, because "
            "activation extraction reads a PREFIX of the tokenized dataset "
            "(select(range(max_samples))): without a shuffle every extraction sees "
            "the same opening slice. Measured 2026-09-17, OpenHermes-2.5 is written "
            "one source at a time, so its first 10% of rows holds 2 of its 15 "
            "sources. Turn it off only to reproduce an ordered tokenization "
            "deliberately."
        ),
    )
    shuffle_seed: Optional[int] = Field(
        None,
        ge=0,
        description=(
            "Seed for the block permutation. Omit it and one is derived from "
            "(dataset, model, max_length) and recorded on the row, so the order is "
            "reproducible either way. 0 is a legitimate seed, not a sentinel."
        ),
    )

    @field_validator("stride")
    @classmethod
    def validate_stride(cls, v: int, info) -> int:
        """Validate that stride is less than or equal to max_length."""
        max_length = info.data.get("max_length", 2048)
        if v > max_length:
            raise ValueError(f"stride ({v}) must be less than or equal to max_length ({max_length})")
        return v


class TokenizePreviewRequest(BaseModel):
    """Schema for tokenization preview request."""

    tokenizer_name: str = Field(..., min_length=1, description="HuggingFace tokenizer name")
    text: str = Field(..., min_length=1, max_length=1000, description="Text to tokenize (max 1000 chars)")
    max_length: int = Field(512, ge=1, le=8192, description="Maximum sequence length")
    padding: Literal["max_length", "longest", "do_not_pad"] = Field("max_length", description="Padding strategy")
    truncation: Literal["longest_first", "only_first", "only_second", "do_not_truncate"] = Field("longest_first", description="Truncation strategy")
    add_special_tokens: bool = Field(True, description="Add special tokens (BOS, EOS, etc.)")
    return_attention_mask: bool = Field(True, description="Return attention mask")


class TokenInfo(BaseModel):
    """Information about a single token."""

    id: int = Field(..., description="Token ID")
    text: str = Field(..., description="Token text")
    type: Literal["special", "regular"] = code_set("tokenize_preview_token_type", description="Token type")
    position: int = Field(..., ge=0, description="Position in sequence")


class TokenizePreviewResponse(BaseModel):
    """Schema for tokenization preview response."""

    tokens: list[TokenInfo] = Field(..., description="List of tokens with metadata")
    attention_mask: Optional[list[int]] = Field(None, description="Attention mask (if requested)")
    token_count: int = Field(..., ge=0, description="Total number of tokens")
    sequence_length: int = Field(..., ge=0, description="Length of tokenized sequence")
    special_token_count: int = Field(..., ge=0, description="Number of special tokens")


class DatasetTokenizationResponse(BaseModel):
    """Schema for dataset tokenization response."""

    id: str = Field(..., description="Unique tokenization identifier")
    dataset_id: UUID = Field(..., description="Parent dataset ID")
    model_id: str = Field(..., description="Model whose tokenizer was used")
    max_length: int = Field(512, description="Maximum sequence length used for tokenization")
    tokenized_path: Optional[str] = Field(None, description="Path to tokenized dataset files")
    tokenizer_repo_id: str = Field(..., description="HuggingFace tokenizer repository ID")
    vocab_size: Optional[int] = Field(None, description="Vocabulary size for this tokenization")
    num_tokens: Optional[int] = Field(None, description="Total number of tokens in tokenized dataset")
    avg_seq_length: Optional[float] = Field(None, description="Average sequence length in tokens")
    status: str = Field(..., description="Current tokenization status")
    progress: Optional[float] = Field(None, description="Tokenization progress (0-100)")
    error_message: Optional[str] = Field(None, description="Error message if status is ERROR")
    celery_task_id: Optional[str] = Field(None, description="Celery task ID for async tokenization")
    created_at: datetime = Field(..., description="Record creation timestamp")
    updated_at: datetime = Field(..., description="Record last update timestamp")
    completed_at: Optional[datetime] = Field(None, description="Timestamp when tokenization completed")
    remove_all_punctuation: bool = Field(False, description="If true, removes ALL punctuation characters from tokens")
    custom_filter_chars: Optional[str] = Field(None, description="Custom characters to filter (e.g., '~@#$%')")

    # ── How this tokenization was built ─────────────────────────────────────
    #
    # All eight were RECORDED AND UNREADABLE: the columns exist on the row and
    # no caller could ever see them, so "is this corpus shuffled?" or "which
    # column was it tokenized on?" could only be answered by opening the
    # database. Surfacing only the two new ones would be the "fixed one
    # representative, never generalized" pattern this repo keeps recording.
    #
    # Every one is Optional with a None default, because NULL means NOT RECORDED
    # for every row written before its column existed. A response that defaulted
    # them to a concrete value would make historical rows assert a provenance
    # they never had — the same misattribution the columns were added to stop.
    text_column: Optional[str] = Field(None, description="Column the text was read from. NULL means auto-detected.")
    chat_format: Optional[str] = Field(None, description="How conversation columns were rendered. NULL means not recorded.")
    pack_sequences: Optional[bool] = Field(None, description="Whether documents were concatenated into full blocks. NULL means not recorded.")
    padding: Optional[str] = Field(None, description="Padding strategy actually used. NULL means not recorded.")
    truncation: Optional[str] = Field(None, description="Truncation strategy actually used. NULL means not recorded.")
    add_special_tokens: Optional[bool] = Field(None, description="Whether BOS/EOS were added. NULL means not recorded.")
    shuffled: Optional[bool] = Field(
        None,
        description=(
            "Whether the packed blocks were permuted before being written. NULL "
            "means not recorded — every tokenization built before this column is "
            "in fact unshuffled, but must not claim a shuffle it never had."
        ),
    )
    shuffle_seed: Optional[int] = Field(
        None,
        description=(
            "Seed of the permutation actually used, so the block order is "
            "reproducible. 0 is a legitimate seed, never a sentinel."
        ),
    )

    model_config = {
        "from_attributes": True,  # Enable ORM mode for SQLAlchemy models
    }


class DatasetTokenizationListResponse(BaseModel):
    """Schema for list of dataset tokenizations."""

    data: list[DatasetTokenizationResponse] = Field(..., description="List of tokenizations")
    total: int = Field(..., ge=0, description="Total number of tokenizations")


class DatasetRow(BaseModel):
    """One row of a downloaded dataset, by its position in the split."""

    position: int
    #: The projected columns' cells, each cut at `max_cell_chars` (a non-string cell is cut as its JSON text).
    values: Dict[str, Any]
    #: The columns whose cell was cut on this row.
    truncated: List[str]


class DatasetRows(BaseModel):
    """One page of a DOWNLOADED dataset's rows, read with no probe dataset view (ENH-010 FU-7a).

    A separate shape from `DatasetResponse` (one answer shape per tool) and from the UI's `/samples` page (page
    numbers, unbounded cells, a Hub fallback and token decoding). Reads only the files on disk.
    """

    dataset_id: str
    name: str
    revision: Optional[str]
    #: The split read (null for a download with no split names) and every split the download has.
    split: Optional[str]
    splits: List[str]
    #: Every column of the split, and the ones this page returns.
    columns: List[str]
    returned_columns: List[str]
    total: int
    offset: int
    limit: int
    next_offset: Optional[int]
    max_cell_chars: int
    rows: List[DatasetRow]
