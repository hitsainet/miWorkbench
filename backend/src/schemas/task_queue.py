"""
Task Queue Pydantic schemas.

This module defines the request and response schemas for task queue operations.
"""

from typing import Optional, Dict, Any, List
from pydantic import BaseModel, ConfigDict, Field, model_validator


class TaskQueueBase(BaseModel):
    """Base schema for task queue entries."""
    task_type: str = Field(..., description="Type of task (download, training, extraction, tokenization)")
    entity_id: str = Field(..., description="ID of the entity being processed")
    entity_type: str = Field(..., description="Type of entity (model, dataset, training, extraction)")
    status: str = Field(..., description="Task status (queued, running, failed, completed, cancelled)")


class TaskQueueCreate(TaskQueueBase):
    """Schema for creating a new task queue entry."""
    task_id: Optional[str] = Field(None, description="Celery task ID")
    retry_params: Optional[Dict[str, Any]] = Field(None, description="Parameters for retry")


class TaskQueueUpdate(BaseModel):
    """Schema for updating a task queue entry."""
    status: Optional[str] = Field(None, description="New status")
    progress: Optional[float] = Field(None, ge=0, le=100, description="Progress percentage")
    error_message: Optional[str] = Field(None, description="Error message")


class FitProgressDetail(BaseModel):
    """A running J-Lens fit's convergence reading, written on its task-queue row each prompt
    (`services/fit_convergence.py`). Other kinds of task leave `progress_detail` null."""

    model_config = ConfigDict(extra="allow")

    kind: Optional[str] = Field(None, description="jlens_fit")
    prompts_seen: Optional[int] = Field(None, description="Prompts counted into the lens so far (earlier runs of a "
                                        "continued part included)")
    total_prompts: Optional[int] = Field(None, description="The cumulative target prompt count")
    last_delta: Optional[float] = Field(None, description="The stop rule's value: the running mean's relative "
                                        "change, the MEAN over the fitted source layers (the reference's "
                                        "mean_rel_change); for window_mean, the mean of the last stop_window of "
                                        "those (null until the first window has filled)")
    convergence_delta: Optional[float] = Field(None, description="The threshold `last_delta` must fall under")
    delta_ratio: Optional[float] = Field(None, description="last_delta / convergence_delta; under 1 once the stop "
                                         "rule's value is below the threshold")
    stop_rule: Optional[str] = Field(None, description="window_mean, running_mean or fixed_count")
    stop_window: Optional[int] = Field(None, description="The stop rule's window, in prompts")
    converged: Optional[bool] = Field(None, description="Whether the stop rule is met")
    split_half_delta: Optional[float] = Field(None, description="Split-half disagreement, a diagnostic; never "
                                              "stops the fit")
    prompts_skipped: Optional[int] = Field(None, description="Prompts skipped as too short")
    max_layer_change: Optional[float] = Field(None, description="A DIAGNOSTIC: the largest single source layer's "
                                              "change at the last prompt; never stops the fit")
    projected_converged_at_prompt: Optional[int] = Field(
        None, description="AN ESTIMATE, not a promise: the prompt count at which the stop rule's value is projected "
        "to reach the threshold, assuming it falls as c/n (c fitted by least squares over recent readings; "
        "n* = c / convergence_delta). Null before 100 prompts or when it cannot be estimated")


class TaskQueueData(BaseModel):
    """Schema for task queue entry data."""
    id: str
    task_id: Optional[str]
    task_type: str
    entity_id: str
    entity_type: str
    status: str
    progress: Optional[float]
    error_message: Optional[str]
    progress_detail: Optional[FitProgressDetail] = Field(
        None, description="A running J-Lens fit's convergence reading (prompts, delta vs threshold, a projected "
        "prompt count), kept on the row so it survives a reload; null for every other kind of task and before "
        "the fit's first prompt")
    retry_params: Optional[Dict[str, Any]]
    retry_count: int
    can_retry: bool = Field(
        True,
        description="False for rows federated from other job tables (read-only in this API)",
    )
    retryable: bool = Field(
        False,
        description="Whether POST /task-queue/{id}/retry would accept this row now (the route's own check: "
        "a failed row of a task type it can re-dispatch); false for every other row, which is re-run "
        "from its own page",
    )
    gpu_uuid: Optional[str] = Field(
        None, description="The GPU (UUID) the task ran on, recorded when it started; null before then"
    )
    result: Optional[Dict[str, Any]] = Field(
        None,
        description="A finished J-space task's own result (e.g. an acquisition's weight_identity, bytes_identical, "
        "lens_id and validation), kept past the one-hour Celery expiry; on GET /task-queue/{id} only. A result over "
        "256 KB keeps its top-level scalars with omitted: true; read it whole with the task's own poll tool. Null "
        "while it runs, for a task that failed, and for every other kind of task",
    )
    gpu_uuids: Optional[List[str]] = Field(
        None,
        description="Every GPU (UUID) of a task whose model was split across GPUs, most free first "
        "(the first is gpu_uuid; layers fill them in CUDA index order); "
        "null for a single-GPU task",
    )
    created_at: Optional[str]
    started_at: Optional[str]
    completed_at: Optional[str]
    updated_at: Optional[str]
    entity_info: Optional[Dict[str, Any]] = Field(None, description="Information about the associated entity")

    model_config = ConfigDict(from_attributes=True)

    @model_validator(mode="after")
    def _redact_sensitive_retry_params(self) -> "TaskQueueData":
        """Strip credentials from retry_params before they leave the backend."""
        if self.retry_params:
            self.retry_params = {
                k: v for k, v in self.retry_params.items()
                if k not in {"access_token", "api_key", "token", "password", "secret"}
            }
        return self


class TaskQueueResponse(BaseModel):
    """Schema for single task queue entry response."""
    data: TaskQueueData


class TaskQueueListResponse(BaseModel):
    """Schema for list of task queue entries response."""
    data: List[TaskQueueData]


class TaskQueueRetryRequest(BaseModel):
    """Schema for retry request."""
    param_overrides: Optional[Dict[str, Any]] = Field(
        None,
        description="Optional parameter overrides for retry (e.g., change quantization, batch size)"
    )


class TaskQueueRetryResponse(BaseModel):
    """Schema for retry response."""
    success: bool
    message: str
    task_queue_id: str
    celery_task_id: str
    retry_count: int
