"""The answers of the routes ENH-014 PW3's tools reach that answered untyped objects before (FR-3.0.5; BRD §9 allows
typing an untyped answer). One file shared by the sub-waves, in two blocks: PW3a's (models, SAEs, labeling, steering
recovery, the failure queue, the WSP bundle), then PW3b's (presets, profiles, curation; 047b FTDD TD-5). Merged at
integration (train W-ENH014, 2026-11-30): each sub-wave had created this file.

Documentation only, as 046 (FR-046.5 as amended 2026-11-26): each route keeps its serializer, and these models are
named in its `responses=`. `required` means always sent; a key one branch writes and another does not is
`may_be_absent()`. PW3a's models were read from their handlers on 2026-11-30, and the HTTP case of every covered route
(`tests/unit/covered_routes/`) checks the served bytes against them. A route a registered tool calls is a covered route,
and every covered route is typed in the answers contract (`tests/unit/test_answers_contract_coverage.py`, an empty
allowance), so these models are what let the tools exist.
"""
from __future__ import annotations

from datetime import datetime
from typing import Any, Optional

from pydantic import BaseModel, ConfigDict, Field

from .answer_fields import may_be_absent


class _Open(BaseModel):
    model_config = ConfigDict(extra="allow")


class Message(BaseModel):
    """A route that answers only what it did, in words."""

    message: str


# ── models.py ──


class ExtractionEstimate(BaseModel):
    """`POST /models/{model_id}/estimate-extraction`."""

    model_id: str
    dataset_id: str
    estimates: dict[str, Any]


class ActivationExtractionQueued(BaseModel):
    """`POST /models/{model_id}/extract-activations`: the job queued."""

    job_id: str
    model_id: str
    dataset_id: str
    extraction_id: str
    status: str
    message: str


# ── saes.py ──


class FeatureExtractionCancelled(BaseModel):
    """`POST /saes/{sae_id}/cancel-extraction`."""

    message: str
    extraction_id: str


# ── trainings.py: each answer is an envelope `{data: …}` ──


class _EvaluationQueued(BaseModel):
    training_id: str
    task_id: str
    status: str
    gpu_request: str


class EvaluationQueued(BaseModel):
    """`POST /trainings/{training_id}/evaluate`."""

    data: _EvaluationQueued


class _FinalizeQueued(BaseModel):
    training_id: str
    task_id: str
    checkpoint_step: Optional[int]
    status: str


class FinalizeQueued(BaseModel):
    """`POST /trainings/{training_id}/finalize`."""

    data: _FinalizeQueued


class _PruneQueued(BaseModel):
    training_id: str
    task_id: str
    status: str


class PruneQueued(BaseModel):
    """`POST /trainings/{training_id}/checkpoints/prune`."""

    data: _PruneQueued


class _PruneAllQueued(BaseModel):
    task_id: str
    status: str
    scope: str


class PruneAllQueued(BaseModel):
    """`POST /trainings/checkpoints/prune-all`."""

    data: _PruneAllQueued


# ── neuronpedia.py ──


class NeuronpediaPushStarted(BaseModel):
    """`POST /neuronpedia/push-local`."""

    push_job_id: str
    task_id: str
    sae_id: str
    status: str
    message: str
    websocket_channel: str


# ── enhanced_labeling.py ──


class EnhancedLabelingCancelled(BaseModel):
    """`POST /enhanced-labeling/{job_id}/cancel`."""

    id: str
    status: str
    message: str


# ── circuit_discovery.py ──


class RunDeleted(BaseModel):
    """`DELETE /circuit-capture/{run_id}` and `DELETE /circuit-discovery/{run_id}`."""

    deleted: str


# ── steering.py ──


class SteeringCleanup(_Open):
    """`POST /steering/cleanup`: the worker's own cleanup report beside the two keys, or `error` when its answer did
    not arrive in time."""

    message: str
    task_id: str
    error: str = may_be_absent()


class SteeringReset(BaseModel):
    """`POST /steering/reset`."""

    message: str
    details: dict[str, str]


# ── task_queue.py ──


class FailedOperationDismissed(BaseModel):
    """`POST /task-queue/failed/{task_type}/{source_id}/dismiss`."""

    dismissed: bool
    task_type: str
    source_id: str


class FailedOperationRestored(BaseModel):
    """`DELETE /task-queue/failed/{task_type}/{source_id}/dismiss` (B 121, train W-ENH014b): the failure is listed again.
    Idempotent: restoring one that was never dismissed answers the same."""

    dismissed: bool
    task_type: str
    source_id: str


class FailedOperationsDismissed(BaseModel):
    """`POST /task-queue/failed/dismiss-all`."""

    dismissed_count: int


# ── features.py ──


class AnalysisGpuCleanup(_Open):
    """`POST /analysis/cleanup`."""

    cleaned: bool
    vram_before_gb: float
    vram_after_gb: float
    vram_freed_gb: float


# ── wsp.py ──


class WspBundleBuilding(BaseModel):
    """`POST /wsp/bundles`: the build queued, with its task-queue row."""

    bundle_id: str
    task_id: str
    task_queue_id: str
    status: str


# ════ ENH-014 PW3b (047b FTDD TD-5) ════

# ── the four preset families: export and import ─────────────────────────────────────────────────────────────────


class ExtractionTemplateExportAnswer(BaseModel):
    """`POST /extraction-templates/export`: the portable form (`ExtractionTemplateService.export_templates`)."""

    version: str
    export_date: str
    count: int
    templates: list[dict[str, Any]] = Field(description="Each template's portable fields (no id, no timestamps)")


class ExtractionTemplateImportError(BaseModel):
    template_name: str
    error: str


class ExtractionTemplateImportAnswer(BaseModel):
    created: int
    updated: int
    skipped: int
    errors: list[ExtractionTemplateImportError]
    total_processed: int


class TemplateExportAnswer(BaseModel):
    """`POST /prompt-templates/export` and `POST /training-templates/export`."""

    version: str
    templates: list[dict[str, Any]] = Field(description="Each template with its id and timestamps")
    exported_at: str


class TemplateImportAnswer(BaseModel):
    """`POST /prompt-templates/import` and `POST /training-templates/import`."""

    created: int
    updated: int
    skipped: int
    total: int


class LabelingPromptTemplateExportAnswer(BaseModel):
    """`POST /labeling-prompt-templates/export`: every custom template, every importable column."""

    version: str
    exported_at: datetime
    templates: list[dict[str, Any]]


class LabelingPromptTemplateImportAnswer(BaseModel):
    success: bool
    message: str
    imported_count: int
    skipped_count: int
    overwritten_count: int
    failed_count: int
    details: list[str]


# ── cluster profiles, features, datasets, labeling, circuit discovery ───────────────────────────────────────────


class ClusterProfileDeleted(BaseModel):
    """`DELETE /cluster-profiles/{profile_id}`."""

    message: str


class FeatureStarAnswer(BaseModel):
    """`POST /features/{feature_id}/star`: the stored star after the change (aqua is never downgraded to yellow)."""

    is_favorite: bool
    # Free text, not an `enum`: the column is a string, and a set here would need a code set whose `null` the
    # registry's `enum` form cannot carry beside `anyOf` (`answers_code_sets.code_set`). The route takes only
    # yellow, purple, aqua or none, and stores only those.
    star_color: Optional[str] = Field(description="yellow, purple, aqua, or null when unstarred")


class TokenizationCancelled(BaseModel):
    """`POST /datasets/{dataset_id}/tokenizations/{tokenization_id}/cancel`."""

    dataset_id: str
    model_id: str
    tokenization_id: str
    status: str = Field(description="cancelled")
    message: str


class JudgeEndpointModel(BaseModel):
    id: str
    owned_by: str


class JudgeEndpointModels(BaseModel):
    """`POST /labeling/models/openai`: the models an OpenAI-compatible (or Ollama) endpoint lists."""

    models: list[JudgeEndpointModel]
    total: int


class RefinedCluster(BaseModel):
    layer: int
    cluster_profile_id: Optional[str]


class RefinedMembersTested(BaseModel):
    up: int
    down: int


class RefinedUnit(BaseModel):
    layer: int
    feature_idx: int


class RefinedPairStats(BaseModel):
    pmi: float
    lift: float
    n_ud: int
    n_up: int
    n_down: int
    n_tokens: int
    spearman: Optional[float]


class RefinedMemberPair(BaseModel):
    up: RefinedUnit
    down: RefinedUnit
    stats: RefinedPairStats
    null_threshold_n_ud: float
    null_percentile: float
    p_value: float
    pooled_p: float
    replicated: bool
    measured_on_this_pair: bool


class RefinedExcludedMember(BaseModel):
    layer: int
    feature_idx: int
    reason: str


class RefinedReplication(BaseModel):
    tested: int
    replicated: int


class RefinedParams(BaseModel):
    s_min: int
    null_shuffles: int
    null_percentile: float
    fdr_q: float
    max_null_tested: int
    seed: int


class ClusterEdgeRefinement(BaseModel):
    """`POST /circuit-discovery/refine-cluster-edge` (Appendix A.4): which member pairs carry one cluster-level edge,
    each measured on its own pair. Association statistics (rung 1 at best), never a causal claim."""

    up_cluster: RefinedCluster
    down_cluster: RefinedCluster
    members_tested: RefinedMembersTested
    pairs_tested: int
    null_capped: bool
    member_pairs: list[RefinedMemberPair]
    excluded_members: list[RefinedExcludedMember]
    replication_rate: RefinedReplication
    params: RefinedParams
    evidence_note: str
