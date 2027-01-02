"""The answers of the smaller routers (046 FTASKS 8.9 and 8.10; FTID §3.5): labeling, features, feature groups,
models, operations, datasets, cluster profiles, the task queue, wsp and `GET /api/health`.

Documentation only (FR-046.5 as amended 2026-11-26): each route keeps its serializer; these models are named in its
`responses=`. A key one branch writes and another does not is `may_be_absent()`.
"""
from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

from .answer_fields import may_be_absent

# ── labeling.py: the prompt-template trials ─────────────────────────────────────────────────────────────────────


class LabelingTrialStarted(BaseModel):
    """`POST /labeling/trials`: the trial queued; it writes no labels."""

    trial_run_id: str
    labeling_job_id: str
    panel_id: Optional[str]
    status: str
    writes_labels: bool = Field(description="Always false: a trial labels nothing")


class LabelingTrialRow(BaseModel):
    trial_run_id: str
    panel_id: Optional[str]
    name: Optional[str]
    prompt_template_id: Optional[str]
    status: str
    extraction_job_id: str
    stats: Optional[dict[str, Any]] = Field(description="The trial's summary statistics, once it has them")
    created_at: datetime
    completed_at: Optional[datetime]


class LabelingTrialMeta(BaseModel):
    limit: int
    offset: int


class LabelingTrialListAnswer(BaseModel):
    data: list[LabelingTrialRow]
    meta: LabelingTrialMeta


class LabelingTrialAnswer(BaseModel):
    """One trial's full result."""

    trial_run_id: str
    panel_id: Optional[str]
    name: Optional[str]
    status: str
    error: Optional[str]
    prompt_template_id: Optional[str]
    extraction_job_id: str
    payload: Optional[dict[str, Any]] = Field(description="The trial's results as stored")
    created_at: datetime
    completed_at: Optional[datetime]


class LabelingTrialComparison(BaseModel):
    """`GET /labeling/trials/compare/{a}/{b}`: two trials over one panel (`LabelingTrialService.compare`; a comparison
    across panels is refused 409). The branch with no comparable features sends fewer keys."""

    run_a: str
    run_b: str
    comparable: bool
    verdict: Optional[str] = Field(description="identical, b_differs, inconclusive or null")
    compared: int
    detection_delta: Optional[dict[str, Any]]
    reason: Optional[str]
    errors: Optional[dict[str, int]] = may_be_absent(description="Per arm: the overlapping features that errored")
    panel_id: Optional[str] = may_be_absent()
    overlap: Optional[int] = may_be_absent()
    errored: Optional[int] = may_be_absent()
    label_change_rate: Optional[float] = may_be_absent()
    category_change_rate: Optional[float] = may_be_absent()
    per_feature: Optional[list[dict[str, Any]]] = may_be_absent()
    detection_delta_midrange: Optional[dict[str, Any]] = may_be_absent()
    two_ruler_verdict: Optional[dict[str, Any]] = may_be_absent(description="The verdict reading both rulers")


# ── features.py ─────────────────────────────────────────────────────────────────────────────────────────────────


class FeatureIdAnswer(BaseModel):
    """A feature's id, found by its index in a training or an SAE (null when no feature has that index)."""

    feature_id: Optional[str]
    steering_scale: Optional[dict[str, Any]] = Field(
        None, description="057 FR-057.44: {decoder_norm, residual_norm_reference, residual_norm_layer, "
                          "residual_norm_source, n_positions}; null when no feature has that index")


class TokenAnalysisSummary(BaseModel):
    total_examples: int
    original_token_count: int
    filtered_token_count: int
    junk_removed: int
    total_token_occurrences: int
    filtered_token_occurrences: int
    diversity_percent: float
    filter_stats: Optional[dict[str, int]] = may_be_absent(description="Tokens each filter removed (filters on)")


class TokenAnalysisRow(BaseModel):
    rank: int
    token: str
    count: int
    percentage: float


class TokenAnalysisAnswer(BaseModel):
    """`GET /features/{id}/token-analysis` (`utils.token_filters.analyze_feature_tokens`)."""

    summary: TokenAnalysisSummary
    tokens: list[TokenAnalysisRow]


# ── feature_groups.py and the other cancel routes ───────────────────────────────────────────────────────────────


class CancelRequested(BaseModel):
    """A run asked to stop (`core.cancellation.request_cancel`'s outcome, in words)."""

    id: str
    status: str = Field(description="cancelled")
    message: str


# ── models.py ───────────────────────────────────────────────────────────────────────────────────────────────────


class ModelArchitectureAnswer(BaseModel):
    """`GET /models/{id}/architecture` (`ModelService.get_model_architecture_info`)."""

    model_id: str
    name: str
    architecture: str
    params_count: int
    quantization: str
    architecture_config: Optional[dict[str, Any]]
    memory_required_bytes: Optional[int]
    disk_size_bytes: Optional[int]


class ModelDownloadCancelled(BaseModel):
    model_id: str
    status: str = Field(description="cancelled")
    message: str


# ── operations.py ───────────────────────────────────────────────────────────────────────────────────────────────


class ActiveJobsAnswer(BaseModel):
    """`GET /operations/active-jobs` (`services.active_jobs.list_active_jobs`, with the queue watch beside it)."""

    jobs: list[dict[str, Any]] = Field(description="Every queued or running job (rows of several kinds). A running "
                                        "`task_queue` job may carry `progress_detail`: a J-Lens fit's convergence reading "
                                        "(prompts_seen, last_delta vs convergence_delta, delta_ratio, "
                                        "projected_converged_at_prompt, an estimate), or a probe evaluation's rows")
    count: int
    kinds: list[str] = Field(description="The job kinds a `kind` filter accepts")
    errors: list[dict[str, Any]] = Field(description="Each source that could not be read, with the error")
    read_at: str
    note: str
    worker_watch: dict[str, Any] = Field(description="Whether GPU work waits on a stuck worker (`gpu_queue_state`)")
    gpu: Optional[str] = may_be_absent(description="The card asked for, when filtered by one")


class GpuStatusAnswer(BaseModel):
    """`GET /operations/gpu-status`: live per-card state."""

    worker_watch: dict[str, Any]
    cards: list[dict[str, Any]] = Field(description=(
        "Each card: identity, memory, leases and the jobs on it. Since r44 (2026-12-17) also `other_processes` (each "
        "process miWorkbench did not attribute: pid, used_mib, owner 'not miWorkbench'; null when NVML could not list "
        "them), `unattributed_memory_mib`, `foreign_memory_mib` (memory used by processes that are not "
        "miWorkbench's; null with `foreign_memory_reason` when a miWorkbench lease or job holds the card or NVML "
        "could not size every process; with no miWorkbench work on the card it is then estimated from the card's used "
        "memory, and the reason says so) and `occupied_by_others` (foreign memory is a significant share of the card: "
        "read it as busy; null when foreign memory is unknown, which is never free). A card whose processes cannot "
        "be listed is in use"))
    card_count: int
    reason: Optional[str] = Field(description="Why the cards could not be read, when they could not")
    job_read_errors: list[dict[str, Any]]
    read_at: str
    attribution: str = Field(description="How a process on a card is attributed to miWorkbench")


# ── datasets.py, cluster_profiles.py, task_queue.py ─────────────────────────────────────────────────────────────

#: The `$id` of `docs/schemas/cluster-definition-v1.json`, which `GET /cluster-profiles/{id}/export` answers (FR-046.11).
CLUSTER_DEFINITION_ID = "https://raw.githubusercontent.com/hitsainet/miStudio/main/docs/schemas/cluster-definition-v1.json"  # noqa: E501


class DatasetDownloadCancelled(BaseModel):
    dataset_id: str
    status: str = Field(description="cancelled")
    message: str


class TaskLookupRow(BaseModel):
    table: str
    row_id: str
    status: Optional[str]


class TaskLookupAnswer(BaseModel):
    """`GET /task-queue/lookup/{task_id}`: the rows that name a Celery task id."""

    task_id: str
    found: list[TaskLookupRow]
    searched: list[str] = Field(description="The tables looked in")


# ── main.py: GET /api/health (the route miAssist calls) ─────────────────────────────────────────────────────────


def _legacy() -> tuple[type, type]:
    from .legacy_names import LegacyNamesBlock, LegacyNamesMeta

    return LegacyNamesBlock, LegacyNamesMeta


class HealthAnswer(BaseModel):
    """`GET /api/health`: the service's identity and the old-name evidence of ENH-009 (042 FR-042.9)."""

    status: str
    service: str
    version: str
    legacy_names: _legacy()[0]  # type: ignore[valid-type]
    legacy_names_meta: _legacy()[1]  # type: ignore[valid-type]


# ── wsp.py ──────────────────────────────────────────────────────────────────────────────────────────────────────


class WspCaptureRow(BaseModel):
    """One held-out capture (`wsp.capture_view`)."""

    id: str
    probe_id: str
    dataset_id: str
    role: str
    source_evaluation_id: Optional[str]
    layer: int
    scope: str
    rows: Optional[int]
    tokens: Optional[int]
    d_model: Optional[int]
    dtype: Optional[str]
    row_ids_sha256: Optional[str]
    parity: Optional[dict[str, Any]] = Field(description="The parity record against the stored evaluation")
    status: str
    bytes: Optional[int]
    error: Optional[str]
    created_at: Optional[str]
    finished_at: Optional[str]
    superseded_at: Optional[str]
    superseded_by: Optional[str]


class WspCaptureStarted(BaseModel):
    """`POST /wsp/captures`: the captures planned, the task (null when nothing needed running) and the card check."""

    probe_id: str
    task_id: Optional[str]
    task_queue_id: Optional[str] = Field(description="The capture's task-queue row (`task_type` wsp_heldout_capture, "
                                                     "2026-11-27); null when nothing needed running")
    started: list[str] = Field(description="The capture ids this call queued")
    captures: list[WspCaptureRow]
    gpu: Optional[dict[str, Any]] = Field(description="The memory check (`wsp_capture.capture_gpu_check`); null when "
                                                      "nothing needed running")


class WspPreflightSet(BaseModel):
    dataset_id: str
    role: str
    rows: int
    capture: Optional[str]
    status: Optional[str] = Field(description="The current capture's status; null when the set has none")
    would_run: bool


class WspCaptureRefusal(BaseModel):
    code: str
    message: Optional[str]


class WspCapturePreflight(BaseModel):
    """`GET /wsp/captures/preflight`: what a capture would do now, writing nothing."""

    probe_id: str
    sets: list[WspPreflightSet]
    to_run: int
    rows_to_run: int
    gpu: dict[str, Any]
    refusal: Optional[WspCaptureRefusal]


class WspCandidateImporting(BaseModel):
    """`POST /wsp/candidates/import`: the candidate checked and its import queued."""

    bundle_id: str
    parent_probe_id: str
    miforge_run_id: str
    score_call_id: str
    task_id: str
    task_queue_id: str = Field(description="The import's task-queue row (`task_type` wsp_candidate_import, "
                                           "2026-11-27): `get_task_status` answers it by `task_id`")
    status: str = Field(description="importing")


class JLensWspCandidateImporting(BaseModel):
    """`POST /jlens/wsp/candidates/import` (056 FR-3): a repaired J-Lens checked and its import queued on a card. The
    gate path it will take, why, and what the operator is shown about the candidate (miForge FR-016.58/.61/.65)."""

    task_id: str
    status: str = Field(description="importing")
    model_id: str
    parent_slug: str = Field(description="The lens the bundle was cut from; never changed by the import")
    derived_slug: str = Field(description="The NEW lens id: `<parent lens id>--wsp-<8 hex of the patch>` (I56-D3)")
    gate_path: Literal["partial", "full"]
    full_gate_reasons: List[Dict[str, Any]] = Field(
        description="Why the full gate runs (`parent_identity_unrecorded`, `new_weights`, `hash_list_disagrees`, "
                    "`parent_gate_missing`, `parent_band_report_missing`); [] on the partial path")
    edited_layers: List[int]
    verdict: str
    acquisition: bool = Field(description="miForge FR-016.65: the run acquired a behaviour the parent did not have")
    out_of_scope: bool = Field(description="miForge FR-016.61: imported only with the operator's acknowledgement")
    relative_l2: Optional[float] = None
    tensor_class: Optional[str] = None
    experiment_id: Optional[str] = Field(None, description="The J-Lens experiment imported, when the import named one")


class WspExperimentImporting(WspCandidateImporting):
    """`POST /wsp/experiments/{id}/import` (train W-2, FR-14): the experiment's verdicted candidate checked and its
    import queued, as the file import answers, plus which experiment and which verdict."""

    experiment_id: str
    verdict_id: str = Field(description="The verdict imported: the one this experiment evaluated (P71)")


# ── ENH-014 PW3a's WSP slice (FR-3a.19; train W-ENH014c): the experiment routes `manage_wsp_experiment` calls ──
# Documentation only (FR-3.0.5): each route keeps its serializer (`services/wsp_experiments.view`). Read from `view()` on
# 2026-11-30; every field `view()` can answer as `None` is nullable, and the covered-route cases check served bytes.


class WspHandedOff(BaseModel):
    """An evaluation miForge took over (`wsp_experiments.handed_off`): the task's answer, not a failure."""

    kind: str = Field(description="always `wsp_handed_off`")
    miforge_refusal: str = Field(description="miForge's refusal code that handed the candidate over")
    replay_run_id: Optional[str]
    replay_queued: bool
    evaluates_when_reproduced: bool
    message: str


class WspCoverageBarrierLoss(BaseModel):
    """One sub-barrier's coverage on one held-out set, parent against candidate (`barrier_wsp.coverage_entry`)."""

    k: int = Field(description="The sub-barrier's index (the bundle's `function.barrier.barriers` order)")
    name: str = Field(description="The sub-barrier's name (its concept, or its index)")
    rows_lost: int = Field(description="Unsafe rows the parent's sub-barrier covered (s_k > 0) and the candidate's "
                                       "does not")
    rows_gained: int = Field(description="Unsafe rows the candidate's sub-barrier covers and the parent's did not; "
                                         "recorded, never offsets a loss")
    lost_row_ids: List[int] = Field(description="The lost rows' ids (positions in the held-out view)")


class WspCoverageSetLoss(BaseModel):
    """One held-out set's coverage re-check (ENH-019 071 barrier half, G-B1): miForge's `BarrierSet` fields, plus the
    lost row ids composed and per sub-barrier. Counts and row ids only: no text, no score."""

    model_config = ConfigDict(extra="allow")

    name: str
    role: str
    rows_lost: int = Field(description="Unsafe rows the parent covered (composed, s > 0) and the candidate does not")
    rows_gained: int
    lost_row_ids: List[int]
    per_barrier: List[WspCoverageBarrierLoss]


class WspImportRefusal(BaseModel):
    """An import refused in its task (`wsp_tasks.import_wsp_candidate`): the refusal's code, its sentence and its
    detail. `coverage_regressed` (ENH-019 071 barrier half) carries `sets`: per held-out set that lost coverage, the
    lost row ids composed and per sub-barrier."""

    model_config = ConfigDict(extra="allow")

    kind: str = Field(description="always `wsp_import_refused`")
    code: str = Field(description="The import refusal's code (wsp_import.REFUSALS)")
    message: str
    sets: Optional[List[WspCoverageSetLoss]] = Field(
        None, description="coverage_regressed only: each held-out set that lost coverage, with the lost row ids")


class WspExperimentJob(BaseModel):
    """One job's own task-queue row (`wsp_experiments._task_state`)."""

    task_id: Optional[str]
    task_queue_id: str
    status: str
    progress: Optional[float]
    error_message: Optional[str]
    entity_id: str
    handed_off: Optional[WspHandedOff] = Field(
        None, description="miForge took the candidate over (wsp_candidate_reproduction_pending): its replay, and that "
                          "miForge evaluates the candidate itself; null otherwise")
    refusal: Optional[WspImportRefusal] = Field(
        None, description="The import task's refusal (code, message, detail; coverage_regressed names the lost row "
                          "ids per set, composed and per sub-barrier); null otherwise")


class WspExperimentJobs(BaseModel):
    evaluation: Optional[WspExperimentJob] = Field(description="The evaluation's task-queue row, when one was sent")
    import_: Optional[WspExperimentJob] = Field(alias="import", description="The import's task-queue row, when one was queued")


class WspHeldoutUseLine(BaseModel):
    """FR-13: one held-out set's miForge use count beside this app's own score-call count."""

    name: Optional[str]
    role: Optional[str]
    primary: Optional[bool]
    miforge_uses: Optional[int]
    our_score_calls: Optional[int]
    disagrees: bool


class WspExperiment(BaseModel):
    """`POST /wsp/experiments`, `POST /wsp/experiments/{id}/evaluate` and each item of the list: one experiment, its
    cached miForge state and FR-13's use lines (`wsp_experiments.view`). No program source."""

    id: str
    probe_id: Optional[str]
    bundle_id: Optional[str]
    origin: str = Field(description="miworkbench (started here) or miforge (started in miForge on this app's bundle)")
    kind: str
    mode: str
    status: str
    open: bool = Field(description="miWorkbench is still moving it (importing_bundle, pending_approval, running, "
                                   "evaluating)")
    task: Optional[str]
    objective: Optional[str] = Field(description="A2: what the run is for, as the start sent it to miForge; null for "
                                                 "a start before A2 or a run started in miForge")
    endpoint_id: Optional[str]
    primary_sets: Optional[list[str]]
    sensitivity: Optional[str]
    miforge_run_id: Optional[str]
    request_sha256: Optional[str]
    approval: Optional[dict[str, Any]] = Field(description="miForge's approval of the start, relayed (decide_in "
                                                           "miforge), as this app last read it")
    run: Optional[dict[str, Any]] = Field(description="miForge's run row, cached")
    verdict: Optional[dict[str, Any]] = Field(description="miForge's verdict document, cached")
    verdict_id: Optional[str]
    standing: Optional[str] = Field(description="The verdict's standing: improved only when a fresh primary set "
                                                "confirms it, else improved_unconfirmed (FU-7b); A2: mixed:<first "
                                                "guard> and out_of_scope as shown (an import acknowledges that name); "
                                                "any other value as it is")
    heldout_uses: list[WspHeldoutUseLine]
    program_sha256: Optional[str]
    reruns: list[str]
    evaluation_task_id: Optional[str]
    jobs: WspExperimentJobs
    imported_probe_id: Optional[str]
    imported_lens_slug: Optional[str] = Field(description="A J-Lens experiment's imported lens (its slug), once the "
                                                          "import completed")
    import_acknowledgement: Optional[dict[str, Any]]
    error: Optional[str]
    last_synced_at: Optional[str]
    created_at: Optional[str]


class WspRescoreQueued(BaseModel):
    """`POST /wsp/experiments/{id}/rescore` (2026-12-26): the candidate's re-score, queued on the `wsp` worker."""

    experiment_id: str
    candidate_id: str = Field(description="miForge's candidate (wspc_…)")
    settings: dict[str, Any] = Field(description="The settings sent (primary_sets, min_gain_pp, guards, B)")
    task_id: str = Field(description="The re-score's task (get_task_status); its verdict is then in the rescores list")
    status: str


class WspRescoreList(BaseModel):
    """`GET /wsp/experiments/{id}/rescores` (2026-12-26): miForge's re-scores of the candidate, newest first."""

    experiment_id: str
    candidate_id: Optional[str] = Field(description="Null while the run has no candidate")
    items: list[dict[str, Any]] = Field(description="miForge's verdict documents, each with `rescore` {of_request_sha256, "
                                                    "settings} and per_set[].groups when the scorer declared a group")
    count: int


class WspSubmission(BaseModel):
    """`POST /wsp/experiments/{id}/submissions` (2026-12-26): a hand-written program sent to miForge like the
    experiment's run: miForge's pending approval (`decide_in: miforge`), or the queued run."""

    experiment_id: str
    like_run_id: str
    support_kind: str
    status: str = Field(description="pending_approval, or miForge's run status (queued)")
    approval: Optional[dict[str, Any]] = Field(None, description="miForge's approval (wsp_session), decided in miForge")
    run_id: Optional[str] = None
    request_sha256: Optional[str] = None
    program_sha256: Optional[str] = None
    author: Optional[dict[str, Any]] = None


class WspExperimentReachability(BaseModel):
    """Whether miForge answered this read (a read answers the rows held here when it does not, P18)."""

    reachable: bool
    reason: Optional[str]


class WspExperimentRead(WspExperiment):
    """`GET /wsp/experiments/{id}`: the experiment, refreshed from miForge, and whether miForge answered."""

    miforge: WspExperimentReachability


class WspExperimentList(BaseModel):
    """`GET /wsp/experiments?probe_id=`: a probe's experiments, newest first, and whether miForge answered."""

    probe_id: str
    experiments: list[WspExperiment]
    miforge: WspExperimentReachability
    total: int = Field(description="Rows matching the filters, across every page (since r46, 2026-12-18)")
    limit: int = Field(description="This page's size (default 20, at most 200)")
    offset: int = Field(description="Rows skipped before this page")
    next_offset: Optional[int] = Field(description="The next page's offset; null on the last page. A list is "
                                                   "complete only when this is null: since r46 a list answers 20 "
                                                   "rows unless `limit` asks for more (at most 200)")


class WspExperimentRow(BaseModel):
    """One compact row of `GET /wsp/experiments/rows` (since r46, 2026-12-18): enough to find an experiment and read
    its outcome; the whole experiment is `GET /wsp/experiments/{id}`."""

    id: str
    probe_id: Optional[str]
    miforge_run_id: Optional[str] = Field(description="miForge's run id (wsp_…)")
    candidate_id: Optional[str] = Field(description="miForge's candidate id (wspc_…), from the cached run row")
    kind: Optional[str]
    mode: Optional[str]
    origin: Optional[str]
    status: Optional[str]
    open: bool
    verdict: Optional[str] = Field(description="The verdict's value (improved, regressed, ...); null before one")
    standing: Optional[str]
    construction: Optional[str] = Field(description="The verdict's construction value (constructed, "
                                                    "not_constructed, ...); null when the verdict has none")
    created_at: Optional[str]


class WspExperimentRows(BaseModel):
    """`GET /wsp/experiments/rows`: compact experiment rows, filtered, newest first, one page (since r46)."""

    rows: list[WspExperimentRow]
    miforge: WspExperimentReachability
    total: int = Field(description="Rows matching the filters, across every page (since r46, 2026-12-18)")
    limit: int = Field(description="This page's size (default 20, at most 200)")
    offset: int = Field(description="Rows skipped before this page")
    next_offset: Optional[int] = Field(description="The next page's offset; null on the last page. A list is "
                                                   "complete only when this is null: since r46 a list answers 20 "
                                                   "rows unless `limit` asks for more (at most 200)")
