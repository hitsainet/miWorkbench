"""The declared overlays: what a tool adds to, wraps around or builds instead of its route's answer (046 WT7, MW5,
FR-046.20).

`scripts/generate_output_schemas.py` types a tool from the contract entry of each route it answers. A tool whose every
`return` is one route's body unchanged (`src/mcp_server/route_map.returns_unchanged`) needs nothing here. Every other
tool needs a row, or a reason from the closed list (`generate_output_schemas.REASONS`): `test_output_overlays.py` pins
the set equality both ways, so a tool that starts building its answer without a row is red, and so is a stale row.

A row says, for one tool:

* `base`: the routes whose body the tool answers (`"<METHOD> <path>"`, miWorkbench's under `/api/v1`, miServer's as
  its contract keys them; miDataworks' and miForge's paths start with `/api/v1` too, so their keys carry the product,
  `"dataworks:<METHOD> <path>"`, `generate_output_schemas._key`);
* `wrapper`: a Pydantic model of the keys the tool adds BESIDE the body (a required field is always added; a field
  with a default is sometimes left out);
* `nest`: the key the body is placed under instead (`send` answers `{"result": <body>, "millm_headers"}`), with
  `wrapper` beside it;
* `variants`: answers the tool builds instead of a route's body (a not-found answer, a page it cuts from a file);
* `items_of`: a `variants` field whose items are the base route's list items, each plus `item_wrapper`'s keys;
* `code`: where the wrapping happens (`module:function`), or the tool itself when it has no separable function.

A field a tool copies from a producer's answer is typed by that producer's definition, never by hand: annotate it
`Any` with `Field(json_schema_extra=contract_ref("<product>", "<Definition>[/<property>|items]…"))` (MF6 §5.3), and
the generator substitutes the definition's schema from the product's contract, so a producer's change re-types the
field at regeneration.

Refusals, argument errors, unavailable answers and pending approvals are typed once, as the schema's ALTERNATIVES
(MW4); a tool that only adds those needs `alternatives_only=True` and nothing else. The legacy `next` is never
constrained (045 A30), and `next_steps` and `approval` are the result language's, at the schema's root: a wrapper
declares neither.

`test_output_overlays.py` drives every row's tool through the SDK client with its base route answering a full body
(the real wrapper code runs) and checks the added keys EQUAL the wrapper's fields, and that the answer validates.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Optional, Union

from pydantic import BaseModel, ConfigDict, Field


class _Open(BaseModel):
    """Overlay models describe keys; the answer stays open (046 SH7: extra keys are allowed)."""

    model_config = ConfigDict(extra="allow")


def contract_ref(product: str, target: str, *, nullable: bool = False, array: bool = False) -> dict[str, Any]:
    """The `json_schema_extra` of a field typed by a producer's contract (`generate_output_schemas.contract_ref`):
    `target` is a definition, optionally a path of properties (`items` for a list's item) beneath it."""
    out: dict[str, Any] = {"x-contract-ref": f"{product}:{target}"}
    if nullable:
        out["x-nullable"] = True
    if array:
        out["x-array"] = True
    return out


def _ref(product: str, target: str, description: str, **kw: Any) -> Any:
    return Field(description=description, json_schema_extra=contract_ref(product, target, **kw))


# ── wrappers: keys beside the route's body ─────────────────────────────────────────────────────────────────────


class SendProvenance(_Open):
    """`miserver_send.send`: miServer's provenance headers, beside the body nested under `result`."""

    millm_headers: dict[str, str] = Field(description="The provenance headers the response carried, verbatim")


class ProbeVerdicts(SendProvenance):
    """`miserver_inference.lift_probe_verdicts`: the body's probe verdicts, lifted to the top."""

    millm_probe_verdicts: list[Any] = Field(description="miServer's probe verdicts for this request; [] when none")


class GenerateProvenance(ProbeVerdicts):
    """`miserver_generate`: also says, coarsely, whether the generation was steered (`miserver_send.steering_state`)."""

    steering_state: str = Field(description="unsteered | steered | unknown | not_reported")


class ProbeIdCopy(_Open):
    """`miserver_probes.with_probe_id`: the imported row's `id`, copied as `probe_id`."""

    probe_id: str = Field(description="miServer's probe id, the same value as `id`")


class ProbeImportAnswer(ProbeIdCopy):
    """`miserver_import_probe` by miWorkbench id: a `mistudio.probe-definition/v2` (MLP) definition's answer adds the
    weights upload's outcome from miWorkbench's send report (`ProbeSendReport`) and, for a steerable barrier, the
    steer-parity upload's (070 follow-up). Absent for a v1 definition. Its `next` (miServer's `ProbeWeightsNext`) is
    then miServer's last `next` after the send, not the import's."""

    head_state: Optional[str] = Field(
        default=None, description="v2 only: ready, or awaiting_weights (then call miserver_upload_probe_weights)")
    weights: Optional[dict[str, Any]] = Field(
        default=None, description="v2 only: miServer's answer to the weights upload; null when none was sent")
    bytes_sent: Optional[int] = Field(default=None, description="v2 only: the weights file's bytes sent")
    weights_seconds: Optional[float] = Field(
        default=None, description="v2 only: the weights upload's elapsed seconds; null when none was sent")
    weights_bytes_per_s: Optional[float] = Field(
        default=None, description="v2 only: the rate the weights upload achieved, bytes per second; null when none "
        "was sent")
    steer_parity_file: Optional[dict[str, Any]] = Field(
        default=None, description="v2 only: the steer-parity file a steerable barrier definition names (path, sha256, "
        "bytes); null when it names none")
    steer_parity_state: Optional[str] = Field(
        default=None, description="v2 only: ready, or awaiting_sidecar (then call miserver_upload_probe_weights with "
        "file='steer_parity'); null when miServer names none, so the file was not sent")
    steer_parity: Optional[dict[str, Any]] = Field(
        default=None, description="v2 only: miServer's answer to the steer-parity upload; null when none was sent")
    steer_parity_bytes_sent: Optional[int] = Field(
        default=None, description="v2 only: the steer-parity file's bytes sent")
    steer_parity_seconds: Optional[float] = Field(
        default=None, description="v2 only: the steer-parity upload's elapsed seconds; null when none was sent")
    steer_parity_bytes_per_s: Optional[float] = Field(
        default=None, description="v2 only: the rate the steer-parity upload achieved; null when none was sent")


class ProgressNote(_Open):
    """`miserver_models._with_progress_note`: says when a download's progress is unknown, not zero."""

    progress_note: Optional[str] = Field(default=None, description="Present while downloading with no reported progress")


class ServingGuardSkipped(_Open):
    """`miserver_delete_circuit`: the delete ran without its serving check."""

    guard_skipped: Optional[str] = Field(default=None, description="serving_state_unreadable, when the check could not run")
    warning: Optional[str] = Field(default=None, description="What that means for live steering")


class LeaseHint(_Open):
    """`miserver_acquire_lease`: the lease nested under `lease`, with how to keep it."""

    hint: str = Field(description="The lease id is shown once; how to keep using it")


class StatusJLensBlock(_Open):
    """`miserver_status` (051, contract v1.37): miServer's J-Lens block beside the detailed health body; absent when
    miServer has no `GET /api/jlens/status` (404)."""

    jlens: Any = Field(description="`GET /api/jlens/status` passed through (`JLensStatus`: `served_identity`, "
                                   "`weights_may_change`, `lenses`), or `{\"error\": ...}` when it could not be read")


class ContextLengthNote(_Open):
    """`miserver_list_models`, per row: the resident model's window could not be read."""

    context_length_note: Optional[str] = Field(default=None, description="Present when the loaded model's window is unknown")
    context_window: Optional[str] = Field(default=None, description="The resident model only, passed through from miServer's /api/health/inference (answers contract revision 12): stated, no_model or not_stated")
    progress_note: Optional[str] = Field(default=None, description="Present while downloading with no reported progress")


class JudgeGateNote(_Open):
    """`probe_monitors._with_gate_note`: why a judge run was not gated by miServer's queue."""

    judge_gate: Optional[str] = Field(default=None, description="The standalone note's code")
    judge_gate_reason: Optional[str] = Field(default=None, description="Its reason")


class TrainingForecast(_Open):
    """`start_probe_training_run`: the memory and time forecasts and the rule recommendation, beside the run."""

    memory_forecast: Optional[dict[str, Any]] = Field(default=None, description="The host-memory forecast (first call)")
    time_forecast: Optional[dict[str, Any]] = Field(default=None, description="The time forecast (first call)")
    rule_recommendation: Optional[dict[str, Any]] = Field(default=None, description="Which pooling rules fit")


class PositiveLabelsNote(_Open):
    """`register_probe_dataset`: a behaviour view whose positive labels the operator has not confirmed says how."""

    positive_labels: Optional[dict[str, Any]] = Field(
        default=None, description="{confirmed: false, next, next_steps}: only the operator can confirm the labels")


class DetectorUnverified(_Open):
    """`miserver_recalibrate_probe`: pushed to a miServer copy whose detector could not be verified."""

    detector_unverified: Optional[bool] = Field(default=None, description="true when miServer states no detector digest")
    detector_unverified_reason: Optional[str] = Field(default=None, description="Why it could not be verified")


# ── variants: answers the tool builds ───────────────────────────────────────────────────────────────────────────


class ApprovalDescription(_Open):
    """`approvals.describe`: one miWorkbench approval row as an agent reads it."""

    approval_request_id: Optional[str] = Field(description="The approval request id")
    tool_name: Optional[str] = Field(description="The tool it gates")
    status: Optional[str] = Field(description="pending | approved | denied | expired | consumed")
    decided: bool = Field(description="false while pending")
    decided_by: Optional[str] = Field(description="Who decided, when decided")
    decided_at: Optional[str] = Field(description="When it was decided")
    consumed_at: Optional[str] = Field(description="When an approved request was used")
    created_at: Optional[str] = Field(description="When it was filed")
    requested_by: Optional[str] = Field(description="Who filed it")
    expires_at: Optional[str] = Field(description="When it expires")
    reason: Optional[str] = Field(description="The operator's or the expiry's reason")
    steering_task_id: Optional[str] = Field(description="The steering task it started, if any")
    payload: Optional[dict[str, Any]] = Field(description="The request it covers")


class TaskNotFound(_Open):
    """`get_task_status`: no task-queue record and no job row for the id."""

    status: Literal["not_found"]
    task_id: Optional[str] = Field(default=None, description="The Celery id asked about")
    task_queue_id: Optional[str] = Field(default=None, description="The task-queue id asked about")


class TaskPointer(_Open):
    """`jobs._answer_lookup`: where a Celery task is recorded, when it has no task-queue record."""

    task_id: str = Field(description="The Celery id asked about")
    status: Any = Field(description="The job row's status")
    found_in: str = Field(description="The table of the job row")
    row_id: str = Field(description="The job row's id")
    also_found: Optional[list[dict[str, Any]]] = Field(default=None, description="Other rows naming the id")


class NothingLeftToLabel(_Open):
    """`resume_labeling`: the extraction's coverage says nothing is left."""

    labeled: int
    reason: str
    coverage: dict[str, Any]


class SteeringSamplesOfCircuit(_Open):
    """`get_steering_samples` with `circuit_id`: the circuit's steering-sample manifests."""

    circuit_id: str
    manifests: list[dict[str, Any]]


class ExtractionDeleted(_Open):
    """`delete_extraction` once the approval is spent: the route answers no JSON (204 at once, or 202 and a plain-text
    note for a large extraction), so the tool says which (train W-7)."""

    extraction_id: str
    status: Literal["deleted", "deletion_queued"]
    note: Optional[str] = Field(default=None, description="Set when the deletion was queued")


class NothingToCapture(_Open):
    """`capture_wsp_heldout`: every held-out set is already captured or under way."""

    probe_id: str
    started: list[Any]
    sets: Any
    note: str


class CaptureRefusedBeforeFiling(_Open):
    """`capture_wsp_heldout`: the preflight's refusal (e.g. `gpu_memory_insufficient`), with the card check and the
    sets beside it; nothing is filed or spent."""

    refused: str
    reason: Optional[str]
    gpu: dict[str, Any]
    sets: list[dict[str, Any]]


class RemoteApprovalNotFound(_Open):
    """`miserver_get_approval_status`: miServer has no such approval."""

    approval_id: str
    status: Literal["not_found"]


class AnyLeaseHeld(_Open):
    """`miserver_lease_status` without a model: whether miServer holds any lease."""

    any_lease_held: bool
    lease: Optional[dict[str, Any]]
    model_loaded: Any
    model_name: Optional[str]
    scope: str


class LoadStarted(_Open):
    """`miserver_load_model`: miServer started the load (no approval was needed)."""

    load_started: Literal[True]
    model: Any = Field(description="miServer's model row")


class BatchResultsPage(_Open):
    """`miserver_batch_results`: one page of a batch's output or error file (JSON Lines rows)."""

    rows: list[dict[str, Any]]
    total: int
    next_offset: Optional[int]
    millm_headers: dict[str, str]


class ModelList(_Open):
    """`miserver_list_models`: every model row (each the route's row plus its notes), and how many."""

    models: list[dict[str, Any]]
    count: int


class ProbeSessionList(_Open):
    """`miserver_probe_sessions.session_summaries`: the route's sessions, each cut to its metadata keys, and how many."""

    sessions: list[dict[str, Any]]
    count: int


class PreflightNotConfigured(_Open):
    """`gpu_preflight`, a sibling with no URL on this server: not consulted, and the verdict does not count it."""

    configured: Literal[False]
    detail: str


class PreflightUnreachable(_Open):
    """`gpu_preflight`, a configured sibling that did not answer (or, for miForge, whose answer its contract refused:
    `refused: contract_mismatch` with the route, revision and pointer, MF6 Q3)."""

    configured: Literal[True]
    reachable: Literal[False]
    url: str
    reason: Any = Field(description="Why, in the sibling's or the client's words")
    refused: Optional[Literal["contract_mismatch"]] = Field(default=None, description="miForge's answer was refused")
    tool: Optional[str] = None
    miforge_route: Optional[str] = Field(default=None, description="The contract key whose answer was refused")
    miforge_status: Optional[int] = None
    contract: Optional[str] = None
    contract_revision: Optional[int] = None
    pointer: Optional[str] = Field(default=None, description="The first failing JSON pointer (never the value)")


class PreflightProcessAttribution(_Open):
    """`gpu_ops.attribute_processes`: which unattributed processes on the card are miServer's own."""

    miserver_pid: Optional[int]
    miserver_state: Optional[Literal["idle_context", "model_resident"]]
    unknown_count: int
    unknown_pids: list[Any]


class PreflightMiServer(_Open):
    """`gpu_ops.miserver_block`, miServer answered: its fields from its `/api/health/detailed` and `/api/health/gpus`
    answers (miServer's contract), and what they mean for this card."""

    configured: Literal[True]
    reachable: Literal[True]
    model_loaded: Any = _ref("miserver", "DetailedHealthResponse/model_loaded", "Whether a model is loaded")
    model_name: Any = _ref("miserver", "DetailedHealthResponse/model_name", "The loaded model")
    model_placement: Any = _ref("miserver", "DetailedHealthResponse/model_placement", "Where it is placed")
    lease: Any = _ref("miserver", "DetailedHealthResponse/lease", "miServer's model lease")
    weights: Any = _ref("miserver", "DetailedHealthResponse/weights", "The served weights")
    card: Any = _ref("miserver", "GpuMemoryResponse/cards/items", "miServer's view of this card, if it lists it",
                     nullable=True)
    resident_on_this_card: bool
    holds_context_on_this_card: bool
    process_attribution: Optional[PreflightProcessAttribution] = None


class PreflightMiForge(_Open):
    """`gpu_ops.miforge_block`, miForge answered: its pending and running runs, each row miForge's `RunRow` verbatim,
    and how many it counts (`total`, MF6 Q5)."""

    configured: Literal[True]
    reachable: Literal[True]
    active_runs: Any = _ref("miforge", "RunRow", "The rows of the running, then the pending, run list", array=True)
    active_run_count: int = Field(description="miForge's own total of both lists")
    truncated: bool = Field(description="true when a list had more runs than one page listed")


class PreflightWorkbench(_Open):
    """`gpu_preflight`'s miWorkbench view: the card and every active job, from its own operations routes."""

    card: Any = _ref("miworkbench", "GpuStatusAnswer/cards/items", "This card, when miWorkbench sees it",
                     nullable=True)
    reason: Any = _ref("miworkbench", "GpuStatusAnswer/reason", "Why the card is not seen, if it is not")
    active_jobs: Any = _ref("miworkbench", "ActiveJobsAnswer/jobs", "Every queued or running job")
    job_read_errors: Any = _ref("miworkbench", "ActiveJobsAnswer/errors", "Sources the job list could not read")
    worker_watch: Any = _ref("miworkbench", "GpuStatusAnswer/worker_watch", "Whether a GPU worker stopped taking work")


class GpuPreflight(_Open):
    """`gpu_preflight`: can a GPU job start on this card, from every product's view (all three blocks typed from
    their producers' contracts, MF6 Q2)."""

    gpu: str
    verdict: Literal["clear", "busy", "uncertain"]
    busy_reasons: list[str]
    uncertain_reasons: list[str]
    informational_reasons: list[str] = Field(
        description="Held but not busy: miWorkbench's own idle GPU worker context (no job, no lease) (Part C gap 2)")
    mistudio: PreflightWorkbench = Field(description="miWorkbench's card, active jobs and worker watch")  # p9: keep, frozen answer key (DR-53)
    millm: Union[PreflightNotConfigured, PreflightUnreachable, PreflightMiServer] = Field(description="miServer's view of the card (configured, reachable, resident model)")  # p9: keep, frozen answer key (DR-53)
    miforge: Union[PreflightNotConfigured, PreflightUnreachable, PreflightMiForge] = Field(
        description="miForge's pending and running runs")
    read_at: Any = _ref("miworkbench", "ActiveJobsAnswer/read_at", "When the active-job list was read")


class ResolvedCandidate(_Open):
    """`import_wsp_candidate`: the miForge candidate a pending import was filed for, projected from miForge's
    candidate summary (`WspCandidateGetCandidateAnswer`) field by field."""

    candidate_id: Any = _ref("miforge", "WspCandidateGetCandidateAnswer/candidate_id", "The candidate (wspc_…)")
    run_id: Any = _ref("miforge", "WspCandidateGetCandidateAnswer/run_id", "Its WSP run")
    bundle_base_sha256: Any = _ref("miforge", "WspCandidateGetCandidateAnswer/bundle_base_sha256", "Its bundle")
    patch_sha256: Any = _ref("miforge", "WspCandidateGetCandidateAnswer/patch_sha256", "Its patch")
    verdict: Any = _ref("miforge", "WspVerdictReading/value", "miForge's verdict on it")


class ImportPendingByCandidate(_Open):
    """`import_wsp_candidate` by candidate id: the filed approval, with the candidate it covers."""

    approval_request_id: str
    status: Literal["pending_approval"]
    hint: str
    candidate: ResolvedCandidate


class ImportRefusedBeforeFiling(_Open):
    """`wsp._refused` (and miForge's own 4xx, relayed by its code, or a `contract_mismatch`): nothing was filed. The
    experiment form (ENH-014 FR-3a.20) names the experiment, its status, or the arguments given beside it."""

    refused: str
    reason: Any
    filed: Literal[False]
    note: str
    candidate_id: Optional[str] = None
    run_id: Optional[str] = None
    bundle_sha256: Optional[str] = None
    missing: Optional[list[str]] = None
    miforge_status: Optional[int] = None
    tool: Optional[str] = None
    miforge_route: Optional[str] = None
    contract: Optional[str] = None
    contract_revision: Optional[int] = None
    pointer: Optional[str] = None
    experiment_id: Optional[str] = None
    experiment_status: Optional[str] = None
    arguments: Optional[list[str]] = None


class ImportUnavailable(_Open):
    """`import_wsp_candidate`: miForge is not configured, does not answer, or answered something unusable."""

    unavailable: Literal["miforge"]
    reason: str
    filed: Optional[Literal[False]] = None
    note: Optional[str] = None


class ExperimentList(_Open):
    """`manage_wsp_experiment(action="list")`: the list route's body, unchanged (each experiment inside
    `experiments[]`, never at the root, so it is not nested as the other actions' are; 047a-wsp TD-2)."""

    probe_id: Any = _ref("miworkbench", "WspExperimentList/probe_id", "The probe")
    experiments: Any = _ref("miworkbench", "WspExperimentList/experiments", "Its experiments, newest first")
    miforge: Any = _ref("miworkbench", "WspExperimentList/miforge", "Whether miForge answered this read")
    total: Any = _ref("miworkbench", "WspExperimentList/total", "Rows matching the filters, across pages")
    limit: Any = _ref("miworkbench", "WspExperimentList/limit", "This page's size")
    offset: Any = _ref("miworkbench", "WspExperimentList/offset", "Rows skipped before this page")
    next_offset: Any = _ref("miworkbench", "WspExperimentList/next_offset", "The next page's offset, or null")


class ExperimentRows(_Open):
    """`manage_wsp_experiment(action="list")` without `full` (2026-12-18): the rows route's body, unchanged —
    compact rows found by probe, miForge run id or candidate id, one page newest first."""

    rows: Any = _ref("miworkbench", "WspExperimentRows/rows", "Compact experiment rows, newest first")
    miforge: Any = _ref("miworkbench", "WspExperimentRows/miforge", "Whether miForge answered this read")
    total: Any = _ref("miworkbench", "WspExperimentRows/total", "Rows matching the filters, across pages")
    limit: Any = _ref("miworkbench", "WspExperimentRows/limit", "This page's size")
    offset: Any = _ref("miworkbench", "WspExperimentRows/offset", "Rows skipped before this page")
    next_offset: Any = _ref("miworkbench", "WspExperimentRows/next_offset", "The next page's offset, or null")


class ExperimentRescores(_Open):
    """`manage_wsp_experiment(action="rescores")` (2026-12-26): the candidate's re-scores, the route's body unchanged."""

    experiment_id: Any = _ref("miworkbench", "WspRescoreList/experiment_id", "The experiment")
    candidate_id: Any = _ref("miworkbench", "WspRescoreList/candidate_id", "miForge's candidate, or null")
    # Not a `_ref`: the generator reads an `items` path segment as an array's items.
    items: list[dict[str, Any]] = Field(description="miForge's re-score verdict documents, newest first, each with "
                                                    "`rescore` and per_set[].groups when the scorer declared a group")
    count: Any = _ref("miworkbench", "WspRescoreList/count", "How many")


class ExperimentRescoreQueued(_Open):
    """`manage_wsp_experiment(action="rescore")` (2026-12-26): the re-score queued on the wsp worker."""

    experiment_id: Any = _ref("miworkbench", "WspRescoreQueued/experiment_id", "The experiment")
    candidate_id: Any = _ref("miworkbench", "WspRescoreQueued/candidate_id", "miForge's candidate")
    settings: Any = _ref("miworkbench", "WspRescoreQueued/settings", "The settings sent")
    task_id: Any = _ref("miworkbench", "WspRescoreQueued/task_id", "The re-score's task")
    status: Any = _ref("miworkbench", "WspRescoreQueued/status", "queued")


class ExperimentSubmission(_Open):
    """`manage_wsp_experiment(action="submit")` (2026-12-26): miForge's approval (decide_in miforge) or the run."""

    experiment_id: Any = _ref("miworkbench", "WspSubmission/experiment_id", "The experiment")
    like_run_id: Any = _ref("miworkbench", "WspSubmission/like_run_id", "The run whose frozen request is copied")
    support_kind: Any = _ref("miworkbench", "WspSubmission/support_kind", "practice or practice_train")


class ExperimentUnavailable(_Open):
    """`manage_wsp_experiment`: a start or an evaluation when miForge is not configured or not answering; nothing
    was filed or started."""

    unavailable: Literal["miforge"]
    reason: str
    filed: Literal[False]
    note: str


class GpuPreflightRefused(_Open):
    """`gpu_preflight`'s two refusals, which answer `refused: true` (a boolean, unlike the shared string code)."""

    refused: Literal[True]
    detail: Any
    gpu: Optional[str] = Field(default=None)
    status_code: Optional[int] = Field(default=None)


# ── the table ───────────────────────────────────────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class Overlay:
    tool: str
    base: tuple[str, ...]
    code: str
    wrapper: Optional[type[BaseModel]] = None
    nest: Optional[str] = None
    variants: tuple[type[BaseModel], ...] = ()
    items_of: Optional[str] = None
    item_wrapper: Optional[type[BaseModel]] = None
    alternatives_only: bool = False
    #: Arguments that reach the base route's answer in the behavioural test (beyond the required ones).
    drive_args: dict[str, Any] = field(default_factory=dict)
    #: Keys of the base answer the tool answers as null BY DESIGN (a secret kept from agents): the behavioural test
    #: compares every other key with the base answer and requires each of these present and null (070 follow-up).
    withheld: tuple[str, ...] = ()


def _alt(tool: str, *base: str, code: str = "", **kw: Any) -> Overlay:
    return Overlay(tool, tuple(base), code or f"tool:{tool}", alternatives_only=True, **kw)


T = "tool:"
SEND = "src.mcp_server.miserver_send:send"
RELAYED = "src.mcp_server.tools.miserver_approvals:relayed"
#: miDataworks' pending answer passes through unchanged, gaining only a `hint` when it has none (046-3).
POLL_HINT = "src.mcp_server.tools.dataworks:with_poll_hint"

_ROWS: list[Overlay] = [
    # ── native tools (miWorkbench routes under /api/v1) ──
    _alt("cancel_steering_task", "DELETE /api/v1/steering/async/task/{}"),
    Overlay("capture_wsp_heldout", ("POST /api/v1/wsp/captures",), T + "capture_wsp_heldout",
            variants=(NothingToCapture, CaptureRefusedBeforeFiling)),
    _alt("delete_experiment", "DELETE /api/v1/steering/experiments/{}"),
    Overlay("delete_extraction", ("DELETE /api/v1/extractions/{}",), T + "delete_extraction",
            variants=(ExtractionDeleted,)),
    _alt("delete_model", "DELETE /api/v1/models/{}", drive_args={"acknowledge_permanent": True}),
    _alt("delete_probe_training_run", "DELETE /api/v1/probe-monitors/runs/{}", drive_args={"acknowledge_permanent": True}),
    _alt("evaluate_probe_monitor", "POST /api/v1/probe-monitors/probes/{}/evaluate"),
    # 050 P4: the route's own answer, or its pending 202 relayed (`family.relay_route_pending`) as the tool-side pending.
    _alt("request_jlens_override", "POST /api/v1/jlens/overrides"),
    _alt("revoke_jlens_override", "POST /api/v1/jlens/overrides/{}/revoke"),
    # 050 P4 4.5: an agent's gate record, on the route that gates every agent.
    _alt("record_jlens_gate", "POST /api/v1/jlens/gate-requests"),
    # Gap G-M (2026-12-19): an agent's record of an acquired lens's identity, on the route that gates every agent.
    _alt("record_jlens_identity", "POST /api/v1/jlens/identity-records"),
    Overlay("get_approval_status", (), "src.mcp_server.tools.approvals:describe", variants=(ApprovalDescription,)),
    _alt("get_feature_by_index", "GET /api/v1/saes/{}/features/by-index/{}",
         "GET /api/v1/trainings/{}/features/by-index/{}", drive_args={"sae_id": "sae_1"}),
    _alt("get_steering_result", "GET /api/v1/steering/async/result/{}"),
    Overlay("get_steering_samples", ("GET /api/v1/validation-manifests/{}",), T + "get_steering_samples",
            variants=(SteeringSamplesOfCircuit,), drive_args={"manifest_id": "vman_1"}),
    # ENH-014 FR-3a.19 (047a-wsp TD-2, TD-8): the experiment under `experiment` (the view's own `approval` is not the
    # result language's); the list's body unchanged (compact rows, or whole experiments with `full`), typed by its
    # contract definition.
    Overlay("manage_wsp_experiment", ("POST /api/v1/wsp/experiments", "GET /api/v1/wsp/experiments/{}",
                                      "POST /api/v1/wsp/experiments/{}/evaluate"),
            "src.mcp_server.tools.wsp_experiments:experiment_answer", nest="experiment",
            variants=(ExperimentList, ExperimentRows, ExperimentUnavailable, ExperimentRescores,
                      ExperimentRescoreQueued, ExperimentSubmission),
            drive_args={"action": "get", "experiment_id": "wsx_000000000001"}),
    Overlay("import_wsp_candidate", ("POST /api/v1/wsp/candidates/import", "POST /api/v1/wsp/experiments/{}/import"),
            "src.mcp_server.tools.wsp:with_import_poll",
            variants=(ImportPendingByCandidate, ImportRefusedBeforeFiling, ImportUnavailable),
            drive_args={"run_document": {"run_id": "wsp_1"}, "patch_manifest": {}, "edit_npz_b64": "QUJD",
                        "approval_request_id": "apr_1"}),
    # ENH-016 056 FR-3: the J-Lens candidate import, the same poll and the same refusals before filing.
    Overlay("import_jlens_wsp_candidate", ("POST /api/v1/jlens/wsp/candidates/import",),
            "src.mcp_server.tools.wsp:with_import_poll",
            variants=(ImportRefusedBeforeFiling, ImportUnavailable),
            drive_args={"run_document": {"run_id": "wsp_1"}, "patch_manifest": {}, "edit_npz_b64": "QUJD",
                        "band_prompts": ["The capital of France is"], "approval_request_id": "apr_1"}),
    Overlay("get_task_status", ("GET /api/v1/task-queue/{}", "GET /api/v1/task-queue/active", "GET /api/v1/task-queue"),
            "src.mcp_server.tools.jobs:_answer_lookup", variants=(TaskNotFound, TaskPointer),
            drive_args={"task_queue_id": "tq_1"}),
    Overlay("gpu_preflight", (), T + "gpu_preflight", variants=(GpuPreflight, GpuPreflightRefused),
            drive_args={"gpu": "GPU-00000000-0000-0000-0000-000000000000"}),
    _alt("list_trainings", "GET /api/v1/trainings"),
    _alt("recalibrate_probe_monitor", "POST /api/v1/probe-monitors/probes/{}/recalibrate"),
    Overlay("register_probe_dataset", ("POST /api/v1/probe-monitors/datasets",), T + "register_probe_dataset",
            wrapper=PositiveLabelsNote, drive_args={"behaviour": "pii", "role": "train"}),
    Overlay("resume_labeling", ("POST /api/v1/labeling/panel",), T + "resume_labeling", variants=(NothingLeftToLabel,)),
    _alt("score_probe_family", "POST /api/v1/probe-monitors/behaviours/{}/family/score-batch", drive_args={"text": "t"}),
    _alt("score_probe_monitor", "POST /api/v1/probe-monitors/probes/{}/score", drive_args={"text": "t"}),
    _alt("score_probe_monitor_batch", "POST /api/v1/probe-monitors/probes/{}/score-batch",
         drive_args={"inputs": [{"text": "t"}]}),
    _alt("start_circuit_capture", "POST /api/v1/circuit-capture"),
    # 070 FR-070.8: the route's own answer, or the tool-side approval (with the acceptance's forecast card beside it).
    _alt("start_barrier_acceptance", "POST /api/v1/probe-monitors/probes/{}/barrier-acceptances"),
    Overlay("start_probe_judge_run", ("POST /api/v1/probe-monitors/judge-runs",),
            "src.mcp_server.tools.probe_monitors:_with_gate_note", wrapper=JudgeGateNote),
    Overlay("start_probe_spot_check", ("POST /api/v1/probe-monitors/spot-checks",),
            "src.mcp_server.tools.probe_monitors:_with_gate_note", wrapper=JudgeGateNote),
    Overlay("start_probe_training_run", ("POST /api/v1/probe-monitors/runs",), T + "start_probe_training_run",
            wrapper=TrainingForecast),
    _alt("steer_combined", "POST /api/v1/steering/async/combined"),
    _alt("steer_compare", "POST /api/v1/steering/async/compare"),
    _alt("steer_sweep", "POST /api/v1/steering/async/sweep"),
    _alt("update_probe_dataset_columns", "PATCH /api/v1/probe-monitors/datasets/{}/columns",
         drive_args={"text_column": "text"}),
    # ── miServer relays (miServer's contract keys) ──
    Overlay("miserver_status", ("GET /api/health/detailed",), T + "miserver_status", wrapper=StatusJLensBlock),
    Overlay("miserver_acquire_lease", ("POST /api/models/{}/lease",), T + "miserver_acquire_lease",
            wrapper=LeaseHint, nest="lease"),
    _alt("miserver_arm_probe", "POST /api/probes/{}/arm"),
    # v1.34 (train W-6, UI-MCP-PARITY): argument refusals before the gate, then the route's own answer.
    _alt("miserver_attach_sae", "POST /api/saes/{}/attach", "POST /api/saes/attach-set",
         drive_args={"sae_id": "sae_x", "layer": 1, "acknowledge_live_change": True}),  # D14b (train PW1r)
    Overlay("miserver_batch_lease", ("POST /v1/batches/{}/lease",), SEND, wrapper=SendProvenance, nest="result"),
    Overlay("miserver_batch_results", (), T + "miserver_batch_results", variants=(BatchResultsPage,)),
    Overlay("miserver_batch_status", ("GET /v1/batches/{}",), SEND, wrapper=SendProvenance, nest="result"),
    Overlay("miserver_cancel_batch", ("POST /v1/batches/{}/cancel",), SEND, wrapper=SendProvenance, nest="result"),
    _alt("miserver_circuit_sensing_clear", "DELETE /api/circuit-sensing/events", drive_args={"circuit_id": "c"}),
    _alt("miserver_circuit_sensing_events", "GET /api/circuit-sensing/events"),
    _alt("miserver_clear_probe_events", "DELETE /api/probes/events", drive_args={"probe_id": "p"}),
    Overlay("miserver_delete_circuit", ("DELETE /api/circuits/{}",), T + "miserver_delete_circuit",
            wrapper=ServingGuardSkipped, drive_args={"acknowledge_serving": True}),
    _alt("miserver_delete_cluster", "DELETE /api/clusters/{}", drive_args={"acknowledge_permanent": True}),
    _alt("miserver_delete_model", "DELETE /api/models/{}", code=RELAYED, drive_args={"acknowledge_permanent": True}),
    _alt("miserver_delete_probe", "DELETE /api/probes/{}", drive_args={"acknowledge_events_deleted": True}),
    _alt("miserver_delete_profile", "DELETE /api/profiles/{}", drive_args={"acknowledge_permanent": True}),
    _alt("miserver_delete_rule_set", "DELETE /api/rule-sets/{}", drive_args={"acknowledge_delete": True}),
    _alt("miserver_download_model", "POST /api/models"),
    Overlay("miserver_embeddings", ("POST /v1/embeddings",), SEND, wrapper=SendProvenance, nest="result"),
    Overlay("miserver_generate", ("POST /v1/chat/completions",),
            "src.mcp_server.tools.miserver_inference:lift_probe_verdicts", wrapper=GenerateProvenance, nest="result"),
    Overlay("miserver_get_approval_status", ("GET /api/approvals/{}",), T + "miserver_get_approval_status",
            variants=(RemoteApprovalNotFound,)),
    Overlay("miserver_get_model", ("GET /api/models/{}",), "src.mcp_server.tools.miserver_models:_with_progress_note",
            wrapper=ProgressNote),
    _alt("miserver_import_circuit", "POST /api/circuits/import", drive_args={"definition": {"x": 1}}),
    _alt("miserver_import_cluster", "POST /api/clusters/import", "POST /api/clusters/hub/import",
         drive_args={"definition": {"x": 1}}),
    Overlay("miserver_import_probe", ("POST /api/probes/import", "POST /api/probes/hub/import"),
            "src.mcp_server.tools.miserver_probes:with_probe_id", wrapper=ProbeImportAnswer,
            drive_args={"definition": {"x": 1}}),
    _alt("miserver_import_rule_set", "POST /api/rule-sets/import", code=RELAYED),
    # 069-C (ENH-019): the weights upload relay answers the miWorkbench send route's report, or its refusal, verbatim.
    _alt("miserver_upload_probe_weights", "POST /api/v1/probe-monitors/probes/{}/send-weights-to-miserver",
         drive_args={"mistudio_probe_id": "pm_0123456789abcdef", "probe_id": "probe_1"}),
    Overlay("miserver_lease_status", ("GET /api/models/{}/lease",), T + "miserver_lease_status",
            variants=(AnyLeaseHeld,), drive_args={"model_id": 1}),
    Overlay("miserver_list_models", ("GET /api/models",), T + "miserver_list_models", variants=(ModelList,),
            items_of="models", item_wrapper=ContextLengthNote),
    Overlay("miserver_load_model", (), T + "miserver_load_model", variants=(LoadStarted,)),
    _alt("miserver_measure_probe_capacity", "POST /api/models/{}/probe-capacity/measure", code=RELAYED),
    Overlay("miserver_probe_sessions", ("GET /api/probes/sessions",),
            "src.mcp_server.tools.miserver_probes:session_summaries", variants=(ProbeSessionList,),
            items_of="sessions"),
    Overlay("miserver_recalibrate_probe", ("POST /api/probes/{}/recalibrate",), T + "miserver_recalibrate_probe",
            wrapper=DetectorUnverified),
    _alt("miserver_renew_lease", "POST /api/models/{}/lease/renew"),
    _alt("miserver_request_probe_limits", "PUT /api/models/{}/probe-limits", code=RELAYED),
    Overlay("miserver_score_chat", ("POST /v1/chat/completions",),
            "src.mcp_server.tools.miserver_inference:lift_probe_verdicts", wrapper=ProbeVerdicts, nest="result"),
    Overlay("miserver_score_completion", ("POST /v1/completions",), SEND, wrapper=SendProvenance, nest="result"),
    Overlay("miserver_score_probes", ("POST /api/probes/score",), SEND, wrapper=SendProvenance, nest="result",
            drive_args={"inputs": [{"text": "t"}]}),
    _alt("miserver_sensing_clear", "DELETE /api/sensing/events", drive_args={"profile_id": "p"}),
    _alt("miserver_sensing_config", "PUT /api/sensing/{}/config", drive_args={"min_k": 1}),
    _alt("miserver_sensing_events", "GET /api/sensing/events"),
    _alt("miserver_set_model_context_ceiling", "PUT /api/models/{}/context-ceiling", code=RELAYED,
         drive_args={"context_ceiling": 4096}),
    _alt("miserver_set_telemetry", "PUT /api/environment", code=RELAYED,
         drive_args={"values": {"TELEMETRY_TRACES_ENABLED": True}}),
    Overlay("miserver_submit_batch", ("POST /v1/batches",), SEND, wrapper=SendProvenance, nest="result"),
    _alt("miserver_unload_model", "POST /api/models/{}/unload", code=RELAYED),
    _alt("miserver_apply_adapter", "POST /api/adapter/apply", code=RELAYED, drive_args={"path": "run/adapters/step-1"}),
    # ENH-019 070-C (miServer 056): barrier steering. Each relay answers miServer's body, its relayed pending, or
    # miServer's refusal with its code unchanged (`_barrier_relay`). The routes enter the vendored contract with 056.
    _alt("miserver_arm_barrier_steering", "POST /api/probes/{}/steer", drive_args={"probe_id": "pr_1"}),
    _alt("miserver_disarm_barrier_steering", "POST /api/probes/{}/steer/disarm", drive_args={"probe_id": "pr_1"}),
    _alt("miserver_barrier_steering_status", "GET /api/probes/steering"),
    # 070 debt (TD-056-1): miServer's `BarrierSteerPreview` with `confirm_token` answered null (withheld from agents,
    # D35; the key stays, as revision 30 requires it).
    _alt("miserver_preview_barrier_steering", "GET /api/probes/{}/steer/preview", drive_args={"probe_id": "pr_1"},
         withheld=("confirm_token",)),
    _alt("miserver_barrier_steering_captures", "GET /api/probes/steering/captures"),
    _alt("miserver_remove_adapter", "POST /api/adapter/remove", code=RELAYED),
    _alt("miserver_update_profile", "PATCH /api/profiles/{}", drive_args={"name": "renamed"}),
    Overlay("miserver_upload_batch_file", ("POST /v1/files",), SEND, wrapper=SendProvenance, nest="result"),
    # ── ENH-014 PW1 (train PW1r, miServer contract v1.35): argument and acknowledgement refusals before the gate, then
    # the route's own answer; the two class-2 deletes relay miServer's pending answer. A family row lists every route
    # its actions call and is driven through one of them.
    _alt("miserver_detach_sae", "POST /api/saes/{}/detach", drive_args={"acknowledge_live_change": True}),
    _alt("miserver_steering", "GET /api/saes/steering", "POST /api/saes/steering", "POST /api/saes/steering/batch",
         "DELETE /api/saes/steering/{}", "DELETE /api/saes/steering", "POST /api/saes/steering/enable",
         "POST /api/saes/steering/disable", drive_args={"action": "get"}),
    _alt("miserver_monitoring", "GET /api/monitoring", "POST /api/monitoring/configure", "POST /api/monitoring/enable",
         "DELETE /api/monitoring/history", "DELETE /api/monitoring/statistics", "POST /api/monitoring/statistics/top",
         drive_args={"action": "get"}),
    _alt("miserver_sae", "POST /api/saes/download", "POST /api/saes/preview", "POST /api/saes/{}/cancel",
         "DELETE /api/saes/{}", drive_args={"action": "preview", "repository_id": "o/r"}),
    _alt("miserver_profile", "POST /api/profiles", "POST /api/profiles/save-current", "POST /api/profiles/import",
         "GET /api/profiles/{}/export", drive_args={"action": "save_current", "name": "n"}),
    _alt("miserver_set_environment", "PUT /api/environment", code=RELAYED,
         drive_args={"values": {"LOG_LEVEL": "INFO"}, "acknowledge_live_change": True}),
    _alt("miserver_reset_breaker", "POST /api/health/circuits/{}/reset", drive_args={"name": "huggingface"}),
    _alt("miserver_model_lock", "POST /api/models/{}/lock", "POST /api/models/{}/unlock",
         drive_args={"model_id": 1, "action": "lock", "acknowledge_live_change": True}),
    _alt("miserver_delete_probe_session", "DELETE /api/probes/sessions/{}", code=RELAYED,
         drive_args={"session_id": "ps_1"}),
    # ── ENH-016 051 (miServer contract v1.37 `miserver_jlens`): each answers its route, a load or mount refusal
    # (`miserver_send.refusal`), or for the three gated tools miServer's relayed pending answer.
    _alt("miserver_list_jlens_lenses", "GET /api/jlens/lenses"),
    _alt("miserver_import_jlens_lens", "POST /api/jlens/lenses/import"),
    _alt("miserver_get_jlens_lens", "GET /api/jlens/lenses/{}"),
    _alt("miserver_delete_jlens_lens", "DELETE /api/jlens/lenses/{}", drive_args={"acknowledge_permanent": True}),
    _alt("miserver_mount_jlens_lens", "POST /api/jlens/lenses/{}/mount", code=RELAYED,
         drive_args={"lens_id": "jl_1"}),
    _alt("miserver_unmount_jlens_lens", "POST /api/jlens/lenses/{}/unmount"),
    _alt("miserver_request_jlens_ungated_override", "POST /api/jlens/lenses/{}/override", code=RELAYED,
         drive_args={"lens_id": "jl_1", "use_class": "watch", "reason": "r"}),
    _alt("miserver_revoke_jlens_ungated_override", "DELETE /api/jlens/lenses/{}/override/{}", code=RELAYED,
         drive_args={"lens_id": "jl_1", "use_class": "watch"}),
    _alt("miserver_jlens_readout", "POST /api/jlens/readout"),
    # ── ENH-016 047-2 / 048-2 (contract v1.38 watchlists, v1.39 intervention profiles): the route's answer, a
    # refusal before sending (an unacknowledged delete, a clear with no scope), or the two gated relays' pending answer.
    _alt("miserver_import_watchlist", "POST /api/jlens/watchlists/import"),
    _alt("miserver_list_watchlists", "GET /api/jlens/watchlists"),
    _alt("miserver_get_watchlist", "GET /api/jlens/watchlists/{}"),
    _alt("miserver_arm_watchlist", "POST /api/jlens/watchlists/{}/arm", code=RELAYED, drive_args={"watchlist_id": "jw_1"}),
    _alt("miserver_disarm_watchlist", "POST /api/jlens/watchlists/{}/disarm"),
    _alt("miserver_delete_watchlist", "DELETE /api/jlens/watchlists/{}", drive_args={"acknowledge_permanent": True}),
    _alt("miserver_watchlist_events", "GET /api/jlens/watch-events"),
    _alt("miserver_get_watchlist_event", "GET /api/jlens/watch-events/{}"),
    _alt("miserver_clear_watchlist_events", "DELETE /api/jlens/watch-events", drive_args={"all": True}),
    _alt("miserver_import_jlens_profile", "POST /api/jlens/profiles/import"),
    # Hub profiles (miServer contract v1.50): the index read and one listed file imported.
    _alt("miserver_list_jlens_hub_documents", "GET /api/jlens/hub-documents",
         drive_args={"repo_id": "o/r", "path_in_repo": "p"}),
    _alt("miserver_import_jlens_hub_document", "POST /api/jlens/hub-documents/import",
         drive_args={"repo_id": "o/r", "path_in_repo": "p", "file": "profiles/a.json"}),
    _alt("miserver_list_jlens_profiles", "GET /api/jlens/profiles"),
    _alt("miserver_get_jlens_profile", "GET /api/jlens/profiles/{}"),
    _alt("miserver_set_jlens_profile_scope", "POST /api/jlens/profiles/{}/scope",
         drive_args={"profile_id": "jp_1", "scope": "write"}),
    _alt("miserver_rename_jlens_profile", "PATCH /api/jlens/profiles/{}",
         drive_args={"profile_id": "jp_1", "name": "n"}),
    _alt("miserver_activate_jlens_profile", "POST /api/jlens/profiles/{}/activate", code=RELAYED,
         drive_args={"profile_id": "jp_1"}),
    _alt("miserver_deactivate_jlens_profile", "POST /api/jlens/profiles/{}/deactivate"),
    _alt("miserver_delete_jlens_profile", "DELETE /api/jlens/profiles/{}", drive_args={"acknowledge_permanent": True}),
    _alt("miserver_delete_batch_file", "DELETE /v1/files/{}", code=RELAYED,
         drive_args={"file_id": "file-1", "acknowledge_permanent": True}),
    # ── ENH-014 PW3a: the family tools (FR-3.0.1) and single-action tools that refuse before sending. Each answers its
    # action's route unchanged, the route's pending 202 as the tool-side pending answer, or a refusal (alternatives).
    _alt("delete_behaviour", "DELETE /api/v1/probe-monitors/behaviours/{}", drive_args={"acknowledge_permanent": True}),
    _alt("delete_circuit_run", "DELETE /api/v1/circuit-capture/{}", "DELETE /api/v1/circuit-discovery/{}"),
    _alt("delete_probe_spot_check", "DELETE /api/v1/probe-monitors/spot-checks/{}"),
    _alt("delete_jlens_intervention_prompts", "DELETE /api/v1/jlens/interventions/{}/prompts",
         drive_args={"record_key": "ir_0123456789abcdef", "acknowledge_permanent": True}),
    _alt("manage_activation_extraction", "POST /api/v1/models/{}/estimate-extraction",
         "POST /api/v1/models/{}/extract-activations", "POST /api/v1/models/{}/extractions/{}/retry",
         "POST /api/v1/models/{}/extractions/{}/cancel", "DELETE /api/v1/models/{}/extractions",
         drive_args={"action": "cancel", "extraction_id": "ext_1"}),
    _alt("manage_enhanced_labeling_job", "POST /api/v1/extractions/{}/label/enhanced/batch",
         "POST /api/v1/enhanced-labeling/{}/cancel", drive_args={"action": "cancel", "job_id": "job_1"}),
    _alt("manage_failed_tasks", "POST /api/v1/task-queue/failed/{}/{}/dismiss", "POST /api/v1/task-queue/failed/dismiss-all",
         "DELETE /api/v1/task-queue/{}", "POST /api/v1/task-queue/{}/retry", drive_args={"action": "dismiss_all"}),
    _alt("manage_feature_extraction", "POST /api/v1/saes/{}/extract-features", "POST /api/v1/saes/batch-extract-features",
         "POST /api/v1/saes/{}/cancel-extraction", "POST /api/v1/gpu-starts/preflight",
         drive_args={"action": "cancel", "sae_id": "sae_1"}),
    _alt("manage_labeling_job", "POST /api/v1/labeling", "POST /api/v1/labeling/{}/cancel", "DELETE /api/v1/labeling/{}",
         drive_args={"action": "cancel", "labeling_job_id": "lj_1"}),
    _alt("manage_model", "PATCH /api/v1/models/{}", "POST /api/v1/models/{}/redownload",
         drive_args={"action": "rename", "name": "renamed"}),
    _alt("manage_neuronpedia", "POST /api/v1/neuronpedia/export", "POST /api/v1/neuronpedia/export/{}/cancel",
         "DELETE /api/v1/neuronpedia/export/{}", "POST /api/v1/neuronpedia/push-local",
         "POST /api/v1/neuronpedia/compute-dashboard-data", drive_args={"action": "cancel_export", "job_id": "npx_1"}),
    _alt("manage_nlp_analysis", "POST /api/v1/extractions/{}/analyze-nlp", "POST /api/v1/features/{}/analyze-nlp",
         "POST /api/v1/extractions/{}/cancel-nlp", "POST /api/v1/extractions/{}/reset-nlp",
         drive_args={"action": "cancel", "extraction_id": "ext_1"}),
    _alt("manage_sae", "POST /api/v1/saes/download", "POST /api/v1/saes/hf/preview", "POST /api/v1/saes/import/file",
         "POST /api/v1/saes/import/training", "POST /api/v1/saes/upload", "DELETE /api/v1/saes/{}",
         drive_args={"action": "preview", "repo_id": "org/repo"}),
    _alt("manage_sae_training", "POST /api/v1/trainings", "POST /api/v1/trainings/{}/control",
         "POST /api/v1/trainings/{}/evaluate", "POST /api/v1/trainings/{}/finalize", "DELETE /api/v1/trainings/{}",
         drive_args={"action": "finalize", "training_id": "train_1"}),
    _alt("manage_steering_recovery", "POST /api/v1/steering/cleanup", "POST /api/v1/steering/reset",
         drive_args={"action": "reset", "acknowledge_live_change": True}),
    _alt("manage_training_checkpoints", "POST /api/v1/trainings/{}/checkpoints/prune",
         "POST /api/v1/trainings/checkpoints/prune-all", "DELETE /api/v1/trainings/{}/checkpoints/{}",
         drive_args={"action": "prune_all"}),
    # ── ENH-014 PW3b: the family tools (each action answers its route's body, or a refusal before anything is sent) ──
    _alt("manage_extraction_template", "POST /api/v1/extraction-templates", "PATCH /api/v1/extraction-templates/{}",
         "DELETE /api/v1/extraction-templates/{}", "POST /api/v1/extraction-templates/{}/favorite",
         "POST /api/v1/extraction-templates/import", "POST /api/v1/extraction-templates/export",
         drive_args={"action": "export"}),
    _alt("manage_prompt_template", "POST /api/v1/prompt-templates", "PATCH /api/v1/prompt-templates/{}",
         "DELETE /api/v1/prompt-templates/{}", "POST /api/v1/prompt-templates/{}/duplicate",
         "POST /api/v1/prompt-templates/{}/favorite", "POST /api/v1/prompt-templates/import",
         "POST /api/v1/prompt-templates/export", drive_args={"action": "export"}),
    _alt("manage_training_template", "POST /api/v1/training-templates", "PATCH /api/v1/training-templates/{}",
         "DELETE /api/v1/training-templates/{}", "POST /api/v1/training-templates/{}/favorite",
         "POST /api/v1/training-templates/import", "POST /api/v1/training-templates/export",
         drive_args={"action": "export"}),
    _alt("manage_labeling_prompt_template", "POST /api/v1/labeling-prompt-templates",
         "PATCH /api/v1/labeling-prompt-templates/{}", "DELETE /api/v1/labeling-prompt-templates/{}",
         "POST /api/v1/labeling-prompt-templates/{}/clone", "POST /api/v1/labeling-prompt-templates/{}/set-default",
         "POST /api/v1/labeling-prompt-templates/import", "POST /api/v1/labeling-prompt-templates/export",
         drive_args={"action": "export"}),
    _alt("manage_setting", "PUT /api/v1/settings", "DELETE /api/v1/settings/{}",
         drive_args={"action": "set", "key": "labeling_default_batch_size", "value": "8"}),
    _alt("manage_cluster_profile", "PATCH /api/v1/cluster-profiles/{}", "DELETE /api/v1/cluster-profiles/{}",
         "POST /api/v1/cluster-profiles/import", drive_args={"action": "update", "profile_id": "cp", "name": "n"}),
    _alt("manage_dataset", "PATCH /api/v1/datasets/{}", "DELETE /api/v1/datasets/{}",
         drive_args={"action": "update", "dataset_id": "d", "name": "n"}),
    _alt("manage_tokenization", "POST /api/v1/datasets/{}/tokenize", "POST /api/v1/datasets/tokenize-preview",
         "POST /api/v1/datasets/{}/tokenizations/{}/cancel", "DELETE /api/v1/datasets/{}/tokenizations/{}",
         drive_args={"action": "cancel", "dataset_id": "d", "tokenization_id": "t"}),
    # ── miDataworks relays (046-3; miDataworks' contract keys, product-qualified) ──
    _alt("dataworks_delete_version", "dataworks:DELETE /api/v1/versions/{}", code=POLL_HINT),
    _alt("dataworks_publish_version", "dataworks:POST /api/v1/publishes", code=POLL_HINT),
    _alt("dataworks_send_detector_set", "dataworks:POST /api/v1/detector-sets/{}/send", code=POLL_HINT),
    _alt("dataworks_start_label_run", "dataworks:POST /api/v1/label-runs", code=POLL_HINT),
    # (052's fit-corpus and minimal-pairs relays answer unchanged: miDataworks does not gate them; train 2.)
]

OVERLAYS: dict[str, Overlay] = {row.tool: row for row in _ROWS}
assert len(OVERLAYS) == len(_ROWS), "a tool has two overlay rows"
