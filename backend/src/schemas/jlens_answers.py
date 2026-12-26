"""The answers of six J-lens routes (046 FTASKS 8.7; FTID §3.5): `jlens.py`.

Documentation only (FR-046.5 as amended 2026-11-26): each route keeps its serializer; these models are named in its
`responses=`. A key one branch writes and another does not is `may_be_absent()`.

`GET /jlens/artifacts/{slug}/document` answers a `mistudio.jlens-artifact/v1` document, a kind published in
`docs/schemas/jspace-contracts-v1.json`, so it gets no model here: its `responses=` is a `$ref` to that file's `$id`
(`JSPACE_CONTRACTS_ID`, FR-046.11), as `GET /circuits/{id}/export` is.
"""
from __future__ import annotations

from typing import Annotated, Any, List, Literal, Optional, Union

from pydantic import BaseModel, ConfigDict, Field, RootModel

from .answer_fields import history_form, may_be_absent
from .jspace_contracts import (
    JLensArtifactDocument,
    JLensArtifactDocumentV2,
    ReadoutRecordDocument,
    WatchlistDocument,
    WorkspaceAnnotationDocument,
)

#: The `$id` of `docs/schemas/jspace-contracts-v1.json` (the four J-space kinds, a `oneOf`), which
#: `GET /jlens/artifacts/{slug}/document` answers one kind of (`JLensArtifactDocument`) unchanged (FR-046.11).
JSPACE_CONTRACTS_ID = "https://raw.githubusercontent.com/hitsainet/miStudio/main/docs/schemas/jspace-contracts-v1.json"  # noqa: E501

# ── GET /jlens/template-lens/{task_id} ──────────────────────────────────────────────────────────────────────────


class TemplateLensLayer(BaseModel):
    """One phrase's direction at one layer."""

    direction: list[float] = Field(description="The unit direction, d_model values")
    separation_in_baseline_std: float
    raw_norm: float


class TemplateLensEntry(BaseModel):
    """One phrase's template (`jlens_probe_tasks._template_lens`): the `TemplateLensSpec` fields, computed."""

    phrase: str
    n_contexts: int
    baseline_set: str
    whitening: str
    direction_available: bool
    contexts_sha256: str
    layers: dict[str, TemplateLensLayer] = Field(description="By layer index (as a string)")


class TemplateLensPoll(BaseModel):
    """`GET /jlens/template-lens/{task_id}`: the build's Celery state and, once it succeeded, its result.

    Four forms, told apart by `status`: a Celery state still running (`stage`); `FAILURE` (`error`); `SUCCESS` with the
    templates; and a task that returned without building (`skipped`, `cancelled`, or `failed` when it lost its GPU
    lease), whose own `status` replaces `SUCCESS` and which carries `scope`, `target_id`, `reason` and `detail`."""

    task_id: str
    status: str = Field(description="A Celery state (PENDING, PROGRESS, SUCCESS, FAILURE, …), or the task's own "
                                    "status when it returned without building: skipped, cancelled or failed")
    stage: Optional[str] = may_be_absent(description="While running: loading_model, baseline or phrases")
    error: Optional[str] = may_be_absent(description="On FAILURE: the exception's text")
    templates: Optional[list[TemplateLensEntry]] = may_be_absent(description="On SUCCESS")
    mode: Optional[str] = may_be_absent(description="On SUCCESS: template_lens")
    model: Optional[str] = may_be_absent(description="On SUCCESS: the model's name")
    hook_target: Optional[str] = may_be_absent(description="On SUCCESS: where the residual was read")
    limitations: Optional[list[str]] = may_be_absent(description="On SUCCESS")
    evidence_rung: Optional[int] = may_be_absent(description="On SUCCESS: 0")
    scope: Optional[str] = may_be_absent(description="Returned without building: the job kind")
    target_id: Optional[str] = may_be_absent(description="Returned without building: the job's target")
    reason: Optional[str] = may_be_absent(description="skipped (already_<status>) or failed (the lease was lost)")
    detail: Optional[str] = may_be_absent(description="cancelled or failed: what stopped it")


# ── POST /jlens/attention-readout ───────────────────────────────────────────────────────────────────────────────


class AttentionHeadComponent(BaseModel):
    """One singular component of one head's projection, read as tokens."""

    head: int
    component: int = Field(description="The component's rank (0 is the largest)")
    singular_value: float
    energy_fraction: float
    toward_tokens: list[str]
    away_tokens: list[str] = Field(description="The other end: a singular vector has no sign")


class AttentionMatrixReadout(BaseModel):
    side: str = Field(description="read (Q/K/V) or write (O)")
    checkpoint_key: str
    n_heads: int
    heads: list[AttentionHeadComponent]


class AttentionReadoutAnswer(BaseModel):
    """`POST /jlens/attention-readout` (`jlens_attention_readout.readout`): weights only, rung 0."""

    layer: int
    head_dim: int
    lens_type: str = Field(description="LOGIT_LENS")
    matrices: dict[str, AttentionMatrixReadout] = Field(description="By projection name, as the model calls it")
    evidence_rung: int
    gate: Optional[dict[str, Any]] = Field(
        None, description="050 FR-050.12: the model's lens's gate block; rung 0 runs in every state and says which")


# ── GET /jlens/annotations ──────────────────────────────────────────────────────────────────────────────────────


class JLensAnnotationLensRef(BaseModel):
    """054 FR-5 (R5): exactly three fields."""

    slug: str = Field(description="The lens's artifact identifier")
    lens_sha256: str = Field(description="64 lowercase hex: the local lens file digest the gate binds to")
    shipped_lens_sha256: Optional[str] = Field(
        description="64 lowercase hex: the digest of the file on the Hub (051's publication record whose local digest "
                    "equals lens_sha256); null while unpublished")


class JLensAnnotationVerdictRow(BaseModel):
    """054 FR-5: one imported judge verdict (never written into the feature's label)."""

    dataset_version: str
    run_id: Optional[str]
    rubric: Optional[str]
    judges: list[Union[str, dict[str, Any]]]
    verdict: Optional[str]
    reviewed_label: Optional[str]
    lexical_disagreement: Optional[float]
    warnings: list[dict[str, Any]]
    imported_at: Optional[str]


class JLensAnnotationRow(BaseModel):
    """One persisted annotation (`JLensFeatureAnnotation`, as `list_annotations` serves it)."""

    feature_index: int
    surface: str = Field(description="decoder or encoder")
    lens_type: str
    layer: int
    lens_kurtosis: Optional[float]
    workspace_class: str
    top_tokens: list[str] = Field(description="Decoded tokens (stored JSON)")
    compared_label: Optional[str]
    disagreement_score: Optional[float]
    has_disagreement: bool
    evidence_rung: int
    updated_at: Optional[str]
    # 054 FR-5 (R5): every key on every row; a value may be null with its reason. miDataworks 026 reads model_id,
    # lens_ref, lexical_disagreement, existing_label, existing_labeler and gate by these names.
    lexical_disagreement: Optional[float] = Field(
        description="Equal to disagreement_score (the name MIDATAWORKS-JSPACE-001 BR-014 reads; PD-054-12)")
    model_id: Optional[str] = Field(description="The Hugging Face repository id of the SAE's model (models.repo_id)")
    model_id_reason: Optional[str] = Field(description="Why model_id is null: sae_has_no_model | model_has_no_repo_id")
    miworkbench_model_id: Optional[str] = Field(description="miWorkbench's internal model id")
    lens_ref: Optional[JLensAnnotationLensRef] = Field(description="The lens a JACOBIAN_LENS row was made with")
    lens_ref_reason: Optional[str] = Field(description="Why lens_ref is null: logit_lens | not_recorded")
    existing_label: Optional[str] = Field(description="The feature's current label (features.name)")
    existing_labeler: Union[str, dict[str, Any]] = Field(
        description="{label_source, label_model}, or the string 'not reported'")
    gate: dict[str, Any] = Field(
        description="050's gate block for lens_ref, or {applies: false, reason: no_lens} when lens_ref is null")
    verdicts: list[JLensAnnotationVerdictRow] = Field(description="Judge verdicts imported beside this annotation")


class JLensAnnotationListAnswer(BaseModel):
    """`GET /jlens/annotations`: the label-disagreement queue, one page."""

    sae_id: str
    total: int
    limit: int
    offset: int
    annotations: list[JLensAnnotationRow]


# ── POST /jlens/documents/validate ──────────────────────────────────────────────────────────────────────────────

#: The four kinds `jspace_documents.parse_document` reads, told apart by `kind`.
JSpaceDocument = Annotated[
    Union[JLensArtifactDocument, WorkspaceAnnotationDocument, ReadoutRecordDocument, WatchlistDocument],
    Field(discriminator="kind"),
]


class JSpaceDocumentValidated(BaseModel):
    """`POST /jlens/documents/validate`: the document's kind and the document as this build reads it."""

    kind: str = Field(description="The document's versioned kind")
    document: JSpaceDocument


# ── POST /jlens/documents/validate-v2 ───────────────────────────────────────────────────────────────────────────


class JLensArtifactV2Validated(BaseModel):
    """`POST /jlens/documents/validate-v2`: an acquired lens's v2 document as this build reads it (train 3 fix A)."""

    kind: Literal["mistudio.jlens-artifact/v2"] = Field(description="The document's versioned kind")
    document: JLensArtifactDocumentV2


# ── GET /jlens/reports/replication ──────────────────────────────────────────────────────────────────────────────


class ReplicationLensResult(BaseModel):
    """One lens's figures (`jlens_replication.ReplicationReport.to_dict`). Null means not measured, never zero."""

    lens: str
    pass_at_k_auc: dict[str, Optional[float]] = Field(description="By evaluation set")
    ablation_kl: Optional[float]
    swap_success_rate: Optional[float]
    coverage: list[str] = Field(description="The evaluation sets that produced a figure")


class ReplicationReportAnswer(BaseModel):
    """`GET /jlens/reports/replication`: the stored replication report (the route answers null when none is stored)."""

    model_id: str
    reference_commit: str
    complete: bool
    missing: dict[str, list[str]] = Field(description="By lens: the evaluation sets it has no figure for")
    evaluation_sets: list[str]
    notes: str
    results: list[ReplicationLensResult] = history_form(description="Per lens (stored JSON)")
    # 050 FR-050.24 to .27 (FTDD 4.6): what a stored report is bound to. Absent from a pre-050 report, which is listed
    # as `report_id: "legacy-unbound"` (readable, never citable by a gate).
    report_id: Optional[str] = may_be_absent(description="The report's id (`rr_...`); `legacy-unbound` for a pre-050 file")
    slug: Optional[str] = may_be_absent(description="The lens (artifact slug) measured")
    lens_sha256: Optional[str] = may_be_absent(description="The SHA-256 of the lens file measured")
    identity: Optional[dict[str, Any]] = may_be_absent(description="The weights identity of the model the run loaded")
    created_at: Optional[str] = may_be_absent(description="When the report was written (ISO 8601, UTC)")
    sets: Optional[list[dict[str, Any]]] = may_be_absent(
        description="Each evaluation set as the run used it: name, source, dataset_id, version_id, commit, rows, "
                    "status (measured or failed) and reason")
    tuned_lens: Optional[str] = may_be_absent(description="`not_available`: the tuned lens is not measured")
    task_id: Optional[str] = may_be_absent(description="The task that wrote the report")
    gpu: Optional[dict[str, Any]] = may_be_absent(description="The card(s) the run used")
    overlap_check_id: Optional[str] = may_be_absent(
        description="052: the overlap report (`ov_...`) the run was checked against; null before 052")


class ReplicationReportList(BaseModel):
    """`GET /jlens/artifacts/{slug}/replication-reports`: every report of a lens, newest first (FR-050.26)."""

    reports: list[ReplicationReportAnswer]


class ReplicationRunAccepted(BaseModel):
    """`POST /jlens/replication-runs`: the queued run, with each set as it was pinned (FR-050.27)."""

    task_id: str
    slug: str
    model_id: str
    sets: list[dict[str, Any]] = Field(description="Each set pinned: name, source, dataset_id, commit, rows")
    queue: str
    overlap_check_id: Optional[str] = Field(None, description="052: the overlap report the run was checked against")


# ── 052: the fitting/evaluation overlap check (FR-052.9 to FR-052.11) ──────────────────────────────────────────────


class OverlapSet(BaseModel):
    """One evaluation set as the check measured it: hashes only, never text."""

    name: str
    source: str = Field(description="`midataworks_version`, `dataset` or `vendored`")
    id: Optional[str] = Field(description="The version id, dataset id or vendored file digest")
    commit: Optional[str]
    rows: int
    overlap: int = Field(description="Rows whose normalised text equals a fitting row's")
    sample_row_ids: list[int] = Field(description="Up to ten overlapping row indices")


class OverlapOmittedSet(BaseModel):
    """An evaluation set the check could NOT read, so did not check (never reported as clean)."""

    name: Optional[str]
    source: Optional[str] = Field(description="`midataworks_version`, `dataset` or `vendored`")
    reason: str = Field(description="Why its rows could not be read")


class OverlapReport(BaseModel):
    """A stored overlap check (`overlap/<id>.json` beside the lens)."""

    id: str = Field(description="`ov_<UTC>_<8 hex>`")
    slug: str
    lens_sha256: Optional[str]
    fit_hashes: Literal["stored", "rederived", "not_checked"] = Field(
        description="Where the fitting rows came from; `not_checked` refuses like an overlap until acknowledged")
    fit_hashes_reason: Optional[str]
    fit_rows: int
    normalisation: str = Field(description="`nfkc_casefold_ws/1`: NFKC, casefold, whitespace collapsed, stripped")
    sets: list[OverlapSet]
    midataworks_report: Optional[dict[str, Any]] = Field(
        description="miDataworks' overlap block when the lens was fitted from a version (counts, report ids); "
                    "recorded only, never a refusal here")
    acknowledged: Optional[dict[str, Any]] = Field(description="{reason, by, at} when an overlap was acknowledged")
    blocked: bool = Field(description="True when an overlap, an unchecked fitting corpus or an unreadable (omitted) "
                                      "set would refuse a run")
    created_at: str
    omitted_sets: list[OverlapOmittedSet] = Field(
        default_factory=list,
        description="Sets left out because their rows could not be read: not checked, so not clean (a report stored "
                    "before this field reads [])")


class IdentityRecordAnswer(BaseModel):
    """`POST /jlens/identity-records` (gap G-M): the weights identity the operator recorded for an ACQUIRED lens, and
    the check it now reads against the weights the model row names (`match`, or `stale` naming what differs)."""

    slug: str
    identity_check: Literal["match", "stale", "not_checked"] = Field(
        description="The lens against the current weights, with the recorded identity")
    changed: list[str] = Field(description="The fields that differ when `stale`; [] otherwise")
    identity: dict[str, Any] = Field(description="The recorded `weights_identity`, as a fit would have recorded it")
    attestation: dict[str, Any] = Field(
        description="{basis: operator_recorded, by, reason, at, approval_id, revision_source}: who stated it and why; "
                    "the lens did not measure it")


class OverlapReportList(BaseModel):
    """`GET /jlens/artifacts/{slug}/overlap-checks`: newest first."""

    reports: list[OverlapReport]


class MidataworksJLensSets(BaseModel):
    """`GET /jlens/midataworks/sets`: miDataworks' J-Lens sets, relayed as it answers (`items`, `total`, ...)."""

    model_config = ConfigDict(extra="allow")

    items: list[dict[str, Any]] = Field(description="One entry per version whose split carries a J-Lens mark")


class ReplicationReportOrNull(RootModel[Optional[ReplicationReportAnswer]]):
    """`GET /jlens/reports/replication`: the stored report, or null when none was recorded (FR-046.8)."""


# ── ENH-016 B3: pass@k over the reference's six evaluation sets ─────────────────────────────────────────────────────


class PassAtKAccepted(BaseModel):
    """`POST /jlens/pass-at-k`: the queued evaluation."""

    task_id: str
    slug: str
    model_id: str
    sets: list[str] = Field(description="The vendored evaluation sets the run measures")
    eval_sets_commit: str = Field(description="The reference commit the vendored sets were taken at")
    queue: str


class PassAtKAnswer(BaseModel):
    """`GET /jlens/artifacts/{slug}/pass-at-k`: the stored pass@k report of this lens file (null when none) and the
    acceptance gate recorded in its validation.json (null when the lens was validated before the gate)."""

    slug: str
    report: Optional[dict[str, Any]] = Field(
        description="pass@1/5/10 and AUC per set, per lens (jlens = JACOBIAN_LENS, logit = LOGIT_LENS), with the gate; "
                    "null when no run describes this lens file")
    acceptance: Optional[dict[str, Any]] = Field(
        description="The SEMANTIC gate's rule and both multihop pass@10 numbers, from validation.json; null when absent")


# ── ENH-016 051-B: the handoff export ─────────────────────────────────────────────────────────────────────────────


class HandoffAccepted(BaseModel):
    """`POST /jlens/handoffs`: the queued export. Poll `get_task_status`; once completed the row names the handoff."""

    task_id: str
    model_id: str
    slug: str = Field(description="The lens id the export uses: `<model-slug>` (the model's default lens) or "
                                  "`<model-slug>@<variant>`")
    queue: str


class HandoffSummary(BaseModel):
    handoff_id: Optional[str]
    created_at: Optional[str]
    slug: Optional[str]
    lens_sha256: Optional[str]
    shipped_lens_sha256: Optional[str]
    lens_gate: Optional[str]
    watchlists: int
    profiles: int
    stale: bool = Field(description="True when the lens file changed or was published again since this export")
    stale_reasons: list[str] = Field(description="lens_changed and/or publication_changed")
    valid: bool = Field(description="False when the stored document breaks the contract as it reads now")


class HandoffProfileCandidate(BaseModel):
    """One intervention record of this lens file, as a profile candidate."""

    record_key: str = Field(description="Pass in `profile_record_keys` (and `acknowledge_unvalidated`) of export_jlens_handoff")
    primitive: Optional[str]
    direction_token: Optional[str]
    target_token: Optional[str]
    layers: list[int]
    direction_basis: Optional[str] = Field(description="unembedding_row_mean_unit | jacobian_pullback (the profile's)")
    strength: Optional[float]
    evidence_rung: Optional[int]
    separated_from_control: Optional[bool]
    n_trials: Optional[int]
    exportable: bool = Field(description="False: the record has no profile form (a held clamp, an explicit vector)")
    eligible: bool = Field(description="True: rung 2 and separated from control; exports with no acknowledgement")
    needs_acknowledgement: bool = Field(description="True: exports only with a reason in acknowledge_unvalidated")
    reason: Optional[str]
    rerun: Optional[dict[str, Any]] = Field(
        None, description="The run_jlens_intervention arguments that repeat this record (with prompts_from_record_key "
                          "= record_key, on its kept prompts); null when it cannot be restated (a raw vector, a clamp)")


class HandoffReadiness(BaseModel):
    """What an export of this lens would meet now: the publication and the profile candidates."""

    lens_sha256: str
    published: bool
    publication_current: bool = Field(description="The latest publication is of this lens file and names a Hub commit")
    publication: Optional[dict[str, Any]]
    refusal: Optional[str] = Field(description="The code an export would be refused with now (jlens_not_published, "
                                               "jlens_publication_stale), or null")
    profiles: list[HandoffProfileCandidate]
    watchlist_store: bool = Field(description="False: saved watchlists (054) are not on this build; export profiles only")


class HandoffList(BaseModel):
    """`GET /jlens/artifacts/{slug}/handoffs`: the stored handoffs (newest first) and what an export would meet now."""

    slug: str
    handoffs: list[HandoffSummary]
    readiness: HandoffReadiness


class HandoffRead(BaseModel):
    """`GET /jlens/handoffs/{handoff_id}`: the stored `miworkbench.jlens-handoff/v1` document, re-validated on read."""

    document: dict[str, Any] = Field(description="The handoff document (docs/schemas/miworkbench-jlens-handoff-v1.json)")
    gate: Optional[dict[str, Any]] = Field(
        description="The 050 gate block the handoff carries (its top-level `gate`; null when it travels under an "
                    "override record with no decision)")
    stale: bool
    stale_reasons: list[str]
    violations: list[dict[str, Any]] = Field(description="Contract violations as it reads now ({rule, path, message})")
    warning: Optional[str]


class HandoffSendError(BaseModel):
    """miServer's refusal of one item, as miServer answered it."""

    http_status: int
    miserver_code: Optional[str] = Field(description="miServer's error code (e.g. WATCHLIST_CONFLICT, JLENS_NOT_FOUND)")
    message: Optional[str]
    details: Optional[dict[str, Any]] = None


class HandoffSendLens(BaseModel):
    status: Literal["imported", "refused"]
    lens_id: Optional[str] = Field(description="miServer's lens id (`jl_…`)")
    import_status: Optional[str] = Field(description="miServer's import state; `importing` until its background "
                                                     "download finishes: poll miserver_get_jlens_lens")
    lens_sha256: Optional[str]
    error: Optional[HandoffSendError]


class HandoffSendWatchlist(BaseModel):
    index: int = Field(description="The entry's position in the handoff's `watchlists`")
    status: Literal["imported", "refused"]
    watchlist_id: Optional[str] = Field(description="miServer's watchlist id (`jw_…`)")
    name: Optional[str]
    error: Optional[HandoffSendError]


class HandoffSendRename(BaseModel):
    status: str = Field(description="`renamed` or `refused`")
    name: str = Field(description="The name asked for (renamed: the name miServer now holds)")
    error: Optional[HandoffSendError]


class HandoffSendProfile(BaseModel):
    index: int = Field(description="The profile's position in the handoff's `profiles`")
    status: Literal["imported", "refused"]
    profile_id: Optional[str] = Field(description="miServer's profile id (`jp_…`)")
    name: Optional[str]
    scope: Optional[str] = Field(None, description="Where miServer serves it (`block_output` or `write`, miServer "
                                                   "v1.51); null when refused or from a miServer before v1.51")
    error: Optional[HandoffSendError]
    rename: Optional[HandoffSendRename] = Field(
        None, description="The name chosen at export applied with miServer's rename (demo gap G1); null when none was "
                          "chosen, the import was refused, or miServer already held that name")


class MiServerProfileRenamed(BaseModel):
    """miServer's stored profile after a rename (the fields of its `JLensProfileDetail` miWorkbench shows)."""

    profile_id: str = Field(description="miServer's profile id (`jp_…`)")
    name: str
    scope: Optional[str] = None
    active: Optional[bool] = None
    primitive: Optional[str] = None


class MiServerProfileScope(BaseModel):
    """miServer's stored profile after its scope was set (the fields of its `JLensProfileDetail` miWorkbench shows)."""

    profile_id: str = Field(description="miServer's profile id (`jp_…`)")
    name: Optional[str] = None
    scope: str = Field(description="`block_output` or `write`")
    active: Optional[bool] = None
    primitive: Optional[str] = None


class HandoffSendNext(BaseModel):
    tool: str
    args: dict[str, Any]
    why: str


class HandoffSendReport(BaseModel):
    """What miServer answered for each item of a sent handoff (acceptance 2026-12-18, G1/G2). Each item answers for
    itself: one refusal does not stop the others."""

    handoff_id: Optional[str]
    lens: HandoffSendLens
    watchlists: list[HandoffSendWatchlist] = Field(description="One per entry, when include_watchlists")
    profiles: list[HandoffSendProfile] = Field(description="One per profile, when include_profiles")
    not_sent: dict[str, int] = Field(description="Entries the handoff carries that were not asked for "
                                                 "({watchlists, profiles})")
    imported: int
    refused: int
    next: list[HandoffSendNext] = Field(default_factory=list, description="Calls to make next")


class HubDocumentFile(BaseModel):
    file: str = Field(description="Path under the lens directory: profiles/<id>.json or watchlists/<name>.json")
    kind: str = Field(description="profile or watchlist")
    sha256: str = Field(description="SHA-256 of the uploaded bytes (listed in documents-index.json)")


class HubDocumentsPublication(BaseModel):
    """One publication of a handoff's documents to the Hub, as recorded in the lens directory's `hub_documents.json`.
    It never carries a token."""

    repo: str = Field(description="The Hub repository (the lens's own)")
    revision: str = Field(description="The Hub commit carrying every file and the index")
    path_in_repo: str = Field(description="The lens directory the documents sit under")
    handoff_id: str = Field(description="The handoff they were taken from")
    lens_sha256: str = Field(description="The shipped lens digest every document binds to (checked on the Hub first)")
    files: list[HubDocumentFile] = Field(description="Every uploaded document")
    index_sha256: str = Field(description="SHA-256 of the uploaded documents-index.json")
    published_at: str
    published_by: Optional[str] = Field(description="operator, or agent:<name>")


class HubDocumentsPublications(BaseModel):
    """`GET /jlens/handoffs/{handoff_id}/hub-documents`: the handoff's Hub publications, oldest first."""

    handoff_id: str
    publications: list[HubDocumentsPublication]


class MidataworksJLensSet(BaseModel):
    """`GET /jlens/midataworks/sets/{version_id}`: one miDataworks J-Lens set, relayed as it answers (its marks per
    split with rows, the overlap state, the caveats a publish would carry and the latest publish)."""

    model_config = ConfigDict(extra="allow")

    version_id: str
    set_kind: Optional[str] = Field(None, description="The J-Lens kind, e.g. fit_corpus or replication_eval")
    splits: list[dict[str, Any]] = Field(default_factory=list, description="{name, rows, mark} per marked split")
    caveats: list[dict[str, Any]] = Field(default_factory=list)
    published: Optional[dict[str, Any]] = Field(None, description="{repo_id, commit} of the latest publish")


# ── 054 (ENH-016): saved watchlists, calibrations, swap demonstrations, judge-label import ────────────────────────


class JLensWatchlistVersionAnswer(BaseModel):
    """One immutable watchlist version; `stale` is computed on read."""

    id: str
    number: int
    lens_slug: str = Field(description="The lens identifier the version is bound to")
    lens_sha256: str = Field(description="The lens file digest the version is bound to")
    scoring_definition: str
    window_aggregation: str = Field(description="mean | max")
    concepts: list[dict[str, Any]] = Field(description="[{token, threshold, calibration_id}]")
    control_set: list[str]
    layers: Optional[list[int]]
    concept_selection: dict[str, Any]
    warnings: list[dict[str, Any]]
    caveats: list[dict[str, Any]] = Field(
        default_factory=list, description="057 FR-057.31: [{code: multi_piece_concept, concept, n_pieces, message}] "
                                          "for each concept of more than one piece (scored by its first piece)")
    threshold_note: Optional[str] = Field(None, description="057 FR-057.31: thresholds scale with the residual norm")
    calibration_id: Optional[str]
    created_at: Optional[str]
    stale: bool
    stale_reason: Optional[str] = Field(description="lens_refitted | lens_missing, or null")
    current_lens_sha256: Optional[str]


class JLensWatchlistCalibrationAnswer(BaseModel):
    """A calibration record: figures and digests only, never row text."""

    id: str
    watchlist_id: str
    from_version_id: str
    lens_slug: str
    lens_sha256: str
    status: str
    task_id: Optional[str]
    source: dict[str, Any]
    target_fpr: float
    scope: str = Field(description="'all' in v1")
    window_aggregation: str
    split_counts: Optional[dict[str, int]]
    leakage_check: Optional[dict[str, Any]]
    per_concept: Optional[dict[str, Any]]
    check4: Optional[dict[str, Any]] = Field(description="One entry per real-traffic split, never pooled")
    family_false_alarm: Optional[dict[str, Any]] = Field(
        None, description="057 FR-057.30: share of held-out negatives on which ANY concept fires, with its Wilson "
                          "interval, the family target and the per-concept target (Šidák when a family target was set); "
                          "null for a calibration made before it was reported")
    warnings: list[dict[str, Any]]
    result_version_id: Optional[str]
    error: Optional[str]
    created_at: Optional[str]
    completed_at: Optional[str]


class JLensWatchlistAnswer(BaseModel):
    """`GET /jlens/watchlists/{id}` (and a list item without `versions`/`calibrations`)."""

    id: str
    name: str
    created_at: Optional[str]
    version_count: int
    latest: Optional[JLensWatchlistVersionAnswer]
    versions: list[JLensWatchlistVersionAnswer] = may_be_absent()
    calibrations: list[JLensWatchlistCalibrationAnswer] = may_be_absent()
    created_version_id: str = may_be_absent()


class JLensWatchlistListAnswer(BaseModel):
    watchlists: list[JLensWatchlistAnswer]
    total: int


class JLensCalibrationAccepted(BaseModel):
    calibration_id: str
    task_id: str
    watchlist_id: str
    from_version_id: str
    scope: str
    window_aggregation: str
    split_counts: dict[str, int]
    gate: dict[str, Any]
    status: str


class JLensSwapDemoAnswer(BaseModel):
    """A saved swap demonstration with its runs; each dispatch carries its result once done."""

    id: str
    name: str
    model_id: str
    lens_slug: str
    lens_sha256: str
    pair_source: dict[str, Any] = Field(description="The source without inline row text; n_rows for inline")
    layers: Optional[list[int]]
    bases: list[str]
    positions: Union[str, list[int]]
    alpha: float
    control_seed: int
    created_at: Optional[str]
    runs: list[dict[str, Any]] = Field(description="[{id, lens_slug, lens_sha256, method, gate, created_at, "
                                                   "dispatches: [{group, basis, direction, n_trials, task_id, result}]}]"
                                                   "; a finished dispatch's result is kept on the run (it outlives "
                                                   "the task backend). result.state: SUCCESS (figures), PENDING / "
                                                   "STARTED (not done), FAILURE / REVOKED, or RESULT_EXPIRED: "
                                                   "finished before figures were kept, so none can be shown "
                                                   "(figures_kept false, message, next run_jlens_swap_demo)")
    token_check: Optional[str] = Field(None, description="On save only (G-C): `checked`, or `unavailable` when the "
                                                         "model's vocabulary could not be read (nothing was checked)")
    multi_token_answers: Optional[list[dict[str, Any]]] = Field(
        None, description="On save only (G-C): [{answer, n_tokens, ids}] for each answer that is not one token, saved "
                          "with acknowledge_multi_token")


class JLensSwapDemoListAnswer(BaseModel):
    demos: list[JLensSwapDemoAnswer]
    total: int


class JLensSwapDemoRunAccepted(BaseModel):
    run_id: str
    demo_id: str
    interventions: int
    dispatches: list[dict[str, Any]]
    method: dict[str, Any] = Field(description="swap_formula, positions, layers, alpha, control construction and seed")
    gate: dict[str, Any]
    status: str


class JLensAnnotationImportReport(BaseModel):
    dataset_version: str
    attached: int
    unmatched: list[dict[str, Any]]
    unmatched_count: int
    warnings: list[dict[str, Any]]
    labels_written: int = Field(description="Always 0: the import never writes a feature's label")


class JLensAnnotationVerdictRemoval(BaseModel):
    """DELETE /jlens/annotations/verdicts (debt B item 1): imported judge verdicts removed; labels never touched."""

    sae_id: str
    dataset_version: str
    feature_index: Optional[int] = Field(None, description="The one feature whose verdict was removed; null: every "
                                                            "verdict of the dataset version on this SAE")
    surface: Optional[str] = None
    lens_type: Optional[str] = None
    removed: int = Field(description="How many verdict rows were removed (0 when none matched)")
    labels_written: int = Field(description="Always 0: removing a verdict never changes a feature's label")


# ── ENH-016 055: price check, corpus band, steering comparison ─────────────────────────────────────────────────────


class PriceCheckAnswer(BaseModel):
    """`POST /jlens/price-check`: a decomposition's or template-lens build's price against its runtime budget (055
    FR-2). Starts nothing. `within_budget: false` is what the start route refuses `jlens_over_budget`."""

    operation: str = Field(description="decomposition or template_lens_build")
    price_seconds: float = Field(description="The order-of-magnitude estimate, seconds (estimate_cost)")
    budget_seconds: float = Field(description="The runtime budget in force, seconds")
    setting: str = Field(description="The runtime setting that holds the budget (Settings → Environment → J-Lens)")
    basis: str = Field(description="How the price was derived")
    within_budget: bool


class CorpusBand(BaseModel):
    """One fit-corpus character band (055 FR-1, R6). miDataworks 026 reads these fields; a rename is a contract
    change."""

    id: str
    target_model: str = Field(description="The target model's Hugging Face repository id")
    target_revision: str = Field(description="The target tokenizer's resolved commit")
    target_band: list[int] = Field(description="[low, high] characters for the target's fit corpus")
    reference_model: str = Field(description="The reference model's Hugging Face repository id")
    reference_revision: str = Field(description="The reference tokenizer's resolved commit")
    reference_band: list[int] = Field(description="[low, high] characters, the reference's known band")
    ratio_reference: float = Field(description="Characters per token of the reference tokenizer on the texts")
    ratio_target: float = Field(description="Characters per token of the target tokenizer on the same texts")
    n_texts: int
    source: dict[str, Any] = Field(description="The text source: dataset id and name, column, sample and digest")
    created_at: Optional[str]


class CorpusBandList(BaseModel):
    """`GET /jlens/corpus-bands`: bands, newest first, filtered by `target_model` when given."""

    items: list[CorpusBand]


class SteeringComparisonAccepted(BaseModel):
    """`POST /jlens/steering-comparisons`: the queued comparison."""

    id: str
    task_id: str
    status: str
    model_id: str
    lens_id: Optional[str] = Field(description="The lens the J-lens arm used (artifact slug; a lens id once B5 lands)")
    sae_id: str
    layer: int
    grid: list[float]
    control_seed: int
    gate: Optional[dict[str, Any]] = Field(None, description="The gate the comparison runs under (050 FR-050.10)")


class SteeringComparisonRecord(BaseModel):
    """`GET /jlens/steering-comparisons/{id}`: one comparison run. `results.concepts[*]` holds each arm's
    per-strength effect, control (Wilson intervals), excess, separation and CE increase, the first separating strength,
    and `comparison` or null with `reason: "arm_missing:<arm>"`."""

    id: str
    status: str
    task_id: Optional[str]
    model_id: str
    lens_id: Optional[str]
    lens_sha256: Optional[str]
    gate: Optional[dict[str, Any]] = Field(description="The gate block the run was queued under (FR-050.10)")
    gate_decision: Optional[str]
    override: Optional[dict[str, Any]]
    sae_id: str
    layer: int
    grid: list[float]
    prompts_sha256: str
    neutral_sha256: str
    neutral_source: Optional[dict[str, Any]]
    control_seed: int
    concepts: list[dict[str, Any]]
    results: Optional[dict[str, Any]]
    error: Optional[str]
    created_at: Optional[str]
    completed_at: Optional[str]


class SteeringComparisonList(BaseModel):
    """`GET /jlens/steering-comparisons`: runs, newest first."""

    items: list[SteeringComparisonRecord]


class SteeringComparisonProposal(BaseModel):
    token: str = Field(description="The concept token: the feature's decoder surface's top Jacobian-lens token")
    feature_index: int
    single_token: Optional[bool] = Field(None, description="Whether the token is one vocabulary token of the SAE's "
                                                         "model; null when its tokenizer cannot be read")
    #: 055 ranking (operator 2026-12-17): evidence that exists without bands; see `ranking` on the answer.
    score: float = Field(0.0, description="The ranking score in [0, 1]: weighted mean of the present evidence "
                                          "components x the single-token factor. Concentration is relative to "
                                          "the candidates (the most concentrated gets 1.0), so the score and "
                                          "min_score are relative, not absolute")
    evidence_coverage: int = Field(0, description="How many of concentration, lens_agreement and label_agreement "
                                                  "were present (0-3); 1 means a concentration-only score")
    rank: int = Field(0, description="1-based position in the ranked candidates (before `limit`)")
    evidence: dict[str, Any] = Field(default_factory=dict, description=(
        "Every component with its value: concentration {value, lens_kurtosis, weight}, lens_agreement {value, "
        "logit_lens_top_tokens, weight}, label_agreement {value, compared_label, weight}, single_token {value, "
        "factor}, workspace_class {value, used}, top_tokens. A null value is absent evidence, not zero"))


class ProposalsRanking(BaseModel):
    """055: how the proposals were ordered."""

    method: str = Field(description="jlens_readout_evidence_v1")
    components: list[dict[str, Any]] = Field(description="[{name, weight} | {name, factor_when_false} | {name, order}]")
    uses_bands: bool = Field(description="True when the rows carry bands and the band-aware order (workspace first) "
                                         "applied")
    tie_break: str = "feature_index ascending"


class ProposalsEmptyReason(BaseModel):
    """055: why the proposer answered no items, machine-readable."""

    kind: str = Field(description="sae_unknown | no_annotations | logit_lens_only | no_rows_for_filter | "
                                  "no_top_tokens | below_min_score")
    message: str
    next: list[dict[str, Any]] = Field(default_factory=list)
    #: Stored decoder annotations of the SAE, by lens type.
    counts: dict[str, int] = Field(default_factory=dict)


class SteeringComparisonProposals(BaseModel):
    """`GET /jlens/steering-comparisons/proposals`: (token, feature) pairs from the stored annotations."""

    sae_id: str
    layer: Optional[int]
    items: list[SteeringComparisonProposal]
    #: 055 (2026-12-17): the lens id the rows were filtered by, or null for every Jacobian lens.
    artifact_id: Optional[str] = None
    reason: Optional[ProposalsEmptyReason] = Field(
        None, description="Why `items` is empty; null when it is not")
    workspace_class_all_unknown: bool = Field(
        False, description="Every matching stored row has workspace_class `unknown`: the lens has no band report "
                           "(compute_jlens_band_report)")
    ranking: Optional[ProposalsRanking] = Field(None, description="055: the ranking method, its components and "
                                                                 "whether bands were used")
    candidates: int = Field(0, description="Ranked candidates before `min_score` and `limit`")
    min_score: Optional[float] = None


# ── demo gaps G2/G3 (2026-12-19): a credited intervention run's kept prompts and per-prompt results ──────────────────


class InterventionControlRank(BaseModel):
    seed: int
    rank: Optional[int] = Field(None, description="The target's rank under this seed's control (null: outside the 50)")


class InterventionPromptRow(BaseModel):
    """One prompt of a run: each arm's rank of the target (0 = top-1; null = outside the top 50 examined), its top-1
    token, and the hit flags the aggregate counts (top-1: rank 0; top-5: rank below 5). The headline control is the
    first seed's."""

    index: int = Field(description="0-based position in the run's prompts")
    prompt: str
    baseline_rank: Optional[int] = None
    intervened_rank: Optional[int] = None
    control_rank: Optional[int] = None
    control_ranks: List[InterventionControlRank] = Field(default_factory=list)
    baseline_top_token: Optional[str] = None
    intervened_top_token: Optional[str] = None
    control_top_token: Optional[str] = None
    baseline_hit_top1: Optional[bool] = None
    intervened_hit_top1: Optional[bool] = None
    control_hit_top1: Optional[bool] = None
    baseline_hit_top5: Optional[bool] = None
    intervened_hit_top5: Optional[bool] = None
    control_hit_top5: Optional[bool] = None


class InterventionPromptsPage(BaseModel):
    """`GET /jlens/interventions/{record_key}/prompts` (`get_jlens_intervention_prompts`)."""

    record_key: str
    slug: str = Field(description="The lens the run was filed beside")
    lens_sha256: Optional[str] = None
    stale: bool = Field(description="The lens file changed since the run")
    n_prompts: int
    offset: int
    limit: int
    rows: List[InterventionPromptRow]


class InterventionPromptsDeleted(BaseModel):
    record_key: str
    deleted: bool
