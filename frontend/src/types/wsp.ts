/**
 * Weight-space programming (ENH-010 044) answers, as `/api/v1/wsp/…` serves them. Every figure is the server's
 * (or miForge's, relayed): nothing here is computed in the browser.
 */

export type WspSensitivityValue = 'sensitive' | 'not_sensitive' | 'unknown';

export interface WspSensitivityBasis {
  source: string;
  ref: string;
  value: string;
}

export interface WspParity {
  passed: boolean;
  reason?: string;
  auroc_stored?: number | null;
  auroc_capture?: number | null;
  count_stored?: number | null;
  count_capture?: number | null;
  max_deviation?: number;
  rows_outside_tolerance?: number;
  rows?: number;
  rows_counted?: number;
  controls?: Record<string, boolean>;
  [key: string]: unknown;
}

/** One held-out capture (`GET /wsp/captures`). `dataset_id` is the probe VIEW (`pmd_…`). */
export interface WspCapture {
  id: string;
  probe_id: string;
  dataset_id: string;
  role: string;
  source_evaluation_id: string | null;
  layer: number;
  rows: number | null;
  tokens: number | null;
  parity: WspParity | null;
  status: 'pending' | 'running' | 'ready' | 'parity_failed' | 'failed' | string;
  bytes: number | null;
  error: string | null;
  created_at: string | null;
  finished_at: string | null;
  superseded_at: string | null;
  superseded_by: string | null;
}

export interface WspCaptureList {
  probe_id: string;
  captures: WspCapture[];
}

export interface WspPreflightSet {
  dataset_id: string;
  role: string;
  rows: number;
  capture: string | null;
  status: string | null;
  would_run: boolean;
}

export interface WspCapturePreflight {
  probe_id: string;
  sets: WspPreflightSet[];
  to_run: number;
  rows_to_run: number;
  gpu: { checked?: boolean; fits?: boolean | null; message?: string; [key: string]: unknown };
  refusal: { code: string; message: string } | null;
}

export interface WspCaptureStarted {
  probe_id: string;
  task_id: string | null;
  task_queue_id: string | null;
  started: string[];
  captures: WspCapture[];
}

export interface WspBaseline {
  kind: string;
  state: 'fitted' | 'pending' | 'refused' | string;
  bar: unknown;
}

export interface WspHeldoutSetRef {
  name: string;
  role: string;
  rows: number;
  view_id: string;
  row_ids_sha256: string;
}

/**
 * ENH-019 071: the bundle kind follows the probe's architecture (`linear` → `linear_probe`, `mlp` → `mlp_probe`,
 * `barrier_mlp` → `barrier_probe`); miForge's `bundle_kind` names. A row built before 071 may read null.
 */
export type WspBundleKind = 'linear_probe' | 'mlp_probe' | 'barrier_probe';

/**
 * One entry of a bundle manifest's `tensors[]` (miForge `$defs.TensorEntry`): the head's tensors in the stored file's
 * order. `editable` is the server's one rule: `mean` and `std` never are.
 */
export interface WspTensorEntry {
  name: string;
  shape: number[];
  dtype: string;
  sha256: string;
  editable: boolean;
}

/** The parts of a bundle manifest the page reads (the summary drops `files[]`). */
export interface WspBundleManifest {
  bundle_kind?: WspBundleKind | string;
  heldout_ref?: { sets?: WspHeldoutSetRef[] };
  tensors?: WspTensorEntry[];
  /** The baseline kinds the build fitted (`baseline:<kind>` heads a scoring call may name). */
  baselines_available?: string[];
  [key: string]: unknown;
}

/** A bundle as `/wsp/bundles` and `/wsp/bundles/{id}/summary` serve it (no file names). */
export interface WspBundle {
  bundle_id: string;
  probe_id: string;
  bundle_kind: WspBundleKind | string | null;
  status: 'building' | 'ready' | 'failed' | string;
  error: string | null;
  bundle_sha256: string | null;
  sensitivity_snapshot: { value: WspSensitivityValue | null; basis: WspSensitivityBasis[] | null };
  capture_ids: string[];
  baseline_pending: string[];
  baselines: WspBaseline[];
  manifest: WspBundleManifest | null;
  created_at: string | null;
}

export interface WspBundleList {
  probe_id: string;
  bundles: WspBundle[];
}

export interface WspBundleStarted {
  bundle_id: string;
  task_id: string;
  task_queue_id: string;
  status: string;
}

export interface WspSensitivity {
  dataset_id: string;
  value: WspSensitivityValue;
  basis: WspSensitivityBasis[];
  read_at: string;
}

export interface WspSensitivityMarked {
  mark: { id: string; dataset_id: string; value: string; reason: string; decided_by: string; created_at: string };
  effective: { value: WspSensitivityValue; basis: WspSensitivityBasis[] };
}

export type WspVerdictValue = 'improved' | 'not_significant' | 'regressed' | 'no_change' | 'unmeasured';

export interface WspHead {
  label: string;
  auroc: number | null;
  recall_at_bar: number | null;
  false_alarms_at_bar: number | null;
  false_alarm_rate: number | null;
  identical_to_parent?: boolean;
  [key: string]: unknown;
}

export interface WspDelta {
  against: string;
  metric: string;
  estimate: number;
  lower: number;
  upper: number;
  worse_if: 'lower' | 'higher';
}

export interface WspSetVerdict {
  name: string;
  role: string;
  primary: boolean;
  value: WspVerdictValue;
  rows: number;
  positives: number;
  negatives: number;
  excluded_truncated: number;
  heldout_uses: number;
  heads: WspHead[];
  deltas: WspDelta[];
  /** A2 (D31): how the bootstrap resampled the set, `row` or `group:<key>`. */
  resample_unit?: string;
  /** A2 (D34/D35): reported, not gating unless the verdict's twin says gating. */
  eta_twin?: number | null;
  /** D31 (2026-12-26, run contract revision 10): the set's results by its declared prompt group, when declared. */
  groups?: WspSetGroups | null;
}

/** One prompt group of a set (miForge `group_figures`): the scorer's opaque id, never the group's value. */
export interface WspSetGroup {
  id: string;
  rows: number;
  positives: number;
  negatives: number;
  /** Keyed by head label; null when the group lacks a class. */
  auroc: Record<string, number | null>;
}

export interface WspSetGroups {
  key: string;
  count: number;
  items: WspSetGroup[];
  truncated: boolean;
}

/** A2 (D29/D30): one control of the ladder. */
export interface WspControlRecord {
  label: string | null;
  n: number;
  variant: 'permuted' | 'targeted' | 'untargeted' | 'same_support';
  selection: 'selected' | 'not_selected';
  practice_auroc: number | null;
  evaluations: number;
  [key: string]: unknown;
}

export interface WspVerdict {
  verdict_id: string;
  value: WspVerdictValue;
  primary_metric: string;
  ci: number;
  reasons: string[];
  per_set: WspSetVerdict[];
  evaluated_at: string;
  /** The scorer's call; an empty `call_id` means the evaluation never reached the scorer (miForge `answered`). */
  scorer?: { call_id?: string | null; [key: string]: unknown };
  /** A2 evidence, each absent on a verdict decided before A2. */
  controls?: WspControlRecord[];
  control_selection?: { k: number; selected: number; not_selected: number; n_eval: number; [key: string]: unknown };
  same_support?: 'applied' | 'not_applicable';
  not_blind?: string[];
  mixed_guards?: string[];
  out_of_scope_moves?: string[];
  acquisition?: true;
  sensitivity_grid?: { min_gain_pp: number; tau_ret_pp: number; value: string }[];
  twin?: { gating: boolean; eta: Record<string, number | null> };
  [key: string]: unknown;
}

export interface WspUseLine {
  name: string;
  role: string;
  primary: boolean;
  miforge_uses: number | null;
  our_score_calls: number | null;
  disagrees: boolean;
}

export type WspExperimentStatus =
  | 'importing_bundle'
  | 'pending_approval'
  | 'running'
  | 'evaluating'
  | 'awaiting_evaluation'
  | 'verdicted'
  | 'imported'
  | 'no_change'
  | 'refused'
  | 'failed'
  | 'cancelled';

export interface WspRunCache {
  status: string | null;
  stop_reason: string | null;
  outcome: string | null;
  outcome_reason: string | null;
  failure: unknown;
  usage: { requests?: number; input_tokens?: number; output_tokens?: number; cost_usd?: number } | null;
  progress: Record<string, unknown> | null;
  candidate_id: string | null;
  started_at: string | null;
  finished_at: string | null;
  [key: string]: unknown;
}

export interface WspJobState {
  task_id: string;
  task_queue_id: string;
  status: 'queued' | 'running' | 'completed' | 'failed' | 'cancelled' | 'orphaned' | string;
  progress: number | null;
  error_message: string | null;
  entity_id: string;
  /** miForge took the candidate over (`wsp_candidate_reproduction_pending`): it replays the run and evaluates the
   * candidate itself; null otherwise. The task row then reads `completed`, never `failed`. */
  handed_off?: WspHandedOff | null;
  /** The import task's refusal as the worker answered it (`wsp_tasks.import_wsp_candidate`); null otherwise. A
   * `coverage_regressed` refusal (ENH-019 071 barrier half) names, per held-out set, the lost row ids composed and per
   * sub-barrier. */
  refusal?: WspImportRefusal | null;
}

export interface WspCoverageBarrierLoss {
  k: number;
  name: string;
  rows_lost: number;
  rows_gained: number;
  lost_row_ids: number[];
}

export interface WspCoverageSetLoss {
  name: string;
  role: string;
  rows_lost: number;
  rows_gained: number;
  lost_row_ids: number[];
  per_barrier: WspCoverageBarrierLoss[];
  [key: string]: unknown;
}

export interface WspImportRefusal {
  kind: 'wsp_import_refused';
  code: string;
  message: string;
  sets?: WspCoverageSetLoss[] | null;
  [key: string]: unknown;
}

export interface WspHandedOff {
  kind: 'wsp_handed_off';
  miforge_refusal: string;
  replay_run_id: string | null;
  replay_queued: boolean;
  evaluates_when_reproduced: boolean;
  message: string;
}

export interface WspExperiment {
  id: string;
  probe_id: string | null;
  bundle_id: string | null;
  origin: 'miworkbench' | 'miforge';
  kind: string;
  mode: string;
  status: WspExperimentStatus;
  open: boolean;
  task: string | null;
  /** A2: null for a start before A2 or a run started in miForge. */
  objective: string | null;
  endpoint_id: string | null;
  primary_sets: string[] | null;
  sensitivity: string | null;
  miforge_run_id: string | null;
  request_sha256: string | null;
  approval: { approval_id?: string; status?: string; action?: string; expires_at?: string; needed?: boolean; decide_in?: string } | null;
  run: WspRunCache | null;
  verdict: WspVerdict | null;
  verdict_id: string | null;
  /** `improved` only when a fresh primary set confirms it; else `improved_unconfirmed` (miForge FU-7b). */
  standing: string | null;
  heldout_uses: WspUseLine[];
  program_sha256: string | null;
  reruns: string[];
  evaluation_task_id: string | null;
  /** The evaluation's and the import's own task-queue rows (queued, running, completed, failed and why). */
  jobs: { evaluation: WspJobState | null; import: WspJobState | null };
  imported_probe_id: string | null;
  /** A J-Lens experiment's imported lens, once its import completed. */
  imported_lens_slug?: string | null;
  import_acknowledgement: Record<string, unknown> | null;
  error: string | null;
  last_synced_at: string | null;
  created_at: string | null;
}

export interface WspMiforgeState {
  reachable: boolean;
  reason: string | null;
}

export interface WspExperimentList {
  probe_id: string;
  experiments: WspExperiment[];
  miforge: WspMiforgeState;
  /** Rows matching the filters, across pages (answers r46). */
  total?: number;
  limit?: number;
  offset?: number;
  next_offset?: number | null;
}

/** One compact row of `GET /wsp/experiments/rows` (answers r46): finds an experiment on any probe. */
export interface WspExperimentRow {
  id: string;
  probe_id: string | null;
  miforge_run_id: string | null;
  candidate_id: string | null;
  kind: string | null;
  mode: string | null;
  status: string | null;
  verdict: string | null;
  standing?: string | null;
  open?: boolean;
  origin?: string | null;
  created_at?: string | null;
}

export interface WspExperimentRows {
  rows: WspExperimentRow[];
  total: number;
  next_offset: number | null;
}

/** The experiments search on a probe's page: a miForge run (`wsp_…`) or candidate (`wspc_…`) id, a status, a page. */
export interface WspExperimentQuery {
  search?: string;
  status?: string;
  kind?: 'inspect' | 'repair' | 'construct';
  mode?: 'session' | 'program';
  limit?: number;
  offset?: number;
}

export interface WspEditorEndpoint {
  id: string;
  model: string | null;
  kind: string | null;
  locality: 'local' | 'external' | string | null;
  runs_refused: { code: string; message: string } | null;
}

export interface WspStartExperimentBody {
  probe_id: string;
  bundle_id: string;
  kind: 'inspect' | 'repair' | 'construct';
  mode: 'session' | 'program';
  task: string;
  /** A2: what the run is for, shown to miForge's operator; miForge refuses a start without it. */
  objective: string;
  endpoint_id: string;
  primary_sets: string[];
  fitting?: 'no_fitting' | 'closed_form_only';
}

export interface WspImportAcknowledgement {
  /** As the experiment shows the verdict; A2 adds `mixed:<first guard>` and `out_of_scope`. */
  verdict: 'not_significant' | 'regressed' | 'unmeasured' | 'improved_unconfirmed' | 'out_of_scope' | `mixed:${string}` | 'mixed';
  reason: string;
}

export interface WspImportAccepted {
  experiment_id: string;
  verdict_id: string;
  bundle_id: string;
  parent_probe_id: string;
  miforge_run_id: string;
  task_id: string;
  task_queue_id: string;
  status: string;
}

/** A WSP-derived probe's lineage (`probe.derived_from`, 044 FR-9). */
export interface WspDerivedFrom {
  parent_probe_id: string;
  parent_detector_digest: string | null;
  patch_sha256: string;
  provider: string;
  provider_version: string;
  verdict: { value: string; run_sha256: string };
  bundle_id?: string;
  miforge_run_id?: string;
  candidate_id?: string;
  verdict_id?: string;
  [key: string]: unknown;
}

/** `POST /wsp/candidates/import`'s body (`CandidateImportRequest`, extra keys refused). ENH-014 PW3a FR-3a.21. */
export interface WspCandidateImportBody {
  run_document: Record<string, unknown>;
  patch_manifest: Record<string, unknown>;
  /** The candidate's `edit.npz`, base64. */
  edit_npz_b64: string;
  acknowledgement?: WspImportAcknowledgement;
}

/** `WspCandidateImporting`: the candidate checked and its import queued. */
export interface WspCandidateImporting {
  bundle_id: string;
  parent_probe_id: string;
  miforge_run_id: string;
  score_call_id: string;
  task_id: string;
  task_queue_id: string;
  status: string;
}

/** A re-score's provenance (2026-12-26): the settings it changed and the run's own request digest. */
export interface WspRescoreProvenance {
  of_request_sha256: string;
  settings: {
    primary_sets?: string[];
    min_gain_pp?: number;
    guards?: { metric: string; set: string; tolerance: number }[];
    B?: number;
  };
}

/** `GET /wsp/experiments/{id}/rescores`: miForge's re-scores of the candidate, newest first. */
export interface WspRescoreList {
  experiment_id: string;
  candidate_id: string | null;
  items: (WspVerdict & { rescore?: WspRescoreProvenance })[];
  count: number;
}

export interface WspRescoreSettings {
  primary_sets?: string[];
  min_gain_pp?: number;
  guards?: { metric: string; set: string; tolerance: number }[];
  B?: number;
}

/** `POST /wsp/experiments/{id}/rescore`: queued on the wsp worker. */
export interface WspRescoreQueued {
  experiment_id: string;
  candidate_id: string;
  settings: WspRescoreSettings;
  task_id: string;
  status: string;
}

/** `POST /wsp/experiments/{id}/submissions`: miForge's approval (decided in miForge) or the queued run. */
export interface WspSubmission {
  experiment_id: string;
  like_run_id: string;
  support_kind: string;
  status?: string | null;
  approval?: { approval_id?: string; status?: string; action?: string; expires_at?: string | null } | null;
  run_id?: string | null;
  request_sha256?: string | null;
  program_sha256?: string | null;
  author?: { kind: string; name: string } | null;
}
