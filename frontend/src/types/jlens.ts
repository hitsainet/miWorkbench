/**
 * J-space lens wire format — the UI mirror of backend/src/schemas/jlens.py.
 *
 * THE WIRE FORMAT IS NOT OURS TO DESIGN (BR-029, PADR IDL-45). These shapes
 * mirror Neuronpedia's lens stream exactly, so the readout panel renders a
 * miWorkbench stream and a Neuronpedia stream with no adaptation layer. Adding a
 * miWorkbench-shaped field here would silently break that property — the panel
 * would keep working against our server and fail against theirs.
 *
 *   meta  = { model, types, layers_by_type, top_n, prompt_len }
 *   token = { position, token, id, is_generated, results: slice[] }
 *   slice = { type, top_tokens[layer][k], top_probs[layer][k] }
 *
 * `top_tokens` entries are DECODED STRINGS, not ids — the backend enforces
 * this because ids type-check against a looser schema and render as
 * unreadable cells.
 */

/**
 * Lens types the stream can CARRY.
 *
 * DIFF is deliberately absent: it is a client-side rendering mode over two
 * transported slices, never a transported type. Adding it here would invite a
 * request for a type the server cannot emit.
 */
export type LensType = 'JACOBIAN_LENS' | 'LOGIT_LENS';

/** What the mode tabs offer. DIFF exists only at this layer. */
export type LensMode = LensType | 'DIFF';

/**
 * Which computations are meaningful at one layer.
 *
 * Layer kind is PER-LAYER state, not a model property: a hybrid model
 * interleaves convolutional and attention layers, so "freeze Q/K" is undefined
 * on some of them. Inapplicable is `null` (absent), never `false` — a `false`
 * gets averaged by a consumer and silently understates (BR-032).
 */
export interface LayerApplicability {
  layer: number;
  has_attention: boolean;
  frozen_qk_applicable: boolean | null;
  broadcast_metrics_applicable: boolean | null;
}

/**
 * One lens type's readout for one token position, across layers.
 *
 * `top_tokens[layerIdx][k]` is indexed by POSITION IN `meta.layers_by_type[type]`,
 * not by the model's absolute layer number. Indexing it with an absolute layer
 * number reads the wrong row wherever the two differ, and produces a plausible
 * grid rather than an error.
 */
export interface LensTypeSlice {
  type: LensType;
  top_tokens: string[][];
  top_probs: number[][];
}

export interface LensMetaMessage {
  kind: 'meta';
  model: string;
  types: LensType[];
  /** Absolute layer indices per lens type. DRIVES THE LAYER AXIS — never assume
   *  a count or a spacing; models here range from 16 to 26+ layers. */
  layers_by_type: Record<string, number[]>;
  top_n: number;
  prompt_len: number;
  layer_applicability?: LayerApplicability[] | null;
}

export interface LensTokenMessage {
  kind: 'token';
  position: number;
  token: string;
  id: number;
  is_generated: boolean;
  results: LensTypeSlice[];
}

export interface ReadoutRequest {
  model_id: string;
  prompt: string;
  types?: LensType[];
  layers?: number[] | null;
  top_n?: number;
  /** Required by the server when `types` includes JACOBIAN_LENS. The logit lens
   *  needs no artifact (BR-005). */
  artifact_id?: string | null;
  /** `"auto"` (the card with the most free memory when the job starts) or a GPU UUID. */
  gpu?: string;
  /**
   * False (the server's default) keeps the model loaded on its card, so the
   * next readout of it skips the load. True frees the card when the readout
   * finishes. A failed readout frees the card either way.
   */
  unload_after?: boolean;
}

/** Non-streaming envelope. CONTAINS a meta message rather than being one. */
export interface ReadoutResponse {
  meta: LensMetaMessage;
  tokens: LensTokenMessage[];
}

/**
 * Sensory / workspace / motor boundaries for one model.
 *
 * THERE IS DELIBERATELY NO DEFAULT VALUE AND NO CONSTANT ANYWHERE IN THIS
 * FEATURE. The reference implementation's L40/L90 are the source paper's
 * Sonnet-4.5 figures; BR-002 forbids porting them to another model and requires
 * the product make porting impossible by construction. Bands render only from a
 * report computed for the selected model, and are absent otherwise — a
 * fallback object would be those figures under another name.
 */
export interface BandReport {
  model: string;
  workspace_start: number;
  motor_start: number;
  /** How the boundaries were derived, surfaced next to the shading. */
  derivation: string;
}

/** Provenance behind the current readout (BR-007). */
export interface ReadoutProvenance {
  /** Absent for the logit lens, which involves no artifact at all. */
  artifact_id: string | null;
  target_layer?: string;
  attention_gradients?: string;
  target_position_scope?: string;
  aggregation?: string;
  corpus?: string;
  n_prompts?: number;
  seq_len?: number;
  dtype?: string;
}

/** One artifact as it exists on disk. PRESENCE, not validity. */
export interface JLensArtifactSummary {
  /** The lens's gate block (050 FR-050.19): its state and the weights identity check. Absent on an older server. */
  gate?: JLensGateBlock | null;
  slug: string;
  directory: string;
  lens_file: string;
  size_bytes: number;
  has_config: boolean;
  /**
   * Layers this artifact covers.
   *
   * EMPTY MEANS UNKNOWN, not "none". An artifact whose config could not be
   * read still holds whatever it holds, and drawing that as zero coverage
   * would assert something the listing never checked.
   */
  layers?: number[];
  /**
   * Layers where J is the identity — the lens there IS the logit lens.
   *
   * The last decoder layer has no blocks after it, so its sub-network is the
   * identity by construction. A Diff at such a layer is empty because the two
   * lenses are the same lens, not because they happen to agree, and an empty
   * top row read without that context looks like a finding.
   */
  degenerate_layers?: number[];
  /**
   * Which block the Jacobian was taken TO.
   *
   * With a `penultimate` target a COMPLETE fit covers 0..N-2, so comparing
   * coverage against the model's layer count renders a full artifact as
   * "25/26" and colours it amber — reporting a recipe choice as a defect.
   */
  target_layer?: string | null;
}

export interface JLensCheckOutcome {
  check: string;
  /** 'pass' | 'fail' | 'not_run'. NOT_RUN is not a pass — see ValidationResponse. */
  status: string;
  detail: string;
  evidence?: Record<string, unknown>;
}

/**
 * The validation verdict, every class reported individually.
 *
 * `passed` is fail-closed and covers all six classes — the gate for handing an
 * artifact to an EXTERNAL consumer. Two of those classes need a live consumer
 * to run at all, so a validation performed from the workbench reports them
 * NOT_RUN and `passed` is false. That is the honest answer, not a defect, and
 * the UI says so rather than showing a red cross.
 */
export interface JLensValidationResponse {
  slug: string;
  passed: boolean;
  summary: string;
  results: JLensCheckOutcome[];
}

/**
 * Fixture for the SEMANTIC validation class.
 *
 * `expected_intermediate` must NOT appear in `prompt`: a token already present
 * is recovered by an artifact that encodes nothing at all, so a fixture that
 * breaks this passes against a broken lens. The server rejects it.
 */
export interface JLensSemanticProbe {
  prompt: string;
  expected_intermediate: string;
  /**
   * Omit to SCAN every fitted layer — the default.
   *
   * Naming a layer asserts WHERE an unspoken intermediate lives, which is a
   * property of the model and not something this project may assume (BR-002).
   * Two such defaults were shipped and both were wrong; the second discarded a
   * converged artifact whose mid-stack readout was the correct concept field.
   */
  layer?: number | null;
  /**
   * An unrelated prompt for which `expected_intermediate` would be absurd.
   *
   * A scan has more chances to hit than a single layer, so it needs a
   * false-positive control: if the token surfaces here too, the check FAILS
   * however well the real prompt scored.
   */
  control_prompt?: string | null;
  top_k?: number;
}

export interface JLensFitRequest {
  model_id: string;
  prompts: string[];
  layers?: number[] | null;
  freeze_qk?: boolean;
  corpus_name?: string;
  /** Without this NOTHING IS PUBLISHED — the suite fails closed on an unrun check. */
  semantic_probe?: JLensSemanticProbe | null;
  /**
   * Publish even when this fit is WEAKER evidence than the artifact it
   * replaces — fewer prompts, or not converged where the incumbent converged.
   *
   * Publishing is otherwise last-writer-wins, and "last" means finished last,
   * not best: a 400-prompt fit that never converged once published over a
   * 1097-prompt fit that did, because the weaker job had been queued hours
   * earlier and only got a worker once the queue drained.
   */
  allow_quality_regression?: boolean;
  /** `"auto"` (the card with the most free memory when the job starts) or a GPU UUID. */
  gpu?: string;
  /**
   * ENH-016 053: keep this fit as a LAYER-GROUP PART under this label instead of publishing it;
   * merge the parts afterwards (`merge_jlens_parts`).
   */
  part_label?: string | null;
  replace_part?: boolean;
}

/** One layer-group fit part kept for a model (`GET /jlens/parts`). */
export interface JLensFitPart {
  label: string;
  layers: number[];
  lens_sha256: string;
  corpus?: string | null;
  n_prompts?: number | null;
  converged?: boolean | null;
  lens_written_at: string;
}

export interface JLensFitPartList {
  model_id: string;
  parts: JLensFitPart[];
}

/** `POST /jlens/parts/merge`: the merged lens is STAGED, with a fresh SHA-256 and gate `none`. */
export interface JLensMergePartsAnswer {
  model_id: string;
  slug: string;
  staged: boolean;
  layers: number[];
  lens_sha256: string;
  gate_state: 'none';
  parts: JLensFitPart[];
  validation: Record<string, unknown>;
  detail: string;
}

export interface JLensFitAccepted {
  task_id: string;
  model_id: string;
  queue: string;
}

/** A queued readout. The result arrives via the task, not this response. */
export interface ReadoutAccepted {
  task_id: string;
  model_id: string;
  status: string;
}

/**
 * A readout task's state.
 *
 * `readout` is null until `status` is SUCCESS. Treating a pending task as an
 * empty readout reproduces exactly the confusion this feature exists to
 * prevent, so `status` is always authoritative.
 */
export interface ReadoutResult {
  task_id: string;
  status: string;
  stage?: string | null;
  readout?: ReadoutResponse | null;
  error?: string | null;
}


/**
 * An intervention and the control it is meaningless without (BR-018).
 *
 * There is no way to request one WITHOUT a control: `k` and `control_seed`
 * define it and both are always sent. An intervention that moves the output
 * says nothing until compared with what a random direction of the same size
 * does.
 */
export interface JLensInterventionRequest {
  model_id: string;
  prompt: string;
  primitive: string;
  layers: number[];
  /** A SINGLE token; the server resolves its unembedding row. */
  direction_token?: string | null;
  /**
   * The token whose RANK is scored in the model's own output.
   *
   * Defaults server-side to `direction_token`. REQUIRED and must DIFFER for
   * `coordinate_swap`: a swap exchanges two coordinates, and one token would be
   * an additive steer wearing a swap's name — which is what the backend used to
   * run, labelled as a swap, before the hook grew a branch for it.
   */
  target_token?: string | null;
  /**
   * MORE PROMPTS, one TRIAL each.
   *
   * The result is a fraction of trials with a Wilson 95% interval; a single
   * prompt yields an interval spanning nearly the whole range, which is the
   * honest rendering of one observation and rarely a finding.
   */
  prompts?: string[] | null;
  strength?: number;
  k?: number;
  control_seed?: number;
  artifact_id?: string | null;
  /** `"auto"` (the card with the most free memory when the job starts) or a GPU UUID. */
  gpu?: string;
}

export interface JLensAnnotateRequest {
  /** All this needs. The rest is resolved server-side from the feature row. */
  feature_id: string;
  model_id?: string;
  sae_id?: string;
  layer?: number;
  label_tokens?: string[];
  top_k?: number;
}

export interface JLensAnnotation {
  feature_id: string;
  layer: number;
  lens_kurtosis: number | null;
  /** UNKNOWN without a band report for this model — a real answer, not a gap. */
  workspace_class: string;
  top_tokens: string[];
  disagreement_score?: number | null;
  has_disagreement?: boolean;
  evidence_rung?: number;
}

export interface JLensWatchlistRequest {
  name: string;
  artifact_ref: string;
  /** REQUIRED. A threshold applied to a differently computed score is a
   *  different detector, and the consumer cannot notice. */
  scoring_definition: string;
  concepts: Array<{ token: string; threshold: number }>;
  control_set?: string[];
}

export interface JLensWatchlistResponse {
  name: string;
  artifact_ref: string;
  scoring_definition: string;
  concept_count: number;
}

/** One hand-typed token, resolved against the model's own vocabulary. */
export interface JLensTokenCheck {
  token: string;
  /** The ids it encodes to — shown, because "[4874, 883]" is what makes
   *  "this is two tokens" concrete. */
  ids: number[];
  n_tokens: number;
  /** Usable as a lens direction, which is defined for exactly one id. */
  usable: boolean;
  detail: string;
}

/** One downloadable candidate in a HuggingFace repo. */
export interface JLensAcquireCandidate {
  path: string;
  size_bytes: number | null;
  /**
   * A `config.yaml` sits beside this file.
   *
   * PRESENCE, NOT A VERDICT. `check_weight_identity` still returns UNVERIFIED
   * when that config names no model, and REFUSES outright when it names a
   * different one — so this says identity CAN be looked for, not that it will
   * check out. The badge said "identity checkable" until a review pointed out
   * the same overclaim.
   */
  has_config: boolean;
  has_convergence: boolean;
  /**
   * Null when NO VERDICT WAS COMPUTED — which has three causes, not one.
   *
   * The endpoint computes one only `if dims and c.size_bytes`: no model named,
   * OR the Hub reported no size, OR the model row lacks the dimensions to
   * derive a bound. Treating null as "fine" permits exactly the download the
   * preview exists to prevent.
   */
  fits_envelope: boolean | null;
  envelope_detail: string | null;
}

export interface JLensAcquirePreview {
  repo_id: string;
  /** The RESOLVED commit. `main` moves, so an acquisition pinned to it is not a
   *  reproducible statement. */
  revision: string;
  candidates: JLensAcquireCandidate[];
}

export interface JLensAcquirePreviewRequest {
  repo_id: string;
  revision?: string;
  model_id?: string;
  access_token?: string;
}

export interface JLensAcquireRequest {
  model_id: string;
  repo_id: string;
  path_in_repo: string;
  revision?: string;
  access_token?: string;
  allow_coverage_loss?: boolean;
  allow_quality_regression?: boolean;
  replace_staged?: boolean;
  /** `"auto"` (the card with the most free memory when the job starts) or a GPU UUID. */
  gpu?: string;
}

export interface JLensPublishRequest {
  model_id: string;
  target_repo: string;
  access_token?: string;
  dataset?: string;
  create_repo?: boolean;
  private?: boolean;
}


// ── ENH-014 PW3c (FR-3c.6 to FR-3c.9): the J-lens actions the operator's UI lacked ──────────────

/** `POST /jlens/tasks/{task_id}/cancel`. Cooperative: a running task stops at its next checkpoint. */
export interface JLensCancelResponse {
  task_id: string;
  cancelled: boolean;
  was_running: boolean;
  detail: string;
}

/** `POST /jlens/artifacts/revalidate`: re-validate the STAGED artifact a refused fit left behind. */
export interface JLensRevalidateRequest {
  model_id: string;
  semantic_probe?: JLensSemanticProbe;
  allow_coverage_loss: boolean;
  allow_quality_regression: boolean;
  gpu: string;
}

export interface JLensRevalidateAccepted {
  task_id: string;
  model_id: string;
  slug: string;
}

/** `POST /jlens/artifacts/{slug}/restore-superseded`: a swap, so it is its own undo. */
export interface JLensRestoreResponse {
  slug: string;
  restored: Record<string, unknown>;
  displaced: Record<string, unknown>;
}

/** `POST /jlens/documents/validate`: stores nothing; an unknown kind is a 422. */
export interface JSpaceDocumentValidated {
  kind: string;
  document: Record<string, unknown>;
}

export interface JLensAttentionReadoutRequest {
  model_id: string;
  layer: number;
  heads?: number[];
  matrices?: string[];
  components: number;
  top_k: number;
}

export interface JLensAttentionHeadComponent {
  head: number;
  component: number;
  singular_value: number;
  energy_fraction: number;
  toward_tokens: string[];
  away_tokens: string[];
}

export interface JLensAttentionReadout {
  layer: number;
  head_dim: number;
  lens_type: string;
  matrices: Record<
    string,
    { side: string; checkpoint_key: string; n_heads: number; heads: JLensAttentionHeadComponent[] }
  >;
  evidence_rung: number;
}

export interface JLensDecomposeRequest {
  model_id: string;
  prompt: string;
  layers: number[];
  positions?: number[];
  k: number;
  control_seed?: number;
  artifact_id?: string;
  gpu: string;
}

export interface JLensDecomposeAccepted {
  task_id: string;
  model_id: string;
  control_seed: number;
  status: string;
}

export interface JLensDecomposition {
  layer: number;
  position: number;
  active_tokens: string[];
  coefficients: number[];
  residual_norm: number;
  provenance: { k: number; solver: string; iterations: number; control_seed: number; [key: string]: unknown };
}

export interface JLensDecomposeResult {
  task_id: string;
  status: string;
  stage?: string | null;
  decompositions?: JLensDecomposition[] | null;
  mode?: string | null;
  lens_type?: string | null;
  error?: string | null;
}

export interface JLensProbeRequest {
  model_id: string;
  prompt: string;
  tokens: string[];
  layers?: number[];
  artifact_id?: string;
  gpu: string;
}

export interface JLensProbeAccepted {
  task_id: string;
  model_id: string;
  status: string;
}

export interface JLensProbeResult {
  task_id: string;
  status: string;
  stage?: string | null;
  scores?: { layer: number; position: number; token: string; score: number }[] | null;
  mode?: string | null;
  lens_type?: string | null;
  error?: string | null;
}

/** `POST /jlens/band-report`. `control_seed` is required: a control that cannot be reproduced is not evidence. */
export interface JLensBandReportRequest {
  model_id: string;
  prompts: string[];
  control_seed: number;
  layers?: number[];
  use_artifact: boolean;
  gpu: string;
}

/** The 202 of band-report, gate, acquire, publish and interventions. */
export interface JLensBandTaskAccepted {
  task_id: string;
  model_id: string;
  queue: string;
}

export interface JLensStoredBandReport {
  model_id: string;
  has_bands: boolean;
  boundaries: Record<string, number> | null;
  derivation: string;
  control_seed: number | null;
  profiles: Record<string, unknown>[];
}

/** `POST /jlens/gate`. Findings, not scores; the rationale is mandatory. */
export interface JLensGateRequest {
  model_id: string;
  claim_set_replicated: boolean;
  larger_scale_indicated: boolean;
  rationale: string;
  replication_report_id: string | null;
}

/** The gate block every J-lens result carries (050 FTDD 4.2); on the gate route and on each listed artifact. */
export interface JLensGateBlock {
  applies: boolean;
  reason?: string;
  slug?: string | null;
  decision?: string | null;
  state?: 'none' | 'go' | 'go_at_larger_scale' | 'no_go' | 'stale' | null;
  stale_reason?: 'lens_changed' | 'band_report_changed' | 'weights_changed' | null;
  identity_check?: 'match' | 'stale' | 'not_checked' | null;
  lens_sha256?: string | null;
  note?: string | null;
  override?: Record<string, unknown> | null;
  warnings?: string[];
}

export interface JLensStoredGate {
  model_id: string;
  decision: string;
  rationale: string;
  blocking: boolean;
  has_bands: boolean;
  gate?: JLensGateBlock | null;
  legacy_unbound?: boolean | null;
  bound?: Record<string, unknown> | null;
  decided_by?: string | null;
  decided_at?: string | null;
  approval_id?: string | null;
}

/** The BR-104 uses an override covers, one standing grant per lens file and use (050 D20). */
export type JLensPathClass =
  | 'intervention'
  | 'watchlist'
  | 'annotation'
  | 'decomposition'
  | 'export_miserver'
  | 'export_hf';

/** `POST /jlens/overrides`: run one use of a lens whose gate blocks it. A reason is mandatory. */
export interface JLensOverrideRequest {
  slug: string;
  path_class: JLensPathClass;
  reason: string;
}

/** One override grant (`OverrideRecordAnswer`): `standing` false once revoked or voided by a lens change. */
export interface JLensOverrideRecord {
  approval_id: string;
  approved_at?: string | null;
  reason: string;
  lens_sha256: string;
  path_class: JLensPathClass | string;
  slug: string;
  requested_by?: string | null;
  decided_in?: string;
  revoked_at?: string | null;
  revoke_reason?: string | null;
  standing?: boolean | null;
}

/** `granted`: written now; `standing`: one already stood; `not_needed`: the gate does not block this use. */
export interface JLensOverrideGrant {
  status: 'granted' | 'standing' | 'not_needed';
  override?: JLensOverrideRecord | null;
  gate: JLensGateBlock;
}

export interface JLensOverrideList {
  overrides: JLensOverrideRecord[];
}

export interface JLensTemplateLensRequest {
  model_id: string;
  vocabulary: Record<string, string[]>;
  baseline_contexts: string[];
  layers: number[];
  ridge: number;
  filter_words?: string[];
  gpu: string;
}

export interface JLensTemplateLensAccepted {
  task_id: string;
  model_id: string;
  status: string;
}

export interface JLensTemplateLensPoll {
  task_id: string;
  status: string;
  stage?: string | null;
  error?: string | null;
  templates?: {
    phrase: string;
    n_contexts: number;
    direction_available: boolean;
    layers: Record<string, { separation_in_baseline_std: number; raw_norm: number }>;
  }[];
  limitations?: string[];
  reason?: string | null;
  detail?: string | null;
}

export interface JLensAnnotationSweepRequest {
  sae_id: string;
  surface: 'decoder' | 'encoder';
  offset: number;
  max_features: number;
  top_k: number;
}

export interface JLensAnnotationSweepAccepted {
  task_id: string;
  sae_id: string;
  status: string;
}

// ── replication runs (050 FR-050.24 to .29) ─────────────────────────────────

/** The reference's six evaluation sets (`jlens_replication.EVALUATION_SETS`). */
export const JLENS_REPLICATION_SETS = [
  'multihop',
  'multilingual',
  'order_ops',
  'poetry',
  'typo',
  'association',
] as const;
export type JLensReplicationSetName = (typeof JLENS_REPLICATION_SETS)[number];

/** `POST /jlens/replication-runs` (`start_jlens_replication_run`). */
export interface JLensReplicationRunRequest {
  slug: string;
  sets: { name: string; dataset_id: string }[];
  reference_commit: string;
  k_max?: number;
  gpu?: string;
}

export interface JLensReplicationRunAccepted {
  task_id: string;
  slug: string;
  model_id: string;
  /** Each set as pinned: name, source, dataset_id, commit, rows. */
  sets: Record<string, unknown>[];
  queue: string;
}

/** One stored replication report (`get_jlens_replication_report`). Fields from 050 are absent on a legacy report. */
export interface JLensReplicationReport {
  model_id: string;
  reference_commit: string;
  complete: boolean;
  missing: Record<string, string[]>;
  evaluation_sets: string[];
  notes: string;
  results: Record<string, unknown>[];
  report_id?: string | null;
  slug?: string | null;
  lens_sha256?: string | null;
  created_at?: string | null;
  sets?: { name: string; status?: string; reason?: string | null; rows?: number | null; commit?: string | null }[] | null;
  tuned_lens?: string | null;
}

/** `GET /jlens/artifacts/{slug}/replication-reports`, newest first (`list_jlens_replication_reports`). */
export interface JLensReplicationReportList {
  reports: JLensReplicationReport[];
}
