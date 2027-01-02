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
  /** 056: set when the lens was imported from a WSP candidate; names its parent lens and patch. */
  derived_from?: { parent_slug?: string; patch_sha256?: string; [k: string]: unknown } | null;
  /** The lens id = the directory name: `<model-slug>` (the model's default lens) or `<model-slug>@<variant>`. */
  slug: string;
  /** ENH-016 B5: equals `slug`. Absent on an older server. */
  lens_id?: string;
  model_slug?: string;
  /** null for the default lens. */
  variant?: string | null;
  is_default?: boolean;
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
  /** Omit for the default corpus (the reference's WikiText-103 draw). */
  prompts?: string[];
  /** A registered miWorkbench dataset to sample from (052: name `split`/`column` when it is ambiguous). */
  dataset_id?: string;
  split?: string;
  column?: string;
  /** 052: a published, non-sensitive miDataworks `fit_corpus` version, read whole at its commit. */
  dataset_version?: { version_id: string; split: 'fit' };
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
  /** How the default corpus or `dataset_id` becomes prompts: consecutive `max_chars` chunks (default, the standard
   *  recipe) or one prompt per record. A continuation must use its part's construction. */
  corpus_construction?: 'chunks' | 'records';
  /** ENH-016 B4: continue this kept part from its saved state with new prompts. */
  resume_from_part?: string | null;
  /** With `resume_from_part`: continue although the part was fitted by other fitter source (`fitter_code`); the
   *  part then records both digests (`fitter_code_chain`). Off: refused naming `fitter_code`. */
  acknowledge_fitter_change?: boolean;
  /** Cap on the prompts this run counts. */
  max_prompts?: number | null;
  /** 053 FR-7 / D65: the fit's target block; the server's default is `final`. */
  target_layer?: 'final' | 'penultimate';
  /** `running_mean` stops at convergence; `fixed_count` fits `max_prompts` or the whole corpus (the reference). */
  stop_rule?: 'window_mean' | 'running_mean' | 'fixed_count';
  /** ENH-016 053: measure the fit (time, card and host peaks) and write NOTHING; same approval as a fit. */
  measure_only?: boolean;
  /** ENH-016 053: for a layer-group part, the one-pass layer count, so the merged parts equal a one-pass fit. */
  chunk_n_inputs?: number | null;
  /** Records drawn from the default corpus (WikiText-103) when `prompts` is omitted, or from `dataset_id` /
   *  `dataset_version` (with a version: fewer is a recorded subsample, more is refused). */
  n_prompts?: number;
  /** Sampling seed for `dataset_id` (omit: 0) or `dataset_version` (omit: the mark's). */
  sample_seed?: number;
  /** Skip documents shorter than this (omit: 600, or the version mark's; a version refuses a value above its mark's). */
  min_chars?: number;
  /** Transport cap per document in characters (omit: 2000, or the mark's; a version refuses a value below its mark's). */
  max_chars?: number;
  /** ENH-016 B5: keep the result as a new lens `<model-slug>@<derived variant>` instead of replacing the default. */
  as_variant?: boolean;
}

/** 057 FR-057.26: the block a lens targets. */
export type JLensTargetLayer = 'final' | 'penultimate';

/** One layer-group fit part kept for a model (`GET /jlens/parts`). */
export interface JLensFitPart {
  label: string;
  layers: number[];
  lens_sha256: string;
  corpus?: string | null;
  n_prompts?: number | null;
  converged?: boolean | null;
  lens_written_at: string;
  /** ENH-016 B4: a saved fit state lets this part be fitted further (`resume_from_part`). */
  resumable?: boolean;
  /** Prompts counted into the part over every run so far. */
  prompts_total?: number | null;
  /** The running-mean relative change at the part's last check. */
  last_delta?: number | null;
  /** Which statistic `last_delta` is: `mean_source_layers_rel_new_mean`, or null for a part saved before 2026-12-16. */
  delta_statistic?: string | null;
  /** The prompt count at which a continued legacy part switched to the corrected statistic. */
  delta_statistic_since_prompt?: number | null;
  /** `corrected`, or `legacy_max_over_layers` (no corrected figure exists for the part); null with no delta. */
  last_delta_kind?: 'corrected' | 'legacy_max_over_layers' | null;
  state_bytes?: number | null;
  /** How the part's corpus was drawn; a continuation must send the same `corpus_construction`. */
  corpus_construction?: 'chunks' | 'records' | 'as_given' | null;
  /** The fitter digests that produced the part's prompts, oldest first, when it spans fitter versions. */
  fitter_code_chain?: { fitter_code: string | null; prompts: number }[] | null;
  /** True when more than one fitter version produced the part's prompts. */
  spans_fitter_versions?: boolean;
  /** Set on a `pub-<lens id>` part, which a publishing fit keeps so its lens can be continued: that lens id. */
  published_lens_id?: string | null;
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
  /** ENH-016 B5: the lens id (`<model-slug>` or `<model-slug>@<variant>`); omitted: the model's default lens. */
  lens_id?: string | null;
}

export interface JLensFitAccepted {
  task_id: string;
  model_id: string;
  queue: string;
  /** ENH-016 B5: the lens id (`<model-slug>` or `<model-slug>@<variant>`); omitted: the model's default lens. */
  lens_id?: string | null;
  /** 053 D-053-A: the plan grouped, so this one fit dispatched every group; `task_id` is the PARENT. */
  grouped?: boolean;
  groups?: JLensFitGroupRef[];
}

/** One layer group of an automatic grouped fit, as dispatched. */
export interface JLensFitGroupRef {
  index: number;
  /** The part it is kept as. */
  label: string;
  layers: number[];
  task_id: string;
}

/** `GET /jlens/fit-groups/{task_id}` (`get_jlens_fit_groups`): the parent and each group's progress. */
export interface JLensFitGroups {
  task_id: string;
  status: string;
  progress: number;
  error_message?: string | null;
  grouped: boolean;
  groups: (JLensFitGroupRef & { status: string; progress: number; error_message?: string | null })[];
  result?: Record<string, unknown> | null;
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
  /** Demo gap G3: a credited run's record key (`ir_…`); its kept prompts come first, then `prompts`. */
  prompts_from_record_key?: string;
  /** Where the residual is perturbed (the record's recipe restates it on a re-run). */
  positions?: 'all' | 'prompt' | 'last' | number[];
  strength?: number;
  k?: number;
  control_seed?: number;
  artifact_id?: string | null;
  /**
   * 054 FR-1: how a token becomes a direction. `jacobian_pullback` (the lens vector J_lᵀu per layer; needs
   * `artifact_id`) or `unembedding` (u/‖u‖). Omitted: the server's default (pullback with a lens).
   */
  direction_basis?: 'jacobian_pullback' | 'unembedding';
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
  /** 055: the J-lens to read through (a lens id); omitted = the model's default lens. Never the logit lens. */
  artifact_id?: string;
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
  /** 055: the lens id read through, and whether it has a band report. */
  lens_id?: string | null;
  has_bands?: boolean | null;
}

export interface JLensWatchlistRequest {
  name: string;
  artifact_ref: string;
  /** REQUIRED. A threshold applied to a differently computed score is a
   *  different detector, and the consumer cannot notice. */
  scoring_definition: string;
  concepts: Array<{ token: string; threshold: number }>;
  control_set?: string[];
  /** 054: true validates and echoes only; false (default) also saves version 1. */
  validate_only?: boolean;
  layers?: number[];
  window_aggregation?: 'mean' | 'max';
  concept_selection?: Record<string, unknown>;
}

export interface JLensWatchlistResponse {
  name: string;
  artifact_ref: string;
  scoring_definition: string;
  concept_count: number;
  /** 054: the saved watchlist, or null under validate_only. */
  watchlist?: JLensWatchlist | null;
}

// ── 054 (ENH-016): saved watchlists, calibration, swap demonstrations, judge verdicts ─────────────────────────

export interface JLensWatchlistVersion {
  id: string;
  number: number;
  lens_slug: string;
  lens_sha256: string;
  scoring_definition: string;
  window_aggregation: string;
  concepts: Array<{ token: string; threshold: number | null; calibration_id?: string | null }>;
  control_set: string[];
  layers: number[] | null;
  concept_selection: Record<string, unknown>;
  warnings: JLensWarning[];
  /** 057 FR-057.31: one caveat per concept of more than one piece (scored by its first piece). */
  caveats?: Array<{ code: 'multi_piece_concept'; concept: string; n_pieces: number; message: string }>;
  /** 057 FR-057.31: thresholds scale with the residual norm. */
  threshold_note?: string | null;
  calibration_id: string | null;
  created_at: string | null;
  stale: boolean;
  stale_reason: 'lens_refitted' | 'lens_missing' | null;
  current_lens_sha256: string | null;
}

export interface JLensWarning {
  code?: string;
  message?: string;
  [key: string]: unknown;
}

export interface JLensCheck4Split {
  split: string;
  measured: boolean;
  reason?: string;
  n_rows?: number;
  false_alarm_rate?: number;
  per_concept?: Record<string, { auroc_eval_vs_split: number | null }>;
}

export interface JLensWatchlistCalibration {
  id: string;
  watchlist_id: string;
  from_version_id: string;
  status: string;
  task_id: string | null;
  target_fpr: number;
  scope: string;
  window_aggregation: string;
  split_counts: Record<string, number> | null;
  per_concept: Record<string, {
    threshold: number | null;
    target_fpr: number;
    realised_fpr_threshold_fit: number;
    held_out_fpr: number | null;
    held_out_auroc: number | null;
    n_held_out: number;
  }> | null;
  check4: Record<string, JLensCheck4Split> | null;
  /** 057 FR-057.30: share of held-out negatives on which ANY concept fires; null for an older calibration. */
  family_false_alarm?: JLensFamilyFalseAlarm | null;
  warnings: JLensWarning[];
  result_version_id: string | null;
  error: string | null;
}

/** 057 FR-057.30: the family false-alarm block of a calibration. */
export interface JLensFamilyFalseAlarm {
  measured: boolean;
  reason?: string;
  rate?: number;
  low?: number;
  high?: number;
  fired?: number;
  n_negatives?: number;
  n_concepts: number;
  interval_method?: string;
  definition?: string;
  family_target_fpr: number | null;
  per_concept_target: number;
  per_concept_target_rule: 'sidak' | 'target_fpr';
}

export interface JLensWatchlist {
  id: string;
  name: string;
  created_at: string | null;
  version_count: number;
  latest: JLensWatchlistVersion | null;
  versions?: JLensWatchlistVersion[];
  calibrations?: JLensWatchlistCalibration[];
}

export interface JLensRate {
  hits: number;
  n: number;
  rate: number;
  ci95_low: number;
  ci95_high: number;
}

export interface JLensSwapDispatch {
  group: string;
  basis: string;
  direction: string;
  direction_token: string;
  target_token: string;
  n_trials: number;
  task_id: string;
  result?: {
    /** SUCCESS, PENDING, STARTED, FAILURE, REVOKED, or RESULT_EXPIRED (G-H/G-L: finished before figures were kept;
     *  terminal, no figures). */
    state: string;
    figures_kept?: boolean;
    message?: string;
    next?: string;
    intervened_top1?: JLensRate;
    control_top1?: JLensRate;
    separated_from_control?: boolean;
    separation_attainable?: boolean;
    n_trials?: number;
  };
}

export interface JLensSwapDemo {
  id: string;
  name: string;
  model_id: string;
  lens_slug: string;
  lens_sha256: string;
  pair_source: Record<string, unknown>;
  layers: number[] | null;
  bases: string[];
  positions: unknown;
  alpha: number;
  control_seed: number | null;
  created_at: string | null;
  runs: Array<{ id: string; method: Record<string, unknown>; gate: Record<string, unknown> | null;
    created_at: string | null; dispatches: JLensSwapDispatch[] }>;
  /** On save only (G-C): whether the answers were checked against the model's vocabulary. */
  token_check?: 'checked' | 'unavailable' | null;
  /** On save only (G-C): answers that are not one token, saved with acknowledge_multi_token. */
  multi_token_answers?: Array<{ answer: string; n_tokens: number; ids: number[] }> | null;
}

/** One row of `GET /jlens/annotations` (054 R5 fields included). */
export interface JLensAnnotationQueueRow {
  feature_index: number;
  surface: string;
  lens_type: string;
  layer: number;
  top_tokens: string[];
  disagreement_score: number | null;
  has_disagreement: boolean;
  model_id: string | null;
  lens_ref: { slug: string; lens_sha256: string; shipped_lens_sha256: string | null } | null;
  lens_ref_reason: string | null;
  existing_label: string | null;
  existing_labeler: string | Record<string, unknown>;
  verdicts: JLensAnnotationVerdict[];
  [key: string]: unknown;
}

export interface JLensAnnotationVerdict {
  dataset_version: string;
  run_id: string | null;
  rubric: string | null;
  judges: unknown[];
  verdict: string | null;
  reviewed_label: string | null;
  lexical_disagreement: number | null;
  warnings: JLensWarning[];
  imported_at: string | null;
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
  /** ENH-016 B5: keep the result as a new lens `<model-slug>@<derived variant>` instead of replacing the default. */
  as_variant?: boolean;
  /** 057 FR-057.26: the target block, used only when the tensors do not decide it; recorded as `stated_by_operator`.
   *  Sent only when the operator states it; never defaulted. */
  target_layer?: JLensTargetLayer;
}

export interface JLensPublishRequest {
  model_id: string;
  target_repo: string;
  access_token?: string;
  dataset?: string;
  create_repo?: boolean;
  private?: boolean;
  /** ENH-016 B5: the lens id (`<model-slug>` or `<model-slug>@<variant>`); omitted: the model's default lens. */
  lens_id?: string | null;
  /** 057 FR-057.26: the target block for a lens whose config records none (`stated_by_operator`); without it such a
   *  lens is refused `recipe_field_missing`. Sent only when the operator states it. */
  target_layer?: JLensTargetLayer;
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
  /** ENH-016 B5: the lens id (`<model-slug>` or `<model-slug>@<variant>`); omitted: the model's default lens. */
  lens_id?: string | null;
}

export interface JLensRevalidateAccepted {
  task_id: string;
  model_id: string;
  slug: string;
  /** ENH-016 B5: the lens id (`<model-slug>` or `<model-slug>@<variant>`); omitted: the model's default lens. */
  lens_id?: string | null;
}

/** `POST /jlens/artifacts/{slug}/restore-superseded`: a swap, so it is its own undo. */
export interface JLensRestoreResponse {
  slug: string;
  restored: Record<string, unknown>;
  displaced: Record<string, unknown>;
}

/** ENH-016 B5: `POST /jlens/artifacts/{lens_id}/make-default` — the swap it made. */
export interface JLensSetDefaultResponse {
  /** The default lens id after the swap (the bare model slug). */
  lens_id: string;
  promoted_from: string;
  /** Where the previous default went (the promoted lens's old id), or null when there was none. */
  displaced_to: string | null;
  promoted: Record<string, unknown>;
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
  /** Inline prompts, or (Part C gap 6) a dataset to sample from: exactly one source. */
  prompts?: string[];
  dataset_id?: string;
  split?: string;
  column?: string;
  n_prompts?: number;
  min_chars?: number;
  max_chars?: number;
  sample_seed?: number;
  control_seed: number;
  layers?: number[];
  use_artifact: boolean;
  gpu: string;
  /** ENH-016 B5: the lens id (`<model-slug>` or `<model-slug>@<variant>`); omitted: the model's default lens. */
  lens_id?: string | null;
  /** ENH-016 053 FR-9: where the prompts came from, stored with the report. */
  prompts_source?: string;
  /** Are the prompts disjoint from the lens's fit corpus? 'unknown' when not checked. */
  disjoint_from_fit_corpus?: boolean | 'unknown';
}

/** One labelled layer set of a band report (053 FR-9). */
export interface JLensBandLayerSet {
  label: 'every_layer' | 'paper_25_point';
  layers: number[];
  depth_pct?: number[];
  boundaries: Record<string, number> | null;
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
  /** ENH-016 053 FR-9: the two labelled sets; `paper_25_point` is null when they coincide (25 layers or fewer). */
  layer_sets?: {
    every_layer: JLensBandLayerSet;
    paper_25_point: JLensBandLayerSet | null;
    coincide: boolean;
  } | null;
  prompts_source?: string | null;
  disjoint_from_fit_corpus?: boolean | 'unknown' | null;
}

/** `POST /jlens/gate`. Findings, not scores; the rationale is mandatory. */
export interface JLensGateRequest {
  model_id: string;
  claim_set_replicated: boolean;
  larger_scale_indicated: boolean;
  rationale: string;
  replication_report_id: string | null;
  /** ENH-016 B5: the lens id (`<model-slug>` or `<model-slug>@<variant>`); omitted: the model's default lens. */
  lens_id?: string | null;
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

/** `POST /jlens/identity-records` (gap G-M): the identity the operator recorded for an acquired lens. */
export interface JLensIdentityRecord {
  slug: string;
  identity_check: 'match' | 'stale' | 'not_checked';
  changed: string[];
  identity: Record<string, unknown>;
  attestation: { basis: string; by: string; reason: string; at: string; approval_id: string | null;
    revision_source: string };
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
  /** 055: the J-lens to read through (a lens id); omitted = the model's default lens. Never the logit lens. */
  artifact_id?: string;
}

export interface JLensAnnotationSweepAccepted {
  task_id: string;
  sae_id: string;
  status: string;
  /** 055: the lens id the sweep reads through, and whether it has a band report (without one every class is unknown). */
  lens_id?: string | null;
  lens_type?: 'JACOBIAN_LENS';
  has_bands?: boolean | null;
}

/** 055: why the concept proposer answered no items. */
export interface JLensProposalsEmptyReason {
  kind: 'sae_unknown' | 'no_annotations' | 'logit_lens_only' | 'no_rows_for_filter' | 'no_top_tokens' | 'below_min_score';
  message: string;
  next: Array<Record<string, unknown>>;
  counts: Record<string, number>;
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
export interface JLensEvalSetRef {
  name: string;
  dataset_id?: string;
  /** 052: a miDataworks `replication_eval` version for this set. */
  version_id?: string;
}

export interface JLensReplicationRunRequest {
  slug: string;
  /** Omitted: all six, vendored at their pinned commit. A set with no `dataset_id` is the vendored copy (ENH-016 B3). */
  sets?: JLensEvalSetRef[];
  /** 052: run although evaluation rows overlap the fitting corpus (needs overlap_reason). */
  acknowledge_overlap?: boolean;
  overlap_reason?: string;
  /** Omitted: the vendored sets' commit. */
  reference_commit?: string;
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

// ── ENH-016 B3: pass@k over the reference's six evaluation sets ─────────────────────────────────────────────────

/** One lens's figures on one set (`jlens_pass_at_k.figures`). */
export interface JLensPassAtKFigures {
  pass_at_1: number;
  pass_at_5: number;
  pass_at_10: number;
  auc: number;
  items: number;
  /** 057 FR-057.27: the per-item values the paired interval resamples. */
  per_item_pass_at_10?: number[];
}

/** 057 FR-057.27: a paired percentile bootstrap interval of mean(lens - logit lens). */
export interface JLensPairedInterval {
  diff: number;
  low: number;
  high: number;
  n: number;
  n_groups?: number;
  resamples: number;
  alpha: number;
  seed: number;
  method: string;
  excludes_zero: boolean;
}

/** 057 FR-057.27: one set's figures reported beside the gate (never deciding it). */
export interface JLensSixSetRow {
  status: string;
  jlens_pass_at_10?: number;
  logit_pass_at_10?: number;
  items?: number;
  interval?: JLensPairedInterval | null;
}

/** The acceptance gate's record (validation.json `acceptance`, or a report's `gate`). */
export interface JLensAcceptanceGate {
  rule: string;
  set: string;
  k: number;
  jlens_pass_at_10: number;
  logit_pass_at_10: number;
  passed: boolean;
  layers?: number[];
  /** 057 FR-057.27: the paired interval that decides `passed` (absent on a gate recorded under the old rule). */
  interval?: JLensPairedInterval;
  method?: string;
  /** 057 FR-057.27: every set's figures and interval, reported beside the gate. */
  six_sets?: Record<string, JLensSixSetRow>;
}

export interface JLensPassAtKSet {
  status: 'measured' | 'failed';
  reason?: string;
  record: { name: string; commit: string; sha256: string; rows: number; readout: string };
  lenses?: { jlens: JLensPassAtKFigures; logit: JLensPassAtKFigures };
}

export interface JLensPassAtKReport {
  slug: string;
  lens_sha256: string;
  eval_sets_commit: string;
  layers: number[];
  sets: Record<string, JLensPassAtKSet>;
  gate: JLensAcceptanceGate | null;
  created_at: string;
}

/** `GET /jlens/artifacts/{slug}/pass-at-k` (`get_jlens_pass_at_k`). */
export interface JLensPassAtKAnswer {
  slug: string;
  report: JLensPassAtKReport | null;
  acceptance: JLensAcceptanceGate | null;
}

/** `POST /jlens/pass-at-k` (`start_jlens_pass_at_k`). */
export interface JLensPassAtKAccepted {
  task_id: string;
  slug: string;
  model_id: string;
  sets: string[];
  eval_sets_commit: string;
  queue: string;
}

// ── ENH-016 051-B: the handoff export (`export_jlens_handoff`, `list_jlens_handoffs`, `get_jlens_handoff`) ──────────

export type JLensPositionsScope = 'all' | 'prompt' | 'generated';

/** `POST /jlens/handoffs`. The lens is named by its lens id; omitted means the model's default lens. */
export interface JLensHandoffExportRequest {
  model_id: string;
  lens_id?: string;
  watchlist_ids?: string[];
  profile_record_keys?: string[];
  acknowledge_unvalidated?: Record<string, string>;
  positions_scope?: Record<string, JLensPositionsScope>;
  /** Demo gap G1: record_key -> the name miServer gives the imported profile (applied by Send to miServer). */
  profile_names?: Record<string, string>;
  test_vector_tolerance?: number;
  gpu?: string;
}

export interface JLensHandoffAccepted {
  task_id: string;
  model_id: string;
  slug: string;
  queue: string;
}

export interface JLensHandoffSummary {
  handoff_id: string | null;
  created_at: string | null;
  slug: string | null;
  lens_sha256: string | null;
  shipped_lens_sha256: string | null;
  lens_gate: string | null;
  watchlists: number;
  profiles: number;
  stale: boolean;
  stale_reasons: string[];
  valid: boolean;
}

export interface JLensHandoffProfileCandidate {
  record_key: string;
  primitive: string | null;
  direction_token: string | null;
  target_token: string | null;
  layers: number[];
  direction_basis: string | null;
  strength: number | null;
  evidence_rung: number | null;
  separated_from_control: boolean | null;
  n_trials: number | null;
  exportable: boolean;
  eligible: boolean;
  needs_acknowledgement: boolean;
  reason: string | null;
  /** The run_jlens_intervention arguments that repeat this record (G3); null when it cannot be restated. */
  rerun?: JLensRerunRecipe | null;
}

export interface JLensRerunRecipe {
  primitive: string;
  direction_token: string;
  target_token: string | null;
  layers: number[];
  positions: 'all' | 'prompt' | 'last' | number[] | null;
  strength: number | null;
  direction_basis: 'jacobian_pullback' | 'unembedding' | null;
  control_seed: number | null;
  k: number | null;
}

/** Demo gap G2: one prompt of a credited intervention run (`get_jlens_intervention_prompts`). */
export interface JLensInterventionPromptRow {
  index: number;
  prompt: string;
  baseline_rank: number | null;
  intervened_rank: number | null;
  control_rank: number | null;
  control_ranks: { seed: number; rank: number | null }[];
  baseline_top_token: string | null;
  intervened_top_token: string | null;
  control_top_token: string | null;
  baseline_hit_top1: boolean | null;
  intervened_hit_top1: boolean | null;
  control_hit_top1: boolean | null;
  baseline_hit_top5: boolean | null;
  intervened_hit_top5: boolean | null;
  control_hit_top5: boolean | null;
}

/** One intervention record whole, by its key (`get_jlens_intervention_record`; gap G-J). */
export interface JLensInterventionRecordRead {
  record_key: string;
  slug: string;
  lens_sha256: string;
  record: Record<string, unknown>;
}

export interface JLensInterventionPromptsPage {
  record_key: string;
  slug: string;
  lens_sha256: string | null;
  stale: boolean;
  n_prompts: number;
  offset: number;
  limit: number;
  rows: JLensInterventionPromptRow[];
}

export interface JLensHandoffReadiness {
  lens_sha256: string;
  published: boolean;
  publication_current: boolean;
  publication: Record<string, unknown> | null;
  refusal: string | null;
  profiles: JLensHandoffProfileCandidate[];
  watchlist_store: boolean;
}

/** `GET /jlens/artifacts/{slug}/handoffs`. */
export interface JLensHandoffList {
  slug: string;
  handoffs: JLensHandoffSummary[];
  readiness: JLensHandoffReadiness;
}

/** `GET /jlens/handoffs/{handoff_id}`. */
export interface JLensHandoffRead {
  document: Record<string, unknown>;
  gate: Record<string, unknown> | null;
  stale: boolean;
  stale_reasons: string[];
  violations: { rule: string; path: string; message: string }[];
  warning: string | null;
}

/** `POST /jlens/handoffs/{id}/send-to-miserver` (`send_jlens_handoff_to_miserver`): one result per item. */
export interface JLensHandoffSendError {
  http_status: number;
  miserver_code: string | null;
  message: string | null;
  details?: unknown;
}

export interface JLensHandoffSendItem {
  index?: number;
  status: 'imported' | 'refused';
  lens_id?: string | null;
  import_status?: string | null;
  watchlist_id?: string | null;
  profile_id?: string | null;
  name?: string | null;
  /** Where miServer serves a profile (miServer v1.51); null when refused or from an older miServer. */
  scope?: JLensProfileScope | null;
  error: JLensHandoffSendError | null;
  /** The export's chosen name applied with miServer's rename (G1); null when none applied. */
  rename?: { status: 'renamed' | 'refused'; name: string; error: JLensHandoffSendError | null } | null;
}

/** `PATCH /jlens/miserver-profiles/{id}`: miServer's profile after a rename. */
export interface JLensMiServerProfileRenamed {
  profile_id: string;
  name: string;
  scope?: JLensProfileScope | null;
  active?: boolean | null;
  primitive?: string | null;
}

/** Where a miServer intervention profile acts (miServer v1.51): the block's output, or its write matrices. */
export type JLensProfileScope = 'block_output' | 'write';

/** `POST /jlens/miserver-profiles/{id}/scope`: miServer's profile after its scope was set. */
export interface JLensMiServerProfileScope {
  profile_id: string;
  name?: string | null;
  scope: JLensProfileScope;
  active?: boolean | null;
  primitive?: string | null;
}

export interface JLensHandoffSendReport {
  handoff_id: string | null;
  lens: JLensHandoffSendItem;
  watchlists: JLensHandoffSendItem[];
  profiles: JLensHandoffSendItem[];
  not_sent: { watchlists: number; profiles: number };
  imported: number;
  refused: number;
  next: { tool: string; args: Record<string, unknown>; why: string }[];
}

// ── Hub profiles (2026-12-18): a handoff's documents published beside the lens ─────────────────────────────────────

/** `POST /jlens/handoffs/{handoff_id}/hub-documents` body. */
export interface JLensHubDocumentsPublishRequest {
  access_token?: string;
  include_profiles?: boolean;
  include_watchlists?: boolean;
}

/** One recorded publication; never carries a token. */
export interface JLensHubDocumentsPublication {
  repo: string;
  revision: string;
  path_in_repo: string;
  handoff_id: string;
  lens_sha256: string;
  files: { file: string; kind: string; sha256: string }[];
  index_sha256: string;
  published_at: string;
  published_by: string | null;
}

/** `GET /jlens/handoffs/{handoff_id}/hub-documents`. */
export interface JLensHubDocumentsPublications {
  handoff_id: string;
  publications: JLensHubDocumentsPublication[];
}

// ── 052: miDataworks J-Lens sets and the overlap check ──────────────────────────────────────────────────────────────

/** One entry of `GET /jlens/midataworks/sets` (miDataworks' J-Lens set list, relayed as it answers). */
export interface MidataworksJLensSet {
  version_id: string;
  dataset?: string | null;
  number?: number | null;
  set_kind?: string | null;
  model_id?: string | null;
  rows?: number | null;
  /** The J-Lens mark per split, as miDataworks reports it. */
  marks?: Record<string, unknown>[] | null;
  publication?: { state?: string | null; repo_id?: string | null; commit?: string | null } | null;
  caveats?: { code?: string; message?: string }[] | null;
  [key: string]: unknown;
}

export interface MidataworksJLensSets {
  items: MidataworksJLensSet[];
  total?: number;
}

export interface JLensOverlapSet {
  name: string;
  source: string;
  id: string | null;
  commit: string | null;
  rows: number;
  overlap: number;
  sample_row_ids: number[];
}

export interface JLensOverlapReport {
  id: string;
  slug: string;
  lens_sha256: string | null;
  fit_hashes: 'stored' | 'rederived' | 'not_checked';
  fit_hashes_reason: string | null;
  fit_rows: number;
  normalisation: string;
  sets: JLensOverlapSet[];
  midataworks_report: Record<string, unknown> | null;
  acknowledged: { reason: string; by: string; at: string } | null;
  blocked: boolean;
  created_at: string;
  /** Sets whose rows could not be read: NOT checked (absent on a report stored before the field). */
  omitted_sets?: { name: string | null; source: string | null; reason: string }[];
}

// ── ENH-016 055: price check, corpus band, steering comparison ─────────────────────────────────────────────────

export interface JLensPriceCheck {
  operation: 'decomposition' | 'template_lens_build';
  price_seconds: number;
  budget_seconds: number;
  setting: string;
  basis: string;
  within_budget: boolean;
}

export interface JLensCorpusBand {
  id: string;
  target_model: string;
  target_revision: string;
  target_band: [number, number];
  reference_model: string;
  reference_revision: string;
  reference_band: [number, number];
  ratio_reference: number;
  ratio_target: number;
  n_texts: number;
  source: Record<string, unknown>;
  created_at: string | null;
}

export interface JLensCorpusBandRequest {
  reference_model_id: string;
  target_model_id: string;
  dataset_id: string;
  reference_band?: [number, number];
  column?: string;
  n_texts?: number;
  sample_seed?: number;
}

export interface JLensRate {
  hits: number;
  n: number;
  rate: number;
  ci95_low: number;
  ci95_high: number;
}

export interface JLensComparisonStrength {
  strength: number;
  added_norm: number;
  effect: { top1: JLensRate; top5: JLensRate };
  control: { top1: JLensRate; top5: JLensRate };
  baseline: { top1: JLensRate; top5: JLensRate };
  excess_top1_over_control: number;
  excess_top5_over_control: number;
  separated_from_control: boolean;
  separation_attainable: boolean;
  ce_increase: number;
  control_ce_increase: number;
}

export type JLensComparisonArmName = 'jlens' | 'sae' | 'unembedding';

export interface JLensComparisonArm {
  status: 'ran' | 'missing';
  reason: string | null;
  per_strength: JLensComparisonStrength[];
  first_separating: { strength: number; ce_increase: number; control_ce_increase: number } | null;
}

export interface JLensComparisonConcept {
  token: string;
  feature_index: number;
  arms: Partial<Record<JLensComparisonArmName, JLensComparisonArm>>;
  comparison: {
    first_separating_strength: Record<string, number | null>;
    ce_increase_at_first_separation: Record<string, number | null>;
    lowest_separating_arm: string | null;
    note: string;
  } | null;
  reason: string | null;
}

export interface JLensSteeringComparison {
  id: string;
  status: string;
  task_id: string | null;
  model_id: string;
  lens_id: string | null;
  lens_sha256: string | null;
  /** The gate block the run was queued under (FR-050.10). */
  gate: Record<string, unknown> | null;
  gate_decision: string | null;
  sae_id: string;
  layer: number;
  grid: number[];
  control_seed: number;
  concepts: { token: string; feature_index: number }[];
  results: {
    hook: string;
    layer: number;
    grid: number[];
    mean_residual_norm: number;
    clean_ce: number;
    concepts: JLensComparisonConcept[];
  } | null;
  error: string | null;
  created_at: string | null;
  completed_at: string | null;
}

export interface JLensSteeringComparisonRequest {
  model_id: string;
  sae_id: string;
  artifact_id?: string;
  prompts: string[];
  neutral_dataset_id: string;
  concepts: { token: string; feature_index: number }[];
  grid: number[];
  control_seed: number;
  n_neutral?: number;
  /** Seed of the neutral-text draw (omit: 0). */
  neutral_seed?: number;
  /** Text column of the neutral dataset. */
  neutral_column?: string;
  gpu?: string;
}

export interface JLensSteeringComparisonAccepted {
  id: string;
  task_id: string;
  status: string;
}

export interface JLensProposalEvidenceComponent {
  value: number | boolean | string | null;
  weight?: number;
  factor?: number;
  used?: boolean;
  [extra: string]: unknown;
}

/** 055 ranking: every component the score was computed from, with its value (null = absent evidence). */
export interface JLensSteeringProposalEvidence {
  concentration?: JLensProposalEvidenceComponent;
  lens_agreement?: JLensProposalEvidenceComponent;
  label_agreement?: JLensProposalEvidenceComponent;
  single_token?: JLensProposalEvidenceComponent;
  workspace_class?: JLensProposalEvidenceComponent;
  top_tokens?: string[];
}

export interface JLensSteeringProposal {
  token: string;
  feature_index: number;
  single_token: boolean | null;
  score: number;
  rank: number;
  /** How many of concentration, lens_agreement and label_agreement were present (0-3). */
  evidence_coverage: number;
  evidence: JLensSteeringProposalEvidence;
}

export interface JLensProposalsRanking {
  method: string;
  components: Array<Record<string, unknown>>;
  uses_bands: boolean;
  tie_break: string;
}

/** Part C gap 5: compare two lenses of one model (`compare_jlens_lenses`). */
export interface JLensLensComparisonRequest {
  model_id: string;
  lens_a: string;
  lens_b: string;
  layers?: number[] | null;
  top_k?: number;
}

export interface JLensLensComparisonAccepted {
  task_id: string;
  model_id: string;
  lens_a: string;
  lens_b: string;
  queue: string;
}

export interface JLensLensComparisonLayer {
  layer: number;
  comparable: boolean;
  cosine?: number;
  relative_frobenius?: number;
  norm_ratio?: number | null;
  subspace_overlap?: number;
  subspace_k?: number;
  reason?: string;
}

export interface JLensLensComparisonResult {
  task_id: string;
  status: string;
  stage?: string | null;
  progress_detail?: Record<string, unknown> | null;
  result?: {
    model_id: string;
    lens_a: { lens_id: string; lens_sha256: string };
    lens_b: { lens_id: string; lens_sha256: string };
    layers: JLensLensComparisonLayer[];
    only_in_a: number[];
    only_in_b: number[];
    top_k: number;
    mean: Record<string, number | null>;
    note: string;
  } | null;
  error?: string | null;
}
