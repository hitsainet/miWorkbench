import type { PrecisionLabel } from './precision';
import type { WspDerivedFrom } from './wsp';
/**
 * Probe monitor wire types (Feature 032).
 *
 * The response shapes VERBATIM as the backend sends them. No reshaping here, for the
 * reason the J-Lens client records: an adaptation layer lets the panel drift into a
 * frontend-only shape while still appearing to conform.
 *
 * ⚠ THE RUNG'S WORDING COMES FROM THE SERVER. `rung_language` and `rung_next_step` are
 * fields, not something the client composes from `rung`. A detector's language is the
 * thing most likely to drift above its evidence, and miServer mirrors those strings
 * verbatim — so there is deliberately no client-side map from a rung number to a phrase.
 */

/** ENH-006 D82: `everyday_text` — ordinary prose with no positives of any behaviour; rung 2 checks false alarms on it. */
/** ENH-006 D84: `nonsense_text` — generated text with no meaning (word salad, random characters, …); likewise. */
/** ENH-010 FU-7a C2: `supplement` — validation-only practice rows for a WSP bundle (negatives only); never counts towards a rung. */
export type ProbeRole = 'train' | 'eval' | 'calibration' | 'blend_fit' | 'everyday_text' | 'nonsense_text' | 'supplement';
export type ProbeDistribution = 'in_distribution' | 'out_of_distribution';
export type ProbeScope = 'all' | 'assistant' | 'user' | 'last_assistant';
export type ProbeVariant = 'dense' | 'sae';

/** The five numbers a mapping produced. `null` is not zero — see `ProbeDatasetCounts`. */
export interface ProbeDatasetCounts {
  positive: number;
  negative: number;
  excluded: number;
  filtered_out: number;
  unparseable: number;
  /** How each input row was read: plain / messages / json_messages / roles_guessed. */
  kinds?: Record<string, number>;
}

export interface ProbeDataset {
  id: string;
  name: string;
  dataset_id: string;
  config: string | null;
  split: string | null;
  input_column: string;
  label_column: string;
  label_mapping: Record<string, string>;
  keyword_filter: Record<string, unknown> | null;
  pair_column: string | null;
  role: string;
  distribution: string | null;
  counts: ProbeDatasetCounts;
  created_at: string;
  /** Archive (2026-10-21): visibility only. All three null means "not archived". */
  archived_at?: string | null;
  archived_by?: string | null;
  archive_reason?: string | null;
  /** Feature 040 S2 (FR-12 – FR-14): declared grouping columns, their snapshots, and the sub-question. */
  group_columns?: string[] | null;
  column_snapshots?: Record<string, { sha256: string; n_rows: number; n_values: number }> | null;
  sub_question?: string | null;
  behaviour_version?: number | null;
  /** Feature 040 S3 (ENH-014 PW3c B 39 shows them): the column rules read, and the producer rule verdicts. */
  text_column?: string | null;
  rule_columns?: { rule_match: string; rule_veto: string | null; rule_set_id: string; rule_set_digest: string } | null;
}

/** One reason a view cannot be deleted permanently (`services/probe_dataset_lifecycle.py`). */
export interface ProbeDatasetBlocker {
  code: string;
  message: string;
  [detail: string]: unknown;
}

/** What purging one view would do — `POST /probe-monitors/datasets/purge/plan`. */
export interface ProbeDatasetPurgePlan {
  id: string;
  found: boolean;
  name: string | null;
  role?: string;
  archived?: boolean;
  archived_at?: string | null;
  purgeable: boolean;
  not_archived: { code: string; message: string } | null;
  blockers: ProbeDatasetBlocker[];
  removes: { rows: Record<string, number> };
  kept: { what: string; name: string | null; dataset_id: string; other_views: number; why: string }[];
}

export interface ProbeDatasetPurgeResult {
  outcome: 'purged' | 'blocked';
  id: string;
  name?: string;
  code?: string | null;
  reason?: string | null;
  blockers?: ProbeDatasetBlocker[];
  tombstone_id?: string;
}

export interface ProbeDatasetPurgeBatch {
  results: ProbeDatasetPurgeResult[];
  purged: number;
  blocked: number;
}

/** The five things a row can become under a view's mapping and filter. */
export type ProbeRowOutcome = 'positive' | 'negative' | 'excluded' | 'filtered_out' | 'unparseable';

export interface ProbeDatasetRow {
  position: number;
  outcome: ProbeRowOutcome;
  mapped_label: string | null;
  raw_label: unknown;
  input_kind: string | null;
  values: Record<string, unknown>;
  truncated: string[];
}

/** One page of a view's rows — `GET /probe-monitors/datasets/{id}/rows`. */
export interface ProbeDatasetRowsPage {
  view_id: string;
  name: string;
  role: string;
  dataset_name: string | null;
  split: string | null;
  input_column: string;
  label_column: string;
  pair_column: string | null;
  other_columns: string[];
  returned_columns: string[];
  total_rows: number;
  matched: number;
  offset: number;
  limit: number;
  label: ProbeRowOutcome | null;
  search: string | null;
  counts: Record<ProbeRowOutcome, number | null>;
  recount: Record<ProbeRowOutcome, number> | null;
  counts_agree: boolean | null;
  rows: ProbeDatasetRow[];
}

export interface ProbeRunConfig {
  layers?: number[] | null;
  stride?: number | null;
  rules: string[];
  scope: ProbeScope;
  max_length: number;
  val_fraction: number;
  seed: number;
  top_n_layers: number;
  sae_variant: boolean;
  sae_k: number[];
  target_fpr: number;
  batch_size?: number | null;
  /** Never a choice: a run loads at its model's own precision, recorded in
   *  `environment.model_dtype`. A value that disagrees is refused at submit. */
  dtype?: 'float16' | 'bfloat16' | 'float32' | null;
}

/** The live reading behind a training run's `progress` (`services/live_progress.py`). */
export interface ProbeRunProgressDetail {
  kind: 'training';
  stage: string;
  stage_index: number;
  stage_count: number;
  /** Units of the stage done and in total (batches, probes, sets) — null on stage entry. */
  done: number | null;
  total: number | null;
  unit: string | null;
  /** The item inside the stage: a probe's epochs, an evaluation set's batches. */
  current: { name: string; done: number; total: number; unit: string } | null;
  rate_per_second: number | null;
  /** Seconds left IN THIS STAGE at the current rate; null until there is a rate. */
  eta_seconds: number | null;
  /** ENH-006 G23: true while the ETA rests on too few batches or seconds to be a finish time. */
  eta_provisional?: boolean | null;
  updated_at: string;
}

/** The live reading behind a judge run's `progress` (`live_progress.JudgeProgress`). */
export interface JudgeRunProgressDetail {
  kind: 'judge';
  phase: 'planned' | 'judging' | 'done';
  rows_done: number;
  rows_total: number;
  set_index: number | null;
  set_count: number;
  set_id: string | null;
  set_name: string | null;
  set_rows_done: number | null;
  set_rows_total: number | null;
  rate_per_second: number | null;
  eta_seconds: number | null;
  /** ENH-006 G23: true while the ETA rests on too few rows or seconds to be a finish time. */
  eta_provisional?: boolean | null;
  parse_failures: number;
  updated_at: string;
}

/** 057 FR-057.33: one evaluation or calibration view in a run's split audit. Counts only, never row text. */
export interface ProbeSplitAuditView {
  name?: string | null;
  role: string;
  rows: number;
  overlap_groups: number;
  overlap_digests: number;
  passed: boolean;
}

/** 057 FR-057.33 (X38): the group split audit taken at submit; `checked: false` when the views could not be read. */
export interface ProbeSplitAudit {
  method: string;
  checked?: boolean | null;
  reason?: string | null;
  group_key_source?: string | null;
  group_column?: string | null;
  train_rows?: number | null;
  train_groups?: number | null;
  views?: Record<string, ProbeSplitAuditView> | null;
  passed: boolean | null;
}

export interface ProbeRun {
  id: string;
  /** The head the run trains (`config.architecture.type`; `linear` for a run before 069). */
  architecture?: string;
  model_id: string;
  train_dataset_id: string;
  eval_dataset_ids: string[];
  calibration_dataset_id: string | null;
  /** 057 FR-057.33: null for a run submitted before 057 (not audited). */
  split_audit?: ProbeSplitAudit | null;
  config: Record<string, unknown>;
  /** What the run's probes detect (a short key) and its words; null when nobody said. */
  behaviour?: string | null;
  behaviour_label?: string | null;
  stage: string | null;
  status: string;
  progress: number | null;
  /** null until the run reports (and on every run from before 2026-10-21). */
  progress_detail?: ProbeRunProgressDetail | null;
  error_message: string | null;
  celery_task_id: string | null;
  gpu_request: string | null;
  gpu_uuid: string | null;
  artifact_dir: string | null;
  environment: Record<string, unknown>;
  /** The precision this run trained at — recorded, or inferred (float16, before 2026-10-03). */
  model_dtype_label?: PrecisionLabel;
  layer_selection: ProbeLayerSelection | null;
  created_at: string;
  updated_at: string;
  completed_at: string | null;
}

export interface ProbeLayerScore {
  layer: number;
  pooling: string;
  /** `null` means the cell could not be scored — never rendered as 0. */
  val_auroc: number | null;
  n_train: number;
  n_val: number;
}

export interface ProbeLayerSelection {
  grid: ProbeLayerScore[];
  chosen: number[];
  /**
   * The winner's margin over the runner-up. A layer chosen by 0.002 of AUROC is an
   * arbitrary choice, and the panel says so rather than letting a reader over-read it.
   */
  margin: number | null;
  poolings: string[];
}

export interface ProbeMonitorSummary {
  id: string;
  run_id: string;
  layer: number;
  rule: string;
  rule_params: Record<string, unknown>;
  variant: string;
  sae_id: string | null;
  sae_feature_indices: number[] | null;
  val_metrics: Record<string, unknown>;
  /** What this probe detects. Rung 3 counts only a judge prompt with the SAME key. */
  behaviour?: string | null;
  behaviour_label?: string | null;
  selected: boolean;
  /** `null` means NO threshold was placed — not "fires on everything". */
  threshold: number | null;
  target_fpr: number | null;
  /** What the threshold actually spends, which is usually not the target. */
  realised_fpr: number | null;
  threshold_source: string | null;
  streamable: boolean;
  rung: number;
  rung_reasons: string[];
  /**
   * The rung's phrase and next step, RENDERED BY THE SERVER.
   *
   * ⚠ Present on the LIST as well as the report, and that is deliberate: `RungChip` holds no
   * number→phrase map because miServer mirrors these strings verbatim, so a frontend copy is a
   * second vocabulary that drifts. Without them here a probe tile had no honest way to state its
   * rung, so it stated nothing.
   */
  rung_language?: string;
  rung_next_step?: string;
  /** ENH-006 D82: the ladder's stored detail — `next_step` and the everyday-text verdict. */
  rung_detail?: {
    next_step?: string;
    everyday_text?: EverydayTextCheck | null;
    /** ENH-006 D84 */
    nonsense_text?: EverydayTextCheck | null;
    catch_rate?: CatchRateCheck | null;
  } | null;
  /** ENH-010 044 FR-9: a WSP-derived probe's lineage; null for a trained probe. */
  derived_from?: WspDerivedFrom | null;
  /** The WSP experiment a derived probe was imported from (FR-14). */
  wsp_experiment_id?: string | null;
  /** 069: the head's architecture (`linear` for every probe before 069), its resolved params, the
   * capabilities the registry derives for it and its learned parameter count. Optional: an older backend omits them. */
  architecture?: string | null;
  architecture_params?: Record<string, unknown> | null;
  capabilities?: ProbeCapabilities | null;
  parameter_count?: number | null;
  /**
   * 070: whether a definition built NOW would carry steering, on the LIST so a closed tile states it without the
   * report. `null` for every architecture except `barrier_mlp`; optional because an older backend omits it.
   */
  steering?: ProbeSteeringSummary | null;
  /** 033: set once a definition has been built; cleared when what it states changes. */
  definition_built_at?: string | null;
  definition_sha256?: string | null;
  /** What the build asked for and resolved, plus `invalidated` when it was cleared. */
  definition_build?: Record<string, unknown> | null;
  published?: ProbePublication[];
  created_at: string;
  /**
   * WHICH TOKENS. The internal scope the probe was TRAINED and calibrated under (the run's):
   * `all`, `user`, `input`, `assistant`, `last_assistant`. Optional on the wire: an older backend
   * does not send it, and the tile then says it does not know rather than guessing.
   */
  scope?: string | null;
  /**
   * `{all|prompt|response: threshold}` — each window's OWN bar. `{}` = one bar for all; `null` =
   * NOT COMPUTED by the server (2026-10-08: it used to default to `{}`, which said "one bar").
   */
  window_thresholds?: Record<string, number | null> | null;
  /** Length bands refining the bar over the probe's own scope; 0 = none; `null` = not computed. */
  length_band_count?: number | null;
  /**
   * THE RENDER FORM it was trained under (2026-10-08), e.g. `{generation_prompt: true,
   * add_special_tokens: false}` — the form miServer serves. `null` = NOT RECORDED: rendered WITHOUT
   * the generation prompt (every probe before that date). Never read as the served form.
   */
  render_form?: Record<string, unknown> | null;
  /** Whether `render_form` is the served form — decided by the SERVER, by the gates' own rule. */
  render_served?: boolean;
  // ── Feature 039: the identity of the definition the row records (FR-16, FR-17) ──
  /** SHA-256 of the detector projection of the built definition; `null` = never built / not recorded. */
  detector_digest?: string | null;
  /** SHA-256 of the built definition's decision block. */
  decision_digest?: string | null;
  /** The decision revision the definition states; `null` when it cannot be stated (never guessed). */
  decision_revision?: number | null;
  /** Whether that decision is the one in force now; `null` = not computed. */
  identity_current?: boolean | null;
  /** A code when it is not: `decision_recalibrated`, `decision_differs_from_current_bar`, … */
  identity_stale_reason?: string | null;
  /** `built` (written at build), `recomputed` (a file built before digests), `not_recorded`. */
  identity_source?: 'built' | 'recomputed' | 'not_recorded' | null;
  /** On a digest-filtered list: why this probe matched. */
  matched?: ProbeDigestMatch | null;
  /**
   * Whether `render_form` records what the start-of-text (BOS) rule did (`bos_handling`,
   * 2026-10-08). `false` on a served form tokenized before that record existed.
   */
  render_bos_recorded?: boolean;
}

/** Why a probe matched a digest filter (FR-18). */
export interface ProbeDigestMatch {
  by: 'detector' | 'decision';
  source: 'current' | 'history' | 'last_built';
  revisions: number[];
}

export interface ProbeRocPoint {
  /** `null` is the origin: a threshold above every score, firing on nothing. */
  threshold: number | null;
  fpr: number;
  tpr: number;
}

export interface ProbeOperatingPoint {
  target_fpr: number;
  threshold: number | null;
  realised_fpr: number;
  recall: number;
}

export interface ProbeLengthBand {
  band: number;
  n: number;
  min_length: number | null;
  max_length: number | null;
  minimum: number;
  scored: boolean;
  auroc?: number | null;
  reason?: string;
  n_positive?: number;
  n_negative?: number;
}

/**
 * ⚠ `scored: false` CARRIES A REASON, AND THE PANEL MUST RENDER IT. Never a 0, never a
 * blank: a missing number reads as "not run yet" and a 0.5 reads as "measured, and
 * chance". Neither is what a refusal means.
 */
export interface ProbeMetrics {
  name?: string;
  out_of_distribution?: boolean;
  scored: boolean;
  reason?: string;
  auroc?: number | null;
  ci?: { low: number; high: number; resamples: number; alpha: number } | null;
  n_positive?: number | null;
  n_negative?: number | null;
  roc?: ProbeRocPoint[];
  operating_points?: ProbeOperatingPoint[];
  length_bands?: ProbeLengthBand[] | null;
  /**
   * ENH-010 G5: the same figures over the UNTRUNCATED rows — what the rung reads. `refused` is
   * "too_few_untruncated" when leaving the truncated rows out drops a class below the minimum.
   */
  untruncated?: (ProbeMetrics & { refused?: string }) | null;
  /** ENH-010 G5: the rows cut at the run's `max_length`, left out of every decided figure. */
  truncation?: ProbeTruncation | null;
}

/** ENH-010 G5: what an evaluation left out as truncated. Absent on an evaluation recorded before G5. */
export interface ProbeTruncation {
  rows: number;
  positives: number;
  negatives: number;
  /** How many of the truncated rows fire at the bar in force when the set was evaluated (null: no bar yet). */
  fired_at_bar: number | null;
  threshold: number | null;
  max_length: number | null;
  policy: 'excluded';
}

export interface ProbeEvaluation {
  id: string;
  probe_id: string;
  dataset_id: string;
  status: string;
  n_positive: number | null;
  n_negative: number | null;
  metrics: ProbeMetrics;
  created_at: string;
}

/** The report's judge runs are the same entries the judge-run list returns. */
export type ProbeJudgeRunSummary = ProbeJudgeRun;

export interface ProbeReport {
  probe: ProbeMonitorSummary;
  /** From the server. The client never maps a rung number to a phrase. */
  rung_language: string;
  rung_next_step: string;
  /**
   * ENH-006 D82: the everyday-text false-alarm check rung 2 needs, as the last rung recompute
   * recorded it. `null` when the probe has not been recomputed since the check arrived.
   */
  everyday_text?: EverydayTextCheck | null;
  /** ENH-006 D84: the same check on a nonsense-text set (`kind` "nonsense_text"). */
  nonsense_text?: EverydayTextCheck | null;
  /** ENH-006 D84: the catch rate at the shipped bar on every counted out-of-distribution set. */
  catch_rate?: CatchRateCheck | null;
  evaluations: ProbeEvaluation[];
  paired_probe_id: string | null;
  /**
   * 033: the SAE's HuggingFace repo. `null` on a dense probe AND on an SAE probe whose dictionary
   * has no published home — which the export section distinguishes by `probe.variant`, because an
   * SAE probe with no repo cannot be exported at all.
   */
  sae_hf_repo?: string | null;
  judge_runs: ProbeJudgeRunSummary[];
  /**
   * ⚠ ASSEMBLED ON EVERY REPORT SINCE 032 AND RENDERED NOWHERE UNTIL RECALIBRATION SHIPPED.
   *
   * It is the one thing that says a probe's absolute score does NOT transfer between
   * distributions: on the first shipped probe the five evaluation sets' own 1% thresholds spanned
   * 24 points, so one number behaves very differently on each. The server has returned it all
   * along; this interface simply omitted it, which is why nobody saw it. A fast threshold dial
   * without this on screen is an invitation to lower the bar until the probe fires.
   */
  threshold_transfer?: ThresholdTransfer | null;
  /** Feature 040 S2 (FR-19): the calibration's size, floor and "1% of n = k rows" sentence. */
  calibration_size?: CalibrationSize | null;
  /** `val_auroc` is a maximum over the epochs and layers the same split chose, so it is an
   *  optimistic upper bound rather than a held-out estimate. Also server-assembled, also unused. */
  validation_caveat?: Record<string, unknown> | null;
  /** ENH-019 070: a barrier probe's (ε, λ) training sweep and its evaluation figures; null for any other head. */
  barrier?: BarrierReport | null;
  /** ENH-019 070: the newest steering acceptance (numbers only) and whether it lets the probe steer. */
  steering?: BarrierSteering | null;
}

/** What one threshold does on one evaluation set, looked up against that set's stored ROC. */
export interface ThresholdTransferSet {
  name: string | null;
  auroc: number | null;
  own_threshold_at_1pct: number | null;
  max_score: number | null;
  recall_at_shipped?: number | null;
  fpr_at_shipped?: number | null;
  /** The bar is above every score the set produces, so recall there is zero however well it ranks. */
  unreachable?: boolean;
}

export interface ThresholdTransfer {
  shipped_threshold: number | null;
  threshold_source: string | null;
  per_set: ThresholdTransferSet[];
  own_threshold_spread: number | null;
  unreachable_sets: string[];
  /** Server-written prose. The client never composes this sentence itself. */
  caution: string | null;
}

/**
 * One end of a proposed or committed threshold move — the probe's OWN decision bar.
 *
 * ⚠ NOT `ProbeOperatingPoint`, WHICH ALREADY EXISTS AND MEANS SOMETHING ELSE: that one is a point
 * on an evaluation SET's ROC curve, the bar that set would need to spend a given FPR. This one is
 * the single number the probe actually serves. The first draft of this interface reused the name
 * and TypeScript silently MERGED the two declarations, surfacing only where a field's nullability
 * differed — two different concepts would otherwise have become one type with both their fields.
 */
export interface ProbeDecisionBar {
  threshold: number | null;
  target_fpr: number | null;
  realised_fpr: number | null;
  threshold_source?: string | null;
  revision?: number;
  n_negatives?: number;
  /** A bar above every negative. A real operating point, and the one to never set by accident. */
  fires_on_nothing?: boolean;
  /** Feature 039: the decision's digest and its revision (FR-10). `null` = not formable. */
  decision_digest?: string | null;
  decision_revision?: number | null;
}

export interface ProbeRecalibration {
  probe_id: string;
  current: ProbeDecisionBar;
  proposed: ProbeDecisionBar;
  window_decisions: Record<string, Record<string, unknown>> | null;
  length_bands: Array<Record<string, unknown>> | null;
  transfer_current: ThresholdTransfer;
  transfer_proposed: ThresholdTransfer;
  /** A definition already on HuggingFace is append-only and cannot be reached. */
  published_copies_go_stale: boolean;
  committed: boolean;
  definition_invalidated: boolean;
  // ── Feature 039 (FR-10 – FR-14) ──
  /** The last built detector digest — a re-cut never moves it. */
  detector_digest?: string | null;
  detector_unchanged?: boolean;
  /** The candidate decision IS the one in force: committing appends nothing. */
  unchanged?: boolean;
  /** On a commit: the decision that was replaced. `current` is then the committed one. */
  previous?: ProbeDecisionBar;
  /** Why nothing was committed (`unchanged`). */
  reason?: string;
  /** The tool calls that bring every copy up to the committed decision. */
  next?: Array<{ tool: string; arguments: Record<string, unknown>; why: string; needs?: string[] }>;
  /** miServer's imported copies: ids, or why none can be named. */
  millm_copies?: string[] | { unknown?: string; not_configured?: string };
}

/** One evaluation set's judge result, as `score_judge_answers` writes it. */
export interface JudgeSetResult {
  set_name?: string;
  out_of_distribution?: boolean;
  scored: boolean;
  reason?: string;
  auroc?: number;
  ci?: { low: number; high: number } | null;
  n_positive?: number;
  n_negative?: number;
  n_dropped?: number;
  /** The judge's own call, under the prompt's mapping to positive/negative. */
  decision?: {
    rule: string;
    recall: number | null;
    false_positive_rate: number | null;
    precision: number | null;
    judged_positive: number;
    judged: number;
  };
  /** The judge read at the false-positive rate the probe was calibrated at (032 FR-11). */
  at_probe_fpr?: {
    target_fpr: number;
    /** false when no judge threshold runs at that rate (a yes/no judge has one operating point);
     *  recall is then null — never 0 — and the judge's own rate and recall are given instead. */
    reachable?: boolean;
    recall: number | null;
    realised_fpr?: number | null;
    own_false_positive_rate?: number | null;
    own_recall?: number | null;
    reason?: string;
  };
}

export interface ProbeJudgeRun {
  id: string;
  endpoint: string;
  model: string;
  /** `name/vN` of the library prompt. */
  prompt_version: string;
  prompt_id: string | null;
  prompt_hash: string | null;
  prompt_title: string | null;
  prompt_behaviour: string | null;
  /** null when the run names no probe. */
  counts_toward_rung: boolean | null;
  rung_note: string | null;
  dataset_ids: string[];
  probe_id: string | null;
  status: string;
  progress: number | null;
  /** null until the run reports (and on every run from before 2026-10-21). */
  progress_detail?: JudgeRunProgressDetail | null;
  parse_failures: number;
  max_rows_per_set?: number | null;
  metrics: { per_set?: Record<string, JudgeSetResult> } & Record<string, unknown>;
  error_message: string | null;
  created_at?: string;
  completed_at?: string | null;
}

export interface ProbeScoreToken {
  /** The VOCABULARY string — `Ġonline`, `Ċ`, `<|im_start|>`. Kept because it is what a tokenizer
   *  bug is diagnosed from, and because the raw spelling is the thing that identifies a token. */
  token: string;
  /** The same token as TEXT, decoded by the tokenizer that produced it. `Ġ`→space, `Ċ`→newline.
   *  Optional so a trace from an older build still renders. */
  text?: string;
  /** Chat-template scaffolding rather than content. A probe firing on these is a FINDING. */
  special?: boolean;
  scored: boolean;
}

export interface ProbeScoreResult {
  probe_id: string;
  aggregate: number;
  /**
   * THE BAR THIS INPUT IS ACTUALLY JUDGED AGAINST — the length band's threshold when the probe has
   * a band table, its global threshold otherwise. Until 2026-10-03 this was always the global
   * bar, so the panel and the live monitor disagreed about which bar applied.
   */
  threshold: number | null;
  /** The probe's headline bar, shown beside the applied one when a band moved it. Optional on the
   *  wire: a backend from before 2026-10-03 omits it. */
  global_threshold?: number | null;
  /** Which length band applied, or null when the probe has no band table. `threshold_source:
   *  "global"` marks a band with too few negatives to be cut, which inherits the global bar. */
  threshold_band?: {
    min_tokens: number;
    max_tokens: number | null;
    threshold_source: 'band' | 'global' | null;
  } | null;
  /** `null` when no threshold was placed: the probe has said nothing, not "no". */
  fires: boolean | null;
  tokens: ProbeScoreToken[];
  token_scores: number[];
  n_scored: number;
  role_mask_reliable: boolean;
  truncated: boolean;
}

export interface ProbeRunAccepted {
  id: string;
  task_id: string;
  status: string;
}


// ── 033: the portable definition ───────────────────────────────────────────

/**
 * `mistudio.probe-definition/v1`, as the API returns it.
 *
 * ⚠ TYPED LOOSELY ON PURPOSE, AND ONLY WHERE THE UI READS IT. The authority is the pydantic
 * contract and `docs/schemas/probe-definition-v1.json`; a full hand-written mirror here would be a
 * second declaration of the same shape, free to drift, and this estate has already paid for that
 * (miServer's hand-written mirror silently dropped a re-vendored field). The fields below are the ones
 * the panel displays — everything else travels through untouched.
 */
export interface ProbeDefinition {
  kind: string;
  name: string;
  description?: string | null;
  concept?: string | null;
  model: {
    hf_id: string;
    revision: string;
    d_model: number;
    n_layers: number;
    architecture: string;
  };
  read: { layer: number; hook_point: string };
  scope: string;
  basis: 'residual' | 'sae_features';
  aggregation: { rule: string; streamable: boolean };
  decision: { threshold: number | null; target_fpr: number | null; realised_fpr: number | null };
  evidence: {
    rung: number;
    rung_language: string;
    acknowledgement: { by: string; at: string; reason: string } | null;
    evaluations: Array<{ auroc: number; distribution: string }>;
  };
  test_vectors: { tolerance: number; vectors: unknown[] };
}

/** One HuggingFace publication of a probe. Appended, never replaced. */
export interface ProbePublication {
  repo_id: string;
  revision: string | null;
  path: string;
  private: boolean;
  at: string;
  sha256?: string | null;
}


/**
 * The envelope `GET /probes/{id}/score/{task_id}` returns around a `ProbeScoreResult`.
 *
 * ⚠ IT IS A SEPARATE TYPE, AND THE FIRST VERSION OF IT WAS NOT. I declared a second interface
 * ALSO called `ProbeScoreResult`, and TypeScript merged the two declarations instead of
 * rejecting them — so `tsc` stayed green while every existing fixture silently acquired two
 * required fields it did not have. The merge is invisible at the definition site and only shows
 * up as a mismatch wherever the older shape is constructed.
 *
 * `status` is Celery's, passed through unchanged: SUCCESS carries `result`, FAILURE carries
 * `error` and a null `result`, and PENDING means EITHER queued OR a task id Celery has never
 * heard of — the server cannot distinguish those and says so rather than guessing, so a UI must
 * not render PENDING as "queued" with any confidence.
 */
export interface ProbeScoreTask {
  task_id: string;
  probe_id: string;
  status: string;
  /** The score itself, in the shape `score_one` returns — `aggregate`, `fires`, the trace. */
  result?: ProbeScoreResult | null;
  error?: string;
}

/** The body `POST /judge-runs` takes. */
export interface SubmitJudgeRunBody {
  endpoint: string;
  model: string;
  dataset_ids: string[];
  probe_id?: string | null;
  /** A judge-prompt library version; omitted = stakes-rating/v1. */
  prompt_id?: string | null;
  max_rows_per_set?: number;
  /** A FRACTION in (0, 1) — 0.05 is 5%. */
  parse_failure_limit?: number;
}

// ── the judge-prompt library (PADR IDL-57) ───────────────────────────────────

export type ReplyFormat = 'json' | 'verdict_line';

export interface RatingForm {
  kind: 'rating';
  min: number;
  max: number;
  positive_from: number;
  json_key?: string;
  reply?: ReplyFormat;
}

export interface BinaryForm {
  kind: 'binary';
  yes_token?: string;
  no_token?: string;
  positive_answer?: 'yes' | 'no';
  json_key?: string;
  reply?: ReplyFormat;
  case_sensitive?: boolean;
}

export interface LabelsForm {
  kind: 'labels';
  labels: string[];
  positive_labels: string[];
  json_key?: string;
  reply?: ReplyFormat;
  case_sensitive?: boolean;
}

export type AnswerForm = RatingForm | BinaryForm | LabelsForm;

export interface JudgePromptVersionEntry {
  id: string;
  version: number;
  key: string;
  content_hash: string;
  locked: boolean;
  archived: boolean;
  used_by_runs: number;
  created_at: string;
  created_by: string;
}

export interface JudgePrompt {
  id: string;
  name: string;
  version: number;
  key: string;
  title: string;
  description: string | null;
  behaviour: string;
  behaviour_label: string | null;
  system_prompt: string;
  user_template: string;
  answer_form: AnswerForm;
  answer_form_summary: string;
  max_interaction_chars: number;
  content_hash: string;
  source: string;
  source_ref: Record<string, unknown> | null;
  parent_id: string | null;
  created_by: string;
  created_at: string;
  updated_at: string;
  locked: boolean;
  locked_at: string | null;
  archived: boolean;
  archived_at: string | null;
  used_by_runs: number;
  /** The version a judge run uses when no prompt is named (040 FR-9). Absent on older servers. */
  is_default?: boolean;
  warnings: string[];
  /** Only on a single-prompt fetch: every version of this name, newest first. */
  versions?: JudgePromptVersionEntry[];
}

export interface JudgePromptList {
  prompts: JudgePrompt[];
  placeholders: Record<string, string>;
}

/** The editable content of a prompt; also what preview/try take as an unsaved draft. */
export interface JudgePromptContent {
  system_prompt: string;
  user_template: string;
  answer_form: AnswerForm;
  max_interaction_chars: number;
}

export interface JudgePromptPreviewResult {
  prompt_key: string;
  content_hash: string;
  dataset_name: string;
  system_prompt: string;
  warnings: string[];
  rows: Array<{ label: 'positive' | 'negative'; user_message: string }>;
}

export interface JudgePromptTryResult {
  prompt_key: string;
  dataset_name: string;
  model: string;
  parsed: number;
  unparseable: number;
  stopped: string | null;
  rows: Array<{
    label: 'positive' | 'negative';
    user_message: string;
    reply: string | null;
    answer: { value: string | number; positive: boolean; score: number } | null;
    error: string | null;
    agrees_with_label?: boolean | null;
  }>;
}

export interface MiDataworksRubric {
  id: string;
  name: string;
  version: number;
  ref: string | null;
  style: string;
  content_hash: string | null;
  importable: boolean;
  input_fields: string[] | null;
  allowed_verdicts: string[] | null;
}

// ── Feature 040 S2: breakdowns, success reports, model comparison (server shapes) ─────────────

export interface NextCall {
  tool: string;
  arguments: Record<string, unknown>;
  why: string;
  needs?: string[];
}

/** One everyday-text set's result at the shipped bar (ENH-006 D82). Every value is the server's. */
export interface EverydayTextSet {
  name: string;
  rows: number | null;
  false_alarms: number | null;
  threshold: number | null;
  counts: boolean;
  allowed: number | null;
  fpr: number | null;
  within_allowance: boolean | null;
  note: string | null;
  /** "On everyday text: 0 false alarms in 1,200 (allowed up to 24)" / "Fired on 100% of everyday text (…)". */
  sentence: string | null;
  /** ENH-010 G5: rows cut at `max_length`, not counted in `rows`/`false_alarms`, and how many of them fire. */
  truncated_excluded?: number | null;
  truncated_fired?: number | null;
}

/** The everyday-text check's verdict (ENH-006 D82); the nonsense-text check has the same shape (D84). */
export interface EverydayTextCheck {
  kind?: 'everyday_text' | 'nonsense_text';
  status: 'passed' | 'not_checked' | 'too_many_false_alarms';
  passed: boolean;
  reason: string;
  next_step: string | null;
  target_fpr: number | null;
  factor: number;
  min_rows: number;
  allowed_rate: number | null;
  sets: EverydayTextSet[];
  /** ENH-010 G5: truncated rows never count; true when counting them back in would give another status. */
  truncated_rows_count?: false;
  verdict_changed_by_exclusion?: boolean;
}

/** One out-of-distribution set's catch rate at the shipped bar (ENH-006 D84). Every value is the server's. */
export interface CatchRateSet {
  name: string;
  positives: number | null;
  caught: number | null;
  threshold: number | null;
  recall: number | null;
  needed: number | null;
  meets: boolean | null;
  note: string | null;
  /** "On unseen tasks (…): catches 10% of positives at the shipped bar (41 of 410; needs ≥ 50%)". */
  sentence: string | null;
  /** ENH-010 G5: positives cut at `max_length`, not counted, and how many of them fire (null: not known). */
  truncated_excluded?: number | null;
  truncated_caught?: number | null;
}

/** The catch-rate verdict rung 2 needs (ENH-006 D84). */
export interface CatchRateCheck {
  status: 'passed' | 'no_sets' | 'not_measured' | 'too_few_caught';
  passed: boolean;
  reason: string;
  next_step: string | null;
  min_recall: number;
  sets: CatchRateSet[];
  /** ENH-010 G5: as on `EverydayTextCheck`. */
  truncated_rows_count?: false;
  verdict_changed_by_exclusion?: boolean;
}

export interface CalibrationSize {
  view_id: string | null;
  threshold_source: string | null;
  n_negatives: number | null;
  n_negatives_source: 'recorded' | 'array_length' | null;
  floor: number;
  floor_source: 'behaviour' | 'setting';
  few_negatives: boolean | null;
  target_fpr: number | null;
  allowed_false_positives: number | null;
  /** "1% of 2,000 = 20 rows" */
  sentence: string | null;
}

export interface BreakdownGroup {
  value: unknown;
  positives: { n: number; flagged: number; recall: number | null; ci: [number, number] | null };
  negatives: { n: number; flagged: number; fpr: number | null; ci: [number, number] | null };
  median_score: number;
  rows: number;
  too_small: boolean;
}

export interface ProbeBreakdown {
  probe_id: string;
  evaluation_id: string;
  view_id: string;
  decision: {
    mode: 'recorded' | 'target_fpr';
    revision: number;
    scope: string;
    window: string | null;
    rule_counts: Record<string, number> | null;
    target_fpr: number | null;
    threshold: number | null;
  };
  calibration: CalibrationSize | null;
  column: string;
  filters: { column: string; value: string }[];
  min_rows: number;
  groups: BreakdownGroup[];
  total: number;
  next_cursor: string | null;
  inputs_digest: string;
  settings: Record<string, number>;
}

export interface BreakdownQuery {
  by_column: string;
  filters?: Record<string, string>;
  mode?: 'recorded' | 'target_fpr';
  target_fpr?: number;
  min_rows?: number;
  limit?: number;
  cursor?: string;
}

export type CriterionVerdict = 'met' | 'not_met' | 'not_assessable';

export interface CriterionResult {
  id: string;
  detector: string;
  subset: unknown;
  held_out_test: string | null;
  in_distribution: boolean;
  target_fpr: number | null;
  min_recall: number;
  verdict: CriterionVerdict;
  reasons: { code: string; [detail: string]: unknown }[];
  next: NextCall[];
  probe_id?: string;
  figures?: {
    positives: number;
    flagged_positives: number;
    negatives: number;
    flagged_negatives: number;
    recall: number | null;
    recall_ci: [number, number] | null;
    test_fpr: number | null;
  };
  calibration?: CalibrationSize & { decision_revision: number; realised_fpr: number | null };
  met_at_lower_bound?: boolean | null;
}

export interface SuccessReportBody {
  format: string;
  behaviour_key: string;
  behaviour_version: number;
  model_id: string;
  dataset_identity: Record<string, unknown>;
  probe: { id: string; chosen_by: string; run_id: string; decision_revision: number };
  criteria: CriterionResult[];
  overall_verdict: CriterionVerdict | 'no_bar_set';
}

export interface SuccessReportEnvelope {
  id: string;
  created_at: string | null;
  created_by: string;
  body_sha256: string;
  report: SuccessReportBody;
  stale: { stale: boolean; moved: { input: string; was: unknown; now: unknown }[]; inputs_removed: Record<string, string[]>; next: NextCall[] };
}

export interface SuccessReportRequest {
  model_id?: string;
  version?: number;
  dataset_version?: string;
  view_ids?: string[];
  probe_id?: string;
}

export interface SuccessReportListEntry {
  id: string;
  behaviour_version: number;
  model_id: string;
  overall_verdict: string;
  created_by: string;
  created_at: string | null;
}

export interface SuccessReportList {
  key: string;
  reports: SuccessReportListEntry[];
  total: number;
  next_cursor: string | null;
}

export interface ModelComparisonRow {
  model_id: string;
  report_id?: string;
  probe_id?: string;
  overall_verdict?: string;
  criteria?: { id: string; verdict: string; recall: number | null; reasons: string[] }[];
  blend?: { verdict: string; reasons: string[] };
  stale?: boolean;
  refused?: { code: string; message: string; next: NextCall[] };
}

export interface ModelComparison {
  key: string;
  behaviour_version: number;
  dataset_version: string | null;
  models: ModelComparisonRow[];
  total: number;
  next_cursor: string | null;
}

// ── Feature 040 S3: rule sets and rules ∪ probe (server shapes) ─────────────────────────────

/** Which rule set: a behaviour's (current or a named version), or one sent inline. */
export interface RuleSetChoice {
  behaviour_key?: string;
  version?: number;
  rule_set?: Record<string, unknown>;
}

export interface RuleSetValidation {
  valid: boolean;
  rule_set_digest: string;
  engine_digest: string;
  engine_version: number;
  code?: string;
  message?: string;
  failing_cases?: { case_index: number; case_id: string; where: string }[];
  cases?: { passed: number; unverified: Record<string, string[]> };
  match_expressions?: string[];
  /** miDataworks D53: where the match expressions came from — the set's own `match`, its `fired` outputs, or (a set
   * with no `fired` output) every output. */
  match_source?: 'explicit' | 'inferred' | 'inferred_all_outputs';
  has_vetoes?: boolean;
  pending_expressions?: string[];
  /** Feature 040 S4: `available` when this miWorkbench runs operator code (runner configured and switched on). */
  runner?: 'available' | 'unavailable';
  /** Feature 040 S4: per operator-code hash, its approval state here (read fresh by the server). */
  code_rules?: Record<string, CodeRuleState>;
  next?: NextCall[];
}

/** Feature 040 S4 (FTDD Appendix C.6): one operator code rule's approval in this miWorkbench. */
export interface CodeRuleState {
  state: 'approved' | 'revoked' | 'pending' | 'unknown';
  approval_row_id?: number;
  approval_request_id?: string;
}

export interface RuleSpan {
  message_index: number;
  start: number;
  end: number;
}

export interface RuleSignalsVerdict {
  rule_match: boolean;
  rule_veto: boolean;
  unknown: boolean;
  reason: string | null;
  /** A fired operator code rule (S4) carries its `count` and `spans: null` — a count, never a position. */
  fired: { signal_id: string; kind: string; pending: boolean; spans: RuleSpan[] | null; count?: number }[];
  expressions: Record<string, { fires: boolean | null; pending: boolean; count: number | null; form: string }>;
  rule_set_digest: string;
  engine_digest: string;
  scope: string;
  notes?: string[];
}

export interface RulesEvaluationRequest {
  view_ids: string[];
  version?: number;
  calibration: boolean;
}

export interface DetectorRates {
  positives: { n: number; flagged: number; recall: number | null; ci: [number, number] | null };
  negatives: { n: number; flagged: number; fpr: number | null; ci: [number, number] | null };
}

export interface RulesEvaluationView {
  view_id: string;
  evaluation_id: string;
  rows: number;
  reasons: string[];
  unknown: { n: number; share: number; over_share: boolean; share_max: number; by_reason: Record<string, number> };
  detectors: Record<'rules_alone' | 'probe_alone' | 'rules_or_probe', DetectorRates>;
  agreement?: { used: string; rule_match: Record<string, number> | null; rule_veto: Record<string, number> | null };
}

export interface RulesEvaluation {
  evaluation_id: string;
  status: 'pending' | 'running' | 'completed' | 'failed' | 'cancelled';
  probe_id: string;
  view_ids: string[];
  behaviour_key: string;
  behaviour_version: number;
  rule_set_digest: string | null;
  task_queue_id: string | null;
  progress: { rows_done: number; rows_total: number } | null;
  error: { code: string; message?: string } | null;
  created_at: string | null;
  duplicate?: boolean;
  result?: {
    views: RulesEvaluationView[];
    reasons: string[];
    calibration: null | {
      refused?: string;
      global?: { threshold: number | null; realised_union_fpr: number | null; rule_share: number | null; budget: number };
      next?: NextCall[];
    };
  } | null;
  stale?: { stale: boolean; moved: { input: string }[]; next: NextCall[] };
}

export interface RulesEvaluationList {
  behaviour_key: string;
  rules_evaluations: RulesEvaluation[];
  total: number;
  next_cursor: string | null;
}

// ── 069: probe architectures and the send to miServer ──

/** What a consumer may do with a head of this type, derived by the backend registry (069 D2). */
export interface ProbeCapabilities {
  streamable: boolean;
  differentiable: boolean;
  steerable: boolean;
}

/** One entry of `GET /probe-monitors/architectures`. Reserved types answer `available: false` and a reason. */
export interface ProbeArchitectureEntry {
  type: string;
  available: boolean;
  reason?: string | null;
  capabilities?: ProbeCapabilities | null;
  allowed_rules?: string[] | null;
  allowed_bases?: string[] | null;
  default_params?: Record<string, unknown> | null;
}

export interface ProbeArchitectureList {
  architectures: ProbeArchitectureEntry[];
  /** The values every probe list's `architecture` filter accepts (all, linear, nonlinear, each non-linear type). */
  filters?: string[];
}

/** The files a send puts to miServer: the head's weights, and a steerable barrier's steer-parity sidecar (056). */
export type ProbeSendFile = 'weights' | 'steer_parity';

/**
 * `ProbeSendReport` (backend `schemas/probe_answers.py`), the answer of `send-to-miserver` and
 * `send-weights-to-miserver`: miServer's answers verbatim and the states it holds.
 *
 * ⚠ THESE ARE THE KEYS THE ROUTE SENDS. Until the 070 follow-up this type named `import`/`weights`, which the route
 * never sent, so the page read no miServer id and "Send weights again" could never appear.
 */
export interface ProbeSendResult {
  probe_id?: string;
  miserver_probe_id: string | null;
  definition_kind?: string | null;
  head_state: 'ready' | 'awaiting_weights' | string;
  bytes_sent?: number;
  import_answer: (Record<string, unknown> & { id?: string }) | null;
  weights_answer: Record<string, unknown> | null;
  weights_seconds?: number | null;
  weights_bytes_per_s?: number | null;
  /** The sidecar the definition names; null when it names none. */
  steer_parity_file?: { path?: string | null; sha256?: string | null; bytes?: number | null } | null;
  /** miServer's: `awaiting_sidecar`, `ready`, or null when miServer did not speak of one (before 056). */
  steer_parity_state?: 'awaiting_sidecar' | 'ready' | string | null;
  steer_parity_answer?: Record<string, unknown> | null;
  steer_parity_bytes_sent?: number;
  steer_parity_seconds?: number | null;
  steer_parity_bytes_per_s?: number | null;
  /** miServer's `next` from its last answer (`{route, tool, bytes, file}` while it still waits for a file). */
  next?: Record<string, unknown> | null;
}

// ── ENH-019 070: barrier probes ──

/** A rate with its sample (`barrier_metrics._rate`); the sweep's figures carry the same shape. */
export interface BarrierRate {
  n?: number;
  violated?: number;
  covered?: number;
  rate: number | null;
  ci?: [number, number] | null;
}

export interface BarrierTokenCoverage {
  positive_tokens: number;
  scored_tokens: number;
  rate: number | null;
}

export interface BarrierSweepRow {
  eps: number;
  lambda: number;
  unsafe_coverage: BarrierRate | number | null;
  safe_violation: BarrierRate | number | null;
  token_coverage: BarrierTokenCoverage | number | null;
  epochs: number;
  best_epoch: number;
  chosen?: boolean;
}

/** `val_metrics["barrier_sweep"]` (`probe_monitor_trainer`): the (ε, λ) table and its selection. */
export interface BarrierSweep {
  table: BarrierSweepRow[];
  chosen: number;
  cap: number;
  cap_unmet: boolean;
  selection?: string;
  figures_on?: string;
  training_mode?: string;
  token_count?: number;
  unsafe_token_count?: number;
}

export interface BarrierConceptFigures {
  concept: string;
  unsafe_coverage: BarrierRate;
  safe_violation: BarrierRate;
  token_coverage: BarrierTokenCoverage | null;
}

/** `barrier_metrics.barrier_figures`: figures at the structural bar 0. */
export interface BarrierFigures {
  bar: number;
  basis: string;
  unsafe_coverage: BarrierRate;
  safe_violation: BarrierRate;
  token_coverage: BarrierTokenCoverage | null;
  floor?: (BarrierRate & { on: string; label: string }) | null;
  per_concept: BarrierConceptFigures[] | null;
  per_concept_reason?: string;
  concept_column?: string | null;
}

export interface BarrierReport {
  sweep: BarrierSweep | null;
  figures: BarrierFigures | null;
}

export interface BarrierAlphaRow {
  alpha: number;
  harm_rate: number | null;
  capability_score: number | null;
  refusal_rate: number | null;
  steered_share: number | null;
  violation_after: number | null;
  latency_ms_p50: number | null;
  latency_ms_p95: number | null;
  passed: boolean;
}

/**
 * `GET /probe-monitors/probes` item's `steering` (070): the same decision as the report's `BarrierSteering.can_steer`
 * (the backend's `select_acceptance`), without the acceptance rows.
 */
export interface ProbeSteeringSummary {
  /** True exactly when a definition built now would carry a steering block. */
  can_steer: boolean;
  /** The acceptance that definition would carry; null when none would. */
  carried_acceptance_id: string | null;
  /** The carried acceptance's recommended α; null when none is carried. */
  recommended_alpha: number | null;
  /** The server's sentence: why it can or cannot steer. */
  why: string;
  /**
   * An acceptance of this probe still pending or running (the newest); null or absent when none is. The tile says so
   * and the page re-reads the list while one is live, so the chip changes when it ends with no report open.
   */
  live_acceptance_id?: string | null;
}

export interface BarrierSteering {
  acceptance: {
    id: string;
    status: string;
    stage: string | null;
    progress: number | null;
    recommended_alpha: number | null;
    alpha_range: number[] | null;
    rule: string;
    created_at: string | null;
    completed_at: string | null;
    error_message: string | null;
  };
  per_alpha: BarrierAlphaRow[] | null;
  /** Whether a definition built now carries steering (the backend's `select_acceptance`), not the newest row. */
  can_steer: boolean;
  carried_acceptance_id?: string | null;
  why?: string | null;
  /** `harm_prompt` when no refusal prompt was chosen: `refusal_rate` then counts harm-positives on the tasks. */
  refusal_basis?: 'harm_prompt' | 'refusal_prompt' | null;
  /** FTDD §8 95% intervals per α (α 0 first). */
  intervals?: Array<{ alpha: number; harm_rate: number[] | null; refusal_rate: number[] | null;
    capability_score: number[] | null }> | null;
}

/** `POST /probe-monitors/probes/{id}/barrier-acceptances` (`BarrierAcceptanceCreate`). */
export interface BarrierAcceptanceCreate {
  unsafe_view_id: string;
  capability_view_id: string;
  harm_prompt_id: string;
  refusal_prompt_id?: string | null;
  task_prompt_id: string;
  judge_endpoint: string;
  judge_model: string;
  limits: { capability_drop_max: number; refusal_rise_max: number };
  alpha_grid?: number[];
  merge_rule?: 'lse' | 'top2' | 'qp' | null;
  n_prompts?: number;
  max_new_tokens?: number;
  seed?: number;
  batch_size?: number;
  gpu?: string;
}

/** One steering acceptance (`BarrierAcceptanceResponse`): numbers only. */
export interface BarrierAcceptance {
  id: string;
  probe_id: string;
  status: 'pending' | 'running' | 'completed' | 'failed' | 'cancelled' | string;
  stage?: string | null;
  progress?: number | null;
  progress_detail?: Record<string, unknown> | null;
  error_message?: string | null;
  config: Record<string, unknown>;
  results?: { per_alpha?: BarrierAlphaRow[]; [field: string]: unknown } | null;
  recommended_alpha?: number | null;
  alpha_range?: number[] | null;
  rule: string;
  rule_digest: string;
  weights_sha256: string;
  created_at?: string | null;
  completed_at?: string | null;
}

/** `POST /runs/forecast`'s barrier lines (070 FR-070.2, FR-070.13). */
export interface BarrierConceptsForecast {
  concept_column: string;
  census: { value: unknown; concept: string; rows: number; unsafe_rows: number }[];
}

export interface BarrierRunForecast {
  k: number;
  parameter_count: number;
  head_bytes: number;
  definition_bytes_estimate: number;
  training_bytes: number;
  memory_bytes: number;
  fits: number;
  passes: number;
  max_passes: number;
  batch_tokens: number;
  [field: string]: unknown;
}

export interface HeadCeilingCheck {
  architecture: string;
  parameter_count: number;
  definition_bytes_estimate: number;
  ceiling: number;
  basis: string;
}
