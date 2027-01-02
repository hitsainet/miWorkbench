/**
 * J-Lens readout API client (Feature 023, doc chain 022 substrate).
 *
 * One call. The response is the upstream wire format verbatim — this module
 * deliberately performs NO reshaping, because an adaptation layer here is
 * exactly what PADR IDL-45 forbids: it would let the panel drift into a
 * miWorkbench-only shape while still appearing to conform.
 */

import { buildQueryString, fetchAPI } from './client';
import type {
  JLensAnnotateRequest,
  JLensIdentityRecord,
  JLensAnnotation,
  JLensAcquirePreview,
  JLensAcquirePreviewRequest,
  JLensAcquireRequest,
  JLensInterventionRequest,
  JLensPublishRequest,
  JLensTokenCheck,
  JLensWatchlistRequest,
  JLensWatchlistResponse,
  JLensWatchlist,
  JLensSwapDemo,
  JLensAnnotationQueueRow,
  JLensArtifactSummary,
  JLensFitAccepted,
  JLensFitGroups,
  JLensFitRequest,
  JLensFitPartList,
  JLensMergePartsAnswer,
  JLensValidationResponse,
  ReadoutAccepted,
  ReadoutRequest,
  ReadoutResult,
  JLensAnnotationSweepAccepted,
  JLensAnnotationSweepRequest,
  JLensProposalsEmptyReason,
  JLensLensComparisonAccepted,
  JLensLensComparisonRequest,
  JLensLensComparisonResult,
  JLensAttentionReadout,
  JLensAttentionReadoutRequest,
  JLensBandReportRequest,
  JLensBandTaskAccepted,
  JLensCancelResponse,
  JLensDecomposeAccepted,
  JLensDecomposeRequest,
  JLensDecomposeResult,
  JLensGateRequest,
  JLensOverrideGrant,
  JLensOverrideList,
  JLensOverrideRecord,
  JLensOverrideRequest,
  JLensProbeAccepted,
  JLensProbeRequest,
  JLensProbeResult,
  JLensPassAtKAccepted,
  JLensHandoffAccepted,
  JLensHandoffExportRequest,
  JLensHandoffList,
  JLensHandoffRead,
  JLensHandoffSendReport,
  JLensMiServerProfileScope,
  JLensMiServerProfileRenamed,
  JLensInterventionPromptsPage,
  JLensInterventionRecordRead,
  JLensProfileScope,
  JLensHubDocumentsPublication,
  JLensHubDocumentsPublications,
  JLensHubDocumentsPublishRequest,
  JLensPriceCheck,
  JLensCorpusBand,
  JLensCorpusBandRequest,
  JLensSteeringComparison,
  JLensSteeringComparisonAccepted,
  JLensSteeringComparisonRequest,
  JLensSteeringProposal,
  JLensProposalsRanking,
  JLensPassAtKAnswer,
  JLensReplicationReport,
  JLensReplicationReportList,
  JLensReplicationRunAccepted,
  JLensReplicationRunRequest,
  JLensEvalSetRef,
  JLensOverlapReport,
  MidataworksJLensSet,
  MidataworksJLensSets,
  JLensRestoreResponse,
  JLensSetDefaultResponse,
  JLensRevalidateAccepted,
  JLensRevalidateRequest,
  JLensStoredBandReport,
  JLensStoredGate,
  JLensTemplateLensAccepted,
  JLensTemplateLensPoll,
  JLensTemplateLensRequest,
  JSpaceDocumentValidated,
} from '../types/jlens';

/** The kind `POST /jlens/documents/validate-v2` reads (train 3 fix A). */
export const JLENS_ARTIFACT_V2_KIND = 'mistudio.jlens-artifact/v2';

/** BR-028: an order-of-magnitude estimate WITH its basis, never a bare number. */
export interface JLensCostEstimate {
  operation: string;
  order_of_magnitude_seconds: number;
  order_of_magnitude_peak_bytes: number;
  basis: string;
  /** ENH-016 053: a fit's two peaks, on the card and on the host (the accumulators live on the host). */
  card_peak_bytes?: number | null;
  host_peak_bytes?: number | null;
  /** ENH-016 053 FR-3: the capacity plan against the cards and host memory detected NOW (with `model_id`). */
  plan?: JLensFitPlan | null;
}

/** The capacity plan of a fit (053 FR-3): `fit` refuses `does_not_fit` with these figures before dispatch. */
export interface JLensFitPlan {
  mode: 'one_pass' | 'groups' | 'does_not_fit' | 'unknown';
  layers: number[];
  groups: number[][];
  group_layers: number;
  card_peak_bytes?: number | null;
  host_peak_bytes?: number | null;
  cards_that_fit: string[];
  recommended_card?: string | null;
  parallel_groups: number;
  host_available_bytes?: number | null;
  one_pass_card_peak_bytes?: number | null;
  one_pass_host_peak_bytes?: number | null;
  reason: string;
}

/** One measured fit (053 FR-1, `list_jlens_fit_measurements`): measured figures beside the plan's quote. */
export interface JLensFitMeasurement {
  id: string;
  kind: 'fit' | 'measure_only';
  task_id?: string | null;
  model_id: string;
  repo_id: string;
  lens_id?: string | null;
  layers: number[];
  layers_to_target: number;
  d_model: number;
  n_prompts: number;
  max_seq_len: number;
  recipe: Record<string, unknown>;
  seconds_total: number;
  seconds_per_prompt: number;
  card_peak_allocated_bytes?: number | null;
  card_peak_reserved_bytes?: number | null;
  host_peak_rss_bytes?: number | null;
  gpu_uuid?: string | null;
  gpu_name?: string | null;
  quoted?: { plan_mode?: string; card_peak_bytes?: number | null; host_peak_bytes?: number | null; seconds?: number | null } | null;
  created_at?: string | null;
}

/** `run_jlens_consumer_checks` (053 FR-8): queued on the GPU, or not run with miServer's reason and the next step. */
export interface JLensConsumerChecksAnswer {
  status: 'queued' | 'not_run';
  slug: string;
  lens_sha256: string;
  task_id?: string | null;
  model_id?: string | null;
  miserver_lens_id?: string | null;
  reason?: string | null;
  next: Record<string, unknown>[];
  results: Record<string, string>;
}

export interface JLensCostEstimateParams {
  operation: 'artifact_construction' | 'readout' | 'intervention_run' | 'decomposition';
  d_model: number;
  n_layers: number;
  n_positions?: number;
  n_prompts?: number;
  weights_bytes?: number;
  n_vocab?: number;
  k?: number;
  /** A fit's depth (050 FR-050.30): blocks from the first up to the deepest fitted (0-based index + 1). */
  layers_to_target?: number;
  /** 053 2.6: blocks the backward traverses, first fitted layer to the target; the time's depth term. With
   * `model_id` the server derives it from the model and `layers`. */
  blocks_to_target?: number;
  /** The model's feed-forward width and attention-head count, for the fitter's backward bound. */
  intermediate?: number;
  heads?: number;
  /** ENH-016 053: with a model, the answer carries the capacity plan (`plan`). */
  model_id?: string;
  /** The layers to plan for (0-based); omit for every layer through the target. Sent as repeated keys. */
  layers?: number[];
  target_layer?: 'final' | 'penultimate';
  max_seq_len?: number;
  gpu?: string;
}

function costEstimateQuery(params: JLensCostEstimateParams): string {
  const { layers, ...rest } = params;
  const base = buildQueryString(rest as unknown as Record<string, unknown>);
  const repeated = (layers ?? []).map((l) => `layers=${encodeURIComponent(String(l))}`).join('&');
  return [base, repeated].filter(Boolean).join('&');
}

/** 056: a queued J-Lens WSP bundle build or held-out capture. */
export interface JLensWspQueued {
  bundle_id: string;
  bundle_kind: 'jlens_layers' | 'jlens_watchlist';
  status: 'building' | 'capturing';
  task_id: string;
  slug: string;
  layers: number[];
}

export interface JLensWspBundleSummary {
  bundle_id: string;
  bundle_kind: string;
  status: string;
  error?: string | null;
  bundle_sha256?: string | null;
  layers?: number[] | null;
  watchlist_version_id?: string | null;
  /** The evaluation sets the bundle holds out, from its manifest's heldout_ref. */
  heldout_sets?: string[] | null;
  heldout_capture?: string | null;
  /** `ready` once a jlens_layers bundle's refit baseline is fitted (`fit_jlens_wsp_baseline`). */
  refit_baseline?: string | null;
  created_at?: string | null;
}

/** 056 FTDD §4: a queued refit baseline (053's fit task, the bundle directory its output). */
export interface JLensWspRefitQueued {
  bundle_id: string;
  status: 'fitting';
  task_id: string;
  slug: string;
  layers: number[];
  n_prompts: number;
}

export interface JLensWspBundleList {
  slug: string;
  bundles: JLensWspBundleSummary[];
}

export const jlensApi = {
  /**
   * Estimate an operation BEFORE committing to it (BR-028, 028 task 4.2). The
   * server refuses an unknown operation rather than defaulting to a cheap number.
   */
  costEstimate: (params: JLensCostEstimateParams) =>
    fetchAPI<JLensCostEstimate>(`/jlens/cost-estimate?${costEstimateQuery(params)}`),

  /** Measured fits, newest first: time, card and host peaks beside the plan's quote (`list_jlens_fit_measurements`). */
  listFitMeasurements: (query: { model_id?: string; kind?: 'fit' | 'measure_only'; limit?: number } = {}) =>
    fetchAPI<{ measurements: JLensFitMeasurement[] }>(
      `/jlens/fit-measurements?${buildQueryString(query as Record<string, unknown>)}`
    ),

  /** 056: build a J-Lens WSP bundle for miForge (`build_jlens_wsp_bundle`; GPU, may wait for the operator). */
  buildWspBundle: (
    slug: string,
    layers: number[],
    gpu: string,
    watchlistVersionId?: string | null,
    calibrationSource?: Record<string, unknown> | null,
    heldoutSets?: string[] | null,
  ) =>
    fetchAPI<JLensWspQueued>(`/jlens/artifacts/${encodeURIComponent(slug)}/wsp-bundles`, {
      method: 'POST',
      body: JSON.stringify({
        layers,
        gpu,
        ...(watchlistVersionId
          ? {
              watchlist_version_id: watchlistVersionId,
              ...(calibrationSource ? { calibration_source: calibrationSource } : {}),
            }
          : {}),
        ...(heldoutSets && heldoutSets.length ? { heldout_sets: heldoutSets } : {}),
      }),
    }),

  /** 056: fit a jlens_layers bundle's refit baseline (`fit_jlens_wsp_baseline`; GPU, a fit approval). */
  fitWspBaseline: (bundleId: string, gpu: string, nPrompts?: number | null) =>
    fetchAPI<JLensWspRefitQueued>(`/jlens/wsp-bundles/${encodeURIComponent(bundleId)}/refit-baseline`, {
      method: 'POST',
      body: JSON.stringify(nPrompts ? { n_prompts: nPrompts, corpus_offset: 0, gpu } : { corpus_offset: 0, gpu }),
    }),

  /** 056: capture a J-Lens WSP bundle's held-out sets for the scorer (`capture_jlens_wsp_heldout`; GPU). */
  captureWspHeldout: (bundleId: string, gpu: string) =>
    fetchAPI<JLensWspQueued>(`/jlens/wsp-bundles/${encodeURIComponent(bundleId)}/heldout-capture`, {
      method: 'POST',
      body: JSON.stringify({ gpu }),
    }),

  /** 056: a lens's J-Lens WSP bundles, newest first (`list_jlens_wsp_bundles`). */
  listWspBundles: (slug: string) =>
    fetchAPI<JLensWspBundleList>(`/jlens/artifacts/${encodeURIComponent(slug)}/wsp-bundles`),

  /** Run a lens's two consumer checks against miServer's mounted copy (`run_jlens_consumer_checks`; GPU). */
  runConsumerChecks: (slug: string, gpu: string) =>
    fetchAPI<JLensConsumerChecksAnswer>(`/jlens/artifacts/${encodeURIComponent(slug)}/consumer-checks`, {
      method: 'POST',
      body: JSON.stringify({ gpu }),
    }),

  /**
   * Request a position x layer readout.
   *
   * `types` defaults server-side to LOGIT_LENS, which needs no artifact
   * (BR-005). Requesting JACOBIAN_LENS without `artifact_id` is refused by the
   * server rather than silently served as logit data under a Jacobian label
   * (BR-019).
   */
  readout: (request: ReadoutRequest) =>
    fetchAPI<ReadoutAccepted>('/jlens/readout', {
      method: 'POST',
      body: JSON.stringify(request),
    }),

  /** Poll a queued readout. Null `readout` until `status` is SUCCESS. */
  readoutResult: (taskId: string) =>
    fetchAPI<ReadoutResult>(`/jlens/readout/${encodeURIComponent(taskId)}`),

  /** 056: import a miForge J-Lens candidate as a derived lens. Waits for the operator's approval. */
  importWspCandidate: (body: Record<string, unknown>) =>
    fetchAPI<Record<string, unknown>>('/jlens/wsp/candidates/import', {
      method: 'POST',
      body: JSON.stringify(body),
    }),

  /** Artifacts present in the mounted registry. Presence, not validity. */
  listArtifacts: () => fetchAPI<JLensArtifactSummary[]>('/jlens/artifacts'),

  /**
   * Run the validation suite. The model's dimensions are required because the
   * envelope bound must come from the model the artifact was fitted for — a
   * bound derived from the wrong model passes while missing a real
   * materialisation.
   */
  validateArtifact: (
    slug: string,
    dims: { d_model: number; n_layers: number; n_vocab: number }
  ) =>
    fetchAPI<JLensValidationResponse>(
      `/jlens/artifacts/${encodeURIComponent(slug)}/validate` +
        `?d_model=${dims.d_model}&n_layers=${dims.n_layers}&n_vocab=${dims.n_vocab}`,
      { method: 'POST' }
    ),

  /**
   * Is a hand-typed string a single token in THIS model's vocabulary?
   *
   * A direction is `W_U[id]`, so any single token has one — including tokens
   * the readout never surfaced, which are the interesting swap targets. But
   * whether a string is ONE token belongs to the model's vocabulary, and the
   * worker's refusal of a multi-token direction arrives only after a 202 and a
   * slot on a single-GPU queue. Weights are not loaded.
   */
  checkTokens: (modelId: string, tokens: string[]) =>
    fetchAPI<JLensTokenCheck[]>('/jlens/token-check', {
      method: 'POST',
      body: JSON.stringify({ model_id: modelId, tokens }),
    }),

  /**
   * What in this repo could be a lens, with sizes. READ-ONLY.
   *
   * Spending a request instead of a download: a mistyped path otherwise costs a
   * multi-gigabyte fetch and a slot on the single-GPU queue before anything
   * notices.
   */
  previewRepo: (request: JLensAcquirePreviewRequest) =>
    fetchAPI<JLensAcquirePreview>('/jlens/acquire/preview', {
      method: 'POST',
      body: JSON.stringify(request),
    }),

  /** Download a published lens and validate it for a local model. */
  acquire: (request: JLensAcquireRequest) =>
    fetchAPI<JLensFitAccepted>('/jlens/acquire', {
      method: 'POST',
      body: JSON.stringify(request),
    }),

  /** Upload this model's validated lens to HuggingFace. */
  publish: (request: JLensPublishRequest) =>
    fetchAPI<JLensFitAccepted>('/jlens/publish', {
      method: 'POST',
      body: JSON.stringify(request),
    }),

  /** Queue an intervention AND its matched control. Poll the task id. */
  intervene: (request: JLensInterventionRequest) =>
    fetchAPI<JLensFitAccepted>('/jlens/interventions', {
      method: 'POST',
      body: JSON.stringify(request),
    }),

  /** Describe an SAE feature in J-space. Rung 0 — present is not used. */
  annotate: (request: JLensAnnotateRequest) =>
    fetchAPI<JLensAnnotation>('/jlens/annotate', {
      method: 'POST',
      body: JSON.stringify(request),
    }),

  /** Validate a watchlist definition. REFUSES one missing its scoring rule. */
  createWatchlist: (request: JLensWatchlistRequest) =>
    fetchAPI<JLensWatchlistResponse>('/jlens/watchlists', {
      method: 'POST',
      body: JSON.stringify(request),
    }),

  /** Queue a fit. GPU-bound and long-running; poll the task id. */
  fit: (request: JLensFitRequest) =>
    fetchAPI<JLensFitAccepted>('/jlens/fit', {
      method: 'POST',
      body: JSON.stringify(request),
    }),

  /** An automatic grouped fit's parent and every group's progress (`get_jlens_fit_groups`). */
  getFitGroups: (taskId: string) => fetchAPI<JLensFitGroups>(`/jlens/fit-groups/${encodeURIComponent(taskId)}`),

  /** The layer-group fit parts kept for a model (`list_jlens_fit_parts`). */
  listFitParts: (modelId: string) =>
    fetchAPI<JLensFitPartList>(`/jlens/parts?${buildQueryString({ model_id: modelId })}`),

  /** Merge layer-group parts into one STAGED artifact on the CPU (`merge_jlens_parts`). */
  mergeFitParts: (modelId: string, parts: string[], replaceStaged = false, asVariant = false) =>
    fetchAPI<JLensMergePartsAnswer>('/jlens/parts/merge', {
      method: 'POST',
      body: JSON.stringify({
        model_id: modelId,
        parts,
        replace_staged: replaceStaged,
        ...(asVariant ? { as_variant: true } : {}),
      }),
    }),

  // ── ENH-014 PW3c (FR-3c.6 to FR-3c.9): the operator's twins of the J-lens MCP tools ──────────

  /**
   * Cancel a running or queued J-space task (`cancel_jlens_task`). ONE function for every
   * card: cooperative, so a running fit stops at its next prompt, not at the click.
   */
  cancelTask: (taskId: string) =>
    fetchAPI<JLensCancelResponse>(`/jlens/tasks/${encodeURIComponent(taskId)}/cancel`, {
      method: 'POST',
    }),

  /** Re-validate the STAGED artifact a refused fit kept (`revalidate_jlens_artifact`). */
  revalidate: (request: JLensRevalidateRequest) =>
    fetchAPI<JLensRevalidateAccepted>('/jlens/artifacts/revalidate', {
      method: 'POST',
      body: JSON.stringify(request),
    }),

  /** Swap the archived artifact back into service (`restore_jlens_artifact`). Its own undo. */
  restoreSuperseded: (slug: string) =>
    fetchAPI<JLensRestoreResponse>(
      `/jlens/artifacts/${encodeURIComponent(slug)}/restore-superseded`,
      { method: 'POST' }
    ),

  /**
   * ENH-016 B5: make `<model-slug>@<variant>` its model's default lens (`set_default_jlens`). A swap: the previous
   * default takes the promoted lens's id, so making it default again swaps them back. Nothing is deleted.
   */
  setDefaultLens: (lensId: string) =>
    fetchAPI<JLensSetDefaultResponse>(
      `/jlens/artifacts/${encodeURIComponent(lensId)}/make-default`,
      { method: 'POST' }
    ),

  /** Read a J-space document by its versioned kind (`validate_jlens_document`). Stores nothing. A
   *  `mistudio.jlens-artifact/v2` document (an acquired lens's) has its own route; the rest go to the v1 one. */
  validateDocument: (document: Record<string, unknown>) =>
    fetchAPI<JSpaceDocumentValidated>(
      document.kind === JLENS_ARTIFACT_V2_KIND ? '/jlens/documents/validate-v2' : '/jlens/documents/validate',
      {
        method: 'POST',
        body: JSON.stringify(document),
      },
    ),

  /** A layer's attention heads as tokens (`jlens_attention_readout`). Weights only, rung 0. */
  attentionReadout: (request: JLensAttentionReadoutRequest) =>
    fetchAPI<JLensAttentionReadout>('/jlens/attention-readout', {
      method: 'POST',
      body: JSON.stringify(request),
    }),

  /** Queue a sparse decomposition of one readout cell (`jlens_decompose`). */
  decompose: (request: JLensDecomposeRequest) =>
    fetchAPI<JLensDecomposeAccepted>('/jlens/decompose', {
      method: 'POST',
      body: JSON.stringify(request),
    }),

  decomposeResult: (taskId: string) =>
    fetchAPI<JLensDecomposeResult>(`/jlens/decompose/${encodeURIComponent(taskId)}`),

  /** Queue a probe of named directions (`jlens_probe`). */
  probe: (request: JLensProbeRequest) =>
    fetchAPI<JLensProbeAccepted>('/jlens/probe', {
      method: 'POST',
      body: JSON.stringify(request),
    }),

  probeResult: (taskId: string) =>
    fetchAPI<JLensProbeResult>(`/jlens/probe/${encodeURIComponent(taskId)}`),

  /** Queue this model's band report (`compute_jlens_band_report`). */
  computeBandReport: (request: JLensBandReportRequest) =>
    fetchAPI<JLensBandTaskAccepted>('/jlens/band-report', {
      method: 'POST',
      body: JSON.stringify(request),
    }),

  /** The stored band report, or null when none was computed (`get_jlens_band_report`). */
  getBandReport: (slug: string) =>
    fetchAPI<JLensStoredBandReport | null>(
      `/jlens/artifacts/${encodeURIComponent(slug)}/band-report`
    ),

  /** Record the Phase-0 GO / NO-GO decision (`record_jlens_gate`). */
  recordGate: (request: JLensGateRequest) =>
    fetchAPI<JLensBandTaskAccepted>('/jlens/gate', {
      method: 'POST',
      body: JSON.stringify(request),
    }),

  /** Gap G-M: record the weights identity of an ACQUIRED lens (`record_jlens_identity`). From the UI it is recorded
   *  at once; an agent's call waits for the operator. `revision` omitted = the loaded weights' commit. */
  recordIdentity: (request: { slug: string; reason: string; revision?: string }) =>
    fetchAPI<JLensIdentityRecord>('/jlens/identity-records', {
      method: 'POST',
      body: JSON.stringify(request),
    }),

  /** The recorded gate decision, or null when none was made (`get_jlens_gate`). */
  getGate: (slug: string) =>
    fetchAPI<JLensStoredGate | null>(`/jlens/artifacts/${encodeURIComponent(slug)}/gate`),

  /** Override a blocked gate for one use (`request_jlens_override`). From the UI the grant is written at once. */
  requestOverride: (request: JLensOverrideRequest) =>
    fetchAPI<JLensOverrideGrant>('/jlens/overrides', {
      method: 'POST',
      body: JSON.stringify(request),
    }),

  /** End a standing override (`revoke_jlens_override`). New runs stop; a run already queued keeps its grant. */
  revokeOverride: (approvalId: string, reason: string) =>
    fetchAPI<JLensOverrideRecord>(`/jlens/overrides/${encodeURIComponent(approvalId)}/revoke`, {
      method: 'POST',
      body: JSON.stringify({ reason }),
    }),

  /** Every override grant of a lens, newest first, with `revoked_at` (`list_jlens_overrides`). */
  listOverrides: (slug: string) =>
    fetchAPI<JLensOverrideList>(`/jlens/overrides?${buildQueryString({ slug })}`),

  /** Start a replication run of one lens over the reference's sets (`start_jlens_replication_run`; GPU). */
  startReplicationRun: (request: JLensReplicationRunRequest) =>
    fetchAPI<JLensReplicationRunAccepted>('/jlens/replication-runs', {
      method: 'POST',
      body: JSON.stringify(request),
    }),

  /** 052: check a lens's fitting corpus against evaluation sets (`run_jlens_overlap_check`; CPU, stored). */
  runOverlapCheck: (request: { slug: string; sets?: JLensEvalSetRef[] }) =>
    fetchAPI<JLensOverlapReport>('/jlens/overlap-checks', {
      method: 'POST',
      body: JSON.stringify(request),
    }),

  /** 052: every stored overlap check of a lens, newest first (`list_jlens_overlap_checks`). */
  listOverlapChecks: (slug: string) =>
    fetchAPI<{ reports: JLensOverlapReport[] }>(`/jlens/artifacts/${encodeURIComponent(slug)}/overlap-checks`),

  /** 052: one miDataworks J-Lens set (marks with rows and band, caveats, publish commit) (`get_midataworks_jlens_set`). */
  getMidataworksSet: (versionId: string) =>
    fetchAPI<MidataworksJLensSet>(`/jlens/midataworks/sets/${encodeURIComponent(versionId)}`),

  /** 052: miDataworks' J-Lens sets for the pickers (`list_midataworks_jlens_sets`); 503 when not connected. */
  listMidataworksSets: (params: { model_id?: string; set_kind?: string }) =>
    fetchAPI<MidataworksJLensSets>(`/jlens/midataworks/sets?${buildQueryString(params)}`),

  /** pass@k of a lens and the logit lens over the vendored six sets (`start_jlens_pass_at_k`; GPU). */
  // 054 (ENH-016): saved watchlists, calibration, swap demonstrations, judge-label import.
  listWatchlists: () => fetchAPI<{ watchlists: JLensWatchlist[]; total: number }>('/jlens/watchlists'),
  getWatchlist: (id: string) => fetchAPI<JLensWatchlist>(`/jlens/watchlists/${encodeURIComponent(id)}`),
  newWatchlistVersion: (id: string, body: Record<string, unknown>) =>
    fetchAPI<JLensWatchlist>(`/jlens/watchlists/${encodeURIComponent(id)}/versions`, {
      method: 'POST',
      body: JSON.stringify(body),
    }),
  calibrateWatchlist: (
    id: string,
    body: { source: Record<string, unknown>; target_fpr: number; family_target_fpr?: number; window_aggregation?: 'mean' | 'max';
      scope?: string; warnings?: Array<Record<string, unknown>>; gpu?: string },
  ) =>
    fetchAPI<{ calibration_id: string; task_id: string; status: string }>(
      `/jlens/watchlists/${encodeURIComponent(id)}/calibrate`,
      { method: 'POST', body: JSON.stringify(body) },
    ),
  saveSwapDemo: (body: { name: string; model_id: string; artifact_id: string; pair_source: Record<string, unknown>;
    layers?: number[]; bases?: string[]; positions?: unknown; alpha?: number; control_seed?: number;
    acknowledge_multi_token?: boolean }) =>
    fetchAPI<JLensSwapDemo>('/jlens/swap-demos', { method: 'POST', body: JSON.stringify(body) }),
  listSwapDemos: (modelId?: string) =>
    fetchAPI<{ demos: JLensSwapDemo[]; total: number }>(
      modelId ? `/jlens/swap-demos?model_id=${encodeURIComponent(modelId)}` : '/jlens/swap-demos',
    ),
  runSwapDemo: (id: string, gpu = 'auto', acknowledgeMultiToken = false) =>
    fetchAPI<{ run_id: string; interventions: number }>(`/jlens/swap-demos/${encodeURIComponent(id)}/runs`, {
      method: 'POST',
      body: JSON.stringify(acknowledgeMultiToken ? { gpu, acknowledge_multi_token: true } : { gpu }),
    }),
  listAnnotations: (saeId: string, limit = 50) =>
    fetchAPI<{ sae_id: string; total: number; annotations: JLensAnnotationQueueRow[] }>(
      `/jlens/annotations?sae_id=${encodeURIComponent(saeId)}&limit=${limit}`,
    ),
  importAnnotationLabels: (body: { source: Record<string, unknown>; manifest?: Record<string, unknown> }) =>
    fetchAPI<{ dataset_version: string; attached: number; unmatched_count: number; labels_written: number;
      warnings: unknown[] }>('/jlens/annotations/import-labels', { method: 'POST', body: JSON.stringify(body) }),
  /** Debt B item 1: remove imported judge verdicts (one feature's from a version, or the whole version's on an SAE);
   *  the annotation and the feature's label stay. MCP: remove_jlens_annotation_verdicts. */
  removeAnnotationVerdicts: (q: { sae_id: string; dataset_version: string; feature_index?: number;
    surface?: string; lens_type?: string }) => {
    const params = new URLSearchParams();
    Object.entries(q).forEach(([k, v]) => { if (v !== undefined && v !== null) params.set(k, String(v)); });
    return fetchAPI<{ sae_id: string; dataset_version: string; feature_index: number | null; surface: string | null;
      lens_type: string | null; removed: number; labels_written: number }>(
      `/jlens/annotations/verdicts?${params.toString()}`, { method: 'DELETE' });
  },
  startPassAtK: (request: { slug: string; sets?: string[]; gpu?: string }) =>
    fetchAPI<JLensPassAtKAccepted>('/jlens/pass-at-k', {
      method: 'POST',
      body: JSON.stringify(request),
    }),

  /** A lens's pass@k table and its recorded acceptance gate (`get_jlens_pass_at_k`). */
  getPassAtK: (slug: string) =>
    fetchAPI<JLensPassAtKAnswer>(`/jlens/artifacts/${encodeURIComponent(slug)}/pass-at-k`),

  /** Export a lens as a miServer handoff (`export_jlens_handoff`; GPU, behind the gate and the approval). */
  exportHandoff: (request: JLensHandoffExportRequest) =>
    fetchAPI<JLensHandoffAccepted>('/jlens/handoffs', {
      method: 'POST',
      body: JSON.stringify(request),
    }),

  /** A lens's stored handoffs and what an export would meet now (`list_jlens_handoffs`). */
  listHandoffs: (slug: string) =>
    fetchAPI<JLensHandoffList>(`/jlens/artifacts/${encodeURIComponent(slug)}/handoffs`),

  /** One stored handoff, re-validated on read (`get_jlens_handoff`). */
  getHandoff: (handoffId: string) =>
    fetchAPI<JLensHandoffRead>(`/jlens/handoffs/${encodeURIComponent(handoffId)}`),

  /** Import a stored handoff into miServer by id; miWorkbench sends the document (`send_jlens_handoff_to_miserver`). */
  sendHandoffToMiServer: (
    handoffId: string,
    request: {
      include_watchlists: boolean;
      include_profiles: boolean;
      on_conflict?: 'rename' | 'fail';
      profile_scope?: JLensProfileScope;
    }
  ) =>
    fetchAPI<JLensHandoffSendReport>(`/jlens/handoffs/${encodeURIComponent(handoffId)}/send-to-miserver`, {
      method: 'POST',
      body: JSON.stringify(request),
    }),

  /** Rename a miServer intervention profile (`miserver_rename_jlens_profile`; demo gap G1). */
  renameMiServerProfile: (profileId: string, name: string) =>
    fetchAPI<JLensMiServerProfileRenamed>(`/jlens/miserver-profiles/${encodeURIComponent(profileId)}`, {
      method: 'PATCH',
      body: JSON.stringify({ name }),
    }),

  /** One intervention record whole, by its key (`get_jlens_intervention_record`; gap G-J). */
  getInterventionRecord: (recordKey: string) =>
    fetchAPI<JLensInterventionRecordRead>(`/jlens/interventions/${encodeURIComponent(recordKey)}`),

  /** A credited intervention run's prompts and per-prompt results (`get_jlens_intervention_prompts`; G2). */
  getInterventionPrompts: (recordKey: string, offset = 0, limit = 100) =>
    fetchAPI<JLensInterventionPromptsPage>(
      `/jlens/interventions/${encodeURIComponent(recordKey)}/prompts?offset=${offset}&limit=${limit}`
    ),

  /** Delete a run's kept prompts (`delete_jlens_intervention_prompts`); its record stays. */
  deleteInterventionPrompts: (recordKey: string) =>
    fetchAPI<{ record_key: string; deleted: boolean }>(`/jlens/interventions/${encodeURIComponent(recordKey)}/prompts`, {
      method: 'DELETE',
    }),

  /** Set where an inactive miServer profile acts (`miserver_set_jlens_profile_scope`; miServer v1.51). */
  setMiServerProfileScope: (profileId: string, scope: JLensProfileScope) =>
    fetchAPI<JLensMiServerProfileScope>(`/jlens/miserver-profiles/${encodeURIComponent(profileId)}/scope`, {
      method: 'POST',
      body: JSON.stringify({ scope }),
    }),

  /** Publish a handoff's profiles (and optionally watchlists) to the Hub beside its lens
   * (`publish_jlens_handoff_to_hub`). The token is sent for the upload only; the answer never carries it. */
  publishHandoffToHub: (handoffId: string, request: JLensHubDocumentsPublishRequest) =>
    fetchAPI<JLensHubDocumentsPublication>(`/jlens/handoffs/${encodeURIComponent(handoffId)}/hub-documents`, {
      method: 'POST',
      body: JSON.stringify(request),
    }),

  /** A handoff's recorded Hub publications (`list_jlens_hub_documents_publications`). */
  listHandoffHubPublications: (handoffId: string) =>
    fetchAPI<JLensHubDocumentsPublications>(`/jlens/handoffs/${encodeURIComponent(handoffId)}/hub-documents`),

  /** Every replication report of a lens, newest first (`list_jlens_replication_reports`). */
  listReplicationReports: (slug: string) =>
    fetchAPI<JLensReplicationReportList>(
      `/jlens/artifacts/${encodeURIComponent(slug)}/replication-reports`
    ),

  /** One replication report by id, else the newest; null when none (`get_jlens_replication_report`). */
  getReplicationReport: (slug: string, reportId?: string) =>
    fetchAPI<JLensReplicationReport | null>(
      `/jlens/reports/replication?${buildQueryString(reportId ? { slug, report_id: reportId } : { slug })}`
    ),

  /** Queue template-lens directions for multi-token phrases (`build_jlens_template_lens`). */
  templateLens: (request: JLensTemplateLensRequest) =>
    fetchAPI<JLensTemplateLensAccepted>('/jlens/template-lens', {
      method: 'POST',
      body: JSON.stringify(request),
    }),

  templateLensResult: (taskId: string) =>
    fetchAPI<JLensTemplateLensPoll>(`/jlens/template-lens/${encodeURIComponent(taskId)}`),

  /** Queue a bounded annotation sweep over one SAE (`start_jlens_annotation_sweep`). CPU only. */
  startAnnotationSweep: (request: JLensAnnotationSweepRequest) =>
    fetchAPI<JLensAnnotationSweepAccepted>('/jlens/annotation-sweeps', {
      method: 'POST',
      body: JSON.stringify(request),
    }),

  /** A lens as a portable document: jlens-artifact/v1 when its recipe is complete, else v2 with the unrecorded
   *  fields named (`get_jlens_artifact_document`; Part C gap 4: an acquired lens is no longer refused). */
  artifactDocument: (slug: string) =>
    fetchAPI<Record<string, unknown>>(`/jlens/artifacts/${encodeURIComponent(slug)}/document-v2`),

  /** Queue a per-layer comparison of two lenses' J matrices (`compare_jlens_lenses`). CPU only. */
  compareLenses: (request: JLensLensComparisonRequest) =>
    fetchAPI<JLensLensComparisonAccepted>('/jlens/lens-comparisons', {
      method: 'POST',
      body: JSON.stringify(request),
    }),

  /** Poll a lens comparison (`get_jlens_lens_comparison`). */
  lensComparison: (taskId: string) =>
    fetchAPI<JLensLensComparisonResult>(`/jlens/lens-comparisons/${encodeURIComponent(taskId)}`),

  /** Price a decomposition or template-lens build against its budget, starting nothing (`jlens_price_check`). */
  priceCheck: (operation: 'decomposition' | 'template_lens_build', request: Record<string, unknown>) =>
    fetchAPI<JLensPriceCheck>('/jlens/price-check', {
      method: 'POST',
      body: JSON.stringify({ operation, request }),
    }),

  /** Measure a target model's fit-corpus character band (`measure_jlens_corpus_band`; CPU). */
  measureCorpusBand: (request: JLensCorpusBandRequest) =>
    fetchAPI<JLensCorpusBand>('/jlens/corpus-bands', { method: 'POST', body: JSON.stringify(request) }),

  /** Stored corpus bands, newest first (`list_jlens_corpus_bands`). */
  listCorpusBands: (targetModel?: string) =>
    fetchAPI<{ items: JLensCorpusBand[] }>(
      `/jlens/corpus-bands${targetModel ? `?${buildQueryString({ target_model: targetModel })}` : ''}`
    ),

  /** Queue a J-lens against SAE steering comparison (`run_jlens_steering_comparison`; GPU). */
  startSteeringComparison: (request: JLensSteeringComparisonRequest) =>
    fetchAPI<JLensSteeringComparisonAccepted>('/jlens/steering-comparisons', {
      method: 'POST',
      body: JSON.stringify(request),
    }),

  /** One comparison (`get_jlens_steering_comparison`). */
  getSteeringComparison: (id: string) =>
    fetchAPI<JLensSteeringComparison>(`/jlens/steering-comparisons/${encodeURIComponent(id)}`),

  /** Comparisons, newest first (`list_jlens_steering_comparisons`). */
  listSteeringComparisons: (modelId?: string) =>
    fetchAPI<{ items: JLensSteeringComparison[] }>(
      `/jlens/steering-comparisons${modelId ? `?${buildQueryString({ model_id: modelId })}` : ''}`
    ),

  /** Concepts proposed from the SAE's stored annotations (`propose_jlens_steering_concepts`). */
  proposeSteeringConcepts: (saeId: string, artifactId?: string, minScore?: number) =>
    fetchAPI<{
      sae_id: string;
      layer: number | null;
      items: JLensSteeringProposal[];
      artifact_id?: string | null;
      reason?: JLensProposalsEmptyReason | null;
      workspace_class_all_unknown?: boolean;
      ranking?: JLensProposalsRanking | null;
      candidates?: number;
      min_score?: number | null;
    }>(
      `/jlens/steering-comparisons/proposals?${buildQueryString({
        sae_id: saeId,
        ...(artifactId ? { artifact_id: artifactId } : {}),
        ...(minScore !== undefined ? { min_score: minScore } : {}),
      })}`
    ),
};
