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
  JLensAnnotation,
  JLensAcquirePreview,
  JLensAcquirePreviewRequest,
  JLensAcquireRequest,
  JLensInterventionRequest,
  JLensPublishRequest,
  JLensTokenCheck,
  JLensWatchlistRequest,
  JLensWatchlistResponse,
  JLensArtifactSummary,
  JLensFitAccepted,
  JLensFitRequest,
  JLensFitPartList,
  JLensMergePartsAnswer,
  JLensValidationResponse,
  ReadoutAccepted,
  ReadoutRequest,
  ReadoutResult,
  JLensAnnotationSweepAccepted,
  JLensAnnotationSweepRequest,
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
  JLensReplicationReport,
  JLensReplicationReportList,
  JLensReplicationRunAccepted,
  JLensReplicationRunRequest,
  JLensRestoreResponse,
  JLensRevalidateAccepted,
  JLensRevalidateRequest,
  JLensStoredBandReport,
  JLensStoredGate,
  JLensTemplateLensAccepted,
  JLensTemplateLensPoll,
  JLensTemplateLensRequest,
  JSpaceDocumentValidated,
} from '../types/jlens';

/** BR-028: an order-of-magnitude estimate WITH its basis, never a bare number. */
export interface JLensCostEstimate {
  operation: string;
  order_of_magnitude_seconds: number;
  order_of_magnitude_peak_bytes: number;
  basis: string;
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
  /** The model's feed-forward width and attention-head count, for the fitter's backward bound. */
  intermediate?: number;
  heads?: number;
}

export const jlensApi = {
  /**
   * Estimate an operation BEFORE committing to it (BR-028, 028 task 4.2). The
   * server refuses an unknown operation rather than defaulting to a cheap number.
   */
  costEstimate: (params: JLensCostEstimateParams) =>
    fetchAPI<JLensCostEstimate>(
      `/jlens/cost-estimate?${buildQueryString(params as unknown as Record<string, unknown>)}`
    ),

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

  /** The layer-group fit parts kept for a model (`list_jlens_fit_parts`). */
  listFitParts: (modelId: string) =>
    fetchAPI<JLensFitPartList>(`/jlens/parts?${buildQueryString({ model_id: modelId })}`),

  /** Merge layer-group parts into one STAGED artifact on the CPU (`merge_jlens_parts`). */
  mergeFitParts: (modelId: string, parts: string[], replaceStaged = false) =>
    fetchAPI<JLensMergePartsAnswer>('/jlens/parts/merge', {
      method: 'POST',
      body: JSON.stringify({ model_id: modelId, parts, replace_staged: replaceStaged }),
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

  /** Read a J-space document by its versioned kind (`validate_jlens_document`). Stores nothing. */
  validateDocument: (document: Record<string, unknown>) =>
    fetchAPI<JSpaceDocumentValidated>('/jlens/documents/validate', {
      method: 'POST',
      body: JSON.stringify(document),
    }),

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
};
