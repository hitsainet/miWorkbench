/**
 * Circuits API client (Feature 018) — through the shared fetchAPI client
 * (auth header, base URL, typed APIError; review R1 fix #1).
 *
 * List rows are SLIM summaries; full members/edges arrive on detail fetch.
 */

import { fetchAPI, buildQueryString, API_V1_BASE } from './client';
import type {
  Circuit, CircuitSummary,
  CircuitCapture, CircuitCaptureCreate,
  DiscoveryRun, DiscoveryCreate,
  ValidateConfig, ValidationManifest,
  CircuitCreateBody, CircuitUpdateBody, SteeringSamplesCreate, ActiveJob,
} from '../types/circuits';

export const circuitsApi = {
  list: (params?: { promoted?: boolean; min_rung?: number; edge_type?: string;
                    limit?: number; offset?: number }) => {
    // buildQueryString returns WITHOUT a leading '?' (R2 B2 — a bare concat
    // produced /circuitspromoted=true and 404'd the first filtered call).
    const qs = buildQueryString(params ?? {});
    return fetchAPI<{ circuits: CircuitSummary[]; total: number }>(
      `/circuits${qs ? `?${qs}` : ''}`);
  },

  get: (id: string) => fetchAPI<Circuit>(`/circuits/${id}`),

  // The edited fields plus expected_version; CircuitUpdateBody has no `faithfulness`.
  update: (id: string, body: CircuitUpdateBody) =>
    fetchAPI<Circuit>(`/circuits/${id}`, {
      method: 'PATCH',
      body: JSON.stringify(body),
    }),

  setPromoted: (id: string, promoted: boolean) =>
    fetchAPI<Circuit>(`/circuits/${id}/promote`, {
      method: 'POST',
      body: JSON.stringify({ promoted }),
    }),

  remove: (id: string) =>
    fetchAPI<{ deleted: string }>(`/circuits/${id}`, { method: 'DELETE' }),

  /** Browser-navigable export URL (Content-Disposition download). */
  exportUrl: (id: string) => `${API_V1_BASE}/circuits/${id}/export`,

  exportSlices: (id: string) =>
    fetchAPI<{ parent_rung: number; parent_rung_language: string; slices: unknown[] }>(
      `/circuits/${id}/export-slices`, { method: 'POST' }),

  /** Build a circuit from a completed discovery run's candidates
   *  (POST /circuit-discovery/{id}/build-circuit). Each key is
   *  [up_layer, up_feature_idx, down_layer, down_feature_idx]. The circuit is
   *  created UNPROMOTED and carries discovery_run_id, so validation can lift it. */
  buildFromDiscovery: (runId: string, body: {
    name: string; narrative?: string; candidate_keys: number[][];
  }) =>
    fetchAPI<Circuit>(`/circuit-discovery/${runId}/build-circuit`, {
      method: 'POST',
      body: JSON.stringify(body),
    }),

  importDefinition: (definition: unknown) =>
    fetchAPI<Circuit>('/circuits/import', {
      method: 'POST',
      body: JSON.stringify(definition),
    }),

  // ── Feature 016: Capture ────────────────────────────────────────────────

  listCaptures: (params?: { limit?: number; offset?: number }) => {
    const qs = buildQueryString(params ?? {});
    return fetchAPI<{ captures: CircuitCapture[]; limit: number; offset: number }>(
      `/circuit-capture${qs ? `?${qs}` : ''}`);
  },

  getCapture: (id: string) => fetchAPI<CircuitCapture>(`/circuit-capture/${id}`),

  /** confirm=false → probe + estimate only; confirm=true → full capture. */
  createCapture: (body: CircuitCaptureCreate) =>
    fetchAPI<{ id: string; task_id: string; status: string; confirmed: boolean }>(
      '/circuit-capture', { method: 'POST', body: JSON.stringify(body) }),

  /** Launch the full capture for an 'estimated' run, on the card in `body.gpu`. */
  confirmCapture: (id: string, body: { gpu: string }) =>
    fetchAPI<{ id: string; task_id: string; status: string }>(
      `/circuit-capture/${id}/confirm`, { method: 'POST', body: JSON.stringify(body) }),

  cancelCapture: (id: string) =>
    fetchAPI<{ id: string; status: string }>(
      `/circuit-capture/${id}/cancel`, { method: 'POST' }),

  deleteCapture: (id: string) =>
    fetchAPI<{ deleted: string }>(`/circuit-capture/${id}`, { method: 'DELETE' }),

  // ── Feature 016: Discovery ──────────────────────────────────────────────

  listDiscoveries: (params?: { capture_run_id?: string; limit?: number; offset?: number }) => {
    const qs = buildQueryString(params ?? {});
    return fetchAPI<{ discoveries: DiscoveryRun[]; limit: number; offset: number }>(
      `/circuit-discovery${qs ? `?${qs}` : ''}`);
  },

  getDiscovery: (id: string, includeCandidates = true) => {
    const qs = buildQueryString({ include_candidates: includeCandidates });
    return fetchAPI<DiscoveryRun>(`/circuit-discovery/${id}${qs ? `?${qs}` : ''}`);
  },

  createDiscovery: (body: DiscoveryCreate) =>
    fetchAPI<{ id: string; task_id: string; status: string }>(
      '/circuit-discovery', { method: 'POST', body: JSON.stringify(body) }),

  startAttribution: (id: string, body: { prompt_limit?: number; gpu: string }) =>
    fetchAPI<{ id: string; task_id: string; status: string }>(
      `/circuit-discovery/${id}/attribution`,
      { method: 'POST', body: JSON.stringify(body) }),

  cancelDiscovery: (id: string) =>
    fetchAPI<{ id: string; status: string }>(
      `/circuit-discovery/${id}/cancel`, { method: 'POST' }),

  cancelAttribution: (id: string) =>
    fetchAPI<{ id: string; attribution_status: string }>(
      `/circuit-discovery/${id}/attribution/cancel`, { method: 'POST' }),

  deleteDiscovery: (id: string) =>
    fetchAPI<{ deleted: string }>(`/circuit-discovery/${id}`, { method: 'DELETE' }),

  // ── Feature 017: Validation + manifests ─────────────────────────────────

  /** Validate the top-K edges of a completed discovery run (rung-2 causal
   *  tier). 409 if not completed / no candidates / a pass is already running;
   *  422 on a bad ordering. */
  startValidation: (id: string, body: ValidateConfig) =>
    fetchAPI<{ id: string; task_id: string; status: string }>(
      `/circuit-discovery/${id}/validate`,
      { method: 'POST', body: JSON.stringify(body) }),

  cancelValidation: (id: string) =>
    fetchAPI<{ id: string; validation_status: string }>(
      `/circuit-discovery/${id}/validate/cancel`, { method: 'POST' }),

  getManifest: (id: string) =>
    fetchAPI<ValidationManifest>(`/validation-manifests/${id}`),

  listManifests: (params?: { discovery_run_id?: string; circuit_id?: string }) => {
    const qs = buildQueryString(params ?? {});
    return fetchAPI<{ manifests: ValidationManifest[] }>(
      `/validation-manifests${qs ? `?${qs}` : ''}`);
  },

  reproduceManifest: (id: string, body: { gpu: string }) =>
    fetchAPI<{ reproduce_of: string; task_id: string; status: string }>(
      `/validation-manifests/${id}/reproduce`, { method: 'POST', body: JSON.stringify(body) }),

  // ── Feature 017: Faithfulness (rung 3) ──────────────────────────────────

  /** Launch a faithfulness run for a promoted/discovered circuit (rung-3 causal
   *  tier: necessity ± sufficiency). 409 if the circuit has no members / no
   *  discovery_run_id / a run is already in flight. */
  startFaithfulness: (
    id: string,
    body: {
      mode?: 'necessity' | 'both';
      k_nonmembers?: number;
      ablate_all_n?: number;
      baseline?: 'zero' | 'corpus_mean';
      n_prompts?: number;
      seed?: number;
      gpu: string;
    },
  ) =>
    fetchAPI<{ circuit_id: string; task_id: string; status: string }>(
      `/circuits/${id}/faithfulness`,
      { method: 'POST', body: JSON.stringify(body) }),

  // Feature 20: calibrate the usable steering band + clamp the served dial.
  startCalibration: (
    id: string,
    body: {
      judge_endpoint: string;
      judge_model: string;
      step_budget?: number;
      probe_count?: number;
      margin?: number;
      seed?: number;
      /** 057 FR-057.22: control arms at the calibrated dial (server default on). */
      controls?: boolean;
      gpu: string;
    },
  ) =>
    fetchAPI<{ circuit_id: string; task_id: string; status: string }>(
      `/circuits/${id}/calibration`,
      { method: 'POST', body: JSON.stringify(body) }),

  // ── ENH-014 PW3c: authoring, run controls, steering samples ─────────────

  /** Hand-assembled circuit (tool `create_circuit`). 422 names the contract violation. */
  create: (body: CircuitCreateBody) =>
    fetchAPI<Circuit>('/circuits', { method: 'POST', body: JSON.stringify(body) }),

  /** Stop a faithfulness run at its next prompt boundary; 409 when nothing runs. */
  cancelFaithfulness: (id: string) =>
    fetchAPI<{ circuit_id: string; faithfulness_status: string; was_running: boolean; message: string }>(
      `/circuits/${encodeURIComponent(id)}/faithfulness/cancel`, { method: 'POST' }),

  /** Stop a strength calibration at its next bisection step; 409 when nothing runs. */
  cancelCalibration: (id: string) =>
    fetchAPI<{ circuit_id: string; calibration_status: string; was_running: boolean; message: string }>(
      `/circuits/${encodeURIComponent(id)}/calibration/cancel`, { method: 'POST' }),

  /** Re-run a calibration manifest (same probes and seed). No body: the reproduction
   *  runs on the GPU request the original calibration was submitted with. */
  reproduceCalibration: (manifestId: string) =>
    fetchAPI<{ reproduces: string; task_id: string; status: string }>(
      `/circuits/calibration-manifests/${encodeURIComponent(manifestId)}/reproduce`,
      { method: 'POST' }),

  /** Record (dial, prompt, unsteered, steered) transcripts (tool `record_steering_samples`). */
  recordSteeringSamples: (body: SteeringSamplesCreate) =>
    fetchAPI<{ record_run_id: string; task_id: string; status: string }>(
      '/circuits/steering-samples', { method: 'POST', body: JSON.stringify(body) }),

  /** Stop a recording at its next sample; samples already recorded are kept. */
  cancelSteeringSamples: (runId: string) =>
    fetchAPI<{ id: string; status: string; was_running: boolean; message: string }>(
      `/circuits/steering-samples/${encodeURIComponent(runId)}/cancel`, { method: 'POST' }),

  /** The recordings still queued or running (a finished one is no longer listed). */
  listActiveSteeringRecordings: () =>
    fetchAPI<{ jobs: ActiveJob[]; errors?: { kind: string; error: string }[] }>(
      '/operations/active-jobs?kind=steering_record'),
};

// ── ENH-014 PW3b (FR-3b.12; sweep row A 9): which member pairs carry one cluster-level edge ──

export interface ClusterEdgeRefinementRequest {
  capture_run_id: string;
  up_cluster_profile_id: string;
  up_layer: number;
  down_cluster_profile_id: string;
  down_layer: number;
}

export interface RefinedMemberPair {
  up: { layer: number; feature_idx: number };
  down: { layer: number; feature_idx: number };
  stats: { pmi: number; lift: number; n_ud: number; n_up: number; n_down: number; n_tokens: number; spearman: number | null };
  p_value: number;
  pooled_p: number;
  replicated: boolean;
}

export interface ClusterEdgeRefinement {
  members_tested: { up: number; down: number };
  pairs_tested: number;
  null_capped: boolean;
  member_pairs: RefinedMemberPair[];
  excluded_members: { layer: number; feature_idx: number; reason: string }[];
  replication_rate: { tested: number; replicated: number };
  evidence_note: string;
}

/** ONE `POST /circuit-discovery/refine-cluster-edge` (CPU statistics; writes nothing). The agent's twin is
 *  `refine_cluster_edge`. */
export function refineClusterEdge(body: ClusterEdgeRefinementRequest): Promise<ClusterEdgeRefinement> {
  return fetchAPI<ClusterEdgeRefinement>('/circuit-discovery/refine-cluster-edge', {
    method: 'POST',
    body: JSON.stringify(body),
  });
}
