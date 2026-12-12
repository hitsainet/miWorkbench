/**
 * Types for cross-feature grouping (Feature 010).
 * Mirrors backend/src/schemas/feature_group.py.
 */

export type GroupingIndexStatus = 'none' | 'pending' | 'computing' | 'completed' | 'failed' | 'cancelled';

export interface GroupingParams {
  context_window?: number;
  similarity_threshold?: number;
  top_examples?: number;
  min_group_size?: number;
}

export interface GroupingStatusResponse {
  status: GroupingIndexStatus;
  run_id: string | null;
  progress: number | null;
  params: Record<string, unknown> | null;
  feature_count: number | null;
  group_count: number | null;
  error_message: string | null;
  computed_at: string | null;
}

export interface FeatureGroupSummary {
  group_id: string;
  normalized_token: string;
  display_token: string;
  member_count: number;
  cohesion: number;
  sample_labels: string[];
}

export interface FeatureGroupListResponse {
  groups: FeatureGroupSummary[];
  total: number;
  limit: number;
  offset: number;
  index_status: string;
}

export interface FeatureGroupMember {
  feature_id: string;
  neuron_index: number;
  name: string;
  category: string | null;
  label_source: string | null;
  star_color: string | null;
  is_favorite: boolean;
  max_activation: number | null;
  activation_frequency: number | null;
  similarity: number;
  context_snippet: string | null;
}

export interface FeatureGroupDetail {
  group_id: string;
  normalized_token: string;
  display_token: string;
  cohesion: number;
  member_count: number;
  members: FeatureGroupMember[];
}

export interface RelatedFeature {
  feature_id: string;
  neuron_index: number | null;
  name: string | null;
  category: string | null;
  score: number;
  link_types: Array<'shared_token' | 'context' | 'correlation'>;
}

export interface RelatedFeaturesResponse {
  seed_feature_id: string;
  related: RelatedFeature[];
}

export interface FeatureGroupsProgressEvent {
  extraction_id: string;
  progress: number;
  stage: string;
}

export interface ApprovalRequest {
  id: string;
  tool_name: string;
  payload: Record<string, unknown>;
  status: 'pending' | 'approved' | 'denied' | 'expired' | 'consumed' | 'failed';
  reason: string | null;
  steering_task_id: string | null;
  created_at: string | null;
  resolved_at: string | null;
  /** Feature 034: when a caller-executed approval (miServer model load) was spent. */
  consumed_at?: string | null;
  /** ENH-008: who asked — the agent's name ("mcp"), or "operator" for a request filed from the UI. */
  requested_by?: string | null;
  /** ENH-008: "operator" on approve or reject, "system" when a pending request expired. */
  decided_by?: string | null;
  /** ENH-008: when it lapses if nothing happens; null when it cannot (steering, decided). */
  expires_at?: string | null;
  /** ENH-006 D81: shared by every request approved in one "Approve all" batch; null otherwise. */
  batch_id?: string | null;
  /** ENH-006 G15: what the asking tool forecast when it filed the request (beside the payload, never in it). */
  forecast?: ApprovalForecast | null;
  /** ENH-015 FR-7: for `mcp_client_connect` only, the request as the contract's `ClientConnectionApproval`. */
  client_connection?: ClientConnection | null;
}

/** ENH-015 (contract `ClientConnectionApproval`): who wants to connect, from where, and where the code goes. */
export interface ClientConnection {
  client_id: string;
  client_name: string;
  redirect_uri: string;
  redirect_is_loopback: boolean;
  warnings: string[];
  source_address: string;
  forwarded_for?: string;
  user_agent: string;
  scope: string;
  resource: string;
  issuer: string;
  requested_at: string;
  expires_at: string;
}

/** ENH-006 G15: a probe run's time forecast as filed on its approval request. */
export interface ApprovalTimeForecast {
  /** False: nothing measured to forecast from (or the forecast could not run); `summary` says which. */
  forecast: boolean;
  /** The one line the operator reads before approving. */
  summary: string;
  /** Rows the evaluating stage scores, after `eval_max_rows`; null when a set's size is unknown. */
  eval_rows?: number | null;
  eval_max_rows?: number | null;
  eval_rows_by_set?: Record<string, number | null>;
  seconds?: { low: number; typical: number; high: number } | null;
  complete?: boolean | null;
}

/** ENH-010 044: what `capture_wsp_heldout` read about the GPU when it filed (its preflight), beside the payload. */
export interface ApprovalGpuForecast {
  /** The one line the operator reads: the card that can take it, or why none can. */
  summary?: string | null;
  /** False: free memory could not be read (no GPU visible, or the model's size unknown). */
  checked?: boolean | null;
  fits?: boolean | null;
  required_mb?: number | null;
  requested?: string | null;
  card?: { index?: number; uuid?: string; name?: string; total_mb?: number; free_mb?: number } | null;
  model_id?: string | null;
  quantization?: string | null;
}

/** ENH-010 044: the held-out sets a capture request names, with their rows. */
export interface ApprovalCaptureSet {
  dataset_id?: string;
  role?: string;
  rows?: number;
  would_run?: boolean;
}

export interface ApprovalForecast {
  time?: ApprovalTimeForecast | null;
  gpu?: ApprovalGpuForecast | null;
  sets?: ApprovalCaptureSet[] | null;
}
