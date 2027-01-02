/**
 * API client for Steering operations.
 *
 * This module provides functions to interact with the backend Steering API.
 * All functions make REAL HTTP requests to the production backend.
 */

import {
  SteeringComparisonRequest,
  SteeringComparisonResponse,
  SteeringStrengthSweepRequest,
  StrengthSweepResponse,
  SteeringExperiment,
  SteeringExperimentListResponse,
  SteeringExperimentSaveRequest,
  CombinedSteeringRequest,
  CombinedSteeringResponse,
  StagedSteeringSetup,
  StagedSteeringSetupCreate,
} from '../types/steering';
import { fetchAPI, buildQueryString } from './client';

// ============================================================================
// Async Task Types (for Celery-based steering)
// ============================================================================

/**
 * Response from submitting an async steering task.
 */
export interface SteeringTaskResponse {
  task_id: string;
  task_type: 'compare' | 'sweep' | 'combined';
  status: string;
  websocket_channel: string;
  message: string;
  submitted_at: string;
  /** Seconds this task may take (backend services/steering_budget.py): the steering time limit +
   * seconds per token x max_new_tokens x (1 + max_new_tokens/1024) x generations. Absent from a backend older than 2026-12-05. */
  timeout_budget_seconds?: number | null;
}

/**
 * Status of an async steering task.
 */
export interface SteeringTaskStatus {
  task_id: string;
  status: 'pending' | 'started' | 'progress' | 'success' | 'failure' | 'revoked';
  percent: number;
  message: string;
  started_at?: string;
  completed_at?: string;
  error?: string;
}

/**
 * Result of an async steering task.
 */
export interface SteeringResultResponse {
  task_id: string;
  status: SteeringTaskStatus;
  result?: SteeringComparisonResponse | StrengthSweepResponse | CombinedSteeringResponse;
}

/**
 * Response from cancelling a steering task.
 */
export interface SteeringCancelResponse {
  task_id: string;
  status: string;
  message: string;
}

// NOTE: The sync generateComparison() function has been removed.
// Use submitAsyncComparison() instead, which uses the Celery-based async API.
// This prevents zombie GPU processes from blocking model.generate() calls.

// NOTE: The sync runStrengthSweep() function has been removed.
// Use submitAsyncSweep() instead, which uses the Celery-based async API.

/**
 * Get list of saved steering experiments with optional filters.
 */
export async function getExperiments(params?: {
  skip?: number;
  limit?: number;
  search?: string;
  sae_id?: string;
  model_id?: string;
  tag?: string;
}): Promise<SteeringExperimentListResponse> {
  const query = params ? buildQueryString(params) : '';
  const endpoint = `/steering/experiments${query ? `?${query}` : ''}`;
  return fetchAPI<SteeringExperimentListResponse>(endpoint);
}

/**
 * Get a single steering experiment by ID.
 */
export async function getExperiment(id: string): Promise<SteeringExperiment> {
  return fetchAPI<SteeringExperiment>(`/steering/experiments/${id}`);
}

/**
 * Save a steering experiment.
 */
export async function saveExperiment(
  request: SteeringExperimentSaveRequest
): Promise<SteeringExperiment> {
  return fetchAPI<SteeringExperiment>('/steering/experiments', {
    method: 'POST',
    body: JSON.stringify(request),
  });
}

/**
 * Delete a steering experiment.
 */
export async function deleteExperiment(id: string): Promise<{ message: string }> {
  return fetchAPI<{ message: string }>(`/steering/experiments/${id}`, {
    method: 'DELETE',
  });
}

/**
 * Abort an in-progress steering comparison.
 */
export async function abortComparison(comparisonId: string): Promise<{ message: string }> {
  return fetchAPI<{ message: string }>(`/steering/compare/${comparisonId}/abort`, {
    method: 'POST',
  });
}

/**
 * Get the status of an in-progress comparison.
 */
export async function getComparisonStatus(
  comparisonId: string
): Promise<{ status: string; progress: number; message: string | null }> {
  return fetchAPI<{ status: string; progress: number; message: string | null }>(
    `/steering/compare/${comparisonId}/status`
  );
}

// ============================================================================
// Async Steering API (Celery-based with WebSocket progress)
// ============================================================================

/**
 * Submit an async steering comparison task.
 * Returns immediately with task_id. Use WebSocket or polling for results.
 */
export async function submitAsyncComparison(
  request: SteeringComparisonRequest
): Promise<SteeringTaskResponse> {
  return fetchAPI<SteeringTaskResponse>('/steering/async/compare', {
    method: 'POST',
    body: JSON.stringify(request),
  });
}

/**
 * Submit an async strength sweep task.
 * Returns immediately with task_id. Use WebSocket or polling for results.
 */
export async function submitAsyncSweep(
  request: SteeringStrengthSweepRequest
): Promise<SteeringTaskResponse> {
  return fetchAPI<SteeringTaskResponse>('/steering/async/sweep', {
    method: 'POST',
    body: JSON.stringify(request),
  });
}

/**
 * Submit an async combined multi-feature steering task.
 * Applies ALL selected features simultaneously in a single generation pass.
 * Returns immediately with task_id. Use WebSocket or polling for results.
 *
 * Use cases:
 * - Test synergistic effects (e.g., "formal" + "positive" = professional tone)
 * - Create complex behavioral changes with multiple influences
 * - Explore feature interactions and emergent behaviors
 */
export async function submitAsyncCombined(
  request: CombinedSteeringRequest
): Promise<SteeringTaskResponse> {
  return fetchAPI<SteeringTaskResponse>('/steering/async/combined', {
    method: 'POST',
    body: JSON.stringify(request),
  });
}

/**
 * Get the result of an async steering task.
 * Returns status and result (if completed).
 */
export async function getTaskResult(taskId: string): Promise<SteeringResultResponse> {
  return fetchAPI<SteeringResultResponse>(`/steering/async/result/${taskId}`);
}

/**
 * Cancel a pending or running steering task.
 */
export async function cancelTask(taskId: string): Promise<SteeringCancelResponse> {
  return fetchAPI<SteeringCancelResponse>(`/steering/async/task/${taskId}`, {
    method: 'DELETE',
  });
}

// ============================================================================
// GPU Memory Management
// ============================================================================

/**
 * Response from GPU cleanup operation.
 */
export interface SteeringCleanupResponse {
  message: string;
  task_id: string;
  success?: boolean;
  models_unloaded?: number;
  saes_unloaded?: number;
  memory_freed_gb?: number;
  error?: string;
}

/**
 * Release GPU memory held by the steering worker.
 * Unloads all cached models and SAEs from VRAM.
 */
export async function cleanupGPU(): Promise<SteeringCleanupResponse> {
  return fetchAPI<SteeringCleanupResponse>('/steering/cleanup', {
    method: 'POST',
  });
}

/**
 * Reset the steering resilience mechanisms (ENH-014 PW3a FR-3a.15, sweep B 116): closes the circuit breaker that
 * opens after repeated steering failures, so requests flow again. `POST /steering/reset`, no body.
 */
export async function resetSteering(): Promise<{ message: string; details?: Record<string, unknown> }> {
  return fetchAPI<{ message: string; details?: Record<string, unknown> }>('/steering/reset', {
    method: 'POST',
  });
}

// ============================================================================
// Steering Mode Control
// ============================================================================

/**
 * Response from mode status check.
 */
export interface SteeringModeStatusResponse {
  active: boolean;
  worker_pid: number | null;
  gpu_memory_mb: number | null;
}

/**
 * Response from enter steering mode operation.
 */
export interface EnterSteeringModeResponse {
  success: boolean;
  message: string;
  worker_pid: number | null;
  already_active: boolean;
}

/**
 * Response from exit steering mode operation.
 */
export interface ExitSteeringModeResponse {
  success: boolean;
  message: string;
  killed_pid: number | null;
  gpu_memory_before: number | null;
  gpu_memory_after: number | null;
  gpu_memory_freed_mb: number;
  already_inactive: boolean;
}

/**
 * Get current steering mode status.
 * Returns whether steering mode is active (worker running).
 */
export async function getSteeringModeStatus(): Promise<SteeringModeStatusResponse> {
  return fetchAPI<SteeringModeStatusResponse>('/steering/mode');
}

/**
 * Enter steering mode by starting the steering worker.
 * Worker will load models on first use and keep them cached.
 */
export async function enterSteeringMode(): Promise<EnterSteeringModeResponse> {
  return fetchAPI<EnterSteeringModeResponse>('/steering/enter-mode', {
    method: 'POST',
  });
}

/**
 * Exit steering mode by killing the steering worker.
 * Releases ALL GPU memory. Steering will be unavailable until enter-mode is called.
 */
export async function exitSteeringMode(): Promise<ExitSteeringModeResponse> {
  return fetchAPI<ExitSteeringModeResponse>('/steering/exit-mode', {
    method: 'POST',
  });
}

/**
 * Feature 013: server-side cluster strength allocation (IDL-29 formula).
 */
export interface ClusterAllocationMemberInput {
  feature_idx: number;
  layer: number;
  similarity?: number | null;
  activation_frequency?: number | null;
  sign?: 1 | -1;
  /** Feature 015: SAE for THIS member's layer; omitted ⇒ request sae_id. */
  sae_id?: string;
}

/**
 * Feature 015: the endpoint returns a UNION — single-layer clusters get the 013
 * `ClusterAllocation` shape (unchanged); clusters spanning >1 layer get the
 * `MultiLayerAllocation` shape (`layers` map + `hazards`). Discriminate with
 * `isMultiLayerAllocation`.
 */
export async function computeClusterAllocation(body: {
  sae_id: string;
  members: ClusterAllocationMemberInput[];
  group_cohesion?: number | null;
  /** Feature 015: circuit whose validated edges quantify cross-layer hazards. */
  circuit_id?: string;
}): Promise<import('../types/steering').AllocationResponse> {
  return fetchAPI<import('../types/steering').AllocationResponse>('/steering/cluster-allocation', {
    method: 'POST',
    body: JSON.stringify(body),
  });
}


/**
 * 057 FR-057.24: the SAE's cluster-law constants, each with its source, and the default budget (the strength a
 * feature gets when its frequency is unknown). The page holds no copy of these numbers.
 */
export async function getClusterConstants(
  saeId: string,
): Promise<import('../types/steering').ClusterConstantsAnswer> {
  return fetchAPI<import('../types/steering').ClusterConstantsAnswer>(
    `/steering/cluster-constants?sae_id=${encodeURIComponent(saeId)}`,
  );
}

// ============================================================================
// Staged steering setups (operator decision 2026-12-05, "Yes, auto-apply")
// ============================================================================

/** The newest staged setup the page has not applied yet, or null. */
export async function getLatestStagedSetup(): Promise<StagedSteeringSetup | null> {
  const answer = await fetchAPI<{ setup: StagedSteeringSetup | null }>('/steering/staged-setups/latest');
  return answer.setup;
}

/** Mark a staged setup applied, so it is applied once. */
export async function markStagedSetupApplied(id: string): Promise<StagedSteeringSetup> {
  return fetchAPI<StagedSteeringSetup>(`/steering/staged-setups/${id}/apply`, { method: 'POST' });
}

/** Stage a setup on the server (the page's own "Stage setup", parity with MCP `stage_steering_setup`). */
export async function stageSteeringSetup(body: StagedSteeringSetupCreate): Promise<StagedSteeringSetup> {
  return fetchAPI<StagedSteeringSetup>('/steering/staged-setups', { method: 'POST', body: JSON.stringify(body) });
}
