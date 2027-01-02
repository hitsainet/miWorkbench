/**
 * System Monitor API Client
 *
 * This module provides functions for fetching GPU and system metrics from the backend.
 */

import { fetchAPI, buildQueryString } from './client';
import type {
  GPUListResponse,
  GPUMetricsResponse,
  GPUInfoResponse,
  GPUProcessesResponse,
  SystemMetricsResponse,
  DiskUsageResponse,
  NetworkRatesResponse,
  DiskRatesResponse,
  AllMonitoringDataResponse,
  ResourceEstimateRequest,
  ResourceEstimateResponse,
} from '../types/system';

/**
 * Get list of available GPUs.
 *
 * @returns Promise resolving to GPU list with count and info for each GPU
 * @throws {APIError} If request fails or GPU monitoring unavailable (503)
 *
 * @example
 * ```typescript
 * const { gpu_count, gpus } = await getGPUList();
 * console.log(`Found ${gpu_count} GPU(s)`);
 * ```
 */
export async function getGPUList(): Promise<GPUListResponse> {
  return fetchAPI<GPUListResponse>('/system/gpu-list');
}

/**
 * Get current metrics for specified GPU.
 *
 * @param gpuId - GPU index. Required: the endpoint no longer assumes card 0.
 * @returns Promise resolving to GPU metrics
 * @throws {APIError} If request fails or invalid GPU ID (400)
 *
 * @example
 * ```typescript
 * const { metrics } = await getGPUMetrics(0);
 * console.log(`GPU Temp: ${metrics.temperature}°C`);
 * console.log(`GPU Memory: ${metrics.memory.used_percent}%`);
 * ```
 */
export async function getGPUMetrics(gpuId: number): Promise<GPUMetricsResponse> {
  const query = buildQueryString({ gpu_id: gpuId });
  return fetchAPI<GPUMetricsResponse>(`/system/gpu-metrics?${query}`);
}

/**
 * Get current metrics for all available GPUs.
 *
 * @returns Promise resolving to metrics for all GPUs
 * @throws {APIError} If request fails or GPU monitoring unavailable (503)
 *
 * @example
 * ```typescript
 * const { gpu_count, gpus } = await getAllGPUMetrics();
 * gpus.forEach(gpu => {
 *   console.log(`GPU ${gpu.gpu_id}: ${gpu.utilization.gpu}%`);
 * });
 * ```
 */
export async function getAllGPUMetrics(): Promise<{
  gpu_count: number;
  gpus: Array<GPUMetricsResponse['metrics']>;
}> {
  return fetchAPI<{
    gpu_count: number;
    gpus: Array<GPUMetricsResponse['metrics']>;
  }>('/system/gpu-metrics/all');
}

/**
 * Get static information about specified GPU.
 *
 * @param gpuId - GPU index. Required: the endpoint no longer assumes card 0.
 * @returns Promise resolving to GPU information
 * @throws {APIError} If request fails or invalid GPU ID (400)
 *
 * @example
 * ```typescript
 * const { info } = await getGPUInfo(0);
 * console.log(`GPU: ${info.name}`);
 * console.log(`Driver: ${info.driver_version}`);
 * console.log(`CUDA: ${info.cuda_version}`);
 * ```
 */
export async function getGPUInfo(gpuId: number): Promise<GPUInfoResponse> {
  const query = buildQueryString({ gpu_id: gpuId });
  return fetchAPI<GPUInfoResponse>(`/system/gpu-info?${query}`);
}

/**
 * Get list of processes using specified GPU.
 *
 * @param gpuId - GPU index. Required: the endpoint no longer assumes card 0.
 * @returns Promise resolving to GPU processes
 * @throws {APIError} If request fails or invalid GPU ID (400)
 *
 * @example
 * ```typescript
 * const { processes } = await getGPUProcesses(0);
 * console.log(`Active processes: ${processes.length}`);
 * processes.forEach(proc => {
 *   console.log(`PID ${proc.pid}: ${proc.process_name} (${proc.gpu_memory_used_mb} MB)`);
 * });
 * ```
 */
export async function getGPUProcesses(gpuId: number): Promise<GPUProcessesResponse> {
  const query = buildQueryString({ gpu_id: gpuId });
  return fetchAPI<GPUProcessesResponse>(`/system/gpu-processes?${query}`);
}

/**
 * Get current system resource metrics (CPU, RAM, swap, disk I/O, network I/O).
 *
 * @returns Promise resolving to system metrics
 * @throws {APIError} If request fails (500)
 *
 * @example
 * ```typescript
 * const { metrics } = await getSystemMetrics();
 * console.log(`CPU: ${metrics.cpu.percent}%`);
 * console.log(`RAM: ${metrics.ram.used_gb}/${metrics.ram.total_gb} GB`);
 * ```
 */
export async function getSystemMetrics(): Promise<SystemMetricsResponse> {
  return fetchAPI<SystemMetricsResponse>('/system/metrics');
}

/**
 * Get disk usage for specified mount points.
 *
 * @param mountPoints - Comma-separated list of mount points (default: "/,/data/")
 * @returns Promise resolving to disk usage information
 * @throws {APIError} If request fails (500)
 *
 * @example
 * ```typescript
 * const { mount_points } = await getDiskUsage('/,/data/');
 * mount_points.forEach(disk => {
 *   console.log(`${disk.mount_point}: ${disk.used_gb}/${disk.total_gb} GB (${disk.percent}%)`);
 * });
 * ```
 */
export async function getDiskUsage(mountPoints?: string): Promise<DiskUsageResponse> {
  const query = mountPoints ? buildQueryString({ mount_points: mountPoints }) : '';
  return fetchAPI<DiskUsageResponse>(`/system/disk-usage${query ? `?${query}` : ''}`);
}

/**
 * Get current network I/O rates (bytes per second).
 *
 * Note: Rates are calculated based on difference from last call.
 * First call may return 0 or inaccurate values.
 *
 * @returns Promise resolving to network rates
 * @throws {APIError} If request fails (500)
 *
 * @example
 * ```typescript
 * const { network_rates } = await getNetworkRates();
 * console.log(`Upload: ${network_rates.sent_mbps} Mbps`);
 * console.log(`Download: ${network_rates.recv_mbps} Mbps`);
 * ```
 */
export async function getNetworkRates(): Promise<NetworkRatesResponse> {
  return fetchAPI<NetworkRatesResponse>('/system/network-rates');
}

/**
 * Get current disk I/O rates (bytes per second).
 *
 * Note: Rates are calculated based on difference from last call.
 * First call may return 0 or inaccurate values.
 *
 * @returns Promise resolving to disk rates
 * @throws {APIError} If request fails (500)
 *
 * @example
 * ```typescript
 * const { disk_rates } = await getDiskRates();
 * console.log(`Read: ${disk_rates.read_mbps} MB/s`);
 * console.log(`Write: ${disk_rates.write_mbps} MB/s`);
 * ```
 */
export async function getDiskRates(): Promise<DiskRatesResponse> {
  return fetchAPI<DiskRatesResponse>('/system/disk-rates');
}

/**
 * Get all monitoring data in a single call (GPU metrics, system metrics, disk usage, I/O rates).
 *
 * This endpoint is optimized for dashboard views that need all metrics at once.
 * It reduces the number of HTTP requests from 7+ to 1.
 *
 * @param gpuId - GPU index. Omit it to get EVERY card in `gpu.cards`; there is
 *   no default card. With an id the response carries that one card, and an id
 *   that names no card is a 400 rather than a silent fallback to card 0.
 * @returns Promise resolving to all monitoring data
 * @throws {APIError} If request fails (400 unknown card, 503 if GPU monitoring unavailable, 500 for other errors)
 *
 * @example
 * ```typescript
 * const data = await getAllMonitoringData();
 * if (data.gpu && 'cards' in data.gpu) {
 *   data.gpu.cards.forEach((card) => console.log(card.gpu_id, card.metrics.utilization.gpu));
 * }
 * ```
 */
export async function getAllMonitoringData(
  gpuId?: number
): Promise<AllMonitoringDataResponse> {
  if (gpuId === undefined) {
    return fetchAPI<AllMonitoringDataResponse>('/system/all');
  }
  const query = buildQueryString({ gpu_id: gpuId });
  return fetchAPI<AllMonitoringDataResponse>(`/system/all?${query}`);
}

/**
 * Get resource estimate for feature extraction configuration.
 *
 * Estimates RAM, GPU memory, and duration for the specified extraction configuration.
 * Provides recommendations and validates against available system resources.
 *
 * @param request - Resource estimation request parameters
 * @returns Promise resolving to resource estimates and recommendations
 * @throws {APIError} If request fails or training not found (404)
 *
 * @example
 * ```typescript
 * const estimate = await getResourceEstimate({
 *   training_id: 'train_123',
 *   evaluation_samples: 10000,
 *   top_k_examples: 100,
 *   batch_size: 64
 * });
 * console.log(`Estimated RAM: ${estimate.resource_estimates.estimated_ram_gb} GB`);
 * console.log(`Duration: ${estimate.resource_estimates.estimated_duration_minutes} min`);
 * if (estimate.resource_estimates.errors.length > 0) {
 *   console.error('Configuration errors:', estimate.resource_estimates.errors);
 * }
 * ```
 */
export async function getResourceEstimate(
  request: Omit<ResourceEstimateRequest, 'training_id'> & { training_id: string }
): Promise<ResourceEstimateResponse> {
  const query = buildQueryString({
    training_id: request.training_id,
    evaluation_samples: request.evaluation_samples,
    top_k_examples: request.top_k_examples,
    ...(request.batch_size !== undefined && { batch_size: request.batch_size }),
    ...(request.num_workers !== undefined && { num_workers: request.num_workers }),
    ...(request.db_commit_batch !== undefined && {
      db_commit_batch: request.db_commit_batch,
    }),
  });
  return fetchAPI<ResourceEstimateResponse>(`/system/resource-estimate?${query}`);
}

/** One compute process on a card that is not miWorkbench's (2026-12-17). */
export interface GpuOtherProcess {
  pid: number | null;
  used_mib: number | null;
  owner: string;
}

/** One card of `GET /operations/gpu-status` (the fields the occupancy panel reads). */
export interface GpuStatusCard {
  uuid: string;
  name: string;
  memory: { total_mib: number; used_mib: number; free_mib: number };
  in_use: boolean;
  in_use_by: string[];
  informational?: string[];
  other_processes: GpuOtherProcess[] | null;
  foreign_memory_mib: number | null;
  foreign_memory_reason: string | null;
  /** null when foreign memory is unknown: never read that as free. */
  occupied_by_others: boolean | null;
}

export interface GpuStatusResponse {
  cards: GpuStatusCard[];
  card_count: number;
  reason: string | null;
}

/**
 * Live per-card state by UUID, with the memory other apps on the card hold
 * (`foreign_memory_mib`, `occupied_by_others`): the same answer as the MCP tool
 * `get_gpu_status`.
 */
export async function getGpuStatus(): Promise<GpuStatusResponse> {
  return fetchAPI<GpuStatusResponse>('/operations/gpu-status');
}

/** What `POST /analysis/cleanup` (MCP `release_analysis_gpu`) freed, in GB as the card sees it. */
export interface AnalysisGpuCleanup {
  cleaned: boolean;
  vram_before_gb: number;
  vram_after_gb: number;
  vram_freed_gb: number;
  message?: string;
  error?: string;
}

/**
 * Free the GPU memory miWorkbench's API holds in idle model caches (a J-lens readout's resident
 * model, the logit-lens and ablation models). The same call as the MCP tool `release_analysis_gpu`.
 */
export async function releaseAnalysisGpu(): Promise<AnalysisGpuCleanup> {
  return fetchAPI<AnalysisGpuCleanup>('/analysis/cleanup', { method: 'POST' });
}
