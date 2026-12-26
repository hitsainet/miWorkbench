/**
 * GPU-start preflight: asks the backend whether a GPU start would be refused,
 * before anything is filed. The same check runs inside the start route, which
 * answers 409 with the refusals when a precondition fails.
 */
import { fetchAPI } from './client';

export interface PreflightNextStep {
  tool: string;
  arguments: Record<string, unknown>;
  why: string;
}

export interface PreflightFinding {
  code: string;
  message: string;
  next: PreflightNextStep[];
  details: Record<string, unknown>;
}

export interface PreflightResponse {
  action: string;
  ok: boolean;
  known: boolean;
  refusals: PreflightFinding[];
  warnings: PreflightFinding[];
  checked: string[];
}

export async function preflightGpuStart(
  action: string,
  args: Record<string, unknown>,
): Promise<PreflightResponse> {
  return fetchAPI<PreflightResponse>('/gpu-starts/preflight', {
    method: 'POST',
    body: JSON.stringify({ action, args }),
  });
}
