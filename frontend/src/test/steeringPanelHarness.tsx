/**
 * Shared test harness for the ENH-014 PW3c steering tests (StrengthSweepCard, SavedExperimentsList): render the REAL
 * SteeringPanel with the real store and the real `api/steering.ts`, spying only on `fetch`. Widgets that are not under
 * test are stubbed by the test files themselves (vi.mock is hoisted per file).
 */

import { vi } from 'vitest';
import { act, render } from '@testing-library/react';
import { SteeringPanel } from '../components/panels/SteeringPanel';
import { useSteeringStore } from '../stores/steeringStore';
import type { SAE } from '../types/sae';

export const BASE = 'http://localhost:8000/api/v1';

export const SAE_FIXTURE = {
  id: 'sae-1', name: 'Test SAE', model_id: 'm-1', layer: 6, status: 'ready',
} as unknown as SAE;

export const json = (body: unknown, status = 200) =>
  new Response(JSON.stringify(body), { status, headers: { 'Content-Type': 'application/json' } });

export type Call = { url: string; method: string; body: unknown };
export function recorded(spy: ReturnType<typeof vi.spyOn>): Call[] {
  return spy.mock.calls.map(([u, i]) => {
    const init = (i ?? {}) as RequestInit;
    return { url: String(u), method: init.method ?? 'GET', body: init.body ? JSON.parse(String(init.body)) : undefined };
  });
}

/** The panel's own mount read (the steering-mode status), which is not under test here. */
export const MODE_STATUS = `${BASE}/steering/mode`;

/** The panel's other mount read: the newest staged steering setup (2026-12-05), applied when there is one. */
export const STAGED_LATEST = `${BASE}/steering/staged-setups/latest`;

export async function mountPanel(state: Record<string, unknown>) {
  useSteeringStore.setState({
    selectedSAE: SAE_FIXTURE,
    selectedFeatures: [],
    prompts: ['Tell me a story'],
    isGenerating: false,
    isCombinedGenerating: false,
    isSweeping: false,
    sweepResults: null,
    currentComparison: null,
    batchState: null,
    combinedMode: false,
    combinedResults: null,
    recentComparisons: [],
    experiments: [],
    experimentsLoading: false,
    error: null,
    taskId: null,
    clusterContext: null,
    clusterBudget: null,
    layerBudgets: null,
    stagedSetupNotice: null,
    previousSetup: null,
    appliedStagedSetupId: null,
    ...state,
  } as never);
  let unmount = () => {};
  await act(async () => {
    unmount = render(<SteeringPanel />).unmount;
  });
  return unmount;
}
