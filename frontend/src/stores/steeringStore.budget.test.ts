/**
 * The page waits for each steering task's OWN budget (2026-12-05).
 *
 * Raising max_new_tokens made Compare fail at a fixed 300 s while the work grows with tokens x
 * generations. The backend returns `timeout_budget_seconds` with the task; every resolver (batch
 * Compare, batch Blended, sweep, combined) must wait that long plus the margin, then fail with a
 * message naming the limit and the settings. No task here ever completes: the clock decides.
 */
import { describe, it, expect, beforeEach, afterEach, vi } from 'vitest';
import { act } from '@testing-library/react';
import { useSteeringStore } from './steeringStore';
import { DEFAULT_GENERATION_PARAMS } from '../types/steering';
import type { SAE } from '../types/sae';
import { BUDGET_MARGIN_SECONDS, PER_TOKEN_SETTING_LABEL } from '../utils/steeringBudget';

vi.mock('../api/steering', () => ({
  submitAsyncComparison: vi.fn(),
  submitAsyncCombined: vi.fn(),
  submitAsyncSweep: vi.fn(),
  cancelTask: vi.fn(),
  computeClusterAllocation: vi.fn(),
  getExperiments: vi.fn(),
  saveExperiment: vi.fn(),
  deleteExperiment: vi.fn(),
  getAsyncTaskResult: vi.fn(),
}));
import * as api from '../api/steering';

// Far past the former fixed limits (300 s per prompt / sweep, 230 s combined).
const BUDGET_S = 1200;
const WAIT_MS = (BUDGET_S + BUDGET_MARGIN_SECONDS) * 1000;
const sae = { id: 'sae-1', name: 'SAE', model_id: 'm-1', layer: 6, status: 'ready' } as unknown as SAE;

function setup() {
  let n = 0;
  const task = (type: string) => (async () => {
    n += 1;
    return { task_id: `t-${n}`, task_type: type, status: 'pending', websocket_channel: '', message: '',
      submitted_at: '', timeout_budget_seconds: BUDGET_S };
  }) as never;
  vi.mocked(api.submitAsyncComparison).mockImplementation(task('compare'));
  vi.mocked(api.submitAsyncCombined).mockImplementation(task('combined'));
  vi.mocked(api.submitAsyncSweep).mockImplementation(task('sweep'));
  vi.mocked(api.cancelTask).mockResolvedValue({} as never);
  act(() => {
    useSteeringStore.setState({
      selectedSAE: sae, selectedFeatures: [], prompts: ['one'],
      generationParams: { ...DEFAULT_GENERATION_PARAMS, max_new_tokens: 2048 }, advancedParams: null,
      isGenerating: false, isSweeping: false, isCombinedGenerating: false, combinedMode: false,
      taskId: null, batchState: null, error: null, clusterContext: null, intensity: 1,
    } as never);
    useSteeringStore.getState().addFeature({ feature_idx: 100, layer: 6, strength: 1.5 } as never);
  });
}

async function advance(ms: number) {
  await act(async () => {
    await vi.advanceTimersByTimeAsync(ms);
  });
}

describe('steering resolvers wait for the task budget', () => {
  beforeEach(() => {
    vi.useFakeTimers();
    vi.clearAllMocks();
    setup();
  });
  afterEach(() => {
    vi.useRealTimers();
  });

  for (const blended of [false, true]) {
    it(`a ${blended ? 'Blended' : 'Compare'} batch prompt outlives 300 s and fails only at its budget`, async () => {
      act(() => useSteeringStore.setState({ combinedMode: blended } as never));
      const done = useSteeringStore.getState().generateBatchComparison(true, true);
      await advance(WAIT_MS - 1_000);
      expect(useSteeringStore.getState().batchState?.results[0].status).toBe('running');
      expect(api.cancelTask).not.toHaveBeenCalled();
      await advance(2_000);
      await done;
      const r = useSteeringStore.getState().batchState!.results[0];
      expect(r.status).toBe('failed');
      expect(r.error).toContain(`${BUDGET_S} s`);
      expect(r.error).toContain(PER_TOKEN_SETTING_LABEL);
      expect(api.cancelTask).toHaveBeenCalledTimes(1);
    });
  }

  it('a sweep waits for its budget', async () => {
    const p = useSteeringStore.getState().runStrengthSweep(100, 6, [1, 2]).catch((e: Error) => e);
    await advance(WAIT_MS - 1_000);
    expect(useSteeringStore.getState().isSweeping).toBe(true);
    await advance(2_000);
    const err = (await p) as Error;
    expect(err.message).toContain(`${BUDGET_S} s`);
    expect(useSteeringStore.getState().error).toContain(PER_TOKEN_SETTING_LABEL);
    expect(api.cancelTask).toHaveBeenCalledTimes(1);
  });

  it('a combined generation waits for its budget, then cancels the task', async () => {
    const p = useSteeringStore.getState().generateCombined(true, true).catch((e: Error) => e);
    await advance(WAIT_MS - 1_000);
    expect(useSteeringStore.getState().isCombinedGenerating).toBe(true);
    await advance(2_000);
    const err = (await p) as Error;
    expect(err.message).toContain(`${BUDGET_S} s`);
    expect(useSteeringStore.getState().error).toContain(PER_TOKEN_SETTING_LABEL);
    expect(useSteeringStore.getState().isCombinedGenerating).toBe(false);
    expect(api.cancelTask).toHaveBeenCalledTimes(1);
  });

  // 2026-12-05 review: batch and single Blended share the resolver slots. Single Blended
  // during a Blended batch superseded the batch's prompt (its GPU task ran on unread), and the
  // batch's cleanup then deleted the new resolver without rejecting it: a hang with no timer.
  it('single Blended is refused while a batch runs, and the batch prompt is untouched', async () => {
    act(() => useSteeringStore.setState({ combinedMode: true } as never));
    const done = useSteeringStore.getState().generateBatchComparison(true, true);
    await advance(1_000);
    const err = await useSteeringStore.getState().generateCombined(true, true).catch((e: Error) => e);
    expect((err as Error).message).toContain('already running');
    expect(api.submitAsyncCombined).toHaveBeenCalledTimes(1);
    await advance(WAIT_MS);
    await done;
    // The batch prompt failed at ITS budget, not as "Superseded".
    expect(useSteeringStore.getState().batchState!.results[0].error).toContain(`${BUDGET_S} s`);
  });

  it('a batch is refused while single Blended runs', async () => {
    const p = useSteeringStore.getState().generateCombined(true, true).catch((e: Error) => e);
    await advance(1_000);
    await useSteeringStore.getState().generateBatchComparison(true, true);
    expect(api.submitAsyncComparison).not.toHaveBeenCalled();
    expect(api.submitAsyncCombined).toHaveBeenCalledTimes(1);
    expect(useSteeringStore.getState().isCombinedGenerating).toBe(true);
    await advance(WAIT_MS);
    expect(((await p) as Error).message).toContain(`${BUDGET_S} s`);
  });

  // Pre-existing fix in single Blended (2026-12-05): the resolver must exist BEFORE the task id is
  // published, because SteeringTaskWatcher subscribes on that id and a completion delivered at once
  // must find something waiting. Simulate the watcher: complete the instant the id appears.
  it('single Blended resolves a completion delivered the moment its task id is published', async () => {
    const result = { combined_id: 't-1', features_applied: [] } as never;
    // The watcher delivers a task's completion ONCE, so do this exactly once.
    let delivered = false;
    const unsub = useSteeringStore.subscribe((state) => {
      if (!delivered && state.taskId === 't-1') {
        delivered = true;
        useSteeringStore.getState().handleAsyncCompleted(result);
      }
    });
    try {
      const p = useSteeringStore.getState().generateCombined(true, true).catch((e: Error) => e);
      await advance(1_000);
      expect(await p).toBe(result);
      expect(useSteeringStore.getState().isCombinedGenerating).toBe(false);
      expect(api.cancelTask).not.toHaveBeenCalled();
    } finally {
      unsub();
    }
  });
});
