/**
 * 057 FR-057.16, .20 (FTASKS 8.2, 8.4): every steering request carries the page's scope and control-arm
 * setting, and the Generation Config controls set them. Five builders, one test each, so a builder that
 * forgets is not hidden by the others.
 */

import { describe, it, expect, vi, beforeEach } from 'vitest';
import { act, fireEvent, render, screen } from '@testing-library/react';

vi.mock('../../api/steering', () => ({
  submitAsyncComparison: vi.fn(),
  submitAsyncCombined: vi.fn(),
  computeClusterAllocation: vi.fn(),
  submitAsyncSweep: vi.fn(),
  cancelTask: vi.fn().mockResolvedValue({}),
  getExperiments: vi.fn(),
  saveExperiment: vi.fn(),
  deleteExperiment: vi.fn(),
}));

import * as steeringApi from '../../api/steering';
import { GenerationConfig } from './GenerationConfig';
import { useSteeringStore } from '../../stores/steeringStore';
import { useSystemMonitorStore } from '../../stores/systemMonitorStore';
import type { SAE } from '../../types/sae';

const RTX_3090_UUID = 'GPU-247aa582-0d1b-e161-8156-983ed1fefc57';
const TWO_CARDS = {
  gpu_count: 2,
  gpus: [
    { gpu_id: 0, name: 'NVIDIA GeForce RTX 3080 Ti', uuid: 'GPU-f47ba814-49a2-603f-3595-275284140251', total_memory_gb: 12 },
    { gpu_id: 1, name: 'NVIDIA GeForce RTX 3090', uuid: RTX_3090_UUID, total_memory_gb: 24 },
  ],
};

const SAE_FIXTURE = {
  id: 'sae-123',
  name: 'Test SAE',
  model_id: 'model-456',
  architecture: 'standard',
  layer: 6,
  d_model: 768,
  n_features: 4096,
  status: 'ready',
  created_at: '2024-01-01T00:00:00Z',
  updated_at: '2024-01-01T00:00:00Z',
} as unknown as SAE;

const accepted = { task_id: 't-1', status: 'pending' } as never;

/** Let a submit reach the API mock; the resolver it then waits on never settles here. */
const settle = () => act(async () => { await new Promise((r) => setTimeout(r, 80)); });

function select(prompts: string[]) {
  act(() => {
    const store = useSteeringStore.getState();
    store.selectSAE(SAE_FIXTURE);
    store.setPrompts(prompts);
    // Only the fields the request builders read; the rest of AddFeatureInput is display metadata.
    store.addFeature({ feature_idx: 100, layer: 6, strength: 2.0 } as Parameters<typeof store.addFeature>[0]);
  });
}

beforeEach(() => {
  vi.clearAllMocks();
  act(() => {
    useSteeringStore.setState({
      selectedSAE: null,
      selectedFeatures: [],
      prompts: [''],
      isGenerating: false,
      isCombinedGenerating: false,
      isSweeping: false,
      batchState: null,
      taskId: null,
      clusterBudget: null,
      layerBudgets: null,
      combinedMode: false,
      gpu: 'auto',
      steeringScope: 'all',
      controlArms: true,
      sweepControlArms: false,
      error: null,
    });
  });
  useSystemMonitorStore.setState({ gpuList: TWO_CARDS } as never);
  vi.mocked(steeringApi.submitAsyncComparison).mockResolvedValue(accepted);
  vi.mocked(steeringApi.submitAsyncCombined).mockResolvedValue(accepted);
  vi.mocked(steeringApi.submitAsyncSweep).mockResolvedValue(accepted);
});


const lastCall = (fn: unknown) => {
  const calls = vi.mocked(fn as (r: Record<string, unknown>) => unknown).mock.calls;
  return calls[0][0] as Record<string, unknown>;
};

describe('the scope and control-arm controls', () => {
  it('set the store from the panel', () => {
    render(<GenerationConfig />);
    fireEvent.change(screen.getByLabelText('Steering scope'), { target: { value: 'generated' } });
    expect(useSteeringStore.getState().steeringScope).toBe('generated');
    fireEvent.click(screen.getByLabelText('Control arms'));
    expect(useSteeringStore.getState().controlArms).toBe(false);
    fireEvent.click(screen.getByLabelText('Control arms in a sweep'));
    expect(useSteeringStore.getState().sweepControlArms).toBe(true);
  });
});

describe('every steering request carries scope and controls (defaults per Q12)', () => {
  it('compare: scope all, controls on by default', async () => {
    select(['P']);
    void useSteeringStore.getState().generateComparison(true, false).catch(() => {});
    await settle();
    expect(steeringApi.submitAsyncComparison).toHaveBeenCalledTimes(1);
    expect(lastCall(steeringApi.submitAsyncComparison)).toMatchObject({ scope: 'all', controls: true });
  });

  it('compare sends the scope picked in the panel', async () => {
    select(['P']);
    render(<GenerationConfig />);
    fireEvent.change(screen.getByLabelText('Steering scope'), { target: { value: 'generated' } });
    fireEvent.click(screen.getByLabelText('Control arms'));
    void useSteeringStore.getState().generateComparison(true, false).catch(() => {});
    await settle();
    expect(lastCall(steeringApi.submitAsyncComparison)).toMatchObject({ scope: 'generated', controls: false });
  });

  it('combined sends them', async () => {
    select(['P']);
    act(() => { useSteeringStore.getState().setSteeringScope('generated'); });
    void useSteeringStore.getState().generateCombined(true, false).catch(() => {});
    await settle();
    expect(steeringApi.submitAsyncCombined).toHaveBeenCalledTimes(1);
    expect(lastCall(steeringApi.submitAsyncCombined)).toMatchObject({ scope: 'generated', controls: true });
    act(() => { useSteeringStore.setState({ isCombinedGenerating: false }); });
  });

  it('sweep sends them, controls opt-in', async () => {
    select(['P']);
    void useSteeringStore.getState().runStrengthSweep(100, 6, [0.5, 1.0]).catch(() => {});
    await settle();
    expect(steeringApi.submitAsyncSweep).toHaveBeenCalledTimes(1);
    expect(lastCall(steeringApi.submitAsyncSweep)).toMatchObject({ scope: 'all', controls: false });
    act(() => { useSteeringStore.setState({ isSweeping: false }); });
  });

  it('batch Compare sends them', async () => {
    select(['A', 'B']);
    act(() => { useSteeringStore.getState().setSteeringScope('generated'); });
    void useSteeringStore.getState().generateBatchComparison(true, false).catch(() => {});
    await settle();
    expect(lastCall(steeringApi.submitAsyncComparison)).toMatchObject({ scope: 'generated', controls: true });
    act(() => { useSteeringStore.getState().abortBatch(); });
  });

  it('batch Blended sends them', async () => {
    select(['A', 'B']);
    act(() => {
      useSteeringStore.setState({ combinedMode: true });
      useSteeringStore.getState().setSteeringScope('generated');
    });
    void useSteeringStore.getState().generateBatchComparison(true, false).catch(() => {});
    await settle();
    expect(lastCall(steeringApi.submitAsyncCombined)).toMatchObject({ scope: 'generated', controls: true });
    act(() => { useSteeringStore.getState().abortBatch(); });
  });
});
