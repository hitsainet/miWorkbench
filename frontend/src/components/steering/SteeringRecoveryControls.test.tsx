/**
 * ENH-014 PW3a FR-3a.15 (sweep B 108, 116): "Free steering GPU" (`POST /steering/cleanup`) and "Reset steering"
 * (`POST /steering/reset`) in the Steering panel's header. The panel is mounted (its heavy children stubbed, as
 * OutputWrapping.test.tsx does); the two calls go through the REAL `api/steering` functions over the fetch recorder:
 * exactly ONE request each, no body (FR-3.0.6).
 *
 * Controls (PW3a record): the `<SteeringRecoveryControls …/>` mount removed from SteeringPanel; `run(cleanupGPU)` and
 * `run(resetSteering)` each replaced by nothing: each red here.
 */
import { describe, it, expect, beforeEach, vi } from 'vitest';
import { act, screen, fireEvent, waitFor } from '@testing-library/react';
import { renderWithProviders as render } from '../../test/renderWithProviders';
import { installFetchRecorder } from '../../test/fetchRecorder';
import { useSteeringStore } from '../../stores/steeringStore';

vi.mock('../../api/steering', async (importOriginal) => {
  const real = (await importOriginal()) as Record<string, unknown>;
  return {
    ...real,
    getTaskResult: vi.fn(),
    getSteeringModeStatus: vi.fn().mockResolvedValue({ active: true }),
    getExperiments: vi.fn().mockResolvedValue({ data: [], pagination: {} }),
  };
});
const SAES_STATE = { saes: [], fetchSAEs: () => {} };
vi.mock('../../stores/saesStore', () => ({
  useSAEsStore: (selector?: (s: typeof SAES_STATE) => unknown) => (selector ? selector(SAES_STATE) : SAES_STATE),
}));
const TEMPLATES_STATE = { templates: [], fetchTemplates: () => {}, createTemplate: () => {} };
vi.mock('../../stores/promptTemplatesStore', () => ({
  usePromptTemplatesStore: (selector?: (s: typeof TEMPLATES_STATE) => unknown) =>
    selector ? selector(TEMPLATES_STATE) : TEMPLATES_STATE,
}));
vi.mock('../../hooks/useSteeringWebSocket', () => ({ useSteeringWebSocket: () => ({}) }));
vi.mock('../steering/FeatureSelector', () => ({ FeatureSelector: () => <div /> }));
vi.mock('../steering/GenerationConfig', () => ({ GenerationConfig: () => <div /> }));
vi.mock('../steering/PromptListEditor', () => ({ PromptListEditor: () => <div /> }));
vi.mock('../steering/HazardBanner', () => ({ HazardBanner: () => <div /> }));
vi.mock('../steering/ComparisonPreview', () => ({ ComparisonPreview: () => <div /> }));

import { SteeringPanel } from '../panels/SteeringPanel';

function world() {
  return installFetchRecorder([
    { method: 'POST', path: '/steering/cleanup', body: { message: 'GPU memory released', task_id: 't1', models_unloaded: 1 } },
    { method: 'POST', path: '/steering/reset', body: { message: 'Resilience mechanisms reset', details: {} } },
  ]);
}

async function mount() {
  useSteeringStore.setState({
    selectedSAE: null, selectedFeatures: [], prompts: [''], isGenerating: false, isCombinedGenerating: false,
    currentComparison: null, batchState: null, combinedMode: false, combinedResults: null, recentComparisons: [],
    error: null,
  } as never);
  await act(async () => {
    render(<SteeringPanel />);
  });
}

describe('Steering panel recovery controls', () => {
  beforeEach(() => vi.spyOn(window, 'confirm').mockReturnValue(true));

  it('Free steering GPU posts one cleanup, with no body', async () => {
    const net = world();
    await mount();
    fireEvent.click(screen.getByRole('button', { name: /free steering gpu/i }));
    await waitFor(() => expect(net.to('POST', '/steering/cleanup')).toHaveLength(1));
    expect(net.to('POST', '/steering/cleanup')[0]).toEqual({ method: 'POST', path: '/steering/cleanup', query: '', body: undefined });
    expect(net.to('POST', '/steering/reset')).toEqual([]);
    await screen.findByText('GPU memory released');
  });

  it('Reset steering posts one reset, with no body', async () => {
    const net = world();
    await mount();
    fireEvent.click(screen.getByRole('button', { name: /reset steering/i }));
    await waitFor(() => expect(net.to('POST', '/steering/reset')).toHaveLength(1));
    expect(net.to('POST', '/steering/reset')[0]).toEqual({ method: 'POST', path: '/steering/reset', query: '', body: undefined });
    expect(net.to('POST', '/steering/cleanup')).toEqual([]);
    await screen.findByText('Resilience mechanisms reset');
  });

  it('sends nothing unless the operator confirms', async () => {
    const net = world();
    vi.mocked(window.confirm).mockReturnValue(false);
    await mount();
    fireEvent.click(screen.getByRole('button', { name: /free steering gpu/i }));
    fireEvent.click(screen.getByRole('button', { name: /reset steering/i }));
    await new Promise((r) => setTimeout(r, 20));
    expect(net.calls.filter((c) => c.method === 'POST')).toEqual([]);
  });
});
