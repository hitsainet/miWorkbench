/**
 * ENH-014 PW3c FR-3c.14 (sweep row B 106): a strength-sweep control on the Steering panel.
 *
 * `steeringStore.runStrengthSweep` posted `POST /steering/async/sweep` (the route of the MCP tool `steer_sweep`) and
 * nothing called it. This renders the REAL SteeringPanel, the real store and the real `api/steering.ts`, spying only on
 * `fetch`; completion is delivered the way SteeringTaskWatcher delivers it (`handleAsyncCompleted`).
 *
 * NEGATIVE CONTROLS (PW3c review notes):
 *   N1 delete `await runStrengthSweep(chosen.feature_idx, chosen.layer, strengths);` -> the sweep test fails
 *   N2 delete the `<StrengthSweepCard />` mount line in SteeringPanel                 -> every test here fails
 */

import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import { act, fireEvent, screen } from '@testing-library/react';

vi.mock('../../config/api', () => ({ API_BASE_URL: 'http://localhost:8000', WS_URL: '', WS_PATH: '/ws/socket.io' }));
const SAES_STATE = { saes: [], fetchSAEs: () => {} };
vi.mock('../../stores/saesStore', () => ({
  useSAEsStore: (selector?: (s: typeof SAES_STATE) => unknown) => (selector ? selector(SAES_STATE) : SAES_STATE),
}));
const TEMPLATES_STATE = { templates: [], fetchTemplates: () => {}, createTemplate: () => {} };
vi.mock('../../stores/promptTemplatesStore', () => ({
  usePromptTemplatesStore: (selector?: (s: typeof TEMPLATES_STATE) => unknown) =>
    selector ? selector(TEMPLATES_STATE) : TEMPLATES_STATE,
}));
vi.mock('../steering/FeatureSelector', () => ({ FeatureSelector: () => <div /> }));
vi.mock('../steering/GenerationConfig', () => ({ GenerationConfig: () => <div /> }));
vi.mock('../steering/PromptListEditor', () => ({ PromptListEditor: () => <div /> }));
vi.mock('../steering/HazardBanner', () => ({ HazardBanner: () => <div /> }));
vi.mock('../steering/ComparisonPreview', () => ({ ComparisonPreview: () => <div /> }));

import { BASE, MODE_STATUS, STAGED_LATEST, json, mountPanel, recorded } from '../../test/steeringPanelHarness';
import { useSteeringStore } from '../../stores/steeringStore';
import { parseStrengths } from './StrengthSweepCard';
import type { StrengthSweepResponse } from '../../types/steering';

const GEN = { max_new_tokens: 64, temperature: 0.7, top_p: 0.9, top_k: 50, num_samples: 1, seed: 42 };
const FEATURE = (over: Record<string, unknown> = {}) => ({
  instance_id: 'inst-1', feature_idx: 100, layer: 6, strength: 2, label: 'dragons', color: 'teal', feature_id: null,
  ...over,
});

const SWEEP_RESULT: StrengthSweepResponse = {
  sweep_id: 'sw-1', sae_id: 'sae-1', model_id: 'm-1', prompt: 'Tell me a story', feature_idx: 100, layer: 6,
  unsteered: { text: 'Once upon a time.', metrics: null },
  results: [
    { strength: 0, text: 'Once upon a time, plain.', metrics: null },
    { strength: 5, text: 'Once upon a time, a dragon.', metrics: { perplexity: 4.2, coherence: null, behavioral_score: null, token_count: 12, generation_time_ms: 80 } },
    { strength: 10, text: 'Dragons dragons dragons.', metrics: null },
  ],
  total_time_ms: 900, created_at: '2026-11-30T00:00:00Z',
};

describe('Steering panel — strength sweep (B 106)', () => {
  let fetchSpy: ReturnType<typeof vi.spyOn>;

  beforeEach(() => {
    fetchSpy = vi.spyOn(globalThis, 'fetch').mockImplementation(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      if (url === MODE_STATUS) return json({ active: false });
      if (url === STAGED_LATEST) return json({ setup: null });
      if (url === `${BASE}/steering/async/sweep` && init?.method === 'POST') return json({ task_id: 'task-sw-1', status: 'pending' });
      return json({ detail: `unexpected ${url}` }, 500);
    });
  });
  afterEach(() => {
    fetchSpy.mockRestore();
    act(() => useSteeringStore.setState({ isSweeping: false, sweepResults: null, taskId: null } as never));
  });

  it('posts ONE sweep with the exact body, then shows the baseline and each strength', async () => {
    await mountPanel({ selectedFeatures: [FEATURE()], gpu: 'auto', generationParams: GEN });

    // Starts from the feature's own strength (2): off, half, as set, double.
    const strengths = screen.getByLabelText(/^Strengths/) as HTMLInputElement;
    expect(strengths.value).toBe('0, 1, 2, 4');
    fireEvent.change(strengths, { target: { value: '0, 5, 10' } });

    await act(async () => {
      fireEvent.click(screen.getByRole('button', { name: 'Run strength sweep' }));
      await new Promise((r) => setTimeout(r, 0));
    });
    expect(screen.getByRole('button', { name: 'Sweeping…' })).toBeDisabled();

    const posts = recorded(fetchSpy).filter((c) => c.method !== 'GET');
    expect(posts).toEqual([{
      url: `${BASE}/steering/async/sweep`,
      method: 'POST',
      body: {
        gpu: 'auto', sae_id: 'sae-1', prompt: 'Tell me a story', feature_idx: 100, layer: 6,
        strength_values: [0, 5, 10], generation_params: GEN,
        scope: 'all', controls: false, // 057: the page's scope; sweep control arms are opt-in
      },
    }]);
    expect(recorded(fetchSpy).map((c) => `${c.method} ${c.url}`)).toEqual([
      `GET ${MODE_STATUS}`,
      `GET ${STAGED_LATEST}`,
      `POST ${BASE}/steering/async/sweep`,
    ]);

    // SteeringTaskWatcher's delivery of the finished task.
    await act(async () => {
      useSteeringStore.getState().handleAsyncCompleted(SWEEP_RESULT);
      await new Promise((r) => setTimeout(r, 0));
    });
    const results = await screen.findByTestId('sweep-results');
    expect(results).toHaveTextContent('Feature #100 · L6 at 3 strengths');
    expect(results).toHaveTextContent('Once upon a time.');
    expect(results).toHaveTextContent('Strength 5');
    expect(results).toHaveTextContent('Once upon a time, a dragon.');
    expect(results).toHaveTextContent('perplexity 4.20');
    expect(results).toHaveTextContent('Dragons dragons dragons.');
  });

  it('sweeps the feature chosen, not the first one', async () => {
    await mountPanel({
      selectedFeatures: [FEATURE(), FEATURE({ instance_id: 'inst-2', feature_idx: 7, layer: 6, strength: 10 })],
      gpu: 'auto', generationParams: GEN,
    });
    fireEvent.change(screen.getByLabelText('Feature to sweep'), { target: { value: 'inst-2' } });
    expect((screen.getByLabelText(/^Strengths/) as HTMLInputElement).value).toBe('0, 5, 10, 20');
    await act(async () => {
      fireEvent.click(screen.getByRole('button', { name: 'Run strength sweep' }));
      await new Promise((r) => setTimeout(r, 0));
    });
    const posts = recorded(fetchSpy).filter((c) => c.method === 'POST');
    expect(posts).toHaveLength(1);
    expect(posts[0].body).toMatchObject({ feature_idx: 7, strength_values: [0, 5, 10, 20] });
  });

  it('refuses fewer than two or non-numeric strengths without sending', async () => {
    await mountPanel({ selectedFeatures: [FEATURE()], gpu: 'auto', generationParams: GEN });
    fireEvent.change(screen.getByLabelText(/^Strengths/), { target: { value: '5' } });
    await act(async () => {
      fireEvent.click(screen.getByRole('button', { name: 'Run strength sweep' }));
    });
    expect(screen.getByText('Give 2 to 10 numeric strengths')).toBeInTheDocument();
    fireEvent.change(screen.getByLabelText(/^Strengths/), { target: { value: '1, x' } });
    await act(async () => {
      fireEvent.click(screen.getByRole('button', { name: 'Run strength sweep' }));
    });
    expect(recorded(fetchSpy).filter((c) => c.method === 'POST')).toEqual([]);
  });

  it('is absent without a selected feature, and offers no feature from another layer\'s SAE', async () => {
    await mountPanel({ selectedFeatures: [FEATURE({ sae_id: 'sae-other-layer' })] });
    expect(screen.queryByRole('button', { name: 'Run strength sweep' })).not.toBeInTheDocument();
  });
});

describe('parseStrengths', () => {
  it('reads numbers split on commas or spaces; null on any non-number', () => {
    expect(parseStrengths('0, -2.5 10')).toEqual([0, -2.5, 10]);
    expect(parseStrengths('1, two')).toBeNull();
  });
});
