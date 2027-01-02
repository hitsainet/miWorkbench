/**
 * Staged steering setups (operator decision 2026-12-05, "Yes, auto-apply"): the REAL SteeringPanel, the real store
 * and the real `api/steering.ts`, spying only on `fetch`.
 *
 * The operator's demo is staged by an MCP agent; opening the page applies it (3 features x 4 strengths, Compare, the
 * five prompts), marks it applied ONCE, turns steering on, and shows the banner. "Restore previous setup" brings the
 * browser's setup back. "Stage setup" posts the page's own setup (parity with MCP `stage_steering_setup`).
 *
 * NEGATIVE CONTROLS (0xcc/reviews/staged_steering_controls_2026-12-05.md):
 *   C3 delete `useStagedSetupLoader(ensureSteeringOn);` in SteeringPanel -> the apply test fails
 */

import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import { act, fireEvent, render, screen, waitFor } from '@testing-library/react';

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
import { SteeringPanel } from '../panels/SteeringPanel';

const SETUP_ID = '3f0c6a52-8a3b-4c1e-9d0e-2b7a1c4d5e6f';
const PROMPTS = ['One.', 'One two.', 'One two three.', 'One two three four.', 'One two three four five.'];
const STRENGTHS = [10, 40, 80, 120];
const SETUP = {
  id: SETUP_ID, model_id: 'm_gemma_it', sae_id: 'sae_gemma20', sae_name: '20-gemmascope-res-16k', layer: 20,
  features: [
    { feature_idx: 11859, layer: 20, label: 'Yelling', strengths: STRENGTHS },
    { feature_idx: 1555, layer: 20, label: 'humor', strengths: STRENGTHS },
    { feature_idx: 2292, layer: 20, label: 'British English', strengths: STRENGTHS },
  ],
  prompts: PROMPTS, prompt_template_id: 't1', prompt_template_name: 'Test_Increasing_Structure',
  generation_params: { max_new_tokens: 100, temperature: 0.7, top_p: 0.9, top_k: 50, num_samples: 1, seed: null },
  combined_mode: false, steering_on: true, staged_by: 'mcp', note: null, created_at: '2026-12-05T00:00:00Z',
  applied_at: null,
};
const GEMMA_SAE = { id: 'sae_gemma20', name: '20-gemmascope-res-16k', model_id: 'm_gemma_it', layer: 20, status: 'ready' };
const APPLY = `${BASE}/steering/staged-setups/${SETUP_ID}/apply`;
const ENTER = `${BASE}/steering/enter-mode`;

describe('Steering panel — staged setups', () => {
  let fetchSpy: ReturnType<typeof vi.spyOn>;
  let latest: unknown;

  beforeEach(() => {
    latest = SETUP;
    fetchSpy = vi.spyOn(globalThis, 'fetch').mockImplementation(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      const method = init?.method ?? 'GET';
      if (url === MODE_STATUS) return json({ active: false, worker_pid: null, gpu_memory_mb: null });
      if (url === STAGED_LATEST) return json({ setup: latest });
      if (url === `${BASE}/saes/sae_gemma20`) return json(GEMMA_SAE);
      if (url === APPLY && method === 'POST') return json({ ...SETUP, applied_at: '2026-12-05T00:01:00Z' });
      if (url === ENTER && method === 'POST') return json({ success: true, message: 'ok' });
      if (url === `${BASE}/steering/staged-setups` && method === 'POST') return json({ ...SETUP, staged_by: 'ui' }, 201);
      return json({ detail: `unexpected ${method} ${url}` }, 500);
    });
  });
  afterEach(() => fetchSpy.mockRestore());

  it('applies the newest staged setup on open, marks it applied once, turns steering on and shows the banner', async () => {
    await mountPanel({ _hasHydrated: true, prompts: ['my own prompt'], selectedFeatures: [] });
    await screen.findByText('Staged setup from mcp applied — press Generate');

    const s = useSteeringStore.getState();
    expect(s.selectedSAE?.id).toBe('sae_gemma20');
    expect(s.selectedFeatures.map((f) => [f.feature_idx, f.layer, f.label, f.strength, f.additional_strengths]))
      .toEqual([
        [11859, 20, 'Yelling', 10, [40, 80, 120]],
        [1555, 20, 'humor', 10, [40, 80, 120]],
        [2292, 20, 'British English', 10, [40, 80, 120]],
      ]);
    expect(s.prompts).toEqual(PROMPTS);
    expect(s.combinedMode).toBe(false); // Compare: each feature and strength against the baseline
    expect(s.generationParams.max_new_tokens).toBe(100);

    await waitFor(() => expect(recorded(fetchSpy).filter((c) => c.url === ENTER)).toHaveLength(1));
    const calls = recorded(fetchSpy);
    expect(calls.filter((c) => c.url === APPLY)).toEqual([{ url: APPLY, method: 'POST', body: undefined }]);
    expect(calls.filter((c) => c.url === STAGED_LATEST)).toHaveLength(1);

    // Restore brings the browser's own setup back and drops the banner.
    await act(async () => {
      fireEvent.click(screen.getByRole('button', { name: /Restore previous setup/ }));
    });
    expect(useSteeringStore.getState().prompts).toEqual(['my own prompt']);
    expect(useSteeringStore.getState().selectedFeatures).toEqual([]);
    expect(screen.queryByText(/press Generate/)).toBeNull();
  });

  it('changes nothing when no setup is staged', async () => {
    latest = null;
    await mountPanel({ _hasHydrated: true, prompts: ['my own prompt'] });
    await waitFor(() => expect(recorded(fetchSpy).map((c) => c.url)).toContain(STAGED_LATEST));
    expect(useSteeringStore.getState().prompts).toEqual(['my own prompt']);
    expect(recorded(fetchSpy).filter((c) => c.method === 'POST')).toEqual([]);
    expect(screen.queryByText(/press Generate/)).toBeNull();
  });

  it('"Stage setup" posts the page\'s own setup', async () => {
    latest = null;
    await mountPanel({
      _hasHydrated: true,
      prompts: ['a', ' '],
      selectedFeatures: [{ instance_id: 'i1', feature_idx: 7, layer: 6, strength: 5, additional_strengths: [9],
        label: 'x', color: 'teal', feature_id: null }],
    });
    await act(async () => {
      fireEvent.click(screen.getByRole('button', { name: 'Stage setup' }));
    });
    const posted = recorded(fetchSpy).filter((c) => c.url === `${BASE}/steering/staged-setups`);
    expect(posted).toHaveLength(1);
    expect(posted[0].body).toMatchObject({
      sae: 'sae-1', features: [{ feature_idx: 7, layer: 6, label: 'x', strengths: [5, 9] }], prompts: ['a'],
      combined_mode: false, staged_by: 'ui',
    });
  });

  it('one Generate after the apply sends 3 features x 4 strengths vs baseline for prompt 1 of 5, nothing stale', async () => {
    // A browser with a stale cluster session (λ 0.5 under a budget) and its own advanced params.
    await mountPanel({
      _hasHydrated: true, prompts: ['my own prompt'], selectedFeatures: [], intensity: 0.5,
      clusterBudget: { total: 1 }, advancedParams: { repetition_penalty: 1.9, presence_penalty: 0,
        frequency_penalty: 0, do_sample: false, stop_sequences: ['.'] },
    });
    await screen.findByText('Staged setup from mcp applied — press Generate');
    fetchSpy.mockImplementation(async (input: RequestInfo | URL) => {
      const url = String(input);
      if (url === `${BASE}/steering/async/compare`) return json({ task_id: 't-1', status: 'pending' });
      return json({ active: true, worker_pid: 1, gpu_memory_mb: 1 });
    });
    void useSteeringStore.getState().generateBatchComparison(true, true);
    await waitFor(() =>
      expect(recorded(fetchSpy).filter((c) => c.url === `${BASE}/steering/async/compare`)).toHaveLength(1));
    const body = recorded(fetchSpy).filter((c) => c.url === `${BASE}/steering/async/compare`)[0].body as {
      sae_id: string; prompt: string; include_unsteered: boolean; advanced_params?: unknown;
      selected_features: { feature_idx: number; strength: number; additional_strengths?: number[] }[];
    };
    expect(body.sae_id).toBe('sae_gemma20');
    expect(body.prompt).toBe(PROMPTS[0]);
    expect(body.include_unsteered).toBe(true);
    expect(body.advanced_params).toBeUndefined();
    expect(body.selected_features.map((f) => [f.feature_idx, f.strength, f.additional_strengths])).toEqual([
      [11859, 10, [40, 80, 120]], [1555, 10, [40, 80, 120]], [2292, 10, [40, 80, 120]],
    ]);
    expect(useSteeringStore.getState().batchState?.totalPrompts).toBe(5);
    await act(async () => { await useSteeringStore.getState().abortBatch(); });
  });

  it('sets Compare over a browser left in Blended, and leaves steering alone when the setup says steering_on false', async () => {
    latest = { ...SETUP, steering_on: false };
    await mountPanel({ _hasHydrated: true, prompts: ['my own prompt'], selectedFeatures: [], combinedMode: true });
    await screen.findByText('Staged setup from mcp applied — press Generate');
    expect(useSteeringStore.getState().combinedMode).toBe(false);
    await waitFor(() => expect(recorded(fetchSpy).filter((c) => c.url === APPLY)).toHaveLength(1));
    expect(recorded(fetchSpy).filter((c) => c.url === ENTER)).toEqual([]);
  });

  it('waits for the persisted state to rehydrate, then reads the staged setup once', async () => {
    await mountPanel({ _hasHydrated: false, prompts: ['my own prompt'], selectedFeatures: [] });
    await waitFor(() => expect(recorded(fetchSpy).map((c) => c.url)).toContain(MODE_STATUS));
    expect(recorded(fetchSpy).filter((c) => c.url === STAGED_LATEST)).toEqual([]);
    await act(async () => { useSteeringStore.setState({ _hasHydrated: true }); });
    await screen.findByText('Staged setup from mcp applied — press Generate');
    // A second hydration signal (a re-run of the effect) never reads or applies again.
    await act(async () => { useSteeringStore.setState({ _hasHydrated: false }); });
    await act(async () => { useSteeringStore.setState({ _hasHydrated: true }); });
    expect(recorded(fetchSpy).filter((c) => c.url === STAGED_LATEST)).toHaveLength(1);
    expect(recorded(fetchSpy).filter((c) => c.url === APPLY)).toHaveLength(1);
  });

  it('a re-apply of the same setup (mark failed, page reopened) keeps the operator\'s real setup for Restore', async () => {
    let applyFails = true;
    const base = fetchSpy.getMockImplementation()!;
    fetchSpy.mockImplementation(async (input: RequestInfo | URL, init?: RequestInit) =>
      String(input) === APPLY && applyFails ? json({ detail: 'down' }, 500) : base(input, init));
    const unmount = await mountPanel({ _hasHydrated: true, prompts: ['my own prompt'], selectedFeatures: [] });
    await screen.findByText('Staged setup from mcp applied — press Generate');
    await waitFor(() => expect(useSteeringStore.getState().error).toMatch(/Could not apply/));
    // The page is reopened (same persisted store); the setup is still unapplied on the server.
    unmount();
    applyFails = false;
    await act(async () => { render(<SteeringPanel />); });
    await waitFor(() => expect(recorded(fetchSpy).filter((c) => c.url === APPLY)).toHaveLength(2));
    await act(async () => {
      fireEvent.click(await screen.findByRole('button', { name: /Restore previous setup/ }));
    });
    expect(useSteeringStore.getState().prompts).toEqual(['my own prompt']);
    expect(useSteeringStore.getState().selectedFeatures).toEqual([]);
  });

  it('clears the replaced setup\'s results on apply', () => {
    const old = { comparison_id: 'old' } as never;
    useSteeringStore.setState({ appliedStagedSetupId: null, currentComparison: old, comparisonId: 'old',
      sweepResults: old, combinedResults: old, combinedResultsTitle: 'old',
      batchState: { isRunning: false, currentIndex: 0, totalPrompts: 1, results: [], aborted: false } } as never);
    useSteeringStore.getState().applyStagedSetup(SETUP as never, GEMMA_SAE as never);
    const s = useSteeringStore.getState();
    expect([s.currentComparison, s.comparisonId, s.sweepResults, s.combinedResults, s.combinedResultsTitle,
      s.batchState]).toEqual([null, null, null, null, null, null]);
  });

  it('the restore snapshot and the id that made it survive a reload (both persisted)', () => {
    useSteeringStore.setState({ appliedStagedSetupId: null, previousSetup: null, prompts: ['mine'],
      selectedFeatures: [] } as never);
    useSteeringStore.getState().applyStagedSetup(SETUP as never, GEMMA_SAE as never);
    const saved = useSteeringStore.persist.getOptions().partialize!(useSteeringStore.getState()) as {
      appliedStagedSetupId?: string; previousSetup?: { prompts: string[] } };
    expect(saved.appliedStagedSetupId).toBe(SETUP_ID);
    expect(saved.previousSetup?.prompts).toEqual(['mine']);
  });
});
