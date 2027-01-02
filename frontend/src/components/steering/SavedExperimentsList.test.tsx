/**
 * ENH-014 PW3c FR-3c.14 (sweep row B 115): saved steering experiments, listed, with Delete.
 *
 * `DELETE /steering/experiments/{experiment_id}` (MCP `delete_experiment`) and `steeringStore.deleteExperiment` /
 * `fetchExperiments` had no component caller, and no component listed saved experiments. This renders the REAL
 * SteeringPanel, the real store and the real `api/steering.ts`, spying only on `fetch`.
 *
 * NEGATIVE CONTROLS (PW3c review notes):
 *   N1 delete `await deleteExperiment(e.id);` in SavedExperimentsList.handleDelete -> the delete test fails
 *   N2 delete `if (next) void fetchExperiments();`                                 -> the list test fails
 *   N3 delete the `<SavedExperimentsList />` mount line in SteeringPanel           -> every test here fails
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

const ID_1 = '0b6f2a3e-51c4-4a8e-9a43-1f1b2c3d4e5f';
const ID_2 = '7d1e9c20-3a4b-4c5d-8e6f-a0b1c2d3e4f5';
const EXP = (id: string, name: string) => ({
  id, name, description: null, sae_id: 'sae-1', model_id: 'm-1', prompt: `prompt of ${name}`,
  selected_features: [{ feature_idx: 1, layer: 6, strength: 2 }, { feature_idx: 2, layer: 6, strength: 3 }],
  generation_params: {}, results: { comparison_id: `cmp-${id}` }, tags: ['humor'],
  created_at: '2026-11-30T00:00:00Z', updated_at: '2026-11-30T00:00:00Z',
});
const LIST = {
  data: [EXP(ID_1, 'dragons at 5'), EXP(ID_2, 'formal tone')],
  pagination: { skip: 0, limit: 50, total: 2, has_more: false },
};

describe('Steering panel — saved experiments (B 115)', () => {
  let fetchSpy: ReturnType<typeof vi.spyOn>;
  let confirmSpy: ReturnType<typeof vi.spyOn>;

  beforeEach(() => {
    fetchSpy = vi.spyOn(globalThis, 'fetch').mockImplementation(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      if (url === MODE_STATUS) return json({ active: false });
      if (url === STAGED_LATEST) return json({ setup: null });
      if (url === `${BASE}/steering/experiments` && (init?.method ?? 'GET') === 'GET') return json(LIST);
      if (url === `${BASE}/steering/experiments/${ID_1}` && init?.method === 'DELETE') {
        return json({ message: `Experiment ${ID_1} deleted` });
      }
      return json({ detail: `unexpected ${init?.method} ${url}` }, 500);
    });
    confirmSpy = vi.spyOn(window, 'confirm');
  });
  afterEach(() => {
    fetchSpy.mockRestore();
    confirmSpy.mockRestore();
  });

  async function openList() {
    await mountPanel({});
    // Not read on every visit to the panel: only the panel's own mount reads so far (mode, staged setup).
    expect(recorded(fetchSpy).map((c) => c.url)).toEqual([MODE_STATUS, STAGED_LATEST]);
    await act(async () => {
      fireEvent.click(screen.getByRole('button', { name: 'Saved experiments' }));
    });
    await screen.findByText('dragons at 5');
  }

  it('lists the saved experiments when opened', async () => {
    await openList();
    expect(screen.getByText('formal tone')).toBeInTheDocument();
    expect(screen.getByText('prompt of formal tone')).toBeInTheDocument();
    expect(recorded(fetchSpy)).toEqual([
      { url: MODE_STATUS, method: 'GET', body: undefined },
      { url: STAGED_LATEST, method: 'GET', body: undefined },
      { url: `${BASE}/steering/experiments`, method: 'GET', body: undefined },
    ]);
  });

  it('confirms naming what is lost, then sends ONE DELETE and drops the row', async () => {
    confirmSpy.mockReturnValue(true);
    await openList();
    await act(async () => {
      fireEvent.click(screen.getByRole('button', { name: 'Delete dragons at 5' }));
    });
    expect(confirmSpy).toHaveBeenCalledTimes(1);
    expect(confirmSpy.mock.calls[0][0]).toBe(
      'Delete saved experiment “dragons at 5”? Its prompt, its 2-feature selection and every steered output saved ' +
      'with it are lost. This cannot be undone.',
    );
    const deletes = recorded(fetchSpy).filter((c) => c.method === 'DELETE');
    expect(deletes).toEqual([{ url: `${BASE}/steering/experiments/${ID_1}`, method: 'DELETE', body: undefined }]);
    expect(recorded(fetchSpy)).toHaveLength(4); // mode, staged setup, list, delete
    expect(screen.queryByText('dragons at 5')).not.toBeInTheDocument();
    expect(screen.getByText('formal tone')).toBeInTheDocument();
  });

  it('sends nothing when the confirmation is declined', async () => {
    confirmSpy.mockReturnValue(false);
    await openList();
    await act(async () => {
      fireEvent.click(screen.getByRole('button', { name: 'Delete dragons at 5' }));
    });
    expect(recorded(fetchSpy).filter((c) => c.method === 'DELETE')).toEqual([]);
    expect(screen.getByText('dragons at 5')).toBeInTheDocument();
  });

  it('keeps the row and shows the refusal in the panel\'s error banner when the delete fails', async () => {
    confirmSpy.mockReturnValue(true);
    await openList();
    fetchSpy.mockResolvedValueOnce(json({ detail: `Experiment not found: ${ID_2}` }, 404));
    await act(async () => {
      fireEvent.click(screen.getByRole('button', { name: 'Delete formal tone' }));
    });
    expect(await screen.findByText(`Experiment not found: ${ID_2}`)).toBeInTheDocument();
    expect(screen.getByText('formal tone')).toBeInTheDocument();
  });
});
