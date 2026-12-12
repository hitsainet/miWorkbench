/**
 * ENH-016 053: "Layer-group parts…" on the artifact strip (the twin of `list_jlens_fit_parts` and
 * `merge_jlens_parts`). The real `api/jlens.ts` runs against a fetch spy; each test asserts the
 * method, path and exact body, and the number of requests.
 */

import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import { fireEvent, render, screen } from '@testing-library/react';
import { routeFetch } from '../../test/fetchRoutes';
import { ArtifactsStrip } from './ArtifactsStrip';
import { useSystemMonitorStore } from '../../stores/systemMonitorStore';

const PART = (label: string, layers: number[]) => ({
  label,
  layers,
  lens_sha256: 'a'.repeat(64),
  corpus: 'wiki-1200docs',
  n_prompts: 1200,
  converged: true,
  lens_written_at: '2026-12-10T20:00:00Z',
});

function mount(onChanged = vi.fn()) {
  render(
    <ArtifactsStrip
      artifacts={[]}
      expectedSlug="tiny-lm"
      dims={{ d_model: 64, n_layers: 4, n_vocab: 100 }}
      modelId="m_1"
      onChanged={onChanged}
    />
  );
  return onChanged;
}

beforeEach(() => {
  useSystemMonitorStore.setState({ gpuList: { gpu_count: 0, gpus: [] } } as never);
});
afterEach(() => vi.restoreAllMocks());

describe('Layer-group parts', () => {
  it('makes no request until opened', () => {
    const f = routeFetch([]);
    mount();
    expect(f.requests()).toEqual([]);
  });

  it('lists the parts, merges the chosen ones with ONE POST and re-lists the registry', async () => {
    const f = routeFetch([
      { method: 'GET', path: '/jlens/parts', body: { model_id: 'm_1', parts: [PART('g0', [0, 1]), PART('g1', [2, 3]), PART('g2', [4])] } },
      {
        method: 'POST',
        path: '/jlens/parts/merge',
        body: {
          model_id: 'm_1', slug: 'tiny-lm', staged: true, layers: [0, 1, 2, 3], lens_sha256: 'b'.repeat(64),
          gate_state: 'none', parts: [PART('g0', [0, 1]), PART('g1', [2, 3])], validation: {}, detail: 'ok',
        },
      },
    ]);
    const onChanged = mount();
    fireEvent.click(screen.getByRole('button', { name: /layer-group parts/i }));
    await screen.findByText('g2');
    fireEvent.click(screen.getByRole('checkbox', { name: 'Include part g2' }));
    fireEvent.click(screen.getByRole('button', { name: /merge parts/i }));

    await screen.findByText(/Merged 2 parts \(4 layers\) into the staged lens bbbbbbbbbbbb/);
    expect(f.to('GET', '/jlens/parts')).toEqual([{ method: 'GET', path: '/jlens/parts?model_id=m_1', body: undefined }]);
    expect(f.writes()).toEqual([
      { method: 'POST', path: '/jlens/parts/merge', body: { model_id: 'm_1', parts: ['g0', 'g1'], replace_staged: false } },
    ]);
    expect(onChanged).toHaveBeenCalledTimes(1);
  });

  it("shows the route's refusal naming the field", async () => {
    routeFetch([
      { method: 'GET', path: '/jlens/parts', body: { model_id: 'm_1', parts: [PART('g0', [0]), PART('g1', [1])] } },
      {
        method: 'POST',
        path: '/jlens/parts/merge',
        status: 409,
        body: { detail: { code: 'jlens_merge_mismatch', field: 'target_layer', message: 'the parts disagree on target_layer' } },
      },
    ]);
    mount();
    fireEvent.click(screen.getByRole('button', { name: /layer-group parts/i }));
    await screen.findByText('g1');
    fireEvent.click(screen.getByRole('button', { name: /merge parts/i }));
    expect((await screen.findByRole('alert')).textContent).toMatch(/target_layer/);
  });

  it('cannot merge fewer than two parts', async () => {
    routeFetch([{ method: 'GET', path: '/jlens/parts', body: { model_id: 'm_1', parts: [PART('g0', [0])] } }]);
    mount();
    fireEvent.click(screen.getByRole('button', { name: /layer-group parts/i }));
    await screen.findByText('g0');
    expect(screen.getByRole('button', { name: /merge parts/i })).toBeDisabled();
  });
});
