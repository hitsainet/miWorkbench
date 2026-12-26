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

  it('stages ONE part only as a new lens: disabled until "As a new lens", then ONE POST with as_variant', async () => {
    const f = routeFetch([
      { method: 'GET', path: '/jlens/parts', body: { model_id: 'm_1', parts: [PART('pc-step', [0, 1, 2, 3])] } },
      {
        method: 'POST',
        path: '/jlens/parts/merge',
        body: {
          model_id: 'm_1', slug: 'tiny-lm', lens_id: 'tiny-lm@merge-20261214', staged: true, layers: [0, 1, 2, 3],
          lens_sha256: 'c'.repeat(64), gate_state: 'none', parts: [PART('pc-step', [0, 1, 2, 3])], validation: {},
          detail: 'ok',
        },
      },
    ]);
    mount();
    fireEvent.click(screen.getByRole('button', { name: /layer-group parts/i }));
    await screen.findByText('pc-step');
    expect(screen.getByRole('button', { name: /merge parts/i })).toBeDisabled();
    fireEvent.click(screen.getByTestId('jlens-merge-as-variant'));
    expect(screen.getByRole('button', { name: /merge parts/i })).toBeEnabled();
    // No part chosen: disabled even with "As a new lens" (the route would answer 422 on an empty list).
    fireEvent.click(screen.getByRole('checkbox', { name: 'Include part pc-step' }));
    expect(screen.getByRole('button', { name: /merge parts/i })).toBeDisabled();
    fireEvent.click(screen.getByRole('checkbox', { name: 'Include part pc-step' }));
    expect(screen.getByRole('button', { name: /merge parts/i })).toBeEnabled();
    fireEvent.click(screen.getByRole('button', { name: /merge parts/i }));
    await screen.findByText(/Merged 1 part \(4 layers\).*tiny-lm@merge-20261214/);
    expect(f.writes()).toEqual([
      {
        method: 'POST', path: '/jlens/parts/merge',
        body: { model_id: 'm_1', parts: ['pc-step'], replace_staged: false, as_variant: true },
      },
    ]);
  });

  it('prices a continuation, then queues ONE fit resuming the part', async () => {
    const resumable = { ...PART('g0', [2, 3]), resumable: true, prompts_total: 400, last_delta: 0.0031, state_bytes: 1024 };
    const f = routeFetch([
      { method: 'GET', path: '/jlens/parts', body: { model_id: 'm_1', parts: [resumable, PART('g1', [0, 1])] } },
      { method: 'GET', path: '/jlens/cost-estimate', body: { operation: 'artifact_construction', order_of_magnitude_seconds: 3600, order_of_magnitude_peak_bytes: 1, basis: 'test basis' } },
      { method: 'POST', path: '/jlens/fit', body: { task_id: 't-9', model_id: 'm_1', queue: 'extraction' } },
    ]);
    mount();
    fireEvent.click(screen.getByRole('button', { name: /layer-group parts/i }));
    await screen.findByText('g0');
    expect(screen.getAllByRole('button', { name: /continue fitting/i })).toHaveLength(1); // only the resumable part
    fireEvent.click(screen.getByRole('button', { name: /continue fitting/i }));
    await screen.findByTestId('jlens-continue-estimate');
    expect(f.writes()).toEqual([]); // priced, not queued
    const est = f.to('GET', '/jlens/cost-estimate');
    expect(est).toHaveLength(1);
    expect(est[0].path).toMatch(/n_layers=2/);
    expect(est[0].path).toMatch(/n_prompts=200/);
    fireEvent.click(screen.getByRole('button', { name: /queue continuation/i }));
    await screen.findByText(/Continuing part g0 with up to 200 new prompts \(task t-9\)/);
    expect(f.writes()).toEqual([
      { method: 'POST', path: '/jlens/fit', body: { model_id: 'm_1', resume_from_part: 'g0', n_prompts: 200, max_prompts: 200 } },
    ]);
  });

  it("shows a published lens's kept state and continues it with ONE fit, saying how to publish the result", async () => {
    const pub = {
      ...PART('pub-tiny-lm', [0, 1, 2, 3]),
      resumable: true,
      prompts_total: 692,
      corpus_construction: 'chunks',
      published_lens_id: 'tiny-lm',
    };
    const f = routeFetch([
      { method: 'GET', path: '/jlens/parts', body: { model_id: 'm_1', parts: [pub] } },
      { method: 'GET', path: '/jlens/cost-estimate', body: { operation: 'artifact_construction', order_of_magnitude_seconds: 3600, order_of_magnitude_peak_bytes: 1, basis: 'b' } },
      { method: 'POST', path: '/jlens/fit', body: { task_id: 't-7', model_id: 'm_1', queue: 'extraction' } },
    ]);
    mount();
    fireEvent.click(screen.getByRole('button', { name: /layer-group parts/i }));
    await screen.findByText('pub-tiny-lm');
    expect(screen.getByTestId('jlens-part-published-pub-tiny-lm').textContent).toMatch(/state of published lens tiny-lm/);
    fireEvent.click(screen.getByRole('button', { name: /continue fitting/i }));
    await screen.findByTestId('jlens-continue-estimate');
    fireEvent.click(screen.getByRole('button', { name: /queue continuation/i }));
    await screen.findByText(/served lens tiny-lm is unchanged.*merge it "As a new lens", then Re-validate staged/);
    expect(f.writes()).toEqual([
      { method: 'POST', path: '/jlens/fit', body: { model_id: 'm_1', resume_from_part: 'pub-tiny-lm', n_prompts: 200, max_prompts: 200 } },
    ]);
  });

  it('continues a part drawn as records with its own corpus construction', async () => {
    const packed = { ...PART('g0', [2, 3]), resumable: true, prompts_total: 400, corpus_construction: 'records' };
    const f = routeFetch([
      { method: 'GET', path: '/jlens/parts', body: { model_id: 'm_1', parts: [packed] } },
      { method: 'GET', path: '/jlens/cost-estimate', body: { operation: 'artifact_construction', order_of_magnitude_seconds: 3600, order_of_magnitude_peak_bytes: 1, basis: 'b' } },
      { method: 'POST', path: '/jlens/fit', body: { task_id: 't-9', model_id: 'm_1', queue: 'extraction' } },
    ]);
    mount();
    fireEvent.click(screen.getByRole('button', { name: /layer-group parts/i }));
    await screen.findByText('g0');
    fireEvent.click(screen.getByRole('button', { name: /continue fitting/i }));
    await screen.findByTestId('jlens-continue-estimate');
    fireEvent.click(screen.getByRole('button', { name: /queue continuation/i }));
    await screen.findByText(/Continuing part g0/);
    expect(f.writes()).toEqual([
      {
        method: 'POST',
        path: '/jlens/fit',
        body: { model_id: 'm_1', resume_from_part: 'g0', corpus_construction: 'records', n_prompts: 200, max_prompts: 200 },
      },
    ]);
  });

  it('continues across a fitter code change only when the box is ticked, and shows a part that spans versions', async () => {
    const spanning = {
      ...PART('pc-step', [2, 3]), resumable: true, prompts_total: 500, spans_fitter_versions: true,
      fitter_code_chain: [{ fitter_code: '3d0c5230aaaaaaaa', prompts: 461 }, { fitter_code: '18fb3fc5bbbbbbbb', prompts: 39 }],
    };
    const f = routeFetch([
      { method: 'GET', path: '/jlens/parts', body: { model_id: 'm_1', parts: [spanning] } },
      { method: 'GET', path: '/jlens/cost-estimate', body: { operation: 'artifact_construction', order_of_magnitude_seconds: 3600, order_of_magnitude_peak_bytes: 1, basis: 'b' } },
      { method: 'POST', path: '/jlens/fit', body: { task_id: 't-9', model_id: 'm_1', queue: 'extraction' } },
    ]);
    mount();
    fireEvent.click(screen.getByRole('button', { name: /layer-group parts/i }));
    await screen.findByText('pc-step');
    expect(screen.getByTestId('jlens-part-spans-fitter-pc-step').textContent).toMatch(/spans 2 fitter versions/);
    fireEvent.click(screen.getByRole('button', { name: /continue fitting/i }));
    await screen.findByTestId('jlens-continue-estimate');
    const box = screen.getByLabelText(/continue across a fitter code change \(recorded\)/i) as HTMLInputElement;
    expect(box.checked).toBe(false); // off by default
    fireEvent.click(box);
    fireEvent.click(screen.getByRole('button', { name: /queue continuation/i }));
    await screen.findByText(/Continuing part pc-step/);
    expect(f.writes()).toEqual([
      {
        method: 'POST',
        path: '/jlens/fit',
        body: { model_id: 'm_1', resume_from_part: 'pc-step', acknowledge_fitter_change: true, n_prompts: 200, max_prompts: 200 },
      },
    ]);
  });
  it('labels a legacy delta as max-over-layers and never a corrected part', async () => {
    const legacy = { ...PART('old', [0, 1]), resumable: true, prompts_total: 400, last_delta: 0.04, delta_statistic: null, last_delta_kind: 'legacy_max_over_layers' };
    const fresh = { ...PART('new', [2, 3]), resumable: true, prompts_total: 400, last_delta: 0.0015, delta_statistic: 'mean_source_layers_rel_new_mean', last_delta_kind: 'corrected' };
    routeFetch([{ method: 'GET', path: '/jlens/parts', body: { model_id: 'm_1', parts: [legacy, fresh] } }]);
    mount();
    fireEvent.click(screen.getByRole('button', { name: /layer-group parts/i }));
    await screen.findByText('old');
    expect(screen.getByTestId('jlens-part-legacy-delta-old').textContent).toMatch(/legacy max-over-layers; no corrected figure/);
    expect(screen.queryByTestId('jlens-part-legacy-delta-new')).toBeNull();
  });
});
