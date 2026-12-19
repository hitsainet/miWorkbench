/**
 * ENH-014 PW3c FR-3c.6: "Restore previous" (A 86) and "Re-validate staged" (A 85) on the
 * artifact strip. The real `api/jlens.ts` runs against a fetch spy; each test asserts the
 * method, the path, the exact JSON body and that the click made exactly one request.
 * The strip is mounted by JLensPanel (asserted in JLensPanel.pw3c.test.tsx).
 */

import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { routeFetch } from '../../test/fetchRoutes';
import { ArtifactsStrip } from './ArtifactsStrip';
import { useSystemMonitorStore } from '../../stores/systemMonitorStore';

const ARTIFACT = {
  slug: 'tiny-lm',
  directory: '/data/jlens/tiny-lm',
  lens_file: 'lens.pt',
  size_bytes: 1_000_000,
  has_config: true,
  layers: [0, 1, 2, 3],
  degenerate_layers: [],
  target_layer: null,
  intervention_records: 0,
};

const DIMS = { d_model: 64, n_layers: 4, n_vocab: 100 };

function mount(onChanged = vi.fn()) {
  render(
    <ArtifactsStrip
      artifacts={[ARTIFACT]}
      expectedSlug="tiny-lm"
      dims={DIMS}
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

describe('A 86: Restore previous', () => {
  it('asks, then swaps the archive back with ONE bodiless POST and re-lists the registry', async () => {
    const confirm = vi.spyOn(window, 'confirm').mockReturnValue(true);
    const f = routeFetch([
      {
        method: 'POST',
        path: '/jlens/artifacts/tiny-lm/restore-superseded',
        body: { slug: 'tiny-lm', restored: { corpus_name: 'wikitext-1097' }, displaced: { corpus_name: 'stale-400' } },
      },
    ]);
    const onChanged = mount();
    fireEvent.click(screen.getByRole('button', { name: /restore previous/i }));

    await screen.findByText(/Restored the archived lens for tiny-lm/);
    expect(confirm).toHaveBeenCalledTimes(1);
    expect(confirm.mock.calls[0][0]).toMatch(/lens serving now becomes the archive/);
    expect(f.requests()).toEqual([
      { method: 'POST', path: '/jlens/artifacts/tiny-lm/restore-superseded', body: undefined },
    ]);
    expect(onChanged).toHaveBeenCalledTimes(1);
  });

  it('sends nothing when the operator declines', () => {
    vi.spyOn(window, 'confirm').mockReturnValue(false);
    const f = routeFetch([]);
    mount();
    fireEvent.click(screen.getByRole('button', { name: /restore previous/i }));
    expect(f.requests()).toEqual([]);
  });

  it("shows the route's refusal when there is no archive", async () => {
    vi.spyOn(window, 'confirm').mockReturnValue(true);
    routeFetch([
      {
        method: 'POST',
        path: '/jlens/artifacts/tiny-lm/restore-superseded',
        status: 404,
        body: { detail: 'No archived artifact for tiny-lm' },
      },
    ]);
    mount();
    fireEvent.click(screen.getByRole('button', { name: /restore previous/i }));
    expect((await screen.findByRole('alert')).textContent).toBe('No archived artifact for tiny-lm');
  });
});

describe('A 85: Re-validate staged', () => {
  it('sends the new semantic probe and both flags as typed, and offers Cancel while it runs', async () => {
    const f = routeFetch([
      {
        method: 'POST',
        path: '/jlens/artifacts/revalidate',
        status: 202,
        body: { task_id: 't-reval', model_id: 'm_1', slug: 'tiny-lm' },
      },
    ]);
    mount();
    fireEvent.click(screen.getByRole('button', { name: /re-validate staged/i }));
    fireEvent.change(screen.getByLabelText(/semantic probe prompt/i), {
      target: { value: 'The capital of the country whose capital is Paris is' },
    });
    fireEvent.change(screen.getByLabelText(/expected intermediate/i), { target: { value: ' France' } });
    fireEvent.click(screen.getByLabelText(/allow coverage loss/i));
    fireEvent.click(screen.getByRole('button', { name: /^re-validate$/i }));

    await screen.findByRole('button', { name: /cancel re-validation/i });
    expect(f.requests()).toEqual([
      {
        method: 'POST',
        path: '/jlens/artifacts/revalidate',
        body: {
          model_id: 'm_1',
          semantic_probe: {
            prompt: 'The capital of the country whose capital is Paris is',
            expected_intermediate: ' France',
          },
          allow_coverage_loss: true,
          allow_quality_regression: false,
          gpu: 'auto',
        },
      },
    ]);
  });

  it('omits the probe when none is given, and refuses a self-evident one without a request', async () => {
    const f = routeFetch([
      { method: 'POST', path: '/jlens/artifacts/revalidate', status: 202, body: { task_id: 't-r', model_id: 'm_1', slug: 'tiny-lm' } },
    ]);
    mount();
    fireEvent.click(screen.getByRole('button', { name: /re-validate staged/i }));
    fireEvent.change(screen.getByLabelText(/semantic probe prompt/i), { target: { value: 'Paris is in' } });
    fireEvent.change(screen.getByLabelText(/expected intermediate/i), { target: { value: 'Paris' } });
    expect(screen.getByRole('button', { name: /^re-validate$/i })).toBeDisabled();

    fireEvent.change(screen.getByLabelText(/semantic probe prompt/i), { target: { value: '' } });
    fireEvent.change(screen.getByLabelText(/expected intermediate/i), { target: { value: '' } });
    fireEvent.click(screen.getByRole('button', { name: /^re-validate$/i }));
    await waitFor(() => expect(f.requests()).toHaveLength(1));
    expect(f.requests()[0].body).toEqual({
      model_id: 'm_1',
      allow_coverage_loss: false,
      allow_quality_regression: false,
      gpu: 'auto',
    });
  });
});
