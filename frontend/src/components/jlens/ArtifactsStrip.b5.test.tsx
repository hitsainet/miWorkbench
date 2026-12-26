/**
 * ENH-016 B5 (multi-lens slots): the lens picker and "Make default", the operator's twin of `set_default_jlens`.
 *
 * Controls (0xcc/reviews/enh016_b5_controls_2026-12-12.md): drop the picker block -> the picker tests fail; send the
 * wrong path from `setDefaultLens` -> the request assertion fails; `activeLensSlug` ignoring the pick -> the store test
 * fails.
 */
import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import { fireEvent, render, screen } from '@testing-library/react';
import { routeFetch } from '../../test/fetchRoutes';
import { ArtifactsStrip } from './ArtifactsStrip';
import { useSystemMonitorStore } from '../../stores/systemMonitorStore';
import { activeLensSlug, lensesOfModel } from '../../stores/jlensStore';

const base = {
  directory: '/data/jlens/x',
  lens_file: 'tiny-lm_jacobian_lens.pt',
  has_config: true,
  layers: [0, 1, 2, 3],
  degenerate_layers: [],
  target_layer: null,
  intervention_records: 0,
};
const DEFAULT = { ...base, slug: 'tiny-lm', lens_id: 'tiny-lm', model_slug: 'tiny-lm', variant: null, is_default: true, size_bytes: 1_000_000 };
const NP = { ...base, slug: 'tiny-lm@neuronpedia', lens_id: 'tiny-lm@neuronpedia', model_slug: 'tiny-lm', variant: 'neuronpedia', is_default: false, size_bytes: 3_000_000 };
const OTHER = { ...base, slug: 'other-lm', size_bytes: 1 };
const DIMS = { d_model: 64, n_layers: 4, n_vocab: 100 };

function mount(onSelectLens = vi.fn(), onChanged = vi.fn(), selectedSlug?: string) {
  render(
    <ArtifactsStrip
      artifacts={[DEFAULT, NP, OTHER]}
      expectedSlug="tiny-lm"
      selectedSlug={selectedSlug}
      onSelectLens={onSelectLens}
      dims={DIMS}
      modelId="m_1"
      onChanged={onChanged}
    />
  );
  return { onSelectLens, onChanged };
}

beforeEach(() => {
  useSystemMonitorStore.setState({ gpuList: { gpu_count: 0, gpus: [] } } as never);
});
afterEach(() => vi.restoreAllMocks());

describe('ENH-016 B5: lenses of this model', () => {
  it('lists every lens of THIS model with its size, marks the default, and picks one', () => {
    routeFetch([]);
    const { onSelectLens } = mount();
    const picker = screen.getByTestId('jlens-lens-picker');
    expect(picker.textContent).toContain('tiny-lm (default) · 1.0 MB');
    expect(picker.textContent).toContain('tiny-lm@neuronpedia · 3.0 MB');
    expect(picker.textContent).not.toContain('other-lm');
    fireEvent.click(screen.getByRole('button', { name: /tiny-lm@neuronpedia/ }));
    expect(onSelectLens).toHaveBeenCalledTimes(1);
    expect(onSelectLens).toHaveBeenCalledWith('tiny-lm@neuronpedia');
  });

  it('Make default asks, sends ONE bodiless POST to the lens id, resets the pick and re-lists', async () => {
    const confirm = vi.spyOn(window, 'confirm').mockReturnValue(true);
    const f = routeFetch([
      {
        method: 'POST',
        path: '/jlens/artifacts/tiny-lm%40neuronpedia/make-default',
        body: { lens_id: 'tiny-lm', promoted_from: 'tiny-lm@neuronpedia', displaced_to: 'tiny-lm@neuronpedia', promoted: {}, displaced: {} },
      },
    ]);
    const { onSelectLens, onChanged } = mount(vi.fn(), vi.fn(), 'tiny-lm@neuronpedia');
    fireEvent.click(screen.getByRole('button', { name: /make default/i }));
    await screen.findByText(/tiny-lm@neuronpedia is now the default lens/);
    expect(confirm).toHaveBeenCalledTimes(1);
    expect(f.requests()).toEqual([
      { method: 'POST', path: '/jlens/artifacts/tiny-lm%40neuronpedia/make-default', body: undefined },
    ]);
    expect(onSelectLens).toHaveBeenCalledWith(null);
    expect(onChanged).toHaveBeenCalledTimes(1);
  });

  it('shows the refusal while a task holds the model', async () => {
    vi.spyOn(window, 'confirm').mockReturnValue(true);
    routeFetch([
      {
        method: 'POST',
        path: '/jlens/artifacts/tiny-lm%40neuronpedia/make-default',
        status: 409,
        body: { detail: 'jlens_lens_in_use: 1 J-lens task(s) of this model are queued or running' },
      },
    ]);
    mount();
    fireEvent.click(screen.getByRole('button', { name: /make default/i }));
    expect((await screen.findByRole('alert')).textContent).toMatch(/queued or running/);
  });
});

describe('ENH-016 B5: the active lens', () => {
  it('is the pick when it is a listed lens of this model, else the default', () => {
    const artifacts = [DEFAULT, NP, OTHER] as never;
    expect(activeLensSlug({ modelRepoId: 'org/tiny-lm', selectedLensId: 'tiny-lm@neuronpedia', artifacts })).toBe('tiny-lm@neuronpedia');
    expect(activeLensSlug({ modelRepoId: 'org/tiny-lm', selectedLensId: null, artifacts })).toBe('tiny-lm');
    expect(activeLensSlug({ modelRepoId: 'org/tiny-lm', selectedLensId: 'other-lm', artifacts })).toBe('tiny-lm');
    expect(activeLensSlug({ modelRepoId: 'org/tiny-lm', selectedLensId: 'tiny-lm@gone', artifacts })).toBe('tiny-lm');
    expect(lensesOfModel(artifacts, 'tiny-lm').map((a: { slug: string }) => a.slug)).toEqual(['tiny-lm', 'tiny-lm@neuronpedia']);
  });
});
