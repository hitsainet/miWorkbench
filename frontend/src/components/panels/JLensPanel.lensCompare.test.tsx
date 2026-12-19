/**
 * Part C gap 5: the lens comparison reached THROUGH THE MOUNTED PANEL (the twin of `compare_jlens_lenses`).
 * The real `api/jlens.ts` runs against a fetch spy: one POST with exactly the fields picked, then the poll, then the
 * per-layer table. Controls (hand-back): the mount in JLensPanel removed, and the card's request body broken, go red.
 */
import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import { act, fireEvent, screen, within } from '@testing-library/react';
import { renderWithProviders as render } from '../../test/renderWithProviders';
import { routeFetch } from '../../test/fetchRoutes';
import { JLensPanel } from './JLensPanel';
import { useJLensStore } from '../../stores/jlensStore';
import { useSystemMonitorStore } from '../../stores/systemMonitorStore';

vi.mock('../../stores/modelsStore');
import { useModelsStore } from '../../stores/modelsStore';

const MODELS = [{ id: 'm_1', name: 'tiny-lm', status: 'ready', repo_id: 'org/tiny-lm', file_path: '/x',
  architecture_config: { hidden_size: 64, num_hidden_layers: 4, vocab_size: 100 } }];
const art = (slug: string) => ({ slug, directory: `/data/jlens/${slug}`, lens_file: 'lens.pt', size_bytes: 1,
  has_config: true, layers: [0, 1], degenerate_layers: [], target_layer: null, intervention_records: 0 });
const ARTIFACTS = [art('tiny-lm'), art('tiny-lm@neuronpedia'), art('other-model')];

beforeEach(() => {
  act(() => useJLensStore.getState().reset());
  useSystemMonitorStore.setState({ gpuList: { gpu_count: 0, gpus: [] } } as never);
  const modelsState = { models: MODELS, fetchModels: vi.fn() };
  const hook = useModelsStore as unknown as ReturnType<typeof vi.fn> & { getState: () => typeof modelsState };
  hook.mockImplementation((selector?: (s: typeof modelsState) => unknown) =>
    selector ? selector(modelsState) : modelsState);
  hook.getState = () => modelsState;
});

afterEach(() => {
  vi.restoreAllMocks();
  vi.useRealTimers();
});

describe('Part C gap 5: compare two lenses from the J-Lens page', () => {
  it('posts the two lenses of this model and shows the per-layer figures', async () => {
    const f = routeFetch([
      { method: 'GET', path: '/jlens/artifacts', body: ARTIFACTS },
      { method: 'GET', path: '/jlens/overrides', body: { overrides: [] } },
      { method: 'POST', path: '/jlens/lens-comparisons', status: 202,
        body: { task_id: 't-c', model_id: 'm_1', lens_a: 'tiny-lm', lens_b: 'tiny-lm@neuronpedia', queue: 'processing' } },
      { method: 'GET', path: '/jlens/lens-comparisons/t-c', body: { task_id: 't-c', status: 'SUCCESS', result: {
        model_id: 'm_1', lens_a: { lens_id: 'tiny-lm', lens_sha256: 'a' }, lens_b: { lens_id: 'tiny-lm@neuronpedia', lens_sha256: 'b' },
        layers: [{ layer: 0, comparable: true, cosine: 0.9876, relative_frobenius: 0.25, norm_ratio: 1.01, subspace_overlap: 0.5, subspace_k: 16 }],
        only_in_a: [], only_in_b: [1], top_k: 16, mean: { cosine: 0.9876, relative_frobenius: 0.25, subspace_overlap: 0.5 },
        note: 'Descriptive, not a verdict.' } } },
    ]);
    render(<JLensPanel />);
    act(() => {
      useJLensStore.setState({ modelId: 'm_1', modelRepoId: 'org/tiny-lm', artifacts: ARTIFACTS as never });
    });
    const card = await screen.findByTestId('jlens-lens-compare');
    expect(within(card).queryByLabelText('Lens A')).toBeNull();
    fireEvent.click(within(card).getByRole('button', { name: /open lens comparison/i }));
    const options = within(within(card).getByLabelText('Lens A')).getAllByRole('option').map((o) => o.textContent);
    expect(options).toEqual(['tiny-lm', 'tiny-lm@neuronpedia']);
    const from = f.requests().length;
    vi.useFakeTimers({ shouldAdvanceTime: true });
    fireEvent.click(within(card).getByRole('button', { name: /compare lenses/i }));
    await act(async () => { await vi.advanceTimersByTimeAsync(3500); });
    vi.useRealTimers();
    await within(card).findByTestId('jlens-lens-compare-result');
    const sent = f.requests().slice(from).filter((r) => r.path.startsWith('/jlens/lens-comparisons'));
    expect(sent).toEqual([
      { method: 'POST', path: '/jlens/lens-comparisons',
        body: { model_id: 'm_1', lens_a: 'tiny-lm', lens_b: 'tiny-lm@neuronpedia', top_k: 16 } },
      { method: 'GET', path: '/jlens/lens-comparisons/t-c', body: undefined },
    ]);
    expect(within(card).getByText('0.9876')).toBeTruthy();
    expect(within(card).getByText(/only in B: 1/)).toBeTruthy();
  });

  it('Part C gap 4: shows the document of an acquired lens, naming what the publisher did not record', async () => {
    const f = routeFetch([
      { method: 'GET', path: '/jlens/artifacts', body: ARTIFACTS },
      { method: 'GET', path: '/jlens/overrides', body: { overrides: [] } },
      { method: 'GET', path: '/jlens/artifacts/tiny-lm%40neuronpedia/document-v2',
        body: { kind: 'mistudio.jlens-artifact/v2', recipe: { unrecorded: ['corpus', 'seq_len'] } } },
    ]);
    render(<JLensPanel />);
    act(() => {
      useJLensStore.setState({ modelId: 'm_1', modelRepoId: 'org/tiny-lm', artifacts: ARTIFACTS as never });
    });
    const card = await screen.findByTestId('jlens-lens-document');
    fireEvent.click(within(card).getByRole('button', { name: /open lens document/i }));
    fireEvent.change(within(card).getByLabelText('Document lens'), { target: { value: 'tiny-lm@neuronpedia' } });
    const from = f.requests().length;
    fireEvent.click(within(card).getByRole('button', { name: /show document/i }));
    await within(card).findByTestId('jlens-lens-document-body');
    expect(f.requests().slice(from)).toEqual([
      { method: 'GET', path: '/jlens/artifacts/tiny-lm%40neuronpedia/document-v2', body: undefined },
    ]);
    expect(within(card).getByText(/not recorded by the publisher: corpus, seq_len/i)).toBeTruthy();
  });
});
