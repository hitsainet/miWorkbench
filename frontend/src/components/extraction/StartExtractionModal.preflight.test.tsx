/**
 * Feature-extraction start form runs the GPU-start preflight before submit.
 *
 * MUTATION CONTROL: remove the preflightGpuStart(...) call in the modal's
 * debounced effect -> every test here fails (no panel, submit not disabled,
 * preflight not called).
 */
import { describe, it, expect, vi, beforeEach } from 'vitest';
import { fireEvent, render, screen, waitFor } from '@testing-library/react';

const createTokenization = vi.fn();

vi.mock('../../api/saes', () => ({
  getReadySAEs: vi.fn(),
  startSAEExtraction: vi.fn(),
  startBatchSAEExtraction: vi.fn(),
}));
vi.mock('../../api/gpuStarts', () => ({ preflightGpuStart: vi.fn() }));
vi.mock('../../stores/featuresStore', () => ({
  useFeaturesStore: () => ({ isLoadingExtraction: false, extractionError: null }),
}));
vi.mock('../../stores/datasetsStore', () => ({
  useDatasetsStore: () => ({
    datasets: [{ id: 'ds_owt', name: 'OpenWebText-2M', status: 'ready' }],
    fetchDatasets: vi.fn(),
    createTokenization,
  }),
}));
vi.mock('../../stores/modelsStore', () => ({
  useModelsStore: () => ({ models: [], fetchModels: vi.fn() }),
}));
vi.mock('../../stores/extractionTemplatesStore', () => ({
  useExtractionTemplatesStore: () => ({
    templates: [], fetchTemplates: vi.fn(), createTemplate: vi.fn(),
  }),
}));

import { getReadySAEs, startSAEExtraction } from '../../api/saes';
import { preflightGpuStart } from '../../api/gpuStarts';
import { StartExtractionModal } from './StartExtractionModal';

const sae = (id: string, layer: number) => ({
  id, name: `L${layer} SAE`, layer, status: 'ready', model_name: 'm',
  architecture: 'jumprelu', n_features: 1024,
});

const tokRefusal = {
  code: 'tokenization_missing',
  message: 'Dataset ds_owt has no tokenization for model m_1.',
  next: [{ tool: 'manage_tokenization', arguments: { action: 'create', dataset_id: 'ds_owt', model_id: 'm_1', max_length: 512 }, why: 'tokenize first' }],
  details: { dataset_id: 'ds_owt', model_id: 'm_1', max_length: 512 },
};
const warning = { code: 'gpu_busy', message: 'The GPU is busy.', next: [], details: {} };
const answer = (refusals: unknown[], warnings: unknown[] = []) => ({
  action: 'extract_features', ok: refusals.length === 0, known: true,
  refusals, warnings, checked: ['tokenization present'],
});

async function openWith(saeCount = 1) {
  vi.mocked(getReadySAEs).mockResolvedValue({ data: [sae('sae_11', 11), sae('sae_12', 12)].slice(0, saeCount) } as never);
  render(<StartExtractionModal isOpen onClose={vi.fn()} />);
  await screen.findByText('L11 SAE');
  fireEvent.click(screen.getByText('L11 SAE'));
  if (saeCount > 1) fireEvent.click(screen.getByText('L12 SAE'));
  fireEvent.click(screen.getByRole('checkbox', { name: 'OpenWebText-2M' }));
}
const submit = () => screen.getByRole('button', { name: /Start (Extraction|Batch)/ });

beforeEach(() => {
  vi.clearAllMocks();
  createTokenization.mockResolvedValue(undefined);
  vi.mocked(startSAEExtraction).mockResolvedValue({ id: 'ext_1' } as never);
});

describe('StartExtractionModal preflight', () => {
  it('calls the preflight with extract_features and the selection', async () => {
    vi.mocked(preflightGpuStart).mockResolvedValue(answer([]) as never);
    await openWith(1);
    await waitFor(() => expect(preflightGpuStart).toHaveBeenCalledWith(
      'extract_features', { sae_id: 'sae_11', dataset_ids: ['ds_owt'] }));
  });

  it('calls batch_extract_features for several SAEs', async () => {
    vi.mocked(preflightGpuStart).mockResolvedValue(answer([]) as never);
    await openWith(2);
    await waitFor(() => expect(preflightGpuStart).toHaveBeenLastCalledWith(
      'batch_extract_features', { sae_ids: ['sae_11', 'sae_12'], dataset_ids: ['ds_owt'] }));
  });

  it('renders a tokenization refusal, disables submit, and Tokenize calls the tokenize client then re-checks', async () => {
    vi.mocked(preflightGpuStart).mockResolvedValue(answer([tokRefusal]) as never);
    await openWith(1);
    expect(await screen.findByText(tokRefusal.message)).toBeInTheDocument();
    expect(screen.getByText(/Needs tokenization for m_1 at 512 tokens/)).toBeInTheDocument();
    expect(screen.getByText('tokenization present')).toBeInTheDocument();
    expect(submit()).toBeDisabled();

    const calls = vi.mocked(preflightGpuStart).mock.calls.length;
    vi.mocked(preflightGpuStart).mockResolvedValue(answer([]) as never);
    fireEvent.click(screen.getByRole('button', { name: 'Tokenize' }));
    await waitFor(() => expect(createTokenization).toHaveBeenCalledTimes(1));
    const [ds, model, payload] = createTokenization.mock.calls[0];
    expect(ds).toBe('ds_owt');
    expect(model).toBe('m_1');
    expect(payload.max_length).toBe(512);
    await waitFor(() => expect(vi.mocked(preflightGpuStart).mock.calls.length).toBeGreaterThan(calls));
    await waitFor(() => expect(submit()).not.toBeDisabled());
  });

  it('leaves submit enabled with only warnings', async () => {
    vi.mocked(preflightGpuStart).mockResolvedValue(answer([], [warning]) as never);
    await openWith(1);
    expect(await screen.findByText('The GPU is busy.')).toBeInTheDocument();
    expect(submit()).not.toBeDisabled();
  });

  it('shows the start route 409 message when submit is refused', async () => {
    vi.mocked(preflightGpuStart).mockResolvedValue(answer([]) as never);
    const err = Object.assign(new Error('Tokenize ds_owt for m_1 first.'), {
      status: 409, data: { code: 'tokenization_missing', message: 'Tokenize ds_owt for m_1 first.', refusals: [tokRefusal], warnings: [] },
    });
    vi.mocked(startSAEExtraction).mockRejectedValue(err);
    await openWith(1);
    await waitFor(() => expect(preflightGpuStart).toHaveBeenCalled());
    fireEvent.click(submit());
    expect(await screen.findByText('Tokenize ds_owt for m_1 first.')).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Tokenize' })).toBeInTheDocument();
  });
});
