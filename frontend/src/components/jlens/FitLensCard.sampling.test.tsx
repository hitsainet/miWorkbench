/**
 * UI/MCP parity (ENH-016 train 2): `fit_jlens_artifact` takes n_prompts, sample_seed, min_chars and max_chars for a
 * dataset or a miDataworks version source; the Fit card must send them too, and never for inline prompts.
 */
import { describe, expect, it, vi, beforeEach } from 'vitest';
import { render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { FitLensCard, parseSampling, EMPTY_SAMPLING } from './FitLensCard';

vi.mock('../../api/jlens', () => ({
  jlensApi: {
    fit: vi.fn(),
    costEstimate: vi.fn(),
    listMidataworksSets: vi.fn().mockRejectedValue(new Error('absent')),
  },
}));
vi.mock('../../api/models', () => ({ getTaskStatus: vi.fn() }));
vi.mock('../../api/datasets', () => ({
  getDatasets: vi.fn().mockResolvedValue({ data: [{ id: 'ds-1', name: 'wiki' }] }),
}));

import { jlensApi } from '../../api/jlens';

beforeEach(() => {
  vi.mocked(jlensApi.fit).mockReset();
  vi.mocked(jlensApi.fit).mockResolvedValue({ task_id: 't-1', model_id: 'm_1', queue: 'extraction' });
});

async function openWithDataset(user: ReturnType<typeof userEvent.setup>) {
  render(<FitLensCard modelId="m_1" onFitted={vi.fn()} />);
  await user.click(screen.getByRole('button', { name: /fit a lens/i }));
  await user.click(screen.getByRole('radio', { name: /^dataset$/i }));
  await waitFor(() => expect(screen.getByRole('option', { name: 'wiki' })).toBeTruthy());
  await user.selectOptions(screen.getByRole('combobox', { name: 'Dataset' }), 'ds-1');
  await user.type(screen.getByLabelText(/probe prompt/i), 'The capital of France is');
  await user.type(screen.getByLabelText(/expected intermediate/i), 'Paris');
}

describe('FitLensCard sampling parameters (parity with fit_jlens_artifact)', () => {
  it('sends n_prompts, sample_seed, min_chars and max_chars for a dataset source, once', async () => {
    const user = userEvent.setup();
    await openWithDataset(user);
    await user.type(screen.getByLabelText('Records'), '500');
    await user.type(screen.getByLabelText('Sample seed'), '7');
    await user.type(screen.getByLabelText('Min chars'), '300');
    await user.type(screen.getByLabelText('Max chars'), '900');
    await user.click(screen.getByRole('button', { name: /^fit$/i }));
    await waitFor(() => expect(jlensApi.fit).toHaveBeenCalledTimes(1));
    const sent = vi.mocked(jlensApi.fit).mock.calls[0][0];
    expect(sent).toMatchObject({ dataset_id: 'ds-1', n_prompts: 500, sample_seed: 7, min_chars: 300, max_chars: 900 });
    expect(sent.prompts).toBeUndefined();
  });

  it('omits blank fields (the server default or the version mark applies)', async () => {
    const user = userEvent.setup();
    await openWithDataset(user);
    await user.type(screen.getByLabelText('Sample seed'), '3');
    await user.click(screen.getByRole('button', { name: /^fit$/i }));
    await waitFor(() => expect(jlensApi.fit).toHaveBeenCalledTimes(1));
    const sent = vi.mocked(jlensApi.fit).mock.calls[0][0];
    expect(sent.sample_seed).toBe(3);
    expect('n_prompts' in sent || 'min_chars' in sent || 'max_chars' in sent).toBe(false);
  });

  it('refuses an out-of-bounds value instead of sending it', async () => {
    const user = userEvent.setup();
    await openWithDataset(user);
    await user.type(screen.getByLabelText('Records'), '50');
    expect(screen.getByRole('button', { name: /^fit$/i })).toBeDisabled();
    expect(screen.getByRole('alert').textContent).toMatch(/whole numbers/);
  });

  it('sends corpus_construction=records for a dataset only when chosen', async () => {
    const user = userEvent.setup();
    await openWithDataset(user);
    const select = screen.getByTestId('jlens-fit-corpus-construction') as HTMLSelectElement;
    expect(select.value).toBe('chunks');
    await user.selectOptions(select, 'records');
    await user.click(screen.getByRole('button', { name: /^fit$/i }));
    await waitFor(() => expect(jlensApi.fit).toHaveBeenCalledTimes(1));
    expect(vi.mocked(jlensApi.fit).mock.calls[0][0]).toMatchObject({ dataset_id: 'ds-1', corpus_construction: 'records' });
  });

  it('sends no corpus_construction by default (the server default is chunks)', async () => {
    const user = userEvent.setup();
    await openWithDataset(user);
    await user.click(screen.getByRole('button', { name: /^fit$/i }));
    await waitFor(() => expect(jlensApi.fit).toHaveBeenCalledTimes(1));
    expect('corpus_construction' in vi.mocked(jlensApi.fit).mock.calls[0][0]).toBe(false);
  });

  it('fits the default corpus with no prompts or dataset, and records when chosen', async () => {
    const user = userEvent.setup();
    render(<FitLensCard modelId="m_1" onFitted={vi.fn()} />);
    await user.click(screen.getByRole('button', { name: /fit a lens/i }));
    await user.click(screen.getByTestId('jlens-fit-source-default'));
    await user.type(screen.getByLabelText(/probe prompt/i), 'The capital of France is');
    await user.type(screen.getByLabelText(/expected intermediate/i), 'Paris');
    expect((screen.getByTestId('jlens-fit-corpus-construction') as HTMLSelectElement).value).toBe('chunks');
    await user.click(screen.getByRole('button', { name: /^fit$/i }));
    await waitFor(() => expect(jlensApi.fit).toHaveBeenCalledTimes(1));
    const first = vi.mocked(jlensApi.fit).mock.calls[0][0];
    expect(['prompts', 'dataset_id', 'dataset_version', 'corpus_construction'].filter((k) => k in first)).toEqual([]);
    expect(first.stop_rule).toBe('window_mean');
  });

  it('sends corpus_construction=records and each stop rule for the default corpus', async () => {
    const user = userEvent.setup();
    render(<FitLensCard modelId="m_1" onFitted={vi.fn()} />);
    await user.click(screen.getByRole('button', { name: /fit a lens/i }));
    await user.click(screen.getByTestId('jlens-fit-source-default'));
    await user.type(screen.getByLabelText(/probe prompt/i), 'The capital of France is');
    await user.type(screen.getByLabelText(/expected intermediate/i), 'Paris');
    await user.selectOptions(screen.getByTestId('jlens-fit-corpus-construction'), 'records');
    await user.selectOptions(screen.getByTestId('jlens-fit-stop-rule'), 'running_mean');
    await user.click(screen.getByRole('button', { name: /^fit$/i }));
    await waitFor(() => expect(jlensApi.fit).toHaveBeenCalledTimes(1));
    const sent = vi.mocked(jlensApi.fit).mock.calls[0][0];
    expect([sent.corpus_construction, sent.stop_rule, sent.prompts, sent.dataset_id]).toEqual(['records', 'running_mean', undefined, undefined]);
  });

  it('offers no corpus construction for inline prompts', async () => {
    const user = userEvent.setup();
    render(<FitLensCard modelId="m_1" onFitted={vi.fn()} />);
    await user.click(screen.getByRole('button', { name: /fit a lens/i }));
    expect(screen.queryByTestId('jlens-fit-corpus-construction')).toBeNull();
  });

  it('shows no sampling fields for inline prompts', async () => {
    const user = userEvent.setup();
    render(<FitLensCard modelId="m_1" onFitted={vi.fn()} />);
    await user.click(screen.getByRole('button', { name: /fit a lens/i }));
    expect(screen.queryByTestId('jlens-fit-sampling')).toBeNull();
  });

  it('parseSampling: blank omitted, bounds enforced', () => {
    expect(parseSampling(EMPTY_SAMPLING)).toEqual({});
    expect(parseSampling({ ...EMPTY_SAMPLING, max_chars: '49' })).toBeNull();
    expect(parseSampling({ ...EMPTY_SAMPLING, min_chars: '1.5' })).toBeNull();
    expect(parseSampling({ ...EMPTY_SAMPLING, n_prompts: '20000' })).toEqual({ n_prompts: 20000 });
  });
});
