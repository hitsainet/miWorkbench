/**
 * 050 FTASKS 7.3: the replication card, one test per state (cost, start, running, failed, finished). The request body
 * and the call count are asserted, not "was called".
 */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { act, fireEvent, render, screen } from '@testing-library/react';

import { ReplicationCard } from './ReplicationCard';
import { useModelsStore } from '../../stores/modelsStore';
import type { Model } from '../../types/model';
import type { JLensReplicationReport } from '../../types/jlens';

const MODEL = {
  id: 'm_tiny',
  name: 'tiny',
  architecture_config: { hidden_size: 64, num_hidden_layers: 4 },
} as unknown as Model;

const REPORT: JLensReplicationReport = {
  model_id: 'm_tiny',
  reference_commit: '581d3986',
  complete: false,
  missing: { 'tiny-lm': ['poetry'] },
  evaluation_sets: ['multihop', 'poetry'],
  notes: '',
  results: [],
  report_id: 'rr_abc123',
  slug: 'tiny-lm',
  created_at: '2026-12-10T14:00:00Z',
  sets: [
    { name: 'multihop', status: 'measured' },
    { name: 'poetry', status: 'failed', reason: 'dataset rows have no intermediates' },
  ],
};

function makeApi(overrides: Partial<Record<string, unknown>> = {}) {
  return {
    costEstimate: vi.fn().mockResolvedValue({
      operation: 'readout',
      order_of_magnitude_seconds: 1,
      order_of_magnitude_peak_bytes: 256,
      basis: 'positions x layers matvecs, plus the resident model',
    }),
    listReplicationReports: vi.fn().mockResolvedValue({ reports: [] }),
    startReplicationRun: vi.fn().mockResolvedValue({
      task_id: 'task-0123456789', slug: 'tiny-lm', model_id: 'm_tiny', sets: [], queue: 'gpu',
    }),
    ...overrides,
  };
}

const DATASETS = async () => [{ id: 'ds_multihop', name: 'multihop @ 581d3986' }];

async function openCard(api: ReturnType<typeof makeApi>, taskStatus = vi.fn()) {
  render(
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    <ReplicationCard modelId="m_tiny" slug="tiny-lm" api={api as any} listDatasets={DATASETS} taskStatus={taskStatus} />
  );
  fireEvent.click(screen.getByRole('button', { name: /replication…/i }));
  expect(await screen.findAllByRole('option', { name: 'multihop @ 581d3986' })).toHaveLength(6);
}

function fillForm() {
  fireEvent.change(screen.getByLabelText('multihop'), { target: { value: 'ds_multihop' } });
  fireEvent.change(screen.getByLabelText(/reference commit/i), { target: { value: '581d3986' } });
}

beforeEach(() => {
  useModelsStore.setState({ models: [MODEL] });
});
afterEach(() => {
  vi.useRealTimers();
});

describe('ReplicationCard (050 7.3)', () => {
  it('cost: asks the server for a readout estimate with the model’s own dimensions, before anything runs', async () => {
    const api = makeApi();
    await openCard(api);
    expect((await screen.findByTestId('jlens-replication-cost')).textContent).toMatch(/per prompt.*1 s.*256 bytes/);
    expect(api.costEstimate).toHaveBeenCalledTimes(1);
    expect(api.costEstimate).toHaveBeenCalledWith({ operation: 'readout', d_model: 64, n_layers: 4 });
    expect(api.startReplicationRun).not.toHaveBeenCalled();
  });

  it('start: refuses to send without a set and a reference commit, then sends exactly one request', async () => {
    const api = makeApi();
    await openCard(api);
    const startBtn = screen.getByRole('button', { name: /start replication run/i });
    expect(startBtn).toBeDisabled();
    expect(screen.getByTestId('jlens-replication-blocked').textContent).toMatch(/at least one evaluation set/);
    fireEvent.change(screen.getByLabelText('multihop'), { target: { value: 'ds_multihop' } });
    fireEvent.change(screen.getByLabelText(/reference commit/i), { target: { value: 'nothex' } });
    expect(screen.getByTestId('jlens-replication-blocked').textContent).toMatch(/7 to 40 hexadecimal/);
    fireEvent.change(screen.getByLabelText(/reference commit/i), { target: { value: '581d3986' } });
    expect(startBtn).toBeEnabled();
    fireEvent.click(startBtn);
    await screen.findByTestId('jlens-replication-running');
    expect(api.startReplicationRun).toHaveBeenCalledTimes(1);
    expect(api.startReplicationRun).toHaveBeenCalledWith({
      slug: 'tiny-lm',
      sets: [{ name: 'multihop', dataset_id: 'ds_multihop' }],
      reference_commit: '581d3986',
      gpu: 'auto',
    });
  });

  it('vendored: a set run from its vendored copy sends no dataset, and an empty commit is left to the server', async () => {
    const api = makeApi();
    await openCard(api);
    fireEvent.change(screen.getByLabelText('poetry'), { target: { value: '__vendored__' } });
    fireEvent.click(screen.getByRole('button', { name: /start replication run/i }));
    await screen.findByTestId('jlens-replication-running');
    expect(api.startReplicationRun).toHaveBeenCalledTimes(1);
    expect(api.startReplicationRun).toHaveBeenCalledWith({ slug: 'tiny-lm', sets: [{ name: 'poetry' }], gpu: 'auto' });
  });

  it('running: says so with the task, and a second start is blocked', async () => {
    const api = makeApi();
    await openCard(api, vi.fn().mockResolvedValue({ state: 'PENDING' }));
    fillForm();
    fireEvent.click(screen.getByRole('button', { name: /start replication run/i }));
    expect((await screen.findByTestId('jlens-replication-running')).textContent).toMatch(/task-012/);
    expect(screen.getByRole('button', { name: /running/i })).toBeDisabled();
  });

  it('failed: a refusal before queuing is shown with the server’s reason, never swallowed', async () => {
    const api = makeApi({
      startReplicationRun: vi.fn().mockRejectedValue(new Error('jlens_replication_set_unpinned: multihop has no recorded commit')),
    });
    await openCard(api);
    fillForm();
    fireEvent.click(screen.getByRole('button', { name: /start replication run/i }));
    expect((await screen.findByTestId('jlens-replication-failed')).textContent).toMatch(/set_unpinned: multihop/);
    expect(screen.getByRole('button', { name: /start replication run/i })).toBeEnabled();
  });

  it('failed: a task that fails says its error', async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    const api = makeApi();
    await openCard(api, vi.fn().mockResolvedValue({ state: 'FAILURE', error: 'CUDA out of memory' }));
    fillForm();
    fireEvent.click(screen.getByRole('button', { name: /start replication run/i }));
    await screen.findByTestId('jlens-replication-running');
    await act(async () => { await vi.advanceTimersByTimeAsync(5000); });
    expect((await screen.findByTestId('jlens-replication-failed')).textContent).toBe('CUDA out of memory');
  });

  it('finished: re-reads the reports and lists them, a failed set with its reason', async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    const list = vi.fn().mockResolvedValueOnce({ reports: [] }).mockResolvedValue({ reports: [REPORT] });
    const api = makeApi({ listReplicationReports: list });
    await openCard(api, vi.fn().mockResolvedValue({ state: 'SUCCESS', result: { report_id: 'rr_abc123' } }));
    fillForm();
    fireEvent.click(screen.getByRole('button', { name: /start replication run/i }));
    await screen.findByTestId('jlens-replication-running');
    await act(async () => { await vi.advanceTimersByTimeAsync(5000); });
    await screen.findByTestId('jlens-replication-finished');
    const reports = screen.getByTestId('jlens-replication-reports');
    expect(await screen.findByText('rr_abc123')).toBeTruthy();
    expect(reports.textContent).toMatch(/incomplete/);
    expect(reports.textContent).toMatch(/poetry failed: dataset rows have no intermediates/);
    expect(list).toHaveBeenCalledTimes(2);
    expect(list).toHaveBeenLastCalledWith('tiny-lm');
  });
});

describe('ReplicationCard (050-2 review, surviving mutation F17)', () => {
  it('sends the reference commit trimmed, as the check that enabled the button read it', async () => {
    const api = makeApi();
    await openCard(api);
    fireEvent.change(screen.getByLabelText('multihop'), { target: { value: 'ds_multihop' } });
    fireEvent.change(screen.getByLabelText(/reference commit/i), { target: { value: '  581d3986 ' } });
    fireEvent.click(screen.getByRole('button', { name: /start replication run/i }));
    await screen.findByTestId('jlens-replication-running');
    expect(api.startReplicationRun).toHaveBeenCalledTimes(1);
    expect(api.startReplicationRun.mock.calls[0][0].reference_commit).toBe('581d3986');
  });
});
