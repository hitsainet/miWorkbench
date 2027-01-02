/**
 * 052 FTASKS 5.1, 5.2 (FR-052.15): the miDataworks version paths of the fit and replication cards, and the overlap
 * result. Request bodies and call counts are asserted, not "was called".
 *
 * MUTATION CONTROLS (recorded in 0xcc/reviews/052_implementation_controls_2026-12-12.md):
 *   * FitLensCard sends `prompts` for a version source          -> "a version source sends dataset_version" red
 *   * the version radio is not disabled on a refusal            -> "not connected: disabled with the reason" red
 *   * ReplicationCard drops the `dw:` prefix branch             -> "a version set is sent as version_id" red
 *   * OverlapResult enables Acknowledge with a blank reason     -> "acknowledge needs a reason" red
 */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { act, fireEvent, render, screen, waitFor } from '@testing-library/react';

vi.mock('../../api/jlens', () => ({
  jlensApi: {
    fit: vi.fn(),
    costEstimate: vi.fn(),
    listMidataworksSets: vi.fn(),
    getMidataworksSet: vi.fn(),
    runOverlapCheck: vi.fn(),
  },
}));
vi.mock('../../api/models', () => ({ getTaskStatus: vi.fn() }));
vi.mock('../../api/datasets', () => ({ getDatasets: vi.fn().mockResolvedValue({ data: [] }) }));

import { APIError } from '../../api/client';
import { jlensApi } from '../../api/jlens';
import { useModelsStore } from '../../stores/modelsStore';
import type { Model } from '../../types/model';
import { FitLensCard } from './FitLensCard';
import { FitSourcePicker, EMPTY_SOURCE } from './FitSourcePicker';
import { OverlapResult } from './OverlapResult';
import { ReplicationCard } from './ReplicationCard';

const MODEL = {
  id: 'm_1',
  name: 'llama',
  repo_id: 'meta-llama/Llama-3.1-8B-Instruct',
  architecture_config: { hidden_size: 64, num_hidden_layers: 4 },
} as unknown as Model;

const SET = {
  version_id: 'dv_fit_1',
  number: 3,
  state: 'published',
  splits: [{ name: 'fit', rows: 120, mark: { set_kind: 'fit_corpus', n: 120, min_chars: 10, max_chars: 200, seed: 7 } }],
  published: { repo_id: 'org/fit', commit: 'c'.repeat(40) },
  caveats: [{ code: 'overlap_not_checked' }],
};

beforeEach(() => {
  vi.clearAllMocks();
  useModelsStore.setState({ models: [MODEL] });
});
afterEach(() => vi.useRealTimers());

describe('FitSourcePicker', () => {
  it('not connected: the version option stays visible, disabled, with the reason in words', async () => {
    const api = {
      listMidataworksSets: vi.fn().mockRejectedValue(new APIError(503, 'not connected')),
      getMidataworksSet: vi.fn(),
    };
    render(<FitSourcePicker modelRepoId="o/m" value={EMPTY_SOURCE} onChange={vi.fn()}
                            listDatasets={async () => []} api={api} />);
    expect(await screen.findByTestId('jlens-fit-version-unavailable')).toHaveTextContent('miDataworks is not connected');
    expect(screen.getByTestId('jlens-fit-source-version')).toBeDisabled();
    expect(api.listMidataworksSets).toHaveBeenCalledTimes(1);
    expect(api.listMidataworksSets).toHaveBeenCalledWith({ model_id: 'o/m', set_kind: 'fit_corpus' });
  });

  it('a chosen version shows what the fit will read: rows, band, n, seed, commit and caveats', async () => {
    const api = {
      listMidataworksSets: vi.fn().mockResolvedValue({ items: [SET] }),
      getMidataworksSet: vi.fn().mockResolvedValue(SET),
    };
    render(<FitSourcePicker modelRepoId="o/m" value={{ ...EMPTY_SOURCE, kind: 'version', versionId: 'dv_fit_1' }}
                            onChange={vi.fn()} listDatasets={async () => []} api={api} />);
    const detail = await screen.findByTestId('jlens-fit-version-detail');
    expect(detail.textContent).toMatch(/120 rows · band 10–200 characters · n 120 · seed 7 · commit cccccccccccc/);
    expect(detail.textContent).toMatch(/overlap_not_checked/);
    expect(api.getMidataworksSet).toHaveBeenCalledWith('dv_fit_1');
  });
});

describe('FitLensCard with a miDataworks version (5.1)', () => {
  it('a version source sends dataset_version, no prompts, and needs no corpus name', async () => {
    vi.mocked(jlensApi.listMidataworksSets).mockResolvedValue({ items: [SET] } as never);
    vi.mocked(jlensApi.getMidataworksSet).mockResolvedValue(SET as never);
    vi.mocked(jlensApi.fit).mockResolvedValue({ task_id: 't1' } as never);
    render(<FitLensCard modelId="m_1" onFitted={vi.fn()} />);
    fireEvent.click(screen.getByRole('button', { name: /fit a lens/i }));
    const radio = await screen.findByTestId('jlens-fit-source-version');
    await waitFor(() => expect(radio).not.toBeDisabled());
    fireEvent.click(radio);
    fireEvent.change(await screen.findByRole('combobox', { name: 'miDataworks version' }), { target: { value: 'dv_fit_1' } });
    fireEvent.change(document.getElementById('jlens-probe-prompt') as HTMLElement, {
      target: { value: 'The capital of the country of the Eiffel Tower is' },
    });
    fireEvent.change(document.getElementById('jlens-probe-expected') as HTMLElement, { target: { value: 'France' } });
    const submit = screen.getByRole('button', { name: /^fit$/i });
    await waitFor(() => expect(submit).not.toBeDisabled());
    fireEvent.click(submit);
    await waitFor(() => expect(jlensApi.fit).toHaveBeenCalledTimes(1));
    const sent = vi.mocked(jlensApi.fit).mock.calls[0][0] as unknown as Record<string, unknown>;
    expect(sent.dataset_version).toEqual({ version_id: 'dv_fit_1', split: 'fit' });
    expect(sent).not.toHaveProperty('prompts');
    expect(sent).not.toHaveProperty('dataset_id');
  });
});

describe('ReplicationCard with miDataworks versions (5.2)', () => {
  const api = () => ({
    costEstimate: vi.fn().mockResolvedValue({ operation: 'readout', order_of_magnitude_seconds: 1,
                                              order_of_magnitude_peak_bytes: 1, basis: 'b' }),
    listReplicationReports: vi.fn().mockResolvedValue({ reports: [] }),
    startReplicationRun: vi.fn(),
  });

  async function open(a: ReturnType<typeof api>, checkOverlap = vi.fn(),
                      listChecks = vi.fn().mockResolvedValue({ reports: [] })) {
    const listVersions = vi.fn().mockResolvedValue({ items: [{ version_id: 'dv_eval_1' }] });
    render(
      // eslint-disable-next-line @typescript-eslint/no-explicit-any
      <ReplicationCard modelId="m_1" slug="org--l" api={a as any} listDatasets={async () => []}
                       listVersions={listVersions} checkOverlap={checkOverlap} listChecks={listChecks}
                       taskStatus={vi.fn()} />,
    );
    fireEvent.click(screen.getByRole('button', { name: /replication…/i }));
    expect(await screen.findAllByRole('option', { name: 'miDataworks dv_eval_1' })).toHaveLength(6);
    expect(listVersions).toHaveBeenCalledWith({ model_id: MODEL.repo_id, set_kind: 'replication_eval' });
    fireEvent.change(screen.getByLabelText('multihop'), { target: { value: 'dw:dv_eval_1' } });
    fireEvent.change(screen.getByLabelText(/reference commit/i), { target: { value: '581d3986' } });
  }

  it('a version set is sent as version_id; an overlap refusal shows the counts and runs on an acknowledged reason',
    async () => {
      const a = api();
      const refusal = new APIError(409, 'overlap', {
        code: 'jlens_eval_overlap', fit_hashes: 'stored',
        sets: [{ name: 'multihop', rows: 10, overlap: 2, sample_row_ids: [3, 7] }],
      });
      a.startReplicationRun.mockRejectedValueOnce(refusal).mockResolvedValueOnce({ task_id: 't-rep', sets: [] });
      await open(a);
      await act(async () => { fireEvent.click(screen.getByRole('button', { name: /start replication run/i })); });
      expect(a.startReplicationRun.mock.calls[0][0].sets).toEqual([{ name: 'multihop', version_id: 'dv_eval_1' }]);
      expect((await screen.findByTestId('jlens-overlap-result')).textContent).toMatch(/multihop: 2 of 10 rows overlap \(rows 3, 7\)/);
      fireEvent.change(screen.getByLabelText(/reason the overlap is acceptable/i), { target: { value: 'on purpose' } });
      await act(async () => { fireEvent.click(screen.getByRole('button', { name: /acknowledge and run/i })); });
      expect(a.startReplicationRun).toHaveBeenCalledTimes(2);
      expect(a.startReplicationRun.mock.calls[1][0]).toMatchObject({ acknowledge_overlap: true,
                                                                     overlap_reason: 'on purpose' });
    });

  it('Check overlap sends the chosen sets once and shows the stored result', async () => {
    const check = vi.fn().mockResolvedValue({ fit_hashes: 'stored', sets: [
      { name: 'multihop', rows: 10, overlap: 0, sample_row_ids: [] }] });
    await open(api(), check);
    await act(async () => { fireEvent.click(screen.getByRole('button', { name: /check overlap/i })); });
    expect(check).toHaveBeenCalledTimes(1);
    expect(check).toHaveBeenCalledWith({ slug: 'org--l', sets: [{ name: 'multihop', version_id: 'dv_eval_1' }] });
    expect((await screen.findByTestId('jlens-overlap-result')).textContent).toMatch(/0 of 10 rows overlap/);
  });
});

describe('OverlapResult', () => {
  it('names a set the check could not read (debt 2026-12-15), and shows nothing when none was omitted', () => {
    const { unmount } = render(<OverlapResult result={{
      fit_hashes: 'stored', sets: [{ name: 'typo', rows: 2, overlap: 0, sample_row_ids: [] }],
      omitted_sets: [{ name: 'poetry', source: 'dataset', reason: 'download incomplete' }],
    }} />);
    expect(screen.getByTestId('jlens-overlap-omitted')).toHaveTextContent('poetry: not checked');
    expect(screen.getByTestId('jlens-overlap-omitted')).toHaveTextContent('download incomplete');
    unmount();
    render(<OverlapResult result={{ fit_hashes: 'stored', sets: [] }} />);
    expect(screen.queryByTestId('jlens-overlap-omitted')).toBeNull();
  });

  it('acknowledge needs a reason, and an unchecked corpus says why', () => {
    const onAck = vi.fn();
    render(<OverlapResult result={{ fit_hashes: 'not_checked', fit_hashes_reason: 'fitted before 052', sets: [] }}
                          onAcknowledge={onAck} />);
    expect(screen.getByTestId('jlens-overlap-not-checked')).toHaveTextContent('fitted before 052');
    const button = screen.getByRole('button', { name: /acknowledge and run/i });
    expect(button).toBeDisabled();
    fireEvent.change(screen.getByLabelText(/reason the overlap is acceptable/i), { target: { value: '  ' } });
    expect(button).toBeDisabled();
    fireEvent.change(screen.getByLabelText(/reason the overlap is acceptable/i), { target: { value: 'ok' } });
    fireEvent.click(button);
    expect(onAck).toHaveBeenCalledTimes(1);
    expect(onAck).toHaveBeenCalledWith('ok');
  });
});

describe('ReplicationCard stored overlap checks (5.2)', () => {
  it('shows the newest stored check of the lens, read once by its slug', async () => {
    const listChecks = vi.fn().mockResolvedValue({ reports: [
      { fit_hashes: 'stored', sets: [{ name: 'typo', rows: 4, overlap: 1, sample_row_ids: [2] }] },
      { fit_hashes: 'stored', sets: [{ name: 'typo', rows: 4, overlap: 0, sample_row_ids: [] }] }] });
    render(
      // eslint-disable-next-line @typescript-eslint/no-explicit-any
      <ReplicationCard modelId="m_1" slug="org--l" api={{ costEstimate: vi.fn().mockResolvedValue(null),
        listReplicationReports: vi.fn().mockResolvedValue({ reports: [] }), startReplicationRun: vi.fn() } as any}
        listDatasets={async () => []} listVersions={vi.fn().mockRejectedValue(new APIError(503, 'x'))}
        listChecks={listChecks} taskStatus={vi.fn()} />,
    );
    fireEvent.click(screen.getByRole('button', { name: /replication…/i }));
    expect((await screen.findByTestId('jlens-overlap-last')).textContent).toMatch(/typo: 1 of 4 rows overlap \(rows 2\)/);
    expect(listChecks).toHaveBeenCalledTimes(1);
    expect(listChecks).toHaveBeenCalledWith('org--l');
  });
});
