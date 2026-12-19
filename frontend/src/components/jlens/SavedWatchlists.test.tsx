/**
 * 054 FR-3/FR-4. MUTATION CONTROLS:
 *   * drop `disabled={!!w.latest?.stale}` on Export -> "stale disables export" fails
 *   * drop the target-FPR check from canCalibrate  -> "calibrate needs a target" fails
 */
import { describe, expect, it, vi, beforeEach } from 'vitest';
import { render, screen, fireEvent, waitFor } from '@testing-library/react';
import { SavedWatchlists } from './WatchlistCard';
import type { JLensWatchlist, JLensWatchlistVersion } from '../../types/jlens';

vi.mock('../../api/jlens', () => ({
  jlensApi: { listWatchlists: vi.fn(), getWatchlist: vi.fn(), calibrateWatchlist: vi.fn(), createWatchlist: vi.fn() },
}));
import { jlensApi } from '../../api/jlens';

const version = (stale: boolean): JLensWatchlistVersion => ({
  id: 'v1', number: 1, lens_slug: 'lens', lens_sha256: 'a'.repeat(64), scoring_definition: 'd',
  window_aggregation: 'mean', concepts: [{ token: ' bomb', threshold: null }], control_set: [], layers: null,
  concept_selection: {}, warnings: [], calibration_id: null, created_at: null, stale,
  stale_reason: stale ? 'lens_refitted' : null, current_lens_sha256: 'b'.repeat(64),
});
const wl = (stale: boolean): JLensWatchlist => ({
  id: 'w1', name: 'weapons', created_at: null, version_count: 1, latest: version(stale), versions: [version(stale)],
  calibrations: [],
});

beforeEach(() => vi.clearAllMocks());

describe('SavedWatchlists', () => {
  it('a stale version says so and its export is disabled with the reason', async () => {
    vi.mocked(jlensApi.listWatchlists).mockResolvedValue({ watchlists: [wl(true)], total: 1 });
    render(<SavedWatchlists />);
    expect(await screen.findByTestId('stale-w1')).toHaveTextContent('stale: lens refitted');
    const exp = screen.getByRole('button', { name: /export/i });
    expect(exp).toBeDisabled();
    expect(exp).toHaveAttribute('title', expect.stringMatching(/refitted/));
  });

  it('a current version can export', async () => {
    vi.mocked(jlensApi.listWatchlists).mockResolvedValue({ watchlists: [wl(false)], total: 1 });
    render(<SavedWatchlists />);
    expect(await screen.findByRole('button', { name: /export/i })).toBeEnabled();
    expect(screen.queryByTestId('stale-w1')).toBeNull();
  });

  it('calibrate needs a target FPR, then sends rows, target and aggregation', async () => {
    vi.mocked(jlensApi.listWatchlists).mockResolvedValue({ watchlists: [wl(false)], total: 1 });
    vi.mocked(jlensApi.getWatchlist).mockResolvedValue(wl(false));
    vi.mocked(jlensApi.calibrateWatchlist).mockResolvedValue({ calibration_id: 'c', task_id: 't', status: 'queued' });
    render(<SavedWatchlists />);
    fireEvent.click(await screen.findByRole('button', { name: 'weapons' }));
    fireEvent.change(await screen.findByLabelText('Calibration rows'),
      { target: { value: '{"row_id":"r1","text":"x","split_role":"threshold_fit","label":0}' } });
    const go = screen.getByRole('button', { name: /calibrate/i });
    expect(go).toBeDisabled();
    fireEvent.change(screen.getByLabelText('Target FPR'), { target: { value: '0.05' } });
    fireEvent.change(screen.getByLabelText('Aggregation'), { target: { value: 'max' } });
    fireEvent.click(go);
    await waitFor(() => expect(jlensApi.calibrateWatchlist).toHaveBeenCalledTimes(1));
    const [id, body] = vi.mocked(jlensApi.calibrateWatchlist).mock.calls[0];
    expect(id).toBe('w1');
    expect(body.target_fpr).toBe(0.05);
    expect(body.window_aggregation).toBe('max');
    expect((body.source as { rows: unknown[] }).rows).toHaveLength(1);
  });
});

describe('SavedWatchlists miDataworks source', () => {
  it('a version id calibrates from that miDataworks version, no inline rows needed', async () => {
    vi.mocked(jlensApi.listWatchlists).mockResolvedValue({ watchlists: [wl(false)], total: 1 });
    vi.mocked(jlensApi.getWatchlist).mockResolvedValue(wl(false));
    vi.mocked(jlensApi.calibrateWatchlist).mockResolvedValue({ calibration_id: 'c', task_id: 't', status: 'queued' });
    render(<SavedWatchlists />);
    fireEvent.click(await screen.findByRole('button', { name: 'weapons' }));
    fireEvent.change(await screen.findByLabelText('Calibration miDataworks version'), { target: { value: 'dv_cal_2' } });
    fireEvent.change(screen.getByLabelText('Target FPR'), { target: { value: '0.05' } });
    fireEvent.click(screen.getByRole('button', { name: /calibrate/i }));
    await waitFor(() => expect(jlensApi.calibrateWatchlist).toHaveBeenCalledTimes(1));
    expect(vi.mocked(jlensApi.calibrateWatchlist).mock.calls[0][1].source)
      .toEqual({ kind: 'midataworks', version_id: 'dv_cal_2' });
  });
});

describe('SavedWatchlists renewal', () => {
  it('"New version on current lens" posts an empty body for that watchlist, once', async () => {
    vi.mocked(jlensApi.listWatchlists).mockResolvedValue({ watchlists: [wl(true)], total: 1 });
    (jlensApi as unknown as { newWatchlistVersion: ReturnType<typeof vi.fn> }).newWatchlistVersion =
      vi.fn().mockResolvedValue(wl(false));
    render(<SavedWatchlists />);
    fireEvent.click(await screen.findByRole('button', { name: /new version on current lens/i }));
    const fn = (jlensApi as unknown as { newWatchlistVersion: ReturnType<typeof vi.fn> }).newWatchlistVersion;
    await waitFor(() => expect(fn).toHaveBeenCalledTimes(1));
    expect(fn.mock.calls[0]).toEqual(['w1', {}]);
  });
});

/** 057 FR-057.30/.31. CONTROLS: drop the family_target_fpr spread; drop the caveat map; drop the threshold note. */
describe('SavedWatchlists 057 family target and caveats', () => {
  const caveated = (): JLensWatchlist => {
    const v = { ...version(false), caveats: [{ code: 'multi_piece_concept' as const, concept: ' Washington',
      n_pieces: 2, message: "' Washington' is 2 tokens; the watchlist scores its FIRST piece only" }],
    threshold_note: 'Scores are raw lens-logit differences with no final norm' };
    return { ...wl(false), latest: v, versions: [v] };
  };

  it('shows the multi-piece caveat and the residual-norm note on a version', async () => {
    vi.mocked(jlensApi.listWatchlists).mockResolvedValue({ watchlists: [caveated()], total: 1 });
    vi.mocked(jlensApi.getWatchlist).mockResolvedValue(caveated());
    render(<SavedWatchlists />);
    fireEvent.click(await screen.findByRole('button', { name: 'weapons' }));
    expect(await screen.findByTestId('caveat-v1- Washington')).toHaveTextContent('FIRST piece only');
    expect(screen.getByTestId('threshold-note-v1')).toHaveTextContent('no final norm');
  });

  it('sends family_target_fpr only when filled, and refuses one outside (0, 1)', async () => {
    vi.mocked(jlensApi.listWatchlists).mockResolvedValue({ watchlists: [wl(false)], total: 1 });
    vi.mocked(jlensApi.getWatchlist).mockResolvedValue(wl(false));
    vi.mocked(jlensApi.calibrateWatchlist).mockResolvedValue({ calibration_id: 'c', task_id: 't', status: 'queued' });
    render(<SavedWatchlists />);
    fireEvent.click(await screen.findByRole('button', { name: 'weapons' }));
    fireEvent.change(await screen.findByLabelText('Calibration rows'),
      { target: { value: '{"row_id":"r1","text":"x","split_role":"threshold_fit","label":0}' } });
    fireEvent.change(screen.getByLabelText('Target FPR'), { target: { value: '0.01' } });
    const go = screen.getByRole('button', { name: /calibrate/i });
    fireEvent.click(go);
    await waitFor(() => expect(jlensApi.calibrateWatchlist).toHaveBeenCalledTimes(1));
    expect(vi.mocked(jlensApi.calibrateWatchlist).mock.calls[0][1]).not.toHaveProperty('family_target_fpr');
    fireEvent.change(screen.getByLabelText('Family target FPR'), { target: { value: '1.5' } });
    expect(go).toBeDisabled();
    fireEvent.change(screen.getByLabelText('Family target FPR'), { target: { value: '0.05' } });
    fireEvent.click(go);
    await waitFor(() => expect(jlensApi.calibrateWatchlist).toHaveBeenCalledTimes(2));
    expect(vi.mocked(jlensApi.calibrateWatchlist).mock.calls[1][1].family_target_fpr).toBe(0.05);
  });
});
