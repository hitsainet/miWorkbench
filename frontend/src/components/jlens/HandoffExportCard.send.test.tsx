/**
 * Acceptance 2026-12-18 (G1/G2, UI-MCP parity): a stored handoff is sent to miServer by id from the card, with its
 * watchlists and profiles as chosen, and each item's result is shown. A stale handoff offers no send.
 */
import { describe, expect, it, vi } from 'vitest';
import { fireEvent, render, screen, waitFor } from '@testing-library/react';

import { HandoffExportCard } from './HandoffExportCard';
import type { JLensHandoffList } from '../../types/jlens';

const row = (id: string, stale = false) => ({
  handoff_id: id, created_at: '2026-12-18T12:20:00Z', slug: 'org--m', lens_sha256: '1'.repeat(64),
  shipped_lens_sha256: '2'.repeat(64), lens_gate: 'go', watchlists: 1, profiles: 1, stale,
  stale_reasons: stale ? ['lens_changed'] : [], valid: true,
});

const listing = (): JLensHandoffList => ({
  slug: 'org--m',
  handoffs: [row('ho_0000000000000001'), row('ho_0000000000000002', true)],
  readiness: {
    lens_sha256: '1'.repeat(64), published: true, publication_current: true, publication: null, refusal: null,
    watchlist_store: true, profiles: [],
  },
} as unknown as JLensHandoffList);

const REPORT = {
  handoff_id: 'ho_0000000000000001',
  lens: { status: 'imported', lens_id: 'jl_000000000001', import_status: 'importing', lens_sha256: null, error: null },
  watchlists: [{ index: 0, status: 'refused', watchlist_id: null, name: null,
    error: { http_status: 409, miserver_code: 'WATCHLIST_CONFLICT', message: 'same entry again' } }],
  profiles: [],
  not_sent: { watchlists: 0, profiles: 1 }, imported: 1, refused: 1, next: [],
};

function makeApi() {
  return {
    listHandoffs: vi.fn().mockResolvedValue(listing()),
    getHandoff: vi.fn(),
    exportHandoff: vi.fn(),
    sendHandoffToMiServer: vi.fn().mockResolvedValue(REPORT),
  };
}

describe('HandoffExportCard: send to miServer', () => {
  it('sends the handoff by id once with the chosen entries and shows each item', async () => {
    const api = makeApi();
    render(<HandoffExportCard modelId="m" slug="org--m" api={api} taskStatus={vi.fn()} />);
    const send = await screen.findByTestId('jlens-handoff-send-ho_0000000000000001');
    fireEvent.click(screen.getByTestId('jlens-handoff-send-profiles'));
    fireEvent.click(send);
    await waitFor(() => expect(api.sendHandoffToMiServer).toHaveBeenCalledTimes(1));
    expect(api.sendHandoffToMiServer).toHaveBeenCalledWith('ho_0000000000000001',
      { include_watchlists: true, include_profiles: false });
    expect((await screen.findByTestId('jlens-handoff-sent')).textContent).toMatch(/1 imported, 1 refused/);
    expect(screen.getByTestId('jlens-handoff-sent-watchlist-0').textContent).toMatch(/WATCHLIST_CONFLICT/);
    expect(screen.getByTestId('jlens-handoff-sent-lens').textContent).toMatch(/jl_000000000001/);
  });

  it('offers no send for a stale handoff', async () => {
    render(<HandoffExportCard modelId="m" slug="org--m" api={makeApi()} taskStatus={vi.fn()} />);
    await screen.findByTestId('jlens-handoff-send-ho_0000000000000001');
    expect(screen.queryByTestId('jlens-handoff-send-ho_0000000000000002')).toBeNull();
  });

  it('sends the chosen profile scope, shows each profile\'s scope and sets it once with the chosen value', async () => {
    const report = {
      ...REPORT,
      watchlists: [],
      profiles: [{ index: 0, status: 'imported', profile_id: 'jp_00000000000b1', name: 'p', scope: 'write', error: null }],
      not_sent: { watchlists: 0, profiles: 0 }, imported: 2, refused: 0,
    };
    const api = {
      ...makeApi(),
      sendHandoffToMiServer: vi.fn().mockResolvedValue(report),
      setMiServerProfileScope: vi.fn().mockResolvedValue({ profile_id: 'jp_00000000000b1', scope: 'block_output' }),
    };
    render(<HandoffExportCard modelId="m" slug="org--m" api={api} taskStatus={vi.fn()} />);
    const send = await screen.findByTestId('jlens-handoff-send-ho_0000000000000001');
    fireEvent.change(screen.getByTestId('jlens-handoff-send-scope'), { target: { value: 'write' } });
    fireEvent.click(send);
    await waitFor(() => expect(api.sendHandoffToMiServer).toHaveBeenCalledTimes(1));
    expect(api.sendHandoffToMiServer).toHaveBeenCalledWith('ho_0000000000000001',
      { include_watchlists: true, include_profiles: true, profile_scope: 'write' });
    expect((await screen.findByTestId('jlens-handoff-sent-profile-0-scope')).textContent).toMatch(/write matrices/);
    fireEvent.change(screen.getByTestId('jlens-handoff-profile-scope-0'), { target: { value: 'block_output' } });
    fireEvent.click(screen.getByTestId('jlens-handoff-profile-scope-set-0'));
    await waitFor(() => expect(api.setMiServerProfileScope).toHaveBeenCalledTimes(1));
    expect(api.setMiServerProfileScope).toHaveBeenCalledWith('jp_00000000000b1', 'block_output');
    await waitFor(() =>
      expect(screen.getByTestId('jlens-handoff-sent-profile-0-scope').textContent).toMatch(/block output/));
  });

  it('shows miServer\'s refusal of a scope change', async () => {
    const report = {
      ...REPORT, watchlists: [],
      profiles: [{ index: 0, status: 'imported', profile_id: 'jp_1', name: 'p', scope: 'block_output', error: null }],
    };
    const api = {
      ...makeApi(),
      sendHandoffToMiServer: vi.fn().mockResolvedValue(report),
      setMiServerProfileScope: vi.fn().mockRejectedValue(new Error('JLENS_PROFILE_ACTIVE: deactivate it first')),
    };
    render(<HandoffExportCard modelId="m" slug="org--m" api={api} taskStatus={vi.fn()} />);
    fireEvent.click(await screen.findByTestId('jlens-handoff-send-ho_0000000000000001'));
    fireEvent.change(await screen.findByTestId('jlens-handoff-profile-scope-0'), { target: { value: 'write' } });
    fireEvent.click(screen.getByTestId('jlens-handoff-profile-scope-set-0'));
    expect((await screen.findByTestId('jlens-handoff-sent-profile-0')).textContent).toMatch(/JLENS_PROFILE_ACTIVE/);
  });
});
