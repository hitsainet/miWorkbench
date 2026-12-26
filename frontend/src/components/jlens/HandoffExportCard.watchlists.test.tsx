/**
 * UI/MCP parity (ENH-016 train 2): export_jlens_handoff takes `watchlist_ids`; with 054's store on the build the card
 * offers this lens's saved watchlists and sends the chosen ones, never a stale one.
 */
import { describe, expect, it, vi } from 'vitest';
import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { HandoffExportCard } from './HandoffExportCard';

const version = (over: Record<string, unknown> = {}) => ({
  id: 'v1', number: 1, lens_slug: 'org--m', lens_sha256: 'a'.repeat(64), scoring_definition: 'd',
  window_aggregation: 'mean', concepts: [], control_set: [], layers: null, concept_selection: {}, warnings: [],
  calibration_id: null, created_at: null, stale: false, stale_reason: null, current_lens_sha256: null, ...over,
});

function makeApi() {
  return {
    listHandoffs: vi.fn().mockResolvedValue({
      slug: 'org--m', handoffs: [],
      readiness: { lens_sha256: 'a'.repeat(64), published: true, publication_current: true,
        publication: { repo: 'o/r', revision: 'b'.repeat(40) }, refusal: null, profiles: [], watchlist_store: true },
    }),
    getHandoff: vi.fn(),
    exportHandoff: vi.fn().mockResolvedValue({ task_id: 'task-1', model_id: 'm', slug: 'org--m', queue: 'extraction' }),
    listWatchlists: vi.fn().mockResolvedValue({
      total: 3,
      watchlists: [
        { id: 'wl-a', name: 'capitals', created_at: null, version_count: 1, latest: version() },
        { id: 'wl-s', name: 'old', created_at: null, version_count: 1,
          latest: version({ stale: true, stale_reason: 'lens_refitted' }) },
        { id: 'wl-x', name: 'other lens', created_at: null, version_count: 1, latest: version({ lens_slug: 'org--z' }) },
      ],
    }),
  };
}

describe('HandoffExportCard carries saved watchlists (parity with export_jlens_handoff)', () => {
  it('offers only this lens\'s watchlists, disables a stale one, and sends the chosen ids once', async () => {
    const api = makeApi();
    render(<HandoffExportCard modelId="m" slug="org--m" api={api} taskStatus={vi.fn()} />);
    fireEvent.click(await screen.findByTestId('jlens-handoff-open'));
    const pick = await screen.findByLabelText('Carry watchlist capitals');
    expect(screen.queryByLabelText('Carry watchlist other lens')).toBeNull();
    expect((screen.getByLabelText('Carry watchlist old') as HTMLInputElement).disabled).toBe(true);
    fireEvent.click(pick);
    fireEvent.click(screen.getByTestId('jlens-handoff-export'));
    await waitFor(() => expect(api.exportHandoff).toHaveBeenCalledTimes(1));
    expect(api.exportHandoff.mock.calls[0][0]).toMatchObject({ model_id: 'm', lens_id: 'org--m', watchlist_ids: ['wl-a'] });
  });

  it('sends no watchlist_ids when none is chosen', async () => {
    const api = makeApi();
    render(<HandoffExportCard modelId="m" slug="org--m" api={api} taskStatus={vi.fn()} />);
    fireEvent.click(await screen.findByTestId('jlens-handoff-open'));
    await screen.findByLabelText('Carry watchlist capitals');
    fireEvent.click(screen.getByTestId('jlens-handoff-export'));
    await waitFor(() => expect(api.exportHandoff).toHaveBeenCalledTimes(1));
    expect('watchlist_ids' in api.exportHandoff.mock.calls[0][0]).toBe(false);
  });
});
