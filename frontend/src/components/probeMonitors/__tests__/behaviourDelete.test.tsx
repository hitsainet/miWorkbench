/**
 * ENH-014 PW3a FR-3a.14 (sweep B 17): Delete on a behaviour's detail, through `behavioursApi.remove` (which had no
 * caller) and the real API client: exactly ONE `DELETE /probe-monitors/behaviours/{key}`, no body (FR-3.0.6). The
 * reads are stubbed; the delete is the real client over the fetch recorder. A key in use is refused 409 by the
 * server, and that refusal is shown.
 *
 * Controls (PW3a record): the Delete button's onClick emptied; `onDeleted={() => setSelected(null)}` removed from
 * BehavioursTab: each red here.
 */
import { render, screen, waitFor, fireEvent } from '@testing-library/react';
import { beforeEach, describe, expect, it, vi } from 'vitest';

import { installFetchRecorder } from '../../../test/fetchRecorder';

const reads = vi.hoisted(() => ({
  list: vi.fn(), get: vi.fn(), versions: vi.fn(), checklist: vi.fn(), history: vi.fn(),
}));
vi.mock('../../../api/behaviours', async (importOriginal) => {
  const real = (await importOriginal()) as { behavioursApi: Record<string, unknown> };
  return { behavioursApi: { ...real.behavioursApi, ...reads } };
});
vi.mock('../../../api/spotChecks', () => ({ spotChecksApi: {
  availability: vi.fn().mockResolvedValue({ available: false, reason: 'not connected', url: null }),
  list: vi.fn().mockResolvedValue({ spot_checks: [] }),
} }));

import { BehavioursTab } from '../BehavioursTab';

const KEY = 'unused-behaviour';
const DETAIL = {
  key: KEY, catalogued: true, current_version: 1, archived: false, archived_at: null, archived_by: null,
  created_by: 'operator', created_at: null, updated_at: null,
  definition: { version: 1, name: 'Unused', description: null, positive_meaning: 'p', negative_meaning: null,
    target_fpr: null, created_by: 'operator', created_at: null },
  counts: { prompts: 0, runs: 0, probes: 0, views: 0 },
  adopted: { prompts: [], runs: [], probes: [], views: [] },
};

beforeEach(() => {
  Object.values(reads).forEach((fn) => fn.mockReset());
  reads.list.mockResolvedValue({ behaviours: [DETAIL], uncatalogued: [] });
  reads.get.mockResolvedValue(DETAIL);
  reads.checklist.mockResolvedValue({ key: KEY, status: 'draft', steps: [] });
  reads.versions.mockResolvedValue({ key: KEY, versions: [] });
  reads.history.mockResolvedValue({ key: KEY, total: 0, entries: [] });
  vi.spyOn(window, 'confirm').mockReturnValue(true);
});

async function openDetail() {
  render(<BehavioursTab />);
  fireEvent.click(await screen.findByRole('button', { name: new RegExp(KEY) }));
  return screen.findByRole('button', { name: /delete behaviour/i });
}

describe('deleting an unused behaviour', () => {
  it('sends one DELETE for the key and clears the selection', async () => {
    const net = installFetchRecorder([{ method: 'DELETE', path: `/probe-monitors/behaviours/${KEY}`, status: 204 }]);
    fireEvent.click(await openDetail());
    await waitFor(() => expect(net.to('DELETE', /behaviours\//)).toHaveLength(1));
    expect(net.to('DELETE', /behaviours\//)[0]).toEqual({
      method: 'DELETE', path: `/probe-monitors/behaviours/${KEY}`, query: '', body: undefined,
    });
    expect(window.confirm).toHaveBeenCalledWith(expect.stringContaining('every version'));
    await waitFor(() => expect(screen.queryByRole('button', { name: /delete behaviour/i })).not.toBeInTheDocument());
  });

  it('sends nothing when the operator does not confirm', async () => {
    const net = installFetchRecorder([]);
    vi.mocked(window.confirm).mockReturnValue(false);
    fireEvent.click(await openDetail());
    await new Promise((r) => setTimeout(r, 20));
    expect(net.to('DELETE', /behaviours\//)).toEqual([]);
  });

  it('shows the 409 refusal of a behaviour in use', async () => {
    installFetchRecorder([{ method: 'DELETE', path: `/probe-monitors/behaviours/${KEY}`, status: 409,
      body: { detail: { code: 'behaviour_in_use', message: 'behaviour is used by 2 probes; archive it instead' } } }]);
    fireEvent.click(await openDetail());
    expect(await screen.findByText(/archive it instead/i)).toBeInTheDocument();
  });
});
