/**
 * Gap G-J (2026-12-19), UI half (UI-MCP parity with get_jlens_intervention_record): each intervention record in the
 * handoff card shows its `record_key`, and "Record" reads that one record whole (one call, its key) and shows it.
 * MUTATION CONTROL (2026-12-19, RED): drop the `api.getInterventionRecord(key)` call from `toggleRecord`.
 */
import { describe, expect, it, vi } from 'vitest';
import { fireEvent, render, screen, waitFor } from '@testing-library/react';

import { HandoffExportCard } from './HandoffExportCard';
import type { JLensHandoffList, JLensHandoffProfileCandidate } from '../../types/jlens';

const KEY = 'ir_0123456789abcdef';
const CAND = {
  record_key: KEY, primitive: 'coordinate_swap', direction_token: ' Cisco', target_token: ' Juniper', layers: [16],
  direction_basis: 'jacobian_pullback', strength: null, evidence_rung: 2, separated_from_control: true, n_trials: 24,
  exportable: true, eligible: true, needs_acknowledgement: false, reason: null, rerun: null,
} as unknown as JLensHandoffProfileCandidate;

const listing = (): JLensHandoffList => ({
  slug: 'org--m',
  handoffs: [],
  readiness: {
    lens_sha256: '1'.repeat(64), published: true, publication_current: true, publication: null, refusal: null,
    watchlist_store: false, profiles: [CAND],
  },
} as unknown as JLensHandoffList);

function makeApi(fail = false) {
  return {
    listHandoffs: vi.fn().mockResolvedValue(listing()),
    getHandoff: vi.fn(),
    exportHandoff: vi.fn(),
    getInterventionRecord: fail
      ? vi.fn().mockRejectedValue(new Error('No intervention record'))
      : vi.fn().mockResolvedValue({ record_key: KEY, slug: 'org--m', lens_sha256: '1'.repeat(64),
        record: { steering_recipe: { primitive: 'coordinate_swap' }, control: { seeds: [3, 4, 5] } } }),
  };
}

describe('gap G-J (UI): one intervention record, whole', () => {
  it('shows each record key and reads one record in full, once', async () => {
    const api = makeApi();
    render(<HandoffExportCard modelId="m" slug="org--m" api={api} taskStatus={vi.fn()} />);
    fireEvent.click(await screen.findByTestId('jlens-handoff-open'));
    expect(screen.getByTestId(`jlens-handoff-key-${KEY}`).textContent).toBe(KEY);
    fireEvent.click(screen.getByTestId(`jlens-handoff-record-${KEY}`));
    await waitFor(() => expect(api.getInterventionRecord).toHaveBeenCalledTimes(1));
    expect(api.getInterventionRecord).toHaveBeenCalledWith(KEY);
    await waitFor(() =>
      expect(screen.getByTestId(`jlens-handoff-record-body-${KEY}`).textContent).toMatch(/"seeds"/));
    fireEvent.click(screen.getByTestId(`jlens-handoff-record-${KEY}`));
    expect(screen.queryByTestId(`jlens-handoff-record-body-${KEY}`)).toBeNull();
    expect(api.getInterventionRecord).toHaveBeenCalledTimes(1);
  });

  it('says when the record cannot be read', async () => {
    const api = makeApi(true);
    render(<HandoffExportCard modelId="m" slug="org--m" api={api} taskStatus={vi.fn()} />);
    fireEvent.click(await screen.findByTestId('jlens-handoff-open'));
    fireEvent.click(screen.getByTestId(`jlens-handoff-record-${KEY}`));
    await waitFor(() =>
      expect(screen.getByTestId(`jlens-handoff-record-body-${KEY}`).textContent).toMatch(/Could not read the record/));
  });
});
