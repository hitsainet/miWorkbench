/**
 * ENH-016 051-B task 4.1: the handoff export card in each state — no lens, unpublished, stale publication, ready with
 * an eligible record, a weak record that needs a reason, an unexportable record, stored handoffs (one stale), the
 * running and failed export — and ONE export request with its payload.
 */
import { describe, expect, it, vi } from 'vitest';
import { fireEvent, render, screen, waitFor } from '@testing-library/react';

import { HandoffExportCard } from './HandoffExportCard';
import type { JLensHandoffList, JLensHandoffProfileCandidate } from '../../types/jlens';

const CAND = (key: string, over: Partial<JLensHandoffProfileCandidate> = {}): JLensHandoffProfileCandidate => ({
  record_key: key, primitive: 'additive', direction_token: ' Rome', target_token: null, layers: [26, 27],
  direction_basis: 'jacobian_pullback', strength: 4, evidence_rung: 2, separated_from_control: true, n_trials: 12,
  exportable: true, eligible: true, needs_acknowledgement: false, reason: null, ...over,
});

function listing(over: Partial<JLensHandoffList['readiness']> = {}, handoffs: JLensHandoffList['handoffs'] = []):
  JLensHandoffList {
  return {
    slug: 'org--m',
    handoffs,
    readiness: {
      lens_sha256: '1'.repeat(64), published: true, publication_current: true,
      publication: { repo: 'org/lenses', revision: 'a'.repeat(40), shipped_lens_sha256: '2'.repeat(64) },
      refusal: null, watchlist_store: false,
      profiles: [
        CAND('ir_good'),
        CAND('ir_weak', { eligible: false, needs_acknowledgement: true, separated_from_control: false,
          reason: 'the intervened arm is not separated from its control' }),
        CAND('ir_clamp', { eligible: false, exportable: false, reason: 'the run held coordinates' }),
      ],
      ...over,
    },
  };
}

function makeApi(list: JLensHandoffList = listing()) {
  return {
    listHandoffs: vi.fn().mockResolvedValue(list),
    getHandoff: vi.fn().mockResolvedValue({ document: { kind: 'miworkbench.jlens-handoff/v1' }, gate: null,
      stale: false, stale_reasons: [], violations: [], warning: null }),
    exportHandoff: vi.fn().mockResolvedValue({ task_id: 'task-0123456789', model_id: 'm', slug: 'org--m',
      queue: 'extraction' }),
  };
}

// eslint-disable-next-line @typescript-eslint/no-explicit-any
const renderCard = (api: any, props: Partial<{ modelId: string; slug: string }> = {}, taskStatus = vi.fn()) =>
  render(<HandoffExportCard modelId={props.modelId ?? 'm'} slug={props.slug ?? 'org--m'} api={api}
    taskStatus={taskStatus} />);

describe('HandoffExportCard (ENH-016 051-B)', () => {
  it('without a lens reads nothing and cannot open', () => {
    const api = makeApi();
    renderCard(api, { slug: '' });
    expect(api.listHandoffs).not.toHaveBeenCalled();
    expect((screen.getByTestId('jlens-handoff-open') as HTMLButtonElement).disabled).toBe(true);
  });

  it.each([
    ['jlens_not_published', /Not published/],
    ['jlens_publication_stale', /another lens file/],
  ])('a %s lens says why and cannot export', async (refusal, text) => {
    const api = makeApi(listing({ refusal, publication_current: false }));
    renderCard(api);
    expect((await screen.findByTestId('jlens-handoff-publication')).textContent).toMatch(text);
    fireEvent.click(screen.getByTestId('jlens-handoff-open'));
    expect((screen.getByTestId('jlens-handoff-export') as HTMLButtonElement).disabled).toBe(true);
    expect(screen.getByTestId('jlens-handoff-blocked').textContent).toMatch(text);
  });

  it('shows each candidate with what it needs; an unexportable one cannot be chosen', async () => {
    renderCard(makeApi());
    fireEvent.click(await screen.findByTestId('jlens-handoff-open'));
    expect(screen.getByTestId('jlens-handoff-candidate-ir_good').textContent).toContain('validated');
    expect(screen.getByTestId('jlens-handoff-candidate-ir_weak').textContent).toMatch(/needs a reason: the intervened/);
    expect(screen.getByTestId('jlens-handoff-candidate-ir_clamp').textContent).toMatch(/not exportable/);
    expect((screen.getByLabelText('Include ir_clamp') as HTMLInputElement).disabled).toBe(true);
    expect(screen.getByTestId('jlens-handoff-no-watchlists')).toBeTruthy();
  });

  it('a weak record blocks the export until it has a reason; the request carries keys, reason and scope once', async () => {
    const api = makeApi();
    renderCard(api);
    fireEvent.click(await screen.findByTestId('jlens-handoff-open'));
    fireEvent.click(screen.getByLabelText('Include ir_good'));
    fireEvent.click(screen.getByLabelText('Include ir_weak'));
    const button = screen.getByTestId('jlens-handoff-export') as HTMLButtonElement;
    expect(button.disabled).toBe(true);
    fireEvent.change(screen.getByLabelText('Reason for ir_weak'), { target: { value: 'swap demo, null result' } });
    fireEvent.change(screen.getByLabelText('Serving positions for ir_good'), { target: { value: 'generated' } });
    expect(button.disabled).toBe(false);
    fireEvent.click(button);
    await waitFor(() => expect(api.exportHandoff).toHaveBeenCalledTimes(1));
    expect(api.exportHandoff).toHaveBeenCalledWith({
      model_id: 'm', lens_id: 'org--m', profile_record_keys: ['ir_good', 'ir_weak'],
      acknowledge_unvalidated: { ir_weak: 'swap demo, null result' }, positions_scope: { ir_good: 'generated' },
      gpu: 'auto',
    });
    expect((await screen.findByTestId('jlens-handoff-running')).textContent).toContain('task-012');
  });

  it('lists stored handoffs, marks a stale one, and downloads the document', async () => {
    const api = makeApi(listing({}, [
      { handoff_id: 'ho_new', created_at: '2026-12-12T18:00:00Z', slug: 'org--m', lens_sha256: '1', lens_gate: 'go',
        shipped_lens_sha256: '2', watchlists: 0, profiles: 2, stale: false, stale_reasons: [], valid: true },
      { handoff_id: 'ho_old', created_at: '2026-12-11T18:00:00Z', slug: 'org--m', lens_sha256: '0', lens_gate: 'go',
        shipped_lens_sha256: '2', watchlists: 0, profiles: 1, stale: true, stale_reasons: ['lens_changed'],
        valid: true },
    ]));
    const create = vi.fn(() => 'blob:x');
    const revoke = vi.fn();
    Object.assign(URL, { createObjectURL: create, revokeObjectURL: revoke });
    renderCard(api);
    expect((await screen.findByTestId('jlens-handoff-row-ho_new')).textContent).toContain('2 profiles');
    expect(screen.queryByTestId('jlens-handoff-stale-ho_new')).toBeNull();
    expect(screen.getByTestId('jlens-handoff-stale-ho_old').textContent).toContain('lens_changed');
    fireEvent.click(screen.getAllByText('Download')[0]);
    await waitFor(() => expect(api.getHandoff).toHaveBeenCalledWith('ho_new'));
    await waitFor(() => expect(create).toHaveBeenCalledTimes(1));
  });

  it('a refused export shows the reason', async () => {
    const api = makeApi();
    api.exportHandoff.mockRejectedValue(new Error('jlens_ungated: the lens is not open for export_miserver'));
    renderCard(api);
    fireEvent.click(await screen.findByTestId('jlens-handoff-open'));
    fireEvent.click(screen.getByTestId('jlens-handoff-export'));
    expect((await screen.findByTestId('jlens-handoff-failed')).textContent).toMatch(/jlens_ungated/);
  });
});
