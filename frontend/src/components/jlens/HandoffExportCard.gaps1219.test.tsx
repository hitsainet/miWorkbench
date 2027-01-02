/**
 * Demo gaps 2026-12-19, UI half (UI-MCP parity):
 *   G1  a profile name chosen at export travels as `profile_names`; an imported profile is renamed in miServer once.
 *   G2  a candidate's per-prompt results are read (one call, the record's key) and shown row by row.
 *   G3  "Run again" re-runs on the kept prompts: `prompts_from_record_key` plus the appended ones, once.
 * MUTATION CONTROLS (run 2026-12-19, each RED): drop `profile_names` from the export body; drop the rename call;
 * drop `prompts_from_record_key` from the re-run body.
 */
import { describe, expect, it, vi } from 'vitest';
import { fireEvent, render, screen, waitFor } from '@testing-library/react';

import { HandoffExportCard } from './HandoffExportCard';
import { InterventionPromptsView } from './InterventionPromptsView';
import type { JLensHandoffList, JLensHandoffProfileCandidate, JLensRerunRecipe } from '../../types/jlens';

const KEY = 'ir_0123456789abcdef';
const RERUN: JLensRerunRecipe = {
  primitive: 'coordinate_swap', direction_token: ' Cisco', target_token: ' Juniper', layers: [16, 23],
  positions: 'all', strength: null, direction_basis: 'jacobian_pullback', control_seed: 3, k: 1,
};
const CAND: JLensHandoffProfileCandidate = {
  record_key: KEY, primitive: 'coordinate_swap', direction_token: ' Cisco', target_token: ' Juniper', layers: [16, 23],
  direction_basis: 'jacobian_pullback', strength: null, evidence_rung: 2, separated_from_control: true, n_trials: 24,
  exportable: true, eligible: true, needs_acknowledgement: false, reason: null, rerun: RERUN,
} as JLensHandoffProfileCandidate;

const listing = (): JLensHandoffList => ({
  slug: 'org--m',
  handoffs: [{ handoff_id: 'ho_0000000000000001', created_at: '2026-12-19T12:00:00Z', slug: 'org--m',
    lens_sha256: '1'.repeat(64), shipped_lens_sha256: '2'.repeat(64), lens_gate: 'go', watchlists: 0, profiles: 1,
    stale: false, stale_reasons: [], valid: true }],
  readiness: {
    lens_sha256: '1'.repeat(64), published: true, publication_current: true, publication: null, refusal: null,
    watchlist_store: false, profiles: [CAND],
  },
} as unknown as JLensHandoffList);

const PAGE = {
  record_key: KEY, slug: 'org--m', lens_sha256: '1'.repeat(64), stale: false, n_prompts: 2, offset: 0, limit: 50,
  rows: [
    { index: 0, prompt: 'Cisco routers run', baseline_rank: 3, intervened_rank: 0, control_rank: null,
      control_ranks: [{ seed: 3, rank: null }], baseline_top_token: ' IOS', intervened_top_token: ' Juniper',
      control_top_token: ' IOS', baseline_hit_top1: false, intervened_hit_top1: true, control_hit_top1: false,
      baseline_hit_top5: true, intervened_hit_top5: true, control_hit_top5: false },
    { index: 1, prompt: 'Cisco switches use', baseline_rank: 9, intervened_rank: 2, control_rank: 12,
      control_ranks: [{ seed: 3, rank: 12 }], baseline_top_token: ' NX', intervened_top_token: ' a',
      control_top_token: ' NX', baseline_hit_top1: false, intervened_hit_top1: false, control_hit_top1: false,
      baseline_hit_top5: false, intervened_hit_top5: true, control_hit_top5: false },
  ],
};

function makeApi() {
  return {
    listHandoffs: vi.fn().mockResolvedValue(listing()),
    getHandoff: vi.fn(),
    exportHandoff: vi.fn().mockResolvedValue({ task_id: 'task-0123456789', model_id: 'm', slug: 'org--m' }),
    sendHandoffToMiServer: vi.fn().mockResolvedValue({
      handoff_id: 'ho_0000000000000001',
      lens: { status: 'imported', lens_id: 'jl_1', import_status: 'ready', lens_sha256: null, error: null },
      watchlists: [],
      profiles: [{ index: 0, status: 'imported', profile_id: 'jp_00000000000b1', name: 'cisco-juniper', scope: 'all',
        error: null, rename: { status: 'renamed', name: 'cisco-juniper', error: null } }],
      not_sent: { watchlists: 0, profiles: 0 }, imported: 2, refused: 0, next: [],
    }),
    renameMiServerProfile: vi.fn().mockResolvedValue({ profile_id: 'jp_00000000000b1', name: 'late band',
      scope: 'all', active: false, primitive: 'coordinate_swap' }),
    getInterventionPrompts: vi.fn().mockResolvedValue(PAGE),
    deleteInterventionPrompts: vi.fn().mockResolvedValue({ record_key: KEY, deleted: true }),
    intervene: vi.fn().mockResolvedValue({ task_id: 'task-rerun-01', model_id: 'm' }),
  };
}

describe('demo gaps 2026-12-19 (UI)', () => {
  it('G1: the export carries the chosen profile name once', async () => {
    const api = makeApi();
    render(<HandoffExportCard modelId="m" slug="org--m" api={api} taskStatus={vi.fn()} />);
    fireEvent.click(await screen.findByTestId('jlens-handoff-open'));
    fireEvent.click(screen.getByLabelText(`Include ${KEY}`));
    fireEvent.change(screen.getByTestId(`jlens-handoff-name-${KEY}`), { target: { value: '  cisco-juniper  ' } });
    fireEvent.click(screen.getByTestId('jlens-handoff-export'));
    await waitFor(() => expect(api.exportHandoff).toHaveBeenCalledTimes(1));
    expect(api.exportHandoff.mock.calls[0][0].profile_names).toEqual({ [KEY]: 'cisco-juniper' });
  });

  it('G1: an imported profile is renamed in miServer once with the typed name', async () => {
    const api = makeApi();
    render(<HandoffExportCard modelId="m" slug="org--m" api={api} taskStatus={vi.fn()} />);
    fireEvent.click(await screen.findByTestId('jlens-handoff-send-profiles'));
    fireEvent.click(screen.getByTestId('jlens-handoff-send-ho_0000000000000001'));
    expect((await screen.findByTestId('jlens-handoff-sent-profile-0-name')).textContent).toMatch(/cisco-juniper/);
    fireEvent.change(screen.getByTestId('jlens-handoff-profile-name-0'), { target: { value: 'late band' } });
    fireEvent.click(screen.getByTestId('jlens-handoff-profile-rename-0'));
    await waitFor(() => expect(api.renameMiServerProfile).toHaveBeenCalledTimes(1));
    expect(api.renameMiServerProfile).toHaveBeenCalledWith('jp_00000000000b1', 'late band');
    await waitFor(() =>
      expect(screen.getByTestId('jlens-handoff-sent-profile-0-name').textContent).toMatch(/late band/));
  });

  it('G2: the card opens a record\'s per-prompt results', async () => {
    const api = makeApi();
    render(<HandoffExportCard modelId="m" slug="org--m" api={api} taskStatus={vi.fn()} />);
    fireEvent.click(await screen.findByTestId('jlens-handoff-open'));
    fireEvent.click(screen.getByTestId(`jlens-handoff-prompts-${KEY}`));
    await waitFor(() => expect(api.getInterventionPrompts).toHaveBeenCalledTimes(1));
    expect(api.getInterventionPrompts).toHaveBeenCalledWith(KEY, 0, 50);
    expect((await screen.findByTestId('jlens-prompts-row-0')).textContent).toMatch(/Cisco routers run.*Juniper/);
    expect(screen.getByTestId('jlens-prompts-row-1').textContent).toMatch(/top-5/);
  });

  it('G3: re-runs on the kept prompts plus appended ones, once', async () => {
    const api = makeApi();
    render(<InterventionPromptsView recordKey={KEY} modelId="m" slug="org--m" rerun={RERUN} api={api} />);
    await screen.findByTestId('jlens-prompts-row-0');
    fireEvent.change(screen.getByLabelText(`More prompts for ${KEY}`), { target: { value: 'Cisco firewalls run\n\n' } });
    fireEvent.click(screen.getByTestId(`jlens-prompts-rerun-${KEY}`));
    await waitFor(() => expect(api.intervene).toHaveBeenCalledTimes(1));
    const body = api.intervene.mock.calls[0][0];
    expect(body.prompts_from_record_key).toBe(KEY);
    expect(body.prompts).toEqual(['Cisco firewalls run']);
    expect(body).toMatchObject({ primitive: 'coordinate_swap', direction_token: ' Cisco', target_token: ' Juniper',
      layers: [16, 23], control_seed: 3, artifact_id: 'org--m', model_id: 'm' });
    expect(await screen.findByTestId(`jlens-prompts-rerun-started-${KEY}`)).toBeTruthy();
  });

  it('G3: deleting the kept prompts calls the delete once', async () => {
    const api = makeApi();
    render(<InterventionPromptsView recordKey={KEY} modelId="m" slug="org--m" rerun={RERUN} api={api} />);
    fireEvent.click(await screen.findByTestId(`jlens-prompts-delete-${KEY}`));
    await waitFor(() => expect(api.deleteInterventionPrompts).toHaveBeenCalledTimes(1));
    expect(api.deleteInterventionPrompts).toHaveBeenCalledWith(KEY);
    expect((await screen.findByRole('alert')).textContent).toMatch(/deleted/);
  });
});
