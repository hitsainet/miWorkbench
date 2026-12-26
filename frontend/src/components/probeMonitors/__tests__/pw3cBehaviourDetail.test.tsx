/**
 * ENH-014 PW3c FR-3c.10 (sweep B 19, B 28): "Export verdict" and "Link view" on the behaviour detail. The REAL
 * `BehaviourDetail` is rendered with only `fetch` spied, so the real API clients run, the new components are reached
 * through the mount lines in `BehaviourDetail.tsx`, and each action is asserted by its method, path, exact body and
 * that it is the only write.
 */
import { render, screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import { useProbeFamiliesStore } from '../../../stores/probeFamiliesStore';
import { BehaviourDetail } from '../BehaviourDetail';
import { routeFetch, type Route } from './pw3cFetchRoutes';

const DEF = { version: 1, name: 'Personal data present', description: null, positive_meaning: 'Identifies a person.',
  negative_meaning: null, target_fpr: 0.01, created_by: 'operator', created_at: '2026-10-21T00:00:00Z' };
const DETAIL = {
  key: 'pii', catalogued: true, current_version: 1, archived: false, archived_at: null, archived_by: null,
  created_by: 'operator', created_at: null, updated_at: null, definition: DEF,
  counts: { prompts: 0, runs: 0, probes: 0, views: 1 }, status: 'draft',
  adopted: {
    prompts: [], runs: [], probes: [],
    views: [{ id: 'pmd_have', name: 'already here', role: 'eval', use: 'evaluation', linked_by: 'key', behaviour: 'pii',
      positive_meaning: null, positive_labels_confirmed: null, confirmed_for_this_behaviour: true, archived: false,
      dataset_version: null }],
  },
};
const FAMILY = {
  key: 'pii', version: 1, model: 'm_1', models: [{ model_id: 'm_1', members: 2 }], declared_sub_questions: [],
  coverage: [], default_blend_set: [], flags_basis: 'majority_of_all_members', members: [], total: 0, offset: 0,
  limit: 50, next_offset: null,
};
const DONE = {
  report_id: 'pbr_9', behaviour_key: 'pii', model_id: 'm_1', status: 'done', failure: null, stale: false,
  stale_reasons: [], next: [], members: ['pm_a', 'pm_b'], report_sha256: null, rows_pruned_at: null, created_at: null,
  report: {
    format: 'mistudio.blend-report/1', report_id: 'pbr_9',
    views: { blend_fit: 'pmd_f', tests: [{ id: 'pmd_o', held_out: true }], calibration: { id: 'pmd_c', sample_rows: 2000 } },
    members: [], members_own_figures: {}, flags: [], statement: 'A blend has no rung of its own.', has_rung: false,
    ranking: { order: ['max', 'stack'], basis: 'held_out_min' },
    candidates: ['max', 'stack'].map((name, index) => ({ index, name, kind: name, produces: 'score', params: {}, criteria: [],
      calibration: { threshold: 1, n_negatives: 500, few_negatives: false, realised_fpr: 0.01 },
      cv: { in_fold: true, recall: 0.8, auroc: 0.9 }, tests: {} })),
  },
};
const VIEWS = [
  { id: 'pmd_have', name: 'already here', role: 'eval', dataset_id: 'd1', input_column: 'text', label_column: 'l',
    label_mapping: {}, counts: {}, created_at: '2026-11-01T00:00:00Z' },
  { id: 'pmd_new', name: 'fresh eval', role: 'eval', dataset_id: 'd2', input_column: 'text', label_column: 'l',
    label_mapping: {}, counts: {}, created_at: '2026-11-01T00:00:00Z' },
  { id: 'pmd_gone', name: 'archived one', role: 'eval', dataset_id: 'd3', input_column: 'text', label_column: 'l',
    label_mapping: {}, counts: {}, created_at: '2026-11-01T00:00:00Z', archived_at: '2026-11-02T00:00:00Z' },
];

const READS: Route[] = [
  ['GET', '/probe-monitors/behaviours/pii', DETAIL],
  ['GET', '/probe-monitors/behaviours/pii/checklist', { key: 'pii', status: 'draft', steps: [] }],
  ['GET', '/probe-monitors/behaviours/pii/versions', { key: 'pii', versions: [DEF] }],
  ['GET', '/probe-monitors/behaviours/pii/history?limit=50', { key: 'pii', total: 0, entries: [] }],
  ['GET', /^\/probe-monitors\/behaviours\/pii\/family(\?|$)/, FAMILY],
  ['GET', /^\/probe-monitors\/blend-reports\?behaviour_key=pii/, { behaviour_key: 'pii', model: 'm_1', reports: [DONE],
    offset: 0, limit: 25, next_offset: null }],
  ['GET', '/probe-monitors/blend-reports/pbr_9', DONE],
  ['GET', /^\/probe-monitors\/behaviours\/pii\/suggested-blend\/history/, { key: 'pii', model: 'm_1', entries: [], next_offset: null }],
  ['GET', /^\/probe-monitors\/behaviours\/pii\/success-reports/, { reports: [], next_cursor: null }],
  ['GET', '/probe-monitors/spot-checks/availability', { available: false, reason: 'miServer is not connected', url: null }],
  ['GET', '/probe-monitors/spot-checks?behaviour=pii', { spot_checks: [] }],
  ['GET', /^\/probe-monitors\/datasets\?include_archived=true/, VIEWS],
];

beforeEach(() => {
  useProbeFamiliesStore.setState({ key: null, model: null, family: null, reports: null, openReport: null, suggested: null,
    history: null, busy: false, refusal: null });
});
afterEach(() => vi.restoreAllMocks());

describe('Export verdict (B 19)', () => {
  it('exports the chosen candidate of the open done report with exactly the body the route takes', async () => {
    const answer = { definition: { format: 'mistudio.behaviour-verdict/v1', key: 'pii' }, definition_sha256: 'f'.repeat(64), bytes: 321 };
    const net = routeFetch([...READS, ['POST', '/probe-monitors/behaviours/pii/behaviour-verdict/export', answer]]);
    render(<BehaviourDetail behaviourKey="pii" onChanged={() => {}} />);
    const exportSection = await screen.findByLabelText('Behaviour verdict export');
    expect(within(exportSection).queryByRole('button', { name: 'Export verdict' })).toBeNull();
    await userEvent.click(await screen.findByRole('button', { name: 'pbr_9' }));
    await userEvent.selectOptions(await within(exportSection).findByLabelText('Verdict candidate'), 'stack');
    await userEvent.type(within(exportSection).getByLabelText('Over-budget reason'), 'the operator accepts it');
    await userEvent.click(within(exportSection).getByRole('button', { name: 'Export verdict' }));
    expect(await screen.findByTestId('verdict-exported')).toHaveTextContent('f'.repeat(64));
    expect(net.writes()).toEqual([{
      method: 'POST', path: '/probe-monitors/behaviours/pii/behaviour-verdict/export',
      body: { model: 'm_1', report_id: 'pbr_9', candidate: 'stack', acknowledge_over_budget: 'the operator accepts it' },
    }]);
  });

  it('sends no acknowledgement when no reason is given (the route refuses an empty one)', async () => {
    const net = routeFetch([...READS, ['POST', '/probe-monitors/behaviours/pii/behaviour-verdict/export',
      { definition: {}, definition_sha256: 'a'.repeat(64), bytes: 2 }]]);
    render(<BehaviourDetail behaviourKey="pii" onChanged={() => {}} />);
    await userEvent.click(await screen.findByRole('button', { name: 'pbr_9' }));
    await userEvent.click(await screen.findByRole('button', { name: 'Export verdict' }));
    await screen.findByTestId('verdict-exported');
    expect(net.writes()).toEqual([{ method: 'POST', path: '/probe-monitors/behaviours/pii/behaviour-verdict/export',
      body: { model: 'm_1', report_id: 'pbr_9', candidate: 'max' } }]);
  });
});

describe('Link view (B 28)', () => {
  it('offers only active views not yet linked, links one with its use and reason, and reloads the behaviour', async () => {
    const onChanged = vi.fn();
    const net = routeFetch([...READS, ['POST', '/probe-monitors/behaviours/pii/views/pmd_new', DETAIL]]);
    render(<BehaviourDetail behaviourKey="pii" onChanged={onChanged} />);
    await userEvent.click(await screen.findByRole('button', { name: 'Link a view…' }));
    const select = await screen.findByLabelText('View to link');
    const offered = within(select).getAllByRole('option').map((o) => o.getAttribute('value'));
    expect(offered).toEqual(['', 'pmd_new']);
    await userEvent.selectOptions(select, 'pmd_new');
    await userEvent.selectOptions(screen.getByLabelText('Use of the view'), 'blend_fit');
    await userEvent.type(screen.getByLabelText('Link reason'), 'fit the blend on it');
    await userEvent.click(screen.getByRole('button', { name: 'Link view' }));
    await waitFor(() => expect(onChanged).toHaveBeenCalledTimes(1));
    expect(net.writes()).toEqual([{ method: 'POST', path: '/probe-monitors/behaviours/pii/views/pmd_new',
      body: { use: 'blend_fit', reason: 'fit the blend on it' } }]);
    // The behaviour is read again after the link.
    expect(net.to('GET', '/probe-monitors/behaviours/pii').length).toBe(2);
  });

  it("sends an empty body when the use is left at the view's own role and no reason is given", async () => {
    const net = routeFetch([...READS, ['POST', '/probe-monitors/behaviours/pii/views/pmd_new', DETAIL]]);
    render(<BehaviourDetail behaviourKey="pii" onChanged={() => {}} />);
    await userEvent.click(await screen.findByRole('button', { name: 'Link a view…' }));
    await userEvent.selectOptions(await screen.findByLabelText('View to link'), 'pmd_new');
    await userEvent.click(screen.getByRole('button', { name: 'Link view' }));
    await waitFor(() => expect(net.writes()).toHaveLength(1));
    expect(net.writes()[0]).toEqual({ method: 'POST', path: '/probe-monitors/behaviours/pii/views/pmd_new', body: {} });
  });
});
