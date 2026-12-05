/**
 * ENH-014 PW3c FR-3c.12 (sweep B 39, B 56, B 60): the view's text column and rule columns in the view-columns editor,
 * the truncation backfill of an old evaluation (both in the REAL `ProbeBreakdown` of `DetectorReports.tsx`), and
 * "Make nonsense-text set" in the REAL `DatasetsTab`. Only `fetch` is spied, so the real clients and stores run; each
 * write is asserted by method, path, exact body and that it is the only write. The columns PATCH must carry exactly
 * the fields filled in.
 */
import { render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import { useBehaviourDetectorsStore } from '../../../stores/behaviourDetectorsStore';
import { useProbeMonitorsStore } from '../../../stores/probeMonitorsStore';
import type { AdoptedProbe } from '../../../types/behaviour';
import { DatasetsTab } from '../DatasetsTab';
import { ProbeBreakdown } from '../DetectorReports';
import { routeFetch, type Route } from './pw3cFetchRoutes';

const PROBES = [{ id: 'pm_1', run_id: 'pmr_1', layer: 3, rule: 'mean', variant: 'dense', rung: 1, behaviour_label: null,
  definition_sha256: null, role: 'primary', training_view_confirmed: true, created_at: null }] as unknown as AdoptedProbe[];
const VIEW = { id: 'pmd_v', name: 'held-out set', role: 'eval', dataset_id: 'd1', config: null, split: 'test',
  input_column: 'prompt', label_column: 'label', label_mapping: {}, keyword_filter: null, pair_column: null,
  distribution: null, counts: {}, created_at: '2026-11-01T00:00:00Z', group_columns: ['source'] };
const evaluation = (truncation: unknown) => ({ id: 'pme_1', probe_id: 'pm_1', dataset_id: 'pmd_v', status: 'done',
  n_positive: 10, n_negative: 10, metrics: truncation ? { truncation } : {}, created_at: '2026-11-01T00:00:00Z' });

function breakdownReads(truncation: unknown = null): Route[] {
  return [
    ['GET', '/probe-monitors/probes/pm_1', { probe: { id: 'pm_1' }, evaluations: [evaluation(truncation)] }],
    ['GET', '/probe-monitors/datasets?include_archived=true', [VIEW]],
  ];
}

const DIGEST = 'ab'.repeat(32);

beforeEach(() => {
  useBehaviourDetectorsStore.setState({ breakdown: null, busy: false, refusal: null });
});
afterEach(() => vi.restoreAllMocks());

async function openBreakdown() {
  render(<ProbeBreakdown probes={PROBES} />);
  await userEvent.click(screen.getByRole('button', { name: 'Load evaluations' }));
  return screen.findByRole('group', { name: 'Rule fields of held-out set' });
}

describe('view rule fields (B 39)', () => {
  it('a text column alone sends only text_column', async () => {
    const net = routeFetch([...breakdownReads(), ['PATCH', '/probe-monitors/datasets/pmd_v/columns',
      { view_id: 'pmd_v', added: ['text_column'], text_column: 'response' }]]);
    await openBreakdown();
    await userEvent.type(screen.getByLabelText('Text column'), ' response ');
    await userEvent.click(screen.getByRole('button', { name: 'Declare rule fields on held-out set' }));
    await waitFor(() => expect(net.writes()).toHaveLength(1));
    expect(net.writes()[0]).toEqual({ method: 'PATCH', path: '/probe-monitors/datasets/pmd_v/columns',
      body: { text_column: 'response' } });
  });

  it('the rule columns alone send only rule_columns, with the veto when given', async () => {
    const net = routeFetch([...breakdownReads(), ['PATCH', '/probe-monitors/datasets/pmd_v/columns',
      { view_id: 'pmd_v', added: ['rule_columns'] }]]);
    await openBreakdown();
    await userEvent.type(screen.getByLabelText('Rule match column'), 'rule_match');
    const button = screen.getByRole('button', { name: 'Declare rule fields on held-out set' });
    expect(button).toBeDisabled(); // the set id and digest are still missing
    await userEvent.type(screen.getByLabelText('Rule veto column'), 'rule_veto');
    await userEvent.type(screen.getByLabelText('Rule set id'), 'pii-rules@3');
    await userEvent.type(screen.getByLabelText('Rule set digest'), DIGEST);
    await userEvent.click(button);
    await waitFor(() => expect(net.writes()).toHaveLength(1));
    expect(net.writes()[0]).toEqual({ method: 'PATCH', path: '/probe-monitors/datasets/pmd_v/columns', body: {
      rule_columns: { rule_match: 'rule_match', rule_set_id: 'pii-rules@3', rule_set_digest: DIGEST, rule_veto: 'rule_veto' } } });
  });

  it('both together send both, and never the group columns', async () => {
    const net = routeFetch([...breakdownReads(), ['PATCH', '/probe-monitors/datasets/pmd_v/columns', { view_id: 'pmd_v', added: [] }]]);
    await openBreakdown();
    await userEvent.type(screen.getByLabelText('Text column'), 'response');
    await userEvent.type(screen.getByLabelText('Rule match column'), 'm');
    await userEvent.type(screen.getByLabelText('Rule set id'), 'r@1');
    await userEvent.type(screen.getByLabelText('Rule set digest'), DIGEST);
    await userEvent.click(screen.getByRole('button', { name: 'Declare rule fields on held-out set' }));
    await waitFor(() => expect(net.writes()).toHaveLength(1));
    expect(net.writes()[0].body).toEqual({ text_column: 'response',
      rule_columns: { rule_match: 'm', rule_set_id: 'r@1', rule_set_digest: DIGEST } });
  });
});

describe('truncation backfill (B 60)', () => {
  it('is offered on an evaluation with no truncation record and posts once to that evaluation', async () => {
    const net = routeFetch([...breakdownReads(), ['POST', '/probe-monitors/probes/pm_1/evaluations/pme_1/backfill-truncation',
      { evaluation_id: 'pme_1', probe_id: 'pm_1', status: 'backfilled', rows: 40, truncated: 3 }]]);
    await openBreakdown();
    await userEvent.click(await screen.findByRole('button', { name: 'Backfill truncation' }));
    expect(await screen.findByRole('status')).toHaveTextContent('Backfilled: 3 of 40 rows were cut');
    expect(net.writes()).toEqual([{ method: 'POST', path: '/probe-monitors/probes/pm_1/evaluations/pme_1/backfill-truncation',
      body: undefined }]);
  });

  it('is not offered on an evaluation that has its record', async () => {
    routeFetch(breakdownReads({ excluded: 0, rows: [], threshold: 1, max_length: 512, policy: 'excluded' }));
    await openBreakdown();
    expect(screen.queryByRole('button', { name: 'Backfill truncation' })).toBeNull();
  });
});

describe('Make nonsense-text set (B 56)', () => {
  beforeEach(() => useProbeMonitorsStore.setState({ datasets: [] }));

  it('posts the rows, seed and name the operator set, once, and re-reads the views', async () => {
    const net = routeFetch([
      ['GET', /^\/probe-monitors\/datasets\?include_archived=true/, []],
      ['GET', /^\/datasets/, { data: [], total: 0 }],
      ['POST', '/probe-monitors/nonsense-text', { dataset: { id: 'u1', name: 'my nonsense' }, view: { ...VIEW, id: 'pmd_n' },
        manifest: {}, next: 'Evaluate a probe on it.' }, 201],
    ]);
    render(<DatasetsTab />);
    await userEvent.clear(screen.getByLabelText('Nonsense rows'));
    await userEvent.type(screen.getByLabelText('Nonsense rows'), '500');
    await userEvent.clear(screen.getByLabelText('Nonsense seed'));
    await userEvent.type(screen.getByLabelText('Nonsense seed'), '3');
    await userEvent.type(screen.getByLabelText('Nonsense set name'), 'my nonsense');
    const before = net.to('GET', '/probe-monitors/datasets?include_archived=true').length;
    await userEvent.click(screen.getByRole('button', { name: 'Make nonsense-text set' }));
    expect(await screen.findByTestId('nonsense-made')).toHaveTextContent('Made my nonsense, view pmd_n. Evaluate a probe on it.');
    expect(net.writes()).toEqual([{ method: 'POST', path: '/probe-monitors/nonsense-text',
      body: { rows: 500, seed: 3, name: 'my nonsense' } }]);
    await waitFor(() => expect(net.to('GET', '/probe-monitors/datasets?include_archived=true').length).toBe(before + 1));
  });

  it('sends the server defaults it shows, and no name when none is given', async () => {
    const net = routeFetch([
      ['GET', /^\/probe-monitors\/datasets\?include_archived=true/, []],
      ['GET', /^\/datasets/, { data: [], total: 0 }],
      ['POST', '/probe-monitors/nonsense-text', { dataset: { id: 'u1', name: 'n' }, view: null, manifest: {}, next: '' }, 201],
    ]);
    render(<DatasetsTab />);
    await userEvent.click(screen.getByRole('button', { name: 'Make nonsense-text set' }));
    await waitFor(() => expect(net.writes()).toHaveLength(1));
    expect(net.writes()[0]).toEqual({ method: 'POST', path: '/probe-monitors/nonsense-text', body: { rows: 2000, seed: 0 } });
  });
});
