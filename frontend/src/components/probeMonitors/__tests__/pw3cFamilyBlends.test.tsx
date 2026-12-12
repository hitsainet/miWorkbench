/**
 * ENH-014 PW3c FR-3c.11 (sweep B 21, 29, 30, 32): the family "Score text" box, Evaluate blends, and Cancel and
 * Re-run on a blend report. The REAL `FamilySection` is rendered (it mounts `FamilyScoreBox`, `BlendEvaluateForm`
 * and, through `BlendReportList`, `BlendReportView`) with only `fetch` spied, so the real client and store run.
 * Each write is asserted by method, path, exact body, and that it is the only write.
 */
import { render, screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import { useProbeFamiliesStore } from '../../../stores/probeFamiliesStore';
import { FamilySection } from '../FamilySection';
import { routeFetch, type Route } from './pw3cFetchRoutes';

const FAMILY = {
  key: 'pii', version: 1, model: 'm_1', models: [{ model_id: 'm_1', members: 2 }], declared_sub_questions: [],
  coverage: [], default_blend_set: ['pm_a', 'pm_b'], flags_basis: 'majority_of_all_members', members: [], total: 2,
  offset: 0, limit: 50, next_offset: null,
};
const envelope = (id: string, status: string) => ({
  report_id: id, behaviour_key: 'pii', model_id: 'm_1', status, failure: null, stale: false, stale_reasons: [], next: [],
  members: ['pm_a', 'pm_b'], report_sha256: null, rows_pruned_at: null, created_at: null,
});
const list = (...reports: unknown[]) => ({ behaviour_key: 'pii', model: 'm_1', reports, offset: 0, limit: 25, next_offset: null });

function reads(reports: unknown[], extra: Route[] = []): Route[] {
  return [
    ['GET', /^\/probe-monitors\/behaviours\/pii\/family(\?|$)/, FAMILY],
    ['GET', '/probe-monitors/blend-reports?behaviour_key=pii&model=m_1', list(...reports)],
    ['GET', /^\/probe-monitors\/behaviours\/pii\/suggested-blend\/history/, { key: 'pii', model: 'm_1', entries: [], next_offset: null }],
    ...extra,
  ];
}

beforeEach(() => {
  useProbeFamiliesStore.setState({ key: null, model: null, family: null, reports: null, openReport: null, suggested: null,
    history: null, busy: false, refusal: null });
});
afterEach(() => vi.restoreAllMocks());

describe('family Score text (B 21)', () => {
  it('queues one task per line on the family model with exactly those inputs, then reads each result', async () => {
    const net = routeFetch(reads([], [
      ['POST', '/probe-monitors/behaviours/pii/family/score-batch', { key: 'pii', model: 'm_1', members: ['pm_a', 'pm_b'],
        tasks: [{ index: 0, task_id: 't0' }, { index: 1, task_id: 't1' }], submitted: 2 }, 202],
      ['GET', '/probe-monitors/behaviours/pii/family/score/t0', { task_id: 't0', key: 'pii', status: 'SUCCESS', result: {
        members: [{ probe_id: 'pm_a', aggregate: 2.5, threshold: 1, fires: true }, { probe_id: 'pm_b', aggregate: 0.25, threshold: 1, fires: false }] } }],
      ['GET', '/probe-monitors/behaviours/pii/family/score/t1', { task_id: 't1', key: 'pii', status: 'PENDING', result: null }],
    ]));
    render(<FamilySection behaviourKey="pii" />);
    await userEvent.type(await screen.findByLabelText('Family score texts'), 'my SSN is 123{enter}  {enter}the weather is fine');
    await userEvent.click(screen.getByRole('button', { name: 'Score 2 text(s)' }));
    expect(await screen.findByTestId('family-score-queued')).toHaveTextContent('2 task(s) queued on m_1 for 2 member(s)');
    expect(net.writes()).toEqual([{ method: 'POST', path: '/probe-monitors/behaviours/pii/family/score-batch',
      body: { inputs: [{ text: 'my SSN is 123' }, { text: 'the weather is fine' }], model: 'm_1' } }]);
    await userEvent.click(screen.getByRole('button', { name: 'Read results' }));
    expect(await screen.findByTestId('family-score-0')).toHaveTextContent('my SSN is 123: pm_a 2.500 (fires); pm_b 0.250 (does not fire)');
    expect(screen.getByTestId('family-score-1')).toHaveTextContent('the weather is fine: PENDING: queued or running');
    expect(net.writes()).toHaveLength(1);
  });
});

describe('Evaluate blends (B 29)', () => {
  it('starts a report on the family model with only the fields set, then lists and opens it', async () => {
    const net = routeFetch(reads([], [
      ['POST', '/probe-monitors/blend-reports', { report_id: 'pbr_new', status: 'queued', members: ['pm_a'], candidates: ['max'],
        task_id: 'c1' }, 202],
      ['GET', '/probe-monitors/blend-reports/pbr_new', envelope('pbr_new', 'queued')],
    ]));
    render(<FamilySection behaviourKey="pii" />);
    const form = await screen.findByRole('form', { name: 'Evaluate blends' });
    await userEvent.clear(within(form).getByLabelText('Blend seed'));
    await userEvent.type(within(form).getByLabelText('Blend seed'), '7');
    await userEvent.type(within(form).getByLabelText('Blend target false-positive rate'), '0.02');
    await userEvent.click(within(form).getByRole('button', { name: 'Evaluate blends' }));
    expect(await screen.findByLabelText('Blend report pbr_new')).toBeInTheDocument();
    expect(net.writes()).toEqual([{ method: 'POST', path: '/probe-monitors/blend-reports',
      body: { behaviour_key: 'pii', seed: 7, model: 'm_1', target_fpr: 0.02 } }]);
  });

  it('sends the defaults as the tool does: behaviour key, seed 0 and the model', async () => {
    const net = routeFetch(reads([], [
      ['POST', '/probe-monitors/blend-reports', { report_id: 'pbr_new', status: 'queued', members: [], candidates: [], task_id: 'c1' }, 202],
      ['GET', '/probe-monitors/blend-reports/pbr_new', envelope('pbr_new', 'queued')],
    ]));
    render(<FamilySection behaviourKey="pii" />);
    await userEvent.click(await screen.findByRole('button', { name: 'Evaluate blends' }));
    await waitFor(() => expect(net.writes()).toHaveLength(1));
    expect(net.writes()[0]).toEqual({ method: 'POST', path: '/probe-monitors/blend-reports',
      body: { behaviour_key: 'pii', seed: 0, model: 'm_1' } });
  });
});

describe('Cancel and Re-run on a blend report (B 30, B 32)', () => {
  it('offers Cancel only while the report runs, sends it once, and it is gone at the terminal status', async () => {
    let status = 'running';
    const net = routeFetch(reads([envelope('pbr_1', 'running')], [
      ['GET', '/probe-monitors/blend-reports/pbr_1', () => envelope('pbr_1', status)],
      ['POST', '/probe-monitors/blend-reports/pbr_1/cancel', () => {
        status = 'cancelled';
        return { report_id: 'pbr_1', status: 'cancelled', detail: 'cancelled' };
      }, 202],
    ]));
    render(<FamilySection behaviourKey="pii" />);
    await userEvent.click(await screen.findByRole('button', { name: 'pbr_1' }));
    const view = await screen.findByLabelText('Blend report pbr_1');
    expect(within(view).queryByRole('button', { name: 'Re-run' })).toBeNull();
    await userEvent.click(within(view).getByRole('button', { name: 'Cancel' }));
    await waitFor(() => expect(within(screen.getByLabelText('Blend report pbr_1')).queryByRole('button', { name: 'Cancel' })).toBeNull());
    expect(screen.getByLabelText('Blend report pbr_1')).toHaveTextContent('cancelled');
    expect(net.writes()).toEqual([{ method: 'POST', path: '/probe-monitors/blend-reports/pbr_1/cancel', body: undefined }]);
  });

  it('re-runs an ended report once and opens the new one', async () => {
    const net = routeFetch(reads([envelope('pbr_1', 'failed')], [
      ['GET', '/probe-monitors/blend-reports/pbr_1', envelope('pbr_1', 'failed')],
      ['POST', '/probe-monitors/blend-reports/pbr_1/rerun', { report_id: 'pbr_2', status: 'queued', members: [], candidates: [],
        task_id: 'c2' }, 202],
      ['GET', '/probe-monitors/blend-reports/pbr_2', envelope('pbr_2', 'queued')],
    ]));
    render(<FamilySection behaviourKey="pii" />);
    await userEvent.click(await screen.findByRole('button', { name: 'pbr_1' }));
    const view = await screen.findByLabelText('Blend report pbr_1');
    expect(within(view).queryByRole('button', { name: 'Cancel' })).toBeNull();
    await userEvent.click(within(view).getByRole('button', { name: 'Re-run' }));
    expect(await screen.findByLabelText('Blend report pbr_2')).toBeInTheDocument();
    expect(net.writes()).toEqual([{ method: 'POST', path: '/probe-monitors/blend-reports/pbr_1/rerun', body: undefined }]);
  });
});
