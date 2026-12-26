/** ENH-016 055 FR-4: one row per arm with the control beside each figure; a missing arm states no comparison; the
 * start sends the form's payload once. */
import { describe, expect, it, vi } from 'vitest';
import { fireEvent, render, screen, waitFor, within } from '@testing-library/react';

import { SteeringComparisonView, parseConcepts } from './SteeringComparisonView';
import type { JLensComparisonArm, JLensSteeringComparison } from '../../types/jlens';

const rate = (r: number) => ({ hits: Math.round(r * 8), n: 8, rate: r, ci95_low: Math.max(0, r - 0.2), ci95_high: Math.min(1, r + 0.2) });
const ran = (sep: boolean): JLensComparisonArm => ({
  status: 'ran', reason: null,
  per_strength: [{
    strength: 1, added_norm: 10, effect: { top1: rate(0.75), top5: rate(1) }, control: { top1: rate(0), top5: rate(0.1) },
    baseline: { top1: rate(0), top5: rate(0) }, excess_top1_over_control: 0.75, excess_top5_over_control: 0.9,
    separated_from_control: sep, separation_attainable: true, ce_increase: 0.123, control_ce_increase: 0.045,
  }],
  first_separating: sep ? { strength: 1, ce_increase: 0.123, control_ce_increase: 0.045 } : null,
});

function record(conceptOverrides: object = {}): JLensSteeringComparison {
  return {
    id: 'jsc_1', status: 'complete', task_id: 't', model_id: 'm', lens_id: 'org--m', lens_sha256: null,
    gate: null, gate_decision: 'GO', sae_id: 's1', layer: 2, grid: [1], control_seed: 0, concepts: [], error: null,
    created_at: null, completed_at: null,
    results: { hook: 'h', layer: 2, grid: [1], mean_residual_norm: 10, clean_ce: 2, concepts: [{
      token: ' Paris', feature_index: 5, arms: { jlens: ran(true), sae: ran(false), unembedding: ran(true) },
      comparison: { first_separating_strength: {}, ce_increase_at_first_separation: {}, lowest_separating_arm: null, note: '' },
      reason: null, ...conceptOverrides,
    }] },
  };
}

function makeApi(items: JLensSteeringComparison[]) {
  return {
    listSteeringComparisons: vi.fn().mockResolvedValue({ items }),
    getSteeringComparison: vi.fn(),
    proposeSteeringConcepts: vi.fn().mockResolvedValue({ sae_id: 's1', layer: null, items: [
      { token: ' Paris', feature_index: 5, single_token: true, score: 0.8, rank: 1, evidence_coverage: 2, evidence: {
        concentration: { value: 0.75, lens_kurtosis: 41.2, weight: 0.5 }, lens_agreement: { value: 0.6, weight: 0.25 },
        label_agreement: { value: null, weight: 0.25 }, single_token: { value: true, factor: 1 },
        workspace_class: { value: 'unknown', used: false } } },
      { token: ' New York', feature_index: 6, single_token: false, score: 0.25, rank: 2, evidence_coverage: 1, evidence: {
        concentration: { value: 0.5, weight: 0.5 }, single_token: { value: false, factor: 0.5 } } }],
    ranking: { method: 'jlens_readout_evidence_v1', components: [], uses_bands: false, tie_break: 'feature_index ascending' } }),
    startSteeringComparison: vi.fn().mockResolvedValue({ id: 'jsc_2', task_id: 't2', status: 'queued' }),
  };
}

const view = (api: ReturnType<typeof makeApi>, lensId = 'org--m') => render(
  <SteeringComparisonView modelId="m" lensId={lensId} api={api}
    listSaes={async () => [{ id: 's1', name: 'res sae', layer: 2, model_id: 'm' }]}
    listDatasets={async () => [{ id: 'ds1', name: 'neutral' }]} />,
);

describe('SteeringComparisonView (ENH-016 055)', () => {
  it('shows one row per arm with the control beside each figure', async () => {
    view(makeApi([record()]));
    const table = await screen.findByTestId('jlens-comparison-concept- Paris');
    for (const arm of ['jlens', 'sae', 'unembedding']) {
      const [row] = within(table).getAllByTestId(`jlens-comparison-arm-${arm}`);
      expect(row.textContent).toContain('75% [55–95]'); // effect with its interval
      expect(row.textContent).toContain('0% [0–20]'); // the control beside it
      expect(row.textContent).toContain('0.123');
      expect(row.textContent).toContain('0.045');
    }
    expect(within(table).getAllByTestId('jlens-comparison-arm-jlens')[0].textContent).toContain('yes (first)');
    expect(within(table).getAllByTestId('jlens-comparison-arm-sae')[0].textContent).toMatch(/no$/);
    expect(screen.queryByTestId('jlens-comparison-none')).toBeNull();
  });

  it('says "no comparison: <arm> missing" when an arm did not run', async () => {
    view(makeApi([record({ arms: { jlens: { status: 'missing', reason: 'no Jacobian lens was named', per_strength: [],
      first_separating: null }, sae: ran(true), unembedding: ran(true) }, comparison: null, reason: 'arm_missing:jlens' })]));
    expect((await screen.findByTestId('jlens-comparison-none')).textContent).toBe('no comparison: jlens missing');
    expect(screen.getByTestId('jlens-comparison-arm-jlens').textContent).toContain('missing: no Jacobian lens was named');
  });

  it('shows a failed run with its reason', async () => {
    view(makeApi([{ ...record(), status: 'failed', results: null, error: 'ValueError: no SAE' }]));
    expect((await screen.findByRole('alert')).textContent).toBe('failed: ValueError: no SAE');
  });

  it('proposes single-token concepts and starts once with the payload', async () => {
    const api = makeApi([]);
    view(api);
    await screen.findByRole('option', { name: 'res sae · L2' });
    fireEvent.change(screen.getByLabelText('SAE'), { target: { value: 's1' } });
    await screen.findByRole('option', { name: 'neutral' });
    fireEvent.change(screen.getByLabelText('Neutral texts'), { target: { value: 'ds1' } });
    fireEvent.change(screen.getByLabelText('Prompts'), { target: { value: 'a\nb\nc\nd' } });
    fireEvent.click(screen.getByText("Propose from the SAE's annotations"));
    await waitFor(() => expect((screen.getByLabelText('Concepts') as HTMLTextAreaElement).value).toBe(' Paris :: 5'));
    fireEvent.click(screen.getByText('Run the comparison'));
    await waitFor(() => expect(api.startSteeringComparison).toHaveBeenCalledTimes(1));
    expect(api.startSteeringComparison).toHaveBeenCalledWith({
      model_id: 'm', sae_id: 's1', prompts: ['a', 'b', 'c', 'd'], neutral_dataset_id: 'ds1',
      concepts: [{ token: ' Paris', feature_index: 5 }], grid: [0.5, 1, 2, 4], control_seed: 0, gpu: 'auto',
      artifact_id: 'org--m',
    });
  });

  it('055: proposes through the shown lens and shows the server reason for an empty answer', async () => {
    const api = makeApi([]);
    api.proposeSteeringConcepts.mockResolvedValue({ sae_id: 's1', layer: null, items: [], reason: {
      kind: 'logit_lens_only', message: 'The SAE\'s 1024 stored decoder annotations were made through the logit lens.',
      next: [], counts: { LOGIT_LENS: 1024 } } });
    view(api, 'gemma-2-2b@merge-20261217');
    await screen.findByRole('option', { name: 'res sae · L2' });
    fireEvent.change(screen.getByLabelText('SAE'), { target: { value: 's1' } });
    fireEvent.click(screen.getByText("Propose from the SAE's annotations"));
    expect((await screen.findByRole('alert')).textContent).toContain('No proposals (logit_lens_only)');
    expect(api.proposeSteeringConcepts).toHaveBeenCalledTimes(1);
    expect(api.proposeSteeringConcepts).toHaveBeenCalledWith('s1', 'gemma-2-2b@merge-20261217', undefined);
  });

  it('055 ranking: shows rank, score and every evidence value per proposal, and sends min_score', async () => {
    const api = makeApi([]);
    view(api);
    await screen.findByRole('option', { name: 'res sae · L2' });
    fireEvent.change(screen.getByLabelText('SAE'), { target: { value: 's1' } });
    fireEvent.change(screen.getByLabelText('Minimum proposal score'), { target: { value: '0.2' } });
    fireEvent.click(screen.getByText("Propose from the SAE's annotations"));
    const first = await screen.findByTestId('jlens-proposal-5');
    const cells = Array.from(first.querySelectorAll('td')).map((td) => td.textContent);
    expect(cells).toEqual(['1', ' Paris', '5', '0.800', '0.750', '0.600', 'absent', 'true', 'unknown']);
    const second = Array.from(screen.getByTestId('jlens-proposal-6').querySelectorAll('td')).map((td) => td.textContent);
    expect(second.slice(0, 4)).toEqual(['2', ' New York', '6', '0.250']);
    const rows = screen.getByTestId('jlens-proposal-table').querySelectorAll('tbody tr');
    expect(Array.from(rows).map((r) => r.getAttribute('data-testid'))).toEqual(['jlens-proposal-5', 'jlens-proposal-6']);
    expect(screen.getByTestId('jlens-proposal-ranking').textContent).toContain('jlens_readout_evidence_v1');
    expect(screen.getByTestId('jlens-proposal-ranking').textContent).toContain('no bands');
    expect(api.proposeSteeringConcepts).toHaveBeenCalledTimes(1);
    expect(api.proposeSteeringConcepts).toHaveBeenCalledWith('s1', 'org--m', 0.2);
  });

  it('055 ranking: clamps the minimum score to 0..1 before sending', async () => {
    const api = makeApi([]);
    view(api);
    await screen.findByRole('option', { name: 'res sae · L2' });
    fireEvent.change(screen.getByLabelText('SAE'), { target: { value: 's1' } });
    fireEvent.change(screen.getByLabelText('Minimum proposal score'), { target: { value: '7' } });
    fireEvent.click(screen.getByText("Propose from the SAE's annotations"));
    await waitFor(() => expect(api.proposeSteeringConcepts).toHaveBeenCalledTimes(1));
    expect(api.proposeSteeringConcepts).toHaveBeenCalledWith('s1', 'org--m', 1);
  });

  it('train 2 parity: sends n_neutral, neutral_seed and neutral_column when filled, once', async () => {
    const api = makeApi([]);
    view(api);
    await screen.findByRole('option', { name: 'res sae · L2' });
    fireEvent.change(screen.getByLabelText('SAE'), { target: { value: 's1' } });
    await screen.findByRole('option', { name: 'neutral' });
    fireEvent.change(screen.getByLabelText('Neutral texts'), { target: { value: 'ds1' } });
    fireEvent.change(screen.getByLabelText('Prompts'), { target: { value: 'a\nb\nc\nd' } });
    fireEvent.change(screen.getByLabelText('Concepts'), { target: { value: ' Paris :: 5' } });
    fireEvent.change(screen.getByLabelText('Neutral count'), { target: { value: '128' } });
    fireEvent.change(screen.getByLabelText('Neutral seed'), { target: { value: '9' } });
    fireEvent.change(screen.getByLabelText('Neutral column'), { target: { value: 'body' } });
    fireEvent.click(screen.getByText('Run the comparison'));
    await waitFor(() => expect(api.startSteeringComparison).toHaveBeenCalledTimes(1));
    expect(api.startSteeringComparison.mock.calls[0][0]).toMatchObject({ n_neutral: 128, neutral_seed: 9, neutral_column: 'body' });
  });

  it('parses concept lines and refuses a malformed one', () => {
    expect(parseConcepts(' Paris :: 5\ndog::7')).toEqual([{ token: ' Paris', feature_index: 5 }, { token: 'dog', feature_index: 7 }]);
    expect(parseConcepts('no index')).toBeNull();
  });
});
