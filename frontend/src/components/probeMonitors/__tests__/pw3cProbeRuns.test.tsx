/**
 * ENH-014 PW3c FR-3c.13 (sweep B 65, 70, 75): the batch score beside the single score box (through the REAL
 * `ProbeMonitorsPanel`, so removing its mount line turns this red), Forecast before Submit on the REAL
 * `ProbeRunForm`, and Cancel on a running spot-check in the REAL `SpotCheckSection`. Only `fetch` is spied (and the
 * socket hook stubbed), so the real clients run; each write is asserted by method, path, exact body and count.
 */
import { act, render, screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

vi.mock('../../../hooks/useProbeMonitorWebSocket', () => ({ useProbeMonitorWebSocket: () => {} }));

import { ProbeMonitorsPanel } from '../../panels/ProbeMonitorsPanel';
import { useModelsStore } from '../../../stores/modelsStore';
import { useProbeMonitorsStore } from '../../../stores/probeMonitorsStore';
import { ProbeRunForm } from '../ProbeRunForm';
import { SpotCheckSection } from '../SpotCheckSection';
import { routeFetch } from './pw3cFetchRoutes';

afterEach(() => vi.restoreAllMocks());

describe('batch score beside the single score box (B 65)', () => {
  const PROBE = {
    id: 'pm_1', run_id: 'pmr_1', layer: 1, rule: 'mean', rule_params: {}, variant: 'dense', sae_id: null,
    sae_feature_indices: null, val_metrics: {}, selected: true, threshold: 1, target_fpr: 0.01, realised_fpr: 0.01,
    threshold_source: 'calibration_set', streamable: true, rung: 1, rung_reasons: [], created_at: '2026-10-23T00:00:00Z',
    definition_built_at: null, definition_sha256: null, definition_build: null, published: [],
  };
  const REPORT = { probe: PROBE, rung_language: 'x', rung_next_step: 'y', evaluations: [], judge_runs: [],
    threshold_transfer: null, paired_probe_id: null, sae_hf_repo: null };

  it('queues one task per line with exactly those inputs, once, and reads each result back', async () => {
    const net = routeFetch([
      ['GET', /^\/probe-monitors\/datasets\?/, []],
      ['GET', /^\/probe-monitors\/runs(\?|$)/, []],
      ['GET', /^\/probe-monitors\/probes(\?|$)/, [PROBE]],
      ['GET', /^\/probe-monitors\/judge-runs(\?|$)/, []],
      ['GET', '/probe-monitors/probes/pm_1', REPORT],
      ['POST', '/probe-monitors/probes/pm_1/score-batch', { probe_id: 'pm_1', submitted: 2,
        tasks: [{ index: 0, task_id: 's0' }, { index: 1, task_id: 's1' }] }, 202],
      ['GET', '/probe-monitors/probes/pm_1/score/s0', { task_id: 's0', probe_id: 'pm_1', status: 'SUCCESS',
        result: { probe_id: 'pm_1', aggregate: 1.75, threshold: 1, fires: true } }],
      ['GET', '/probe-monitors/probes/pm_1/score/s1', { task_id: 's1', probe_id: 'pm_1', status: 'FAILURE', error: 'model gone' }],
    ]);
    act(() => useProbeMonitorsStore.setState({ activeTab: 'probes', probes: [PROBE] as never, report: REPORT as never,
      openProbeId: 'pm_1' } as never));
    render(<ProbeMonitorsPanel />);
    const box = await screen.findByRole('region', { name: 'Score several texts' });
    await userEvent.type(within(box).getByLabelText('Batch score texts'), 'first text{enter}{enter}second text');
    await userEvent.click(within(box).getByRole('button', { name: 'Score 2 text(s)' }));
    expect(await within(box).findByTestId('batch-score-queued')).toHaveTextContent('2 score task(s) queued');
    expect(net.writes()).toEqual([{ method: 'POST', path: '/probe-monitors/probes/pm_1/score-batch',
      body: { inputs: [{ text: 'first text' }, { text: 'second text' }] } }]);
    await userEvent.click(within(box).getByRole('button', { name: 'Read results' }));
    expect(await within(box).findByTestId('batch-score-0')).toHaveTextContent('first text: 1.750 (fires)');
    expect(within(box).getByTestId('batch-score-1')).toHaveTextContent('second text: failed: model gone');
    expect(net.writes()).toHaveLength(1);
  });
});

describe('Forecast before Submit (B 70)', () => {
  const TRAIN = { id: 'pmd_t', name: 'train view', role: 'train', dataset_id: 'd1', config: null, split: 'train',
    input_column: 'text', label_column: 'l', label_mapping: {}, keyword_filter: null, pair_column: null,
    distribution: null, counts: {}, created_at: '2026-11-01T00:00:00Z' };
  const EXPECTED = {
    model_id: 'm_1', train_dataset_id: 'pmd_t', eval_dataset_ids: [], calibration_dataset_id: null,
    config: { rules: ['mean', 'max', 'last', 'attention'], scope: 'all', max_length: 4096, top_n_layers: 1, target_fpr: 0.01,
      seed: 1337, sae_variant: false, val_fraction: 0.15, stride: 5, architecture: { type: 'linear', params: {} } },
    gpu: 'auto', behaviour: null, behaviour_label: null,
  };

  beforeEach(() => {
    window.localStorage.clear();
    useProbeMonitorsStore.setState({ datasets: [] });
    useModelsStore.setState({ models: [] });
  });

  async function fillForm() {
    render(<ProbeRunForm />);
    await userEvent.selectOptions(await screen.findByLabelText('Model'), await screen.findByRole('option', { name: 'Model one' }));
    await screen.findByRole('option', { name: 'train view (pmd_t)' });
    await userEvent.selectOptions(screen.getByLabelText('Training view'), 'pmd_t');
  }

  it('sends the run body Submit would send, once, and shows memory and time', async () => {
    const net = routeFetch([
      ['GET', '/models', { data: [{ id: 'm_1', name: 'Model one', status: 'ready' }] }],
      ['GET', /^\/probe-monitors\/datasets\?/, [TRAIN]],
      ['POST', '/probe-monitors/runs/forecast', { checked: true, fits: true, needed_gib: 3.2, usable_gib: 20,
        time_forecast: { forecast: true, summary: 'about 40 minutes', eval_rows: null, eval_rows_by_set: {} },
        rule_recommendation: { refusal: null } }],
      ['POST', '/probe-monitors/runs', { id: 'pmr_new', status: 'queued' }, 202],
    ]);
    await fillForm();
    await userEvent.click(screen.getByRole('button', { name: 'Forecast' }));
    expect(await screen.findByTestId('probe-run-forecast-memory')).toHaveTextContent('Memory: fits (needs 3.2 GiB of 20.0 GiB usable)');
    expect(screen.getByTestId('approval-time-forecast')).toHaveTextContent('Time forecast: about 40 minutes');
    expect(net.writes()).toEqual([{ method: 'POST', path: '/probe-monitors/runs/forecast', body: EXPECTED }]);
    // The same body is what Submit sends: one builder, not two copies.
    await userEvent.click(screen.getByRole('button', { name: 'Start probe run' }));
    await waitFor(() => expect(net.writes()).toHaveLength(2));
    expect(net.writes()[1]).toEqual({ method: 'POST', path: '/probe-monitors/runs', body: EXPECTED });
  });

  it('a forecast that could not be made never reads as fitting, and a rule refusal is shown', async () => {
    routeFetch([
      ['GET', '/models', { data: [{ id: 'm_1', name: 'Model one', status: 'ready' }] }],
      ['GET', /^\/probe-monitors\/datasets\?/, [TRAIN]],
      ['POST', '/probe-monitors/runs/forecast', { checked: false, fits: null, reason: 'the tokenizer is not on disk',
        rule_recommendation: { refusal: { code: 'rule_choice', message: 'mean is not recommended for this view' } } }],
    ]);
    await fillForm();
    await userEvent.click(screen.getByRole('button', { name: 'Forecast' }));
    expect(await screen.findByTestId('probe-run-forecast-memory')).toHaveTextContent('Memory: not checked — the tokenizer is not on disk');
    expect(screen.getByTestId('probe-run-forecast-result')).toHaveTextContent('Submit would be refused: mean is not recommended');
  });
});

describe('Cancel a running spot-check (B 75)', () => {
  const check = (status: string) => ({ id: 'psc_1', behaviour: 'pii', prompt_id: 'jp_1', prompt_key: 'pii/v1', endpoint: 'http://j/v1',
    model: 'q', status, progress: 0.5, error_message: null, partial: status === 'cancelled', parse_failures: 0, metrics: null,
    pinned: false, excerpts_expire_at: null, created_at: null, sample_spec: {} });

  it('shows Cancel only while it runs, posts once, and Cancel is gone once it ended', async () => {
    let status = 'running';
    const net = routeFetch([
      ['GET', '/probe-monitors/spot-checks/availability', { available: true, reason: null, url: 'http://s' }],
      ['GET', '/probe-monitors/spot-checks?behaviour=pii', () => ({ spot_checks: [check(status), { ...check('done'), id: 'psc_0' }] })],
      ['POST', '/probe-monitors/spot-checks/psc_1/cancel', () => {
        status = 'cancelled';
        return { id: 'psc_1', status: 'cancelling' };
      }, 202],
    ]);
    render(<SpotCheckSection behaviourKey="pii" prompts={[{ id: 'jp_1', key: 'pii/v1', title: 'PII', archived: false }]} />);
    const runs = await screen.findByRole('list', { name: 'Spot-check runs' });
    await waitFor(() => expect(within(runs).getAllByRole('listitem')).toHaveLength(2));
    expect(within(runs).getAllByRole('button', { name: 'Cancel' })).toHaveLength(1);
    await userEvent.click(within(runs).getByRole('button', { name: 'Cancel' }));
    await waitFor(() => expect(within(runs).queryByRole('button', { name: 'Cancel' })).toBeNull());
    expect(net.writes()).toEqual([{ method: 'POST', path: '/probe-monitors/spot-checks/psc_1/cancel', body: undefined }]);
  });
});
