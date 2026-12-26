/**
 * "Weight-space experiments" on the probe page (ENH-010 044 FR-16, US-1; train W-2, 2026-11-28).
 *
 * Operator, 2026-11-28: WSP work ran with no UI showing its progress or completion. These pin that each piece of it
 * is shown with its state — queued, running, done, failed — and that every action sends exactly one request with
 * exactly its payload. Only the network is mocked (the WSP client, the probes client, the task queue).
 *
 * Controls (record 0xcc/reviews/train_w2_wsp_ui_2026-11-28.md):
 *   U1  the panel stops mounting <WspSection>                    → "the probe page mounts the section" red
 *   U2  WspCaptures stops calling requestCapture                  → "requests a capture once" red
 *   U3  the section stops polling while something runs            → "polls while a capture runs" red
 *   U4  the tile stops rendering WSP job rows                     → "a bundle build shows its stage on the tile" red
 */
import { act, fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import type { TaskQueueEntry } from '../../../types/taskQueue';
import type { ProbeMonitorSummary } from '../../../types/probeMonitor';
import type { WspBundle, WspCapture } from '../../../types/wsp';

const wsp = vi.hoisted(() => ({
  listCaptures: vi.fn(),
  capturePreflight: vi.fn(),
  startCapture: vi.fn(),
  listBundles: vi.fn(),
  startBundle: vi.fn(),
  getSensitivity: vi.fn(),
  markSensitivity: vi.fn(),
  listExperiments: vi.fn(),
  startExperiment: vi.fn(),
  evaluateExperiment: vi.fn(),
  importExperiment: vi.fn(),
  listEditorEndpoints: vi.fn(),
}));
const api = vi.hoisted(() => ({
  listDatasets: vi.fn(),
  listRuns: vi.fn(),
  listProbes: vi.fn(),
  listJudgeRuns: vi.fn(),
  listJudgePrompts: vi.fn(),
  getReport: vi.fn(),
}));
const tasks = vi.hoisted(() => ({ getActiveTasks: vi.fn() }));

vi.mock('../../../api/wsp', () => ({ wspApi: wsp }));
vi.mock('../../../api/probeMonitors', () => ({ probeMonitorsApi: api }));
vi.mock('../../../api/taskQueue', () => tasks);
vi.mock('../../../hooks/useProbeMonitorWebSocket', () => ({ useProbeMonitorWebSocket: () => undefined }));

import { ProbeMonitorsPanel } from '../../panels/ProbeMonitorsPanel';
import { WspSection } from '../WspSection';
import { useProbeMonitorsStore } from '../../../stores/probeMonitorsStore';
import { useWspStore } from '../../../stores/wspStore';

const PROBE = 'pm_wsp000000001';

function capture(over: Partial<WspCapture> = {}): WspCapture {
  return {
    id: 'wac_1', probe_id: PROBE, dataset_id: 'pmd_eval', role: 'eval', source_evaluation_id: 'pme_1', layer: 11,
    rows: 5000, tokens: null, parity: null, status: 'ready', bytes: null, error: null, created_at: null,
    finished_at: null, superseded_at: null, superseded_by: null, ...over,
  };
}

function bundle(over: Partial<WspBundle> = {}): WspBundle {
  return {
    bundle_id: 'wsb_1', probe_id: PROBE, bundle_kind: 'linear_probe', status: 'ready', error: null,
    bundle_sha256: 'a'.repeat(64), sensitivity_snapshot: { value: 'unknown', basis: [] }, capture_ids: [],
    baseline_pending: [], baselines: [{ kind: 'lda', state: 'fitted', bar: null }],
    manifest: { heldout_ref: { sets: [{ name: 'eval-pmd_eval', role: 'eval', rows: 5000, view_id: 'pmd_eval', row_ids_sha256: '1'.repeat(64) }] } },
    created_at: null, ...over,
  };
}

function row(over: Partial<TaskQueueEntry> = {}): TaskQueueEntry {
  return {
    id: 'tq_b', task_id: 'celery-b', task_type: 'wsp_bundle_build', entity_id: PROBE, entity_type: 'probe_monitor',
    status: 'running', progress: 60, error_message: null, retry_params: null, retry_count: 0, can_retry: true,
    created_at: '2026-11-28T12:00:00Z', started_at: '2026-11-28T12:00:01Z', completed_at: null, updated_at: null,
    entity_info: { name: `Probe ${PROBE}`, progress_detail: { kind: 'wsp_bundle_build', bundle_id: 'wsb_2', stage: 'baselines', stage_index: 3, stage_count: 5 } },
    ...over,
  } as unknown as TaskQueueEntry;
}

function probe(): ProbeMonitorSummary {
  return {
    id: PROBE, run_id: 'pmr_x', layer: 11, rule: 'mean', rule_params: {}, variant: 'dense', sae_id: null,
    sae_feature_indices: null, val_metrics: { val_auroc: 0.99 }, selected: false, threshold: 2.8, target_fpr: 0.01,
    realised_fpr: 0.01, threshold_source: 'validation_negatives', streamable: true, rung: 1, rung_reasons: [],
    rung_language: 'detects in distribution', rung_next_step: null, created_at: '2026-09-26T10:00:00Z',
  } as unknown as ProbeMonitorSummary;
}

beforeEach(() => {
  Object.values(wsp).forEach((fn) => fn.mockReset());
  Object.values(api).forEach((fn) => fn.mockReset());
  tasks.getActiveTasks.mockReset();
  window.localStorage.clear();
  useWspStore.setState({ probeId: null, captures: [], bundles: [], experiments: [], miforge: null, experimentQuery: {}, experimentsTotal: null, preflight: null, preflightRefusal: null, refusal: null, sensitivity: {}, endpoints: null, busy: false });
  wsp.listCaptures.mockResolvedValue({ probe_id: PROBE, captures: [] });
  wsp.listBundles.mockResolvedValue({ probe_id: PROBE, bundles: [] });
  wsp.listExperiments.mockResolvedValue({ probe_id: PROBE, experiments: [], miforge: { reachable: true, reason: null } });
  wsp.capturePreflight.mockResolvedValue({
    probe_id: PROBE, sets: [{ dataset_id: 'pmd_eval', role: 'eval', rows: 5000, capture: null, status: null, would_run: true }],
    to_run: 1, rows_to_run: 5000, gpu: { checked: true, fits: true, message: 'fits on the RTX 3090 (24 GB)' }, refusal: null,
  });
  wsp.listEditorEndpoints.mockResolvedValue({ endpoints: [] });
  wsp.getSensitivity.mockResolvedValue({ dataset_id: 'ds', value: 'unknown', basis: [], read_at: 'now' });
  api.listDatasets.mockResolvedValue([]);
  api.listRuns.mockResolvedValue([]);
  api.listProbes.mockResolvedValue([probe()]);
  api.listJudgeRuns.mockResolvedValue([]);
  api.listJudgePrompts.mockResolvedValue({ prompts: [], placeholders: {} });
  api.getReport.mockResolvedValue({
    probe: probe(), rung_language: 'detects in distribution', rung_next_step: '', evaluations: [], paired_probe_id: null,
    judge_runs: [], threshold_transfer: null,
  });
  tasks.getActiveTasks.mockResolvedValue({ data: [] });
});

afterEach(() => {
  vi.useRealTimers();
});

describe('the probe page', () => {
  it('mounts the section on the open probe, and opening it loads the probe once', async () => {
    useProbeMonitorsStore.setState({ activeTab: 'probes', probes: [], report: null, openProbeId: null });
    render(<ProbeMonitorsPanel />);
    fireEvent.click(await screen.findByTestId('probe-report-toggle'));
    fireEvent.click(await screen.findByTestId('wsp-section-toggle'));
    await waitFor(() => expect(wsp.listExperiments).toHaveBeenCalledTimes(1));
    expect(wsp.listCaptures).toHaveBeenCalledWith(PROBE);
    expect(wsp.listBundles).toHaveBeenCalledWith(PROBE);
    expect(wsp.listExperiments).toHaveBeenCalledWith(PROBE, {});
    expect(await screen.findByTestId('wsp-captures-none')).toHaveTextContent('not captured yet');
  });

  it('a bundle build shows its stage on the tile, from its task-queue row', async () => {
    tasks.getActiveTasks.mockResolvedValue({ data: [row()] });
    useProbeMonitorsStore.setState({ activeTab: 'probes', probes: [], report: null, openProbeId: null });
    render(<ProbeMonitorsPanel />);
    const line = await screen.findByTestId('wsp-job');
    expect(line).toHaveAttribute('data-task-type', 'wsp_bundle_build');
    expect(line).toHaveTextContent('Building the bundle — running, stage 4/5: fitting the five baselines');
  });
});

describe('captures', () => {
  it('names the GPU cost, then requests a capture once with the probe', async () => {
    wsp.startCapture.mockResolvedValue({ probe_id: PROBE, task_id: 't', task_queue_id: 'tq', started: ['wac_1'], captures: [] });
    render(<WspSection probeId={PROBE} datasets={[]} trainViewId={null} initiallyOpen />);
    fireEvent.click(await screen.findByTestId('wsp-capture-request'));
    const confirm = screen.getByTestId('wsp-capture-confirm');
    expect(confirm).toHaveTextContent('A GPU job: 1 set, 5,000 rows');
    expect(confirm).toHaveTextContent('fits on the RTX 3090');
    fireEvent.click(within(confirm).getByTestId('wsp-capture-start'));
    await waitFor(() => expect(wsp.startCapture).toHaveBeenCalledTimes(1));
    expect(wsp.startCapture).toHaveBeenCalledWith(PROBE, undefined);
  });

  it('shows queued, running, done with its parity numbers, and failed', async () => {
    wsp.listCaptures.mockResolvedValue({
      probe_id: PROBE,
      captures: [
        capture({ id: 'a', status: 'pending', dataset_id: 'pmd_a' }),
        capture({ id: 'b', status: 'running', dataset_id: 'pmd_b' }),
        capture({ id: 'c', status: 'ready', parity: { passed: true, auroc_stored: 0.9903, auroc_capture: 0.9903, count_stored: 41, count_capture: 41, rows_outside_tolerance: 0 } }),
        capture({ id: 'd', status: 'parity_failed', dataset_id: 'pmd_d', parity: { passed: false, reason: 'scores_differ' } }),
      ],
    });
    render(<WspSection probeId={PROBE} datasets={[]} trainViewId={null} initiallyOpen />);
    const rows = await screen.findAllByTestId('wsp-capture');
    expect(rows.map((r) => r.getAttribute('data-status'))).toEqual(['pending', 'running', 'ready', 'parity_failed']);
    expect(rows[0]).toHaveTextContent('queued');
    expect(rows[2]).toHaveTextContent('parity: passed · AUROC stored 0.9903 vs captured 0.9903 · caught at the bar: stored 41 vs captured 41');
    expect(rows[3]).toHaveTextContent('parity: failed (scores_differ)');
  });

  it('polls while a capture runs, and stops when it is done', async () => {
    vi.useFakeTimers();
    wsp.listCaptures
      .mockResolvedValueOnce({ probe_id: PROBE, captures: [capture({ status: 'running' })] })
      .mockResolvedValue({ probe_id: PROBE, captures: [capture({ status: 'ready' })] });
    render(<WspSection probeId={PROBE} datasets={[]} trainViewId={null} initiallyOpen />);
    await act(async () => { await vi.advanceTimersByTimeAsync(10); });
    expect(wsp.listCaptures).toHaveBeenCalledTimes(1);
    await act(async () => { await vi.advanceTimersByTimeAsync(5000); });
    expect(wsp.listCaptures).toHaveBeenCalledTimes(2);
    await act(async () => { await vi.advanceTimersByTimeAsync(15000); });
    expect(wsp.listCaptures).toHaveBeenCalledTimes(2);
  });
});

describe('bundles and sensitivity', () => {
  it('builds a bundle once with the probe, and shows building, ready and failed', async () => {
    wsp.listCaptures.mockResolvedValue({ probe_id: PROBE, captures: [capture()] });
    wsp.listBundles.mockResolvedValue({
      probe_id: PROBE,
      bundles: [bundle(), bundle({ bundle_id: 'wsb_f', status: 'failed', error: 'heldout_reused: scored 3 times', bundle_sha256: null })],
    });
    wsp.startBundle.mockResolvedValue({ bundle_id: 'wsb_2', task_id: 't', task_queue_id: 'tq', status: 'building' });
    render(<WspSection probeId={PROBE} datasets={[]} trainViewId={null} initiallyOpen />);
    const rows = await screen.findAllByTestId('wsp-bundle');
    expect(rows[0]).toHaveTextContent('ready');
    expect(within(rows[0]).getByTestId('wsp-bundle-baselines')).toHaveTextContent('lda fitted');
    expect(rows[1]).toHaveTextContent('heldout_reused: scored 3 times');
    fireEvent.click(screen.getByTestId('wsp-bundle-build'));
    await waitFor(() => expect(wsp.startBundle).toHaveBeenCalledTimes(1));
    expect(wsp.startBundle).toHaveBeenCalledWith(PROBE, undefined);
  });

  it('records the operator mark once, with its value and reason, then reads the value again', async () => {
    const view = { id: 'pmd_train', name: 'hh-rlhf', dataset_id: 'ds-uuid-1' } as never;
    wsp.markSensitivity.mockResolvedValue({ mark: {}, effective: { value: 'not_sensitive', basis: [] } });
    render(<WspSection probeId={PROBE} datasets={[view]} trainViewId="pmd_train" initiallyOpen />);
    const item = await screen.findByTestId('wsp-sensitivity');
    await waitFor(() => expect(wsp.getSensitivity).toHaveBeenCalledWith('ds-uuid-1'));
    fireEvent.click(within(item).getByTestId('wsp-sensitivity-open'));
    fireEvent.change(within(item).getByTestId('wsp-sensitivity-reason'), { target: { value: 'public benchmark text' } });
    fireEvent.click(within(item).getByTestId('wsp-sensitivity-save'));
    await waitFor(() => expect(wsp.markSensitivity).toHaveBeenCalledTimes(1));
    expect(wsp.markSensitivity).toHaveBeenCalledWith('ds-uuid-1', 'not_sensitive', 'public benchmark text');
    await waitFor(() => expect(wsp.getSensitivity).toHaveBeenCalledTimes(2));
  });
});

describe('miForge', () => {
  it('says miForge is not reachable, and offers no start', async () => {
    wsp.listExperiments.mockResolvedValue({ probe_id: PROBE, experiments: [], miforge: { reachable: false, reason: 'MIFORGE_API_URL is not set' } });
    render(<WspSection probeId={PROBE} datasets={[]} trainViewId={null} initiallyOpen />);
    expect(await screen.findByTestId('wsp-miforge-unreachable')).toHaveTextContent('MIFORGE_API_URL is not set');
    expect(screen.queryByTestId('wsp-experiment-form')).toBeNull();
  });

  it('starts an experiment once with exactly the form', async () => {
    wsp.listBundles.mockResolvedValue({ probe_id: PROBE, bundles: [bundle()] });
    wsp.listEditorEndpoints.mockResolvedValue({ endpoints: [{ id: 'ep_local', model: 'qwen', kind: 'openai', locality: 'local', runs_refused: null }] });
    wsp.startExperiment.mockResolvedValue({ id: 'wsx_1' });
    render(<WspSection probeId={PROBE} datasets={[]} trainViewId={null} initiallyOpen />);
    const form = await screen.findByTestId('wsp-experiment-form');
    await waitFor(() => expect(within(form).getByTestId('wsp-form-endpoint').querySelectorAll('option').length).toBe(2));
    fireEvent.change(within(form).getByTestId('wsp-form-kind'), { target: { value: 'construct' } });
    fireEvent.change(within(form).getByTestId('wsp-form-endpoint'), { target: { value: 'ep_local' } });
    fireEvent.change(within(form).getByTestId('wsp-form-task'), { target: { value: 'cut false alarms' } });
    fireEvent.change(within(form).getByTestId('wsp-form-objective'), { target: { value: 'fewer false alarms on everyday text' } });
    fireEvent.click(within(form).getByTestId('wsp-form-start'));
    await waitFor(() => expect(wsp.startExperiment).toHaveBeenCalledTimes(1));
    expect(wsp.startExperiment).toHaveBeenCalledWith({
      probe_id: PROBE, bundle_id: 'wsb_1', kind: 'construct', mode: 'session', task: 'cut false alarms',
      objective: 'fewer false alarms on everyday text', endpoint_id: 'ep_local', primary_sets: ['eval-pmd_eval'],
    });
  });

  it('says what refused a start, by its code', async () => {
    const { APIError } = await import('../../../api/client');
    wsp.listBundles.mockResolvedValue({ probe_id: PROBE, bundles: [bundle()] });
    wsp.listEditorEndpoints.mockResolvedValue({ endpoints: [{ id: 'ep_x', model: 'm', kind: 'k', locality: 'external', runs_refused: null }] });
    wsp.startExperiment.mockRejectedValue(new APIError(409, 'only a not_sensitive bundle', { code: 'external_endpoint_needs_not_sensitive', message: 'only a not_sensitive bundle may reach an external editor' }));
    render(<WspSection probeId={PROBE} datasets={[]} trainViewId={null} initiallyOpen />);
    const form = await screen.findByTestId('wsp-experiment-form');
    await waitFor(() => expect(within(form).getByTestId('wsp-form-endpoint').querySelectorAll('option').length).toBe(2));
    fireEvent.change(within(form).getByTestId('wsp-form-endpoint'), { target: { value: 'ep_x' } });
    fireEvent.change(within(form).getByTestId('wsp-form-task'), { target: { value: 't' } });
    fireEvent.change(within(form).getByTestId('wsp-form-objective'), { target: { value: 'o' } });
    fireEvent.click(within(form).getByTestId('wsp-form-start'));
    expect(await screen.findByTestId('wsp-refusal')).toHaveTextContent('external_endpoint_needs_not_sensitive: only a not_sensitive bundle');
  });
});

describe('finding an experiment (2026-12-18: 135 experiments on one probe, no way to find one run)', () => {
  // Controls: drop the form's setExperimentQuery call → "searches by run id" red; drop the store's query argument to
  // listExperiments → both red; drop the Show more button's handler → "pages" red.
  function listed(n: number, total: number) {
    return {
      probe_id: PROBE,
      experiments: Array.from({ length: n }, (_, i) => ({ id: `wsx_${String(i).padStart(12, '0')}`, status: 'verdicted', open: false, jobs: {} })),
      miforge: { reachable: true, reason: null },
      total, limit: n, offset: 0, next_offset: n < total ? n : null,
    };
  }

  it('searches by run id: one more request, carrying the search', async () => {
    render(<WspSection probeId={PROBE} datasets={[]} trainViewId={null} initiallyOpen />);
    await waitFor(() => expect(wsp.listExperiments).toHaveBeenCalledTimes(1));
    const form = await screen.findByTestId('wsp-experiment-search');
    fireEvent.change(within(form).getByLabelText('Find by miForge run or candidate id'), { target: { value: ' wsp_85e19f679756 ' } });
    fireEvent.submit(form);
    await waitFor(() => expect(wsp.listExperiments).toHaveBeenCalledTimes(2));
    expect(wsp.listExperiments).toHaveBeenLastCalledWith(PROBE, { search: 'wsp_85e19f679756', offset: undefined });
  });

  it('pages by offset: Older asks for the next 20, also past 200', async () => {
    wsp.listExperiments.mockResolvedValue(listed(20, 235));
    render(<WspSection probeId={PROBE} datasets={[]} trainViewId={null} initiallyOpen />);
    expect(await screen.findByTestId('wsp-experiments-count')).toHaveTextContent('1–20 of 235');
    fireEvent.click(screen.getByTestId('wsp-experiments-more'));
    await waitFor(() => expect(wsp.listExperiments).toHaveBeenCalledTimes(2));
    expect(wsp.listExperiments).toHaveBeenLastCalledWith(PROBE, { offset: 20 });
    act(() => useWspStore.setState({ experimentQuery: { offset: 200 } }));
    fireEvent.click(screen.getByTestId('wsp-experiments-more'));
    await waitFor(() => expect(wsp.listExperiments).toHaveBeenLastCalledWith(PROBE, { offset: 220 }));
    fireEvent.click(screen.getByTestId('wsp-experiments-newer'));
    await waitFor(() => expect(wsp.listExperiments).toHaveBeenLastCalledWith(PROBE, { offset: 200 }));
  });

  it('filters by kind and by mode, each one request', async () => {
    render(<WspSection probeId={PROBE} datasets={[]} trainViewId={null} initiallyOpen />);
    await waitFor(() => expect(wsp.listExperiments).toHaveBeenCalledTimes(1));
    fireEvent.change(await screen.findByLabelText('Experiment kind'), { target: { value: 'construct' } });
    await waitFor(() => expect(wsp.listExperiments).toHaveBeenCalledTimes(2));
    expect(wsp.listExperiments).toHaveBeenLastCalledWith(PROBE, { kind: 'construct', offset: undefined });
    fireEvent.change(screen.getByLabelText('Experiment mode'), { target: { value: 'program' } });
    await waitFor(() => expect(wsp.listExperiments).toHaveBeenCalledTimes(3));
    expect(wsp.listExperiments).toHaveBeenLastCalledWith(PROBE, { kind: 'construct', mode: 'program', offset: undefined });
  });

  it('an experiment id or other text is not searched, and says why', async () => {
    render(<WspSection probeId={PROBE} datasets={[]} trainViewId={null} initiallyOpen />);
    await waitFor(() => expect(wsp.listExperiments).toHaveBeenCalledTimes(1));
    const form = await screen.findByTestId('wsp-experiment-search');
    const box = within(form).getByLabelText('Find by miForge run or candidate id');
    fireEvent.change(box, { target: { value: 'wsx_3d35fe7ca0c5' } });
    fireEvent.submit(form);
    expect(await screen.findByTestId('wsp-experiment-search-problem')).toHaveTextContent('is an experiment id');
    fireEvent.change(box, { target: { value: 'hello' } });
    fireEvent.submit(form);
    expect(await screen.findByTestId('wsp-experiment-search-problem')).toHaveTextContent('nothing was searched');
    expect(wsp.listExperiments).toHaveBeenCalledTimes(1);
  });
});
