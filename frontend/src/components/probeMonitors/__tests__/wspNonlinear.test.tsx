/**
 * ENH-019 071 FTASKS 6.1 – 6.4 (FR-071.10): non-linear bundle kinds on the probe page.
 *
 * - each bundle shows its kind (from the server's `bundle_kind`) and the manifest's tensor table, each tensor marked
 *   editable or read-only by the server's flag (`layers.0.weight` editable, `mean` not); the build button still sends
 *   exactly one request with only the probe;
 * - a `wsp_phase_not_enabled` refusal (409, detail `{code, message, setting}`) names the setting and where the
 *   operator turns it on;
 * - the experiment view lists the baselines the bundle fitted (`baselines_available`, `mlp_refit` included) and says
 *   which a held-out set was not scored against;
 * - the import dialog, the file import and the lineage say the new probe keeps the parent's architecture.
 *
 * Only the network is mocked (the WSP client). Controls (0xcc/reviews/071_implementation_controls_2026-12-28.md):
 *   N1 WspBundles stops rendering <TensorTable>                    → "shows the kind and the tensor table" red
 *   N2 refusalOf drops `setting`                                   → "names the setting" red
 *   N3 WspSection stops passing baselinesAvailable                 → "lists the bundle's baselines" red
 */
import { fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import { beforeEach, describe, expect, it, vi } from 'vitest';

import type { WspBundle, WspCapture, WspExperiment, WspTensorEntry } from '../../../types/wsp';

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
  importCandidate: vi.fn(),
  listEditorEndpoints: vi.fn(),
  listRescores: vi.fn(),
  rescoreExperiment: vi.fn(),
  submitProgram: vi.fn(),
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
import { useProbeMonitorsStore } from '../../../stores/probeMonitorsStore';
import { WspSection } from '../WspSection';
import { WspLineage } from '../WspLineage';
import { useWspStore } from '../../../stores/wspStore';

const PROBE = 'pm_wspmlp000001';

function tensor(name: string, shape: number[], editable: boolean): WspTensorEntry {
  return { name, shape, dtype: 'float32', sha256: '0'.repeat(64), editable };
}

const MLP_TENSORS = [
  tensor('mean', [16], false),
  tensor('std', [16], false),
  tensor('layers.0.weight', [8, 16], true),
  tensor('layers.0.bias', [8], true),
  tensor('layers.1.weight', [1, 8], true),
  tensor('layers.1.bias', [1], true),
];
const MLP_BASELINES = ['logistic_regression', 'lda', 'diff_of_means', 'threshold_recut', 'affine_recalibration', 'mlp_refit'];

function capture(): WspCapture {
  return {
    id: 'wac_1', probe_id: PROBE, dataset_id: 'pmd_eval', role: 'eval', source_evaluation_id: 'pme_1', layer: 11,
    rows: 5000, tokens: null, parity: null, status: 'ready', bytes: null, error: null, created_at: null,
    finished_at: null, superseded_at: null, superseded_by: null,
  };
}

function bundle(over: Partial<WspBundle> = {}): WspBundle {
  return {
    bundle_id: 'wsb_mlp', probe_id: PROBE, bundle_kind: 'mlp_probe', status: 'ready', error: null,
    bundle_sha256: 'a'.repeat(64), sensitivity_snapshot: { value: 'unknown', basis: [] }, capture_ids: [],
    baseline_pending: [], baselines: MLP_BASELINES.map((kind) => ({ kind, state: 'fitted', bar: null })),
    manifest: { bundle_kind: 'mlp_probe', tensors: MLP_TENSORS, baselines_available: MLP_BASELINES },
    created_at: null, ...over,
  };
}

/** A verdicted experiment on `wsb_mlp` whose set was scored against the linear five only. */
function experiment(value = 'improved'): WspExperiment {
  const labels = ['parent', 'candidate', 'control', ...MLP_BASELINES.filter((k) => k !== 'mlp_refit').map((k) => `baseline:${k}`)];
  return {
    id: 'wsx_mlp', probe_id: PROBE, bundle_id: 'wsb_mlp', origin: 'miworkbench', kind: 'repair', mode: 'session',
    status: 'verdicted', open: false, task: 't', objective: null, endpoint_id: 'ep_local', primary_sets: ['eval-a'],
    sensitivity: 'unknown', miforge_run_id: null, request_sha256: null, approval: null, run: null,
    verdict: {
      verdict_id: 'wsv_1', value, primary_metric: 'auroc', ci: 0.95, reasons: [], evaluated_at: null,
      per_set: [{
        name: 'eval-a', role: 'eval', primary: true, value, rows: 100, positives: 40, negatives: 60,
        excluded_truncated: 0, heldout_uses: 1,
        heads: labels.map((label) => ({ label, auroc: 0.9, recall_at_bar: 0.8, false_alarms_at_bar: 3, false_alarm_rate: 0.05 })),
        deltas: [],
      }],
    } as never,
    verdict_id: 'wsv_1', standing: value,
    heldout_uses: [{ name: 'eval-a', role: 'eval', primary: true, miforge_uses: 1, our_score_calls: 1, disagrees: false }],
    program_sha256: null, reruns: [], evaluation_task_id: null, jobs: { evaluation: null, import: null },
    imported_probe_id: null, import_acknowledgement: null, error: null, last_synced_at: null, created_at: null,
  } as unknown as WspExperiment;
}

beforeEach(() => {
  Object.values(wsp).forEach((fn) => fn.mockReset());
  useWspStore.setState({ probeId: null, captures: [], bundles: [], experiments: [], miforge: null, experimentQuery: {}, experimentsTotal: null, preflight: null, preflightRefusal: null, refusal: null, sensitivity: {}, endpoints: null, busy: false });
  wsp.listCaptures.mockResolvedValue({ probe_id: PROBE, captures: [capture()] });
  wsp.listBundles.mockResolvedValue({ probe_id: PROBE, bundles: [bundle()] });
  wsp.listExperiments.mockResolvedValue({ probe_id: PROBE, experiments: [], miforge: { reachable: true, reason: null } });
  wsp.listEditorEndpoints.mockResolvedValue({ endpoints: [] });
  wsp.listRescores.mockResolvedValue({ rescores: [] });
  wsp.getSensitivity.mockResolvedValue({ dataset_id: 'ds', value: 'unknown', basis: [], read_at: 'now' });
});

describe('an MLP bundle', () => {
  it('shows the kind and the tensor table, editable as the server says', async () => {
    render(<WspSection probeId={PROBE} datasets={[]} trainViewId={null} initiallyOpen architecture="mlp" />);
    const [row] = await screen.findAllByTestId('wsp-bundle');
    const kind = within(row).getByTestId('wsp-bundle-kind');
    expect(kind).toHaveAttribute('data-kind', 'mlp_probe');
    expect(kind).toHaveTextContent('MLP probe');
    const table = within(row).getByTestId('wsp-bundle-tensors');
    expect(table).toHaveTextContent('tensors: 6 (4 editable)');
    const byName = Object.fromEntries(
      within(table).getAllByTestId('wsp-bundle-tensor').map((r) => [r.getAttribute('data-name'), r.getAttribute('data-editable')]),
    );
    expect(byName).toEqual({
      mean: 'false', std: 'false', 'layers.0.weight': 'true', 'layers.0.bias': 'true', 'layers.1.weight': 'true', 'layers.1.bias': 'true',
    });
    // the order is the manifest's (the stored file's), never re-sorted here
    expect(within(table).getAllByTestId('wsp-bundle-tensor').map((r) => r.getAttribute('data-name'))).toEqual(MLP_TENSORS.map((t) => t.name));
  });

  it('a bundle built before 071 (no kind) reads as a linear probe bundle, with no tensor table', async () => {
    wsp.listBundles.mockResolvedValue({ probe_id: PROBE, bundles: [bundle({ bundle_kind: null, manifest: null })] });
    render(<WspSection probeId={PROBE} datasets={[]} trainViewId={null} initiallyOpen />);
    const [row] = await screen.findAllByTestId('wsp-bundle');
    expect(within(row).getByTestId('wsp-bundle-kind')).toHaveTextContent('linear probe');
    expect(within(row).queryByTestId('wsp-bundle-tensors')).toBeNull();
  });

  it('the build button sends one request with the probe only', async () => {
    wsp.startBundle.mockResolvedValue({ bundle_id: 'wsb_2', task_id: 't', task_queue_id: 'tq', status: 'building' });
    render(<WspSection probeId={PROBE} datasets={[]} trainViewId={null} initiallyOpen architecture="mlp" />);
    fireEvent.click(await screen.findByTestId('wsp-bundle-build'));
    await waitFor(() => expect(wsp.startBundle).toHaveBeenCalledTimes(1));
    expect(wsp.startBundle).toHaveBeenCalledWith(PROBE, undefined);
  });

  it('a switched-off kind names the setting and where the operator turns it on', async () => {
    const { APIError } = await import('../../../api/client');
    wsp.startBundle.mockRejectedValue(new APIError(409, 'mlp_probe weight-space bundles are switched off (wsp_mlp_enabled)', {
      code: 'wsp_phase_not_enabled', message: 'mlp_probe weight-space bundles are switched off (wsp_mlp_enabled)', setting: 'wsp_mlp_enabled',
    }));
    render(<WspSection probeId={PROBE} datasets={[]} trainViewId={null} initiallyOpen architecture="mlp" />);
    fireEvent.click(await screen.findByTestId('wsp-bundle-build'));
    const hint = await screen.findByTestId('wsp-refusal-setting');
    expect(hint).toHaveAttribute('data-setting', 'wsp_mlp_enabled');
    expect(hint).toHaveTextContent('Turn wsp_mlp_enabled on in Settings → Environment');
    expect(screen.getByTestId('wsp-refusal')).toHaveTextContent('wsp_phase_not_enabled');
    expect(wsp.startBundle).toHaveBeenCalledTimes(1);
  });

  it('any other refusal carries no setting line', async () => {
    const { APIError } = await import('../../../api/client');
    wsp.startBundle.mockRejectedValue(new APIError(409, 'x', { code: 'capture_not_ready', message: 'capture first' }));
    render(<WspSection probeId={PROBE} datasets={[]} trainViewId={null} initiallyOpen />);
    fireEvent.click(await screen.findByTestId('wsp-bundle-build'));
    expect(await screen.findByTestId('wsp-refusal')).toHaveTextContent('capture_not_ready');
    expect(screen.queryByTestId('wsp-refusal-setting')).toBeNull();
  });
});

describe('an MLP experiment', () => {
  it("lists the bundle's baselines, mlp_refit included, and the one a set was not scored against", async () => {
    wsp.listExperiments.mockResolvedValue({ probe_id: PROBE, experiments: [experiment()], miforge: { reachable: true, reason: null } });
    render(<WspSection probeId={PROBE} datasets={[]} trainViewId={null} initiallyOpen architecture="mlp" />);
    expect(await screen.findByTestId('wsp-baselines-available')).toHaveTextContent(`Baselines the bundle fitted: ${MLP_BASELINES.join(', ')}`);
    expect(screen.getByTestId('wsp-baselines-missing')).toHaveTextContent('not scored on this set: mlp_refit');
  });

  it('the import dialog says the new probe keeps the MLP architecture', async () => {
    wsp.listExperiments.mockResolvedValue({ probe_id: PROBE, experiments: [experiment()], miforge: { reachable: true, reason: null } });
    render(<WspSection probeId={PROBE} datasets={[]} trainViewId={null} initiallyOpen architecture="mlp" />);
    fireEvent.click(await screen.findByTestId('wsp-experiment-import'));
    const keeps = await screen.findByTestId('wsp-import-architecture');
    expect(keeps).toHaveAttribute('data-architecture', 'mlp');
    expect(keeps).toHaveTextContent('architecture (MLP)');
    expect(screen.getByTestId('wsp-candidate-architecture')).toHaveTextContent('architecture (MLP)');
  });

  it('so does the acknowledgement dialog of a verdict that is not improved', async () => {
    wsp.listExperiments.mockResolvedValue({ probe_id: PROBE, experiments: [experiment('not_significant')], miforge: { reachable: true, reason: null } });
    render(<WspSection probeId={PROBE} datasets={[]} trainViewId={null} initiallyOpen architecture="mlp" />);
    fireEvent.click(await screen.findByTestId('wsp-experiment-import'));
    expect(await screen.findByTestId('wsp-import-claim')).toBeInTheDocument();
    expect(screen.getByTestId('wsp-import-architecture')).toHaveAttribute('data-architecture', 'mlp');
  });
});

describe('the probe page', () => {
  it("hands the open probe's architecture to the lineage and the weight-space section", async () => {
    const mlpProbe = {
      id: PROBE, run_id: 'pmr_x', layer: 11, rule: 'mean', rule_params: {}, variant: 'dense', sae_id: null,
      sae_feature_indices: null, val_metrics: { val_auroc: 0.99 }, selected: false, threshold: 2.8, target_fpr: 0.01,
      realised_fpr: 0.01, threshold_source: 'validation_negatives', streamable: true, rung: 1, rung_reasons: [],
      rung_language: 'detects in distribution', rung_next_step: null, created_at: '2026-12-28T10:00:00Z',
      architecture: 'mlp', architecture_params: { hidden_widths: [8] },
      derived_from: { parent_probe_id: 'pm_parent', provider: 'miwsp_engine', provider_version: '1', patch_sha256: 'b'.repeat(64), verdict: { value: 'improved' } },
    };
    Object.values(api).forEach((fn) => fn.mockReset());
    tasks.getActiveTasks.mockReset();
    api.listDatasets.mockResolvedValue([]);
    api.listRuns.mockResolvedValue([]);
    api.listProbes.mockResolvedValue([mlpProbe]);
    api.listJudgeRuns.mockResolvedValue([]);
    api.listJudgePrompts.mockResolvedValue({ prompts: [], placeholders: {} });
    api.getReport.mockResolvedValue({
      probe: mlpProbe, rung_language: 'detects in distribution', rung_next_step: '', evaluations: [], paired_probe_id: null,
      judge_runs: [], threshold_transfer: null,
    });
    tasks.getActiveTasks.mockResolvedValue({ data: [] });
    useProbeMonitorsStore.setState({ activeTab: 'probes', probes: [], report: null, openProbeId: null });
    render(<ProbeMonitorsPanel />);
    fireEvent.click(await screen.findByTestId('probe-report-toggle'));
    expect(await screen.findByTestId('wsp-lineage-architecture')).toHaveAttribute('data-architecture', 'mlp');
    fireEvent.click(await screen.findByTestId('wsp-section-toggle'));
    expect(await screen.findByTestId('wsp-candidate-architecture')).toHaveAttribute('data-architecture', 'mlp');
  });
});

describe('the lineage', () => {
  it("names the derived probe's architecture", () => {
    render(
      <WspLineage
        architecture="mlp"
        derivedFrom={{
          parent_probe_id: 'pm_parent', provider: 'miwsp_engine', provider_version: '1', patch_sha256: 'b'.repeat(64),
          verdict: { value: 'improved' }, miforge_run_id: 'wsr_1', candidate_id: 'wspc_1',
        } as never}
      />,
    );
    expect(screen.getByTestId('wsp-lineage-architecture')).toHaveTextContent('MLP');
  });
});
