/**
 * Operator request 2026-12-29: every list mixing linear and non-linear probes filters by head — "All" (the default),
 * "Linear", "Non-linear", then each registered non-linear type, read from `GET /probe-monitors/architectures`'s
 * `filters`. Mounted with only the network mocked: the Probes tab (client-side over the whole list, plus basis,
 * rule, layer, rung and selected-only), the Runs tab (server-side: the request carries the filter), the judge
 * form's probe picker and a behaviour's adopted probes.
 */
import { render, screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { beforeEach, describe, expect, it, vi } from 'vitest';

import type { ProbeMonitorSummary, ProbeRun } from '../../../types/probeMonitor';
import type { BehaviourDetail as Detail } from '../../../types/behaviour';

const FILTERS = ['all', 'linear', 'nonlinear', 'barrier_mlp', 'mlp'];

const api = vi.hoisted(() => ({
  listDatasets: vi.fn(),
  listRuns: vi.fn(),
  listProbes: vi.fn(),
  listJudgeRuns: vi.fn(),
  listJudgePrompts: vi.fn(),
  listArchitectures: vi.fn(),
  getReport: vi.fn(),
}));
const tasks = vi.hoisted(() => ({ getActiveTasks: vi.fn() }));
const behaviours = vi.hoisted(() => ({
  get: vi.fn(), checklist: vi.fn(), versions: vi.fn(), history: vi.fn(), setRole: vi.fn(),
}));
vi.mock('../../../api/probeMonitors', () => ({ probeMonitorsApi: api }));
vi.mock('../../../api/taskQueue', () => tasks);
vi.mock('../../../api/behaviours', () => ({ behavioursApi: behaviours }));
vi.mock('../../../api/spotChecks', () => ({ spotChecksApi: {
  availability: vi.fn().mockResolvedValue({ available: false, reason: 'off', url: null }),
  list: vi.fn().mockResolvedValue({ spot_checks: [] }),
} }));
vi.mock('../../../api/probeFamilies', () => ({ probeFamiliesApi: {
  getFamily: vi.fn().mockResolvedValue(null),
  listReports: vi.fn().mockResolvedValue({ behaviour_key: 'pii', reports: [], offset: 0, limit: 25, next_offset: null }),
  getSuggestedBlendHistory: vi.fn().mockResolvedValue({ key: 'pii', model: 'm_1', entries: [], next_offset: null }),
  exportUrl: vi.fn(() => '/api/v1/x'),
} }));
vi.mock('../../../hooks/useProbeMonitorWebSocket', () => ({ useProbeMonitorWebSocket: () => undefined }));

import { ProbeMonitorsPanel } from '../../panels/ProbeMonitorsPanel';
import { useProbeMonitorsStore, DEFAULT_RUN_FILTER } from '../../../stores/probeMonitorsStore';
import { JudgeRunForm } from '../JudgeRunForm';
import { BehaviourDetail } from '../BehaviourDetail';
import { filterOptions, matchesArchitecture, typeLabel } from '../architectureFilterValues';

function probe(id: string, architecture: string | undefined, extra: Partial<ProbeMonitorSummary> = {}): ProbeMonitorSummary {
  return {
    id, run_id: 'pmr_x', layer: 11, rule: 'mean', rule_params: {}, variant: 'dense', sae_id: null,
    sae_feature_indices: null, val_metrics: {}, selected: false, threshold: 1, target_fpr: 0.01, realised_fpr: 0.01,
    threshold_source: 'validation_negatives', streamable: true, rung: 1, rung_reasons: [],
    rung_language: 'detects in distribution', rung_next_step: null, created_at: '2026-12-29T10:00:00Z',
    ...(architecture ? { architecture } : {}), ...extra,
  } as unknown as ProbeMonitorSummary;
}

function run(id: string, architecture: string): ProbeRun {
  return {
    id, architecture, model_id: 'm_1', train_dataset_id: 'pmd_1', eval_dataset_ids: [], calibration_dataset_id: null,
    config: {}, status: 'completed', stage: null, progress: 100, error_message: null, environment: {},
    layer_selection: null, created_at: '2026-12-29T10:00:00Z', updated_at: '2026-12-29T10:00:00Z', completed_at: null,
  } as unknown as ProbeRun;
}

// A legacy row (no `architecture`: linear), an mlp at layer 2 rung 2 over SAE features, a selected barrier (max, rung 3).
const PROBES = [
  probe('pm_lin', undefined),
  probe('pm_mlp', 'mlp', { layer: 2, rung: 2, variant: 'sae' }),
  probe('pm_bar', 'barrier_mlp', { rule: 'max', rung: 3, selected: true }),
];

beforeEach(() => {
  Object.values(api).forEach((fn) => fn.mockReset());
  Object.values(behaviours).forEach((fn) => fn.mockReset());
  tasks.getActiveTasks.mockReset();
  window.localStorage.clear();
  useProbeMonitorsStore.setState({ runFilter: DEFAULT_RUN_FILTER, filteredRuns: null, probes: [], runs: [] });
  api.listDatasets.mockResolvedValue([]);
  api.listRuns.mockResolvedValue([run('pmr_lin', 'linear'), run('pmr_mlp', 'mlp')]);
  api.listProbes.mockResolvedValue(PROBES);
  api.listJudgeRuns.mockResolvedValue([]);
  api.listJudgePrompts.mockResolvedValue({ prompts: [], placeholders: {} });
  api.listArchitectures.mockResolvedValue({ architectures: [], filters: FILTERS });
  tasks.getActiveTasks.mockResolvedValue({ data: [] });
});

const shownProbes = () => screen.queryAllByTestId('probe-row').map((row) => row.closest('li')?.textContent ?? '');

async function probesTab() {
  useProbeMonitorsStore.setState({ activeTab: 'probes' });
  render(<ProbeMonitorsPanel />);
  await waitFor(() => expect(screen.getAllByTestId('probe-row')).toHaveLength(3));
  // The registry's types arrived as options.
  await screen.findByRole('option', { name: 'Barrier MLP' });
}

describe('the values', () => {
  it('labels the groups and each registered type, and reads a row without the field as linear', () => {
    expect(filterOptions(FILTERS).map((o) => o.label)).toEqual(['All', 'Linear', 'Non-linear', 'Barrier MLP', 'MLP']);
    expect(typeLabel('attention_pooled')).toBe('Attention Pooled');
    expect(matchesArchitecture(undefined, 'linear', FILTERS)).toBe(true);
    expect(matchesArchitecture('zz_new', 'nonlinear', [...FILTERS, 'zz_new'])).toBe(true);
    expect(matchesArchitecture('zz_new', 'nonlinear', FILTERS)).toBe(false);
  });
});

describe('the Probes tab', () => {
  it('defaults to All and filters by each value', async () => {
    await probesTab();
    const control = screen.getByTestId('probe-filter-architecture') as HTMLSelectElement;
    expect(control.value).toBe('all');
    const count = async (value: string, expected: number) => {
      await userEvent.selectOptions(control, value);
      expect(shownProbes()).toHaveLength(expected);
    };
    await count('linear', 1);
    await count('nonlinear', 2);
    await count('mlp', 1);
    await count('barrier_mlp', 1);
    await count('all', 3);
  });

  it('filters by basis, rule, layer, rung and selected', async () => {
    await probesTab();
    const one = async (testId: string, value: string, expected: number) => {
      await userEvent.selectOptions(screen.getByTestId(testId), value);
      expect(shownProbes()).toHaveLength(expected);
      await userEvent.selectOptions(screen.getByTestId(testId), '');
    };
    await one('probe-filter-variant', 'sae', 1);
    await one('probe-filter-rule', 'max', 1);
    await one('probe-filter-layer', '2', 1);
    await one('probe-filter-rung', '2', 2);
    await userEvent.click(screen.getByTestId('probe-filter-selected'));
    expect(shownProbes()).toHaveLength(1);
  });
});

describe('the Runs tab', () => {
  it('defaults to All and asks the server for the chosen head', async () => {
    useProbeMonitorsStore.setState({ activeTab: 'runs' });
    render(<ProbeMonitorsPanel />);
    await waitFor(() => expect(screen.getAllByTestId('run-row')).toHaveLength(2));
    const control = screen.getByTestId('run-filter-architecture') as HTMLSelectElement;
    expect(control.value).toBe('all');
    expect(api.listRuns.mock.calls.every((call) => call.length === 0)).toBe(true);
    api.listRuns.mockImplementation(async (filter?: { architecture?: string }) =>
      filter ? [run('pmr_mlp', 'mlp')] : [run('pmr_lin', 'linear'), run('pmr_mlp', 'mlp')]);
    await screen.findByRole('option', { name: 'MLP' });
    await userEvent.selectOptions(control, 'nonlinear');
    await waitFor(() => expect(screen.getAllByTestId('run-row')).toHaveLength(1));
    expect(api.listRuns).toHaveBeenCalledWith({ architecture: 'nonlinear', status: undefined, modelId: undefined });
    await userEvent.selectOptions(screen.getByTestId('run-filter-status'), 'failed');
    expect(api.listRuns).toHaveBeenLastCalledWith({ architecture: 'nonlinear', status: 'failed', modelId: undefined });
  });
});

describe('the judge form picker', () => {
  it('lists every probe under All and only the chosen head otherwise', async () => {
    render(<JudgeRunForm datasets={[]} probes={PROBES} onSubmit={() => undefined} />);
    const picker = screen.getByTestId('judge-probe');
    const options = () => within(picker).getAllByRole('option').map((o) => (o as HTMLOptionElement).value).filter(Boolean);
    expect((screen.getByTestId('judge-probe-architecture') as HTMLSelectElement).value).toBe('all');
    expect(options()).toEqual(['pm_lin', 'pm_mlp', 'pm_bar']);
    await screen.findByRole('option', { name: 'MLP' });
    await userEvent.selectOptions(screen.getByTestId('judge-probe-architecture'), 'nonlinear');
    expect(options()).toEqual(['pm_mlp', 'pm_bar']);
    await userEvent.selectOptions(screen.getByTestId('judge-probe-architecture'), 'linear');
    expect(options()).toEqual(['pm_lin']);
  });
});

describe("a behaviour's adopted probes", () => {
  it('filter by head', async () => {
    const adopted = (id: string, architecture?: string) => ({
      id, run_id: 'pmr_1', layer: 1, rule: 'mean', variant: 'dense', rung: 1, behaviour_label: null,
      definition_sha256: null, role: 'candidate', training_view_confirmed: true, created_at: null,
      ...(architecture ? { architecture } : {}),
    });
    const detail = {
      key: 'pii', catalogued: true, current_version: 1, archived: false, archived_at: null, archived_by: null,
      created_by: 'operator', created_at: null, updated_at: null, status: 'draft',
      counts: { prompts: 0, runs: 0, probes: 2, views: 0 },
      definition: { version: 1, name: 'PII', description: null, positive_meaning: 'p', negative_meaning: null,
        target_fpr: 0.01, created_by: 'operator', created_at: '2026-12-29T00:00:00Z' },
      adopted: { prompts: [], runs: [], views: [], probes: [adopted('pm_a'), adopted('pm_b', 'mlp')] },
    } as unknown as Detail;
    behaviours.get.mockResolvedValue(detail);
    behaviours.checklist.mockResolvedValue({ key: 'pii', status: 'draft', steps: [] });
    behaviours.versions.mockResolvedValue({ key: 'pii', versions: [] });
    behaviours.history.mockResolvedValue({ key: 'pii', total: 0, entries: [] });
    render(<BehaviourDetail behaviourKey="pii" onChanged={() => undefined} />);
    await screen.findByLabelText('Role of pm_a');
    expect((screen.getByTestId('behaviour-probe-architecture') as HTMLSelectElement).value).toBe('all');
    expect(screen.getByLabelText('Role of pm_b')).toBeInTheDocument();
    await screen.findByRole('option', { name: 'MLP' });
    await userEvent.selectOptions(screen.getByTestId('behaviour-probe-architecture'), 'nonlinear');
    expect(screen.queryByLabelText('Role of pm_a')).toBeNull();
    expect(screen.getByLabelText('Role of pm_b')).toBeInTheDocument();
  });
});
