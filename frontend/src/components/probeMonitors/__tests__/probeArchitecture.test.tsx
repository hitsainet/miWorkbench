/**
 * 069 FR-069.16: the Architecture selector on the ONE probe run form (FTID §5).
 *
 * Through the REAL `ProbeRunForm` and the REAL `api/probeMonitors.ts`; only `fetch` is spied, so each
 * submit is asserted by method, path, exact body and count.
 *
 * MUTATION CONTROLS (069 FTASKS 10.5, recorded in 0xcc/reviews/069_implementation_controls_2026-12-27.md):
 *   A1  `config.architecture = …` removed from `runBody`      → the payload tests (linear and mlp) red
 *   A2  `filterRules` not applied to the payload             → "mlp drops attention" red
 *   A3  reserved types offered enabled                       → "reserved disabled with reason" red
 *   A4  the SAE-basis check in `groupArchitectures` removed  → "SAE variant disables mlp" red
 */
import { act, render, screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

vi.mock('../../../hooks/useProbeMonitorWebSocket', () => ({ useProbeMonitorWebSocket: () => {} }));

import { useModelsStore } from '../../../stores/modelsStore';
import { useProbeMonitorsStore } from '../../../stores/probeMonitorsStore';
import { ProbeRunForm } from '../ProbeRunForm';
import { ProbeMonitorsPanel } from '../../panels/ProbeMonitorsPanel';
import { architecturePayload, groupArchitectures, parameterCount } from '../architectureOptions';
import { routeFetch } from './pw3cFetchRoutes';

const ALL_RULES = ['mean', 'max', 'last', 'softmax', 'attention', 'rolling_mean_max'];
const ARCHITECTURES = {
  architectures: [
    { type: 'linear', available: true, capabilities: { streamable: true, differentiable: true, steerable: false },
      allowed_rules: ALL_RULES, allowed_bases: ['residual', 'sae_features'], default_params: {} },
    { type: 'mlp', available: true, capabilities: { streamable: true, differentiable: true, steerable: false },
      allowed_rules: ALL_RULES.filter((r) => r !== 'attention'), allowed_bases: ['residual'],
      default_params: { hidden_widths: [256, 256], activation: 'relu', norm: 'none', dropout: 0.1 } },
    { type: 'kernel', available: false, reason: 'reserved: kernel probes are not specified yet',
      capabilities: null, allowed_rules: [], allowed_bases: [], default_params: null },
  ],
};
const TRAIN = { id: 'pmd_t', name: 'train view', role: 'train', dataset_id: 'd1', config: null, split: 'train',
  input_column: 'text', label_column: 'l', label_mapping: {}, keyword_filter: null, pair_column: null,
  distribution: null, counts: {}, created_at: '2026-11-01T00:00:00Z' };

function routes() {
  return routeFetch([
    ['GET', '/models', { data: [{ id: 'm_1', name: 'Model one', status: 'ready',
      architecture_config: { hidden_size: 64 } }] }],
    ['GET', /^\/probe-monitors\/datasets\?/, [TRAIN]],
    ['GET', '/probe-monitors/architectures', ARCHITECTURES],
    ['POST', '/probe-monitors/runs', { id: 'pmr_new', status: 'queued' }, 202],
  ]);
}

async function fillForm() {
  render(<ProbeRunForm />);
  await userEvent.selectOptions(await screen.findByLabelText('Model'), await screen.findByRole('option', { name: 'Model one' }));
  await screen.findByRole('option', { name: 'train view (pmd_t)' });
  await userEvent.selectOptions(screen.getByLabelText('Training view'), 'pmd_t');
  await screen.findByRole('option', { name: 'mlp' });
}

beforeEach(() => {
  window.localStorage.clear();
  act(() => {
    useProbeMonitorsStore.setState({ datasets: [] });
    useModelsStore.setState({ models: [] });
  });
});
afterEach(() => vi.restoreAllMocks());

describe('the selector', () => {
  it('lists reserved types under "Not available yet", disabled, with the registry reason', async () => {
    routes();
    await fillForm();
    const select = screen.getByTestId('probe-architecture-select');
    const group = within(select).getByRole('group', { name: 'Not available yet' });
    const kernel = within(group).getByRole('option', { name: 'kernel' }) as HTMLOptionElement;
    expect(kernel.disabled).toBe(true);
    expect(screen.getByTestId('probe-architecture-reason-kernel')).toHaveTextContent('kernel probes are not specified yet');
    expect((within(select).getByRole('option', { name: 'linear' }) as HTMLOptionElement).selected).toBe(true);
  });

  it('the SAE variant disables mlp, with the reason', async () => {
    routes();
    await fillForm();
    await userEvent.click(screen.getByText('also train a k-sparse probe over an SAE basis'));
    const mlp = within(screen.getByTestId('probe-architecture-select')).getByRole('option', { name: /^mlp/ }) as HTMLOptionElement;
    expect(mlp.disabled).toBe(true);
    expect(screen.getByTestId('probe-architecture-reason-mlp')).toHaveTextContent('SAE variant');
  });

  it('mlp disables the attention rule and shows the live parameter count', async () => {
    routes();
    await fillForm();
    await userEvent.selectOptions(screen.getByTestId('probe-architecture-select'), 'mlp');
    expect((screen.getByTestId('probe-rule-attention') as HTMLInputElement).disabled).toBe(true);
    expect(screen.getByTestId('probe-rule-unavailable-attention')).toHaveTextContent('not available for MLP probes');
    // 64→256→256→1: 64·256+256 + 256·256+256 + 256+1 = 82,689 (= backend parameter_count)
    expect(screen.getByTestId('probe-architecture-param-count')).toHaveTextContent('82,689');
  });
});

describe('the submit payload', () => {
  it('a linear run sends config.architecture {type: linear, params: {}}, once', async () => {
    const net = routes();
    await fillForm();
    await userEvent.click(screen.getByRole('button', { name: 'Start probe run' }));
    await waitFor(() => expect(net.to('POST', '/probe-monitors/runs')).toHaveLength(1));
    const body = net.to('POST', '/probe-monitors/runs')[0].body as { config: Record<string, unknown> };
    expect(body.config.architecture).toEqual({ type: 'linear', params: {} });
    expect(body.config.rules).toEqual(['mean', 'max', 'last', 'attention']);
  });

  it('an mlp run sends its params and drops the persisted attention rule, once', async () => {
    const net = routes();
    await fillForm();
    await userEvent.selectOptions(screen.getByTestId('probe-architecture-select'), 'mlp');
    await userEvent.selectOptions(screen.getByLabelText('activation'), 'gelu');
    await userEvent.click(screen.getByRole('button', { name: 'Start probe run' }));
    await waitFor(() => expect(net.writes()).toHaveLength(1));
    const body = net.to('POST', '/probe-monitors/runs')[0].body as { config: Record<string, unknown> };
    expect(body.config.architecture).toEqual({
      type: 'mlp',
      params: { hidden_widths: [256, 256], activation: 'gelu', norm: 'none', dropout: 0.1 },
    });
    expect(body.config.rules).toEqual(['mean', 'max', 'last']);
  });
});

describe('architectureOptions (pure)', () => {
  it('counts parameters as the backend does, LayerNorm on hidden blocks only', () => {
    expect(parameterCount('linear', 64)).toBe(65);
    const p = { hidden_widths: [8], activation: 'relu', norm: 'layernorm', dropout: 0 };
    expect(parameterCount('mlp', 4, p)).toBe(4 * 8 + 8 + 2 * 8 + 8 + 1);
  });
  it('a reserved type is never selectable and a linear payload has empty params', () => {
    const g = groupArchitectures(ARCHITECTURES.architectures, { saeVariant: false });
    expect(g.notYet.map((o) => o.type)).toEqual(['kernel']);
    expect(g.available.every((o) => !o.disabled)).toBe(true);
    expect(architecturePayload('linear')).toEqual({ type: 'linear', params: {} });
  });
});

describe('the report architecture block (through the REAL panel)', () => {
  it('shows the type, widths, parameter count and capabilities of an MLP probe', async () => {
    const PROBE = {
      id: 'pm_1', run_id: 'pmr_1', layer: 1, rule: 'mean', rule_params: {}, variant: 'dense', sae_id: null,
      sae_feature_indices: null, val_metrics: {}, selected: true, threshold: 1, target_fpr: 0.01, realised_fpr: 0.01,
      threshold_source: 'calibration_set', streamable: true, rung: 1, rung_reasons: [], created_at: '2026-12-27T00:00:00Z',
      definition_built_at: null, definition_sha256: null, definition_build: null, published: [],
      architecture: 'mlp', architecture_params: { hidden_widths: [512, 128], activation: 'gelu', norm: 'layernorm' },
      parameter_count: 12345, capabilities: { streamable: true, differentiable: true, steerable: false },
    };
    const REPORT = { probe: PROBE, rung_language: 'x', rung_next_step: 'y', evaluations: [], judge_runs: [],
      threshold_transfer: null, paired_probe_id: null, sae_hf_repo: null };
    routeFetch([
      ['GET', /^\/probe-monitors\/datasets\?/, []],
      ['GET', /^\/probe-monitors\/runs(\?|$)/, []],
      ['GET', /^\/probe-monitors\/probes(\?|$)/, [PROBE]],
      ['GET', /^\/probe-monitors\/judge-runs(\?|$)/, []],
      ['GET', '/probe-monitors/probes/pm_1', REPORT],
    ]);
    act(() => useProbeMonitorsStore.setState({ activeTab: 'probes', probes: [PROBE] as never, report: REPORT as never,
      openProbeId: 'pm_1' } as never));
    render(<ProbeMonitorsPanel />);
    const block = await screen.findByTestId('probe-architecture-block');
    expect(within(block).getByTestId('probe-architecture-type')).toHaveTextContent('mlp');
    expect(block).toHaveTextContent('512 → 128');
    expect(block).toHaveTextContent('12,345');
    expect(within(block).getByTestId('probe-capability-differentiable')).toBeInTheDocument();
  });
});
