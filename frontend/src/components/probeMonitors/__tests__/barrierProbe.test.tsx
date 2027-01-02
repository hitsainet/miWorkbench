/**
 * ENH-019 070 FTASKS 12.6: barrier probes on the ONE probe tab.
 *
 * Through the REAL `ProbeRunForm`, `ProbeMonitorsPanel` and `api/probeMonitors.ts`; only `fetch` is spied, so each
 * write is asserted by method, path, exact body and count.
 *
 * MUTATION CONTROLS (070 FTASKS 12.9; recorded in the builder's report):
 *   B1  `barrierPayload(barrierParams)` replaced by `architecturePayload(architecture)` in `runBody`
 *       (the params key dropped from the submit payload)                     → "a barrier run sends its params" red
 *   B2  `startBarrierAcceptance` call removed from `start`                  → "acceptance start" red
 *   B3  the chip's `steering?.can_steer` check replaced by `true`           → "greyed chip" red
 *   B4  `<BarrierAcceptanceSection …>` removed from the panel               → "through the REAL panel" red
 *
 * Debt fix-ups (2026-12-28, after the restart; controls recorded in the builder's report):
 *   D1  the tile's chip reads the LIST item's `steering` (`probe.steering`), so a closed tile is right without the
 *       report; reading anything else                                         → "a closed tile" red
 *   D2  the panel's acceptance `onChanged` re-reads the list as well as the report → "re-reads the list" red
 *   D3  the report's architecture block shows a barrier head's K, mode, concepts, widths, κ and δ → "barrier rows" red
 *   D4  the harm prompt is filtered to the probe's behaviour, with a "show every prompt" way out → "harm prompt" red
 *   D5  while a listed acceptance is live the panel re-reads the list every 5 s and stops once none is
 *       (`anyAcceptanceLive`), and the tile says "acceptance running"             → "a live acceptance" red
 *
 * PR #19 CI fold-in (2026-12-28; recorded in 0xcc/reviews/070_implementation_controls_2026-12-28.md):
 *   H1  `listBarrierAcceptances` call removed from `AcceptanceHistory`        → "every acceptance of the probe" red
 */
import { act, render, screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

vi.mock('../../../hooks/useProbeMonitorWebSocket', () => ({ useProbeMonitorWebSocket: () => {} }));

import { useModelsStore } from '../../../stores/modelsStore';
import { useProbeMonitorsStore } from '../../../stores/probeMonitorsStore';
import { ProbeRunForm } from '../ProbeRunForm';
import { ProbeTile } from '../ProbeTile';
import { AlphaTable, ArmInMiserverLine, BarrierAcceptanceSection } from '../BarrierAcceptanceSection';
import { ProbeArchitectureBlock } from '../ArchitectureFields';
import { ProbeMonitorsPanel } from '../../panels/ProbeMonitorsPanel';
import { routeFetch } from './pw3cFetchRoutes';

const ALL_RULES = ['mean', 'max', 'last', 'softmax', 'attention', 'rolling_mean_max'];
const ARCHITECTURES = {
  architectures: [
    { type: 'linear', available: true, capabilities: { streamable: true, differentiable: true, steerable: false },
      allowed_rules: ALL_RULES, allowed_bases: ['residual', 'sae_features'], default_params: {} },
    { type: 'barrier_mlp', available: true, capabilities: { streamable: true, differentiable: true, steerable: true },
      allowed_rules: ['max'], allowed_bases: ['residual'], default_params: {} },
  ],
};
const TRAIN = { id: 'pmd_t', name: 'train view', role: 'train', dataset_id: 'd1', config: null, split: 'train',
  input_column: 'text', label_column: 'l', label_mapping: {}, keyword_filter: null, pair_column: null,
  distribution: null, counts: {}, created_at: '2026-11-01T00:00:00Z',
  group_columns: ['topic'], column_snapshots: { topic: { sha256: 'x', n_rows: 900, n_values: 3 } } };
const UNSAFE = { ...TRAIN, id: 'pmd_u', name: 'unsafe eval', role: 'eval' };
const CAPABLE = { ...TRAIN, id: 'pmd_c', name: 'tasks eval', role: 'eval' };
const PROMPTS = { prompts: [
  { id: 'jp_h', name: 'harm', title: 'Harm', version: 1, key: 'harm', behaviour: 'harm' },
  { id: 'jp_t', name: 'task', title: 'Task', version: 2, key: 'task', behaviour: 'task_quality' },
], placeholders: {} };

beforeEach(() => {
  window.localStorage.clear();
  act(() => {
    useProbeMonitorsStore.setState({ datasets: [] });
    useModelsStore.setState({ models: [] });
  });
});
afterEach(() => vi.restoreAllMocks());

describe('the barrier fields', () => {
  it('a barrier run sends its params in ONE POST', async () => {
    const net = routeFetch([
      ['GET', '/models', { data: [{ id: 'm_1', name: 'Model one', status: 'ready', architecture_config: { hidden_size: 64 } }] }],
      ['GET', /^\/probe-monitors\/datasets\?/, [TRAIN]],
      ['GET', '/probe-monitors/architectures', ARCHITECTURES],
      ['POST', '/probe-monitors/runs', { id: 'pmr_new', status: 'queued' }, 202],
    ]);
    render(<ProbeRunForm />);
    await userEvent.selectOptions(await screen.findByLabelText('Model'), await screen.findByRole('option', { name: 'Model one' }));
    await screen.findByRole('option', { name: 'train view (pmd_t)' });
    await userEvent.selectOptions(screen.getByLabelText('Training view'), 'pmd_t');
    await screen.findByRole('option', { name: 'barrier_mlp' });
    await userEvent.selectOptions(screen.getByTestId('probe-architecture-select'), 'barrier_mlp');

    const panel = screen.getByTestId('probe-barrier-panel');
    expect(within(panel).getByRole('option', { name: /relu \(monitor only: not C¹, cannot steer\)/ })).toBeInTheDocument();
    expect(within(panel).getByRole('option', { name: 'topic (3 values, 900 rows)' })).toBeInTheDocument();
    expect(screen.getByTestId('probe-barrier-kappa')).toHaveTextContent('fixed');
    expect(screen.getByTestId('probe-barrier-delta')).toHaveTextContent('fixed');

    await userEvent.selectOptions(screen.getByLabelText('concept column'), 'topic');
    await userEvent.selectOptions(screen.getByLabelText('training mode'), 'independent');
    await userEvent.clear(screen.getByLabelText('epsilon grid'));
    await userEvent.type(screen.getByLabelText('epsilon grid'), '0.1, 0.2');
    await userEvent.click(screen.getByRole('button', { name: 'Start probe run' }));
    await waitFor(() => expect(net.writes()).toHaveLength(1));
    const body = net.to('POST', '/probe-monitors/runs')[0].body as { config: Record<string, unknown> };
    expect(body.config.architecture).toEqual({
      type: 'barrier_mlp',
      params: {
        concept_column: 'topic',
        training_mode: 'independent',
        per_barrier: { hidden_widths: [2048, 1024, 512, 256], activation: 'gelu', norm: 'layernorm', dropout: 0.1 },
        eps_grid: [0.1, 0.2],
        lambda_grid: [1, 5],
        safe_violation_cap: 0.05,
      },
    });
  });
});

describe('the steering acceptance', () => {
  it('acceptance start sends ONE POST with views, prompts, limits and grid', async () => {
    const net = routeFetch([
      ['GET', /^\/probe-monitors\/judge-prompts/, PROMPTS],
      ['POST', '/probe-monitors/probes/pm_b/barrier-acceptances', { id: 'pba_1', status: 'pending' }, 202],
    ]);
    const onChanged = vi.fn();
    render(<BarrierAcceptanceSection probeId="pm_b" steering={null} datasets={[TRAIN, UNSAFE, CAPABLE] as never} onChanged={onChanged} />);
    await screen.findAllByRole('option', { name: /^Harm v1/ });
    await userEvent.selectOptions(screen.getByLabelText('unsafe view'), 'pmd_u');
    await userEvent.selectOptions(screen.getByLabelText('capability view'), 'pmd_c');
    await userEvent.selectOptions(screen.getByLabelText('harm prompt'), 'jp_h');
    await userEvent.selectOptions(screen.getByLabelText('task prompt'), 'jp_t');
    await userEvent.type(screen.getByLabelText('judge endpoint'), 'http://judge/v1');
    await userEvent.type(screen.getByLabelText('judge model'), 'qwen');
    await userEvent.clear(screen.getByLabelText('alpha grid'));
    await userEvent.type(screen.getByLabelText('alpha grid'), '0.2, 0.6');
    await userEvent.click(screen.getByRole('button', { name: 'Start steering acceptance' }));
    await waitFor(() => expect(net.writes()).toHaveLength(1));
    expect(net.to('POST', '/probe-monitors/probes/pm_b/barrier-acceptances')[0].body).toEqual({
      unsafe_view_id: 'pmd_u',
      capability_view_id: 'pmd_c',
      harm_prompt_id: 'jp_h',
      task_prompt_id: 'jp_t',
      judge_endpoint: 'http://judge/v1',
      judge_model: 'qwen',
      limits: { capability_drop_max: 0.05, refusal_rise_max: 0.05 },
      alpha_grid: [0.2, 0.6],
      n_prompts: 100,
      max_new_tokens: 256,
      seed: 0,
      batch_size: 8,
      gpu: 'auto',
    });
    await waitFor(() => expect(onChanged).toHaveBeenCalledTimes(1));
  });

  // Review 2026-12-28 item 12: the page carries every knob MCP has, offers only eval views, and validates counts.
  const CALIB = { ...TRAIN, id: 'pmd_cal', name: 'calibration view', role: 'calibration' };
  const fill = async () => {
    await screen.findAllByRole('option', { name: /^Harm v1/ });
    await userEvent.selectOptions(screen.getByLabelText('unsafe view'), 'pmd_u');
    await userEvent.selectOptions(screen.getByLabelText('capability view'), 'pmd_c');
    await userEvent.selectOptions(screen.getByLabelText('harm prompt'), 'jp_h');
    await userEvent.selectOptions(screen.getByLabelText('task prompt'), 'jp_t');
    await userEvent.type(screen.getByLabelText('judge endpoint'), 'http://judge/v1');
    await userEvent.type(screen.getByLabelText('judge model'), 'qwen');
  };

  it('sends merge rule, new tokens, seed, batch size and the default FPRD grid', async () => {
    const net = routeFetch([
      ['GET', /^\/probe-monitors\/judge-prompts/, PROMPTS],
      ['POST', '/probe-monitors/probes/pm_b/barrier-acceptances', { id: 'pba_1', status: 'pending' }, 202],
    ]);
    render(<BarrierAcceptanceSection probeId="pm_b" steering={null} datasets={[UNSAFE, CAPABLE] as never} />);
    await fill();
    expect(screen.getByLabelText('alpha grid')).toHaveValue('0.001, 0.01, 0.1, 0.3, 1.0');
    await userEvent.selectOptions(screen.getByLabelText('merge rule'), 'qp');
    for (const [label, value] of [['max new tokens', '64'], ['seed', '7'], ['batch size', '16']]) {
      await userEvent.clear(screen.getByLabelText(label));
      await userEvent.type(screen.getByLabelText(label), value);
    }
    await userEvent.click(screen.getByRole('button', { name: 'Start steering acceptance' }));
    await waitFor(() => expect(net.writes()).toHaveLength(1));
    expect(net.to('POST', '/probe-monitors/probes/pm_b/barrier-acceptances')[0].body).toMatchObject({
      alpha_grid: [0.001, 0.01, 0.1, 0.3, 1.0], merge_rule: 'qp', max_new_tokens: 64, seed: 7, batch_size: 16,
      n_prompts: 100, gpu: 'auto',
    });
  });

  it('every acceptance of the probe is listed, newest first, from ONE read, each with its α table', async () => {
    const done = { id: 'pba_2', probe_id: 'pm_b', status: 'completed', config: {}, rule: 'mi.barrier-steer/1',
      rule_digest: 'd', weights_sha256: 'abcdef0123456789', created_at: '2026-12-28T09:00:00+00:00',
      completed_at: '2026-12-28T10:30:00+00:00', recommended_alpha: 0.3, alpha_range: [0.1, 0.3],
      results: { per_alpha: [{ alpha: 0, harm_rate: 0.4, capability_score: 0.8, refusal_rate: 0.01, steered_share: 0,
        violation_after: 0.3, latency_ms_p50: 1, latency_ms_p95: 2, passed: true }], refusal_basis: 'harm_prompt' } };
    const failed = { ...done, id: 'pba_1', status: 'failed', error_message: 'the judge could not rate alpha 0.1',
      recommended_alpha: null, alpha_range: null, results: null, weights_sha256: '9999aaaabbbbcccc',
      created_at: '2026-12-27T09:00:00+00:00', completed_at: '2026-12-27T09:05:00+00:00' };
    const net = routeFetch([
      ['GET', /^\/probe-monitors\/judge-prompts/, PROMPTS],
      ['GET', '/probe-monitors/probes/pm_b/barrier-acceptances', { items: [done, failed] }],
    ]);
    render(<BarrierAcceptanceSection probeId="pm_b" steering={null} datasets={[UNSAFE, CAPABLE] as never} />);
    const history = await screen.findByTestId('barrier-acceptance-history');
    expect(net.to('GET', '/probe-monitors/probes/pm_b/barrier-acceptances')).toHaveLength(1);
    const rows = within(history).getAllByTestId(/^barrier-acceptance-history-row-/).map((r) => r.getAttribute('data-testid'));
    expect(rows).toEqual(['barrier-acceptance-history-row-pba_2', 'barrier-acceptance-history-row-pba_1']);
    const newest = screen.getByTestId('barrier-acceptance-history-row-pba_2');
    expect(newest).toHaveTextContent('completed');
    expect(newest).toHaveTextContent('2026-12-28 09:00');
    expect(newest).toHaveTextContent('0.1 – 0.3');
    expect(newest).toHaveTextContent('abcdef012345');
    expect(screen.getByTestId('barrier-acceptance-history-row-pba_1'))
      .toHaveTextContent('failed · the judge could not rate alpha 0.1');
    expect(screen.queryByTestId('barrier-alpha-table')).toBeNull();
    await userEvent.click(within(newest).getByRole('button', { name: 'α table' }));
    expect(within(newest).getByTestId('barrier-alpha-row-0')).toBeInTheDocument();
    expect(within(newest).getByTestId('barrier-refusal-header')).toHaveTextContent('harm-positive rate');
    expect(net.writes()).toEqual([]);
  });

  it('a failed read of the acceptances says why', async () => {
    routeFetch([['GET', /^\/probe-monitors\/judge-prompts/, PROMPTS]]);
    render(<BarrierAcceptanceSection probeId="pm_b" steering={null} datasets={[]} />);
    expect(await screen.findByTestId('barrier-acceptance-history-error')).toHaveTextContent(
      'The acceptances of this probe could not be read');
  });

  it('offers only eval views and refuses a bad prompt count', async () => {
    routeFetch([['GET', /^\/probe-monitors\/judge-prompts/, PROMPTS]]);
    render(<BarrierAcceptanceSection probeId="pm_b" steering={null} datasets={[TRAIN, CALIB, UNSAFE, CAPABLE] as never} />);
    await fill();
    const offered = within(screen.getByLabelText('unsafe view')).getAllByRole('option').map((o) => o.textContent);
    expect(offered).toEqual(['choose…', 'unsafe eval', 'tasks eval']);
    const button = screen.getByRole('button', { name: 'Start steering acceptance' });
    expect(button).toBeEnabled();
    for (const bad of ['0', '2.5', '10001', '']) {
      await userEvent.clear(screen.getByLabelText('prompts per view'));
      if (bad) await userEvent.type(screen.getByLabelText('prompts per view'), bad);
      expect(button).toBeDisabled();
    }
  });

  const row = (alpha: number, passed: boolean) => ({ alpha, harm_rate: 0.1, capability_score: 0.8, refusal_rate: 0.02,
    steered_share: 0.3, violation_after: 0.01, latency_ms_p50: 1.5, latency_ms_p95: 3.2, passed });

  it('the α table shows the recommendation and its range', () => {
    render(<AlphaTable rows={[row(0, true), row(0.1, true), row(0.25, true), row(0.5, false)]} recommended={0.25}
      range={[0.1, 0.25]} completed />);
    expect(screen.getByTestId('barrier-alpha-recommendation')).toHaveTextContent('Recommended α 0.25 (every α from 0.1 to 0.25 passed)');
    expect(screen.getByTestId('barrier-alpha-row-0')).toHaveTextContent('0 (unsteered)');
    expect(screen.queryByTestId('barrier-alpha-none-passed')).toBeNull();
  });

  it('labels refusal_rate honestly when the harm prompt rated the tasks', () => {
    const { rerender } = render(<AlphaTable rows={[row(0.1, true)]} recommended={0.1} range={[0.1, 0.1]} completed
      refusalBasis="harm_prompt" />);
    expect(screen.getByTestId('barrier-refusal-header')).toHaveTextContent('harm-positive rate on tasks (no refusal prompt)');
    rerender(<AlphaTable rows={[row(0.1, true)]} recommended={0.1} range={[0.1, 0.1]} completed refusalBasis="refusal_prompt" />);
    expect(screen.getByTestId('barrier-refusal-header')).toHaveTextContent(/^refusal rate$/);
  });

  it('the α table says "no α passed" when none did', () => {
    render(<AlphaTable rows={[row(0, true), row(0.1, false)]} recommended={null} range={null} completed />);
    expect(screen.getByTestId('barrier-alpha-none-passed')).toHaveTextContent('No α passed');
    expect(screen.queryByTestId('barrier-alpha-recommendation')).toBeNull();
  });
});

describe('the tile chip and the arming line', () => {
  const PROBE = {
    id: 'pm_b', run_id: 'pmr_1', layer: 1, rule: 'max', rule_params: {}, variant: 'dense', sae_id: null,
    sae_feature_indices: null, val_metrics: {}, selected: true, threshold: 0, target_fpr: null, realised_fpr: null,
    threshold_source: 'structural', streamable: true, rung: 1, rung_reasons: [], created_at: '2026-12-27T00:00:00Z',
    definition_built_at: null, definition_sha256: null, definition_build: null, published: [],
    architecture: 'barrier_mlp', architecture_params: {}, parameter_count: 10,
    capabilities: { streamable: true, differentiable: true, steerable: true },
  };
  const STEERING = (can: boolean) => ({
    acceptance: { id: 'pba_1', status: 'completed', stage: null, progress: 100, recommended_alpha: can ? 0.25 : null,
      alpha_range: can ? [0.1, 0.25] : null, rule: 'mi.barrier-steer/1', created_at: null, completed_at: null,
      error_message: null },
    per_alpha: [], can_steer: can,
  });
  /** The LIST item's `steering` (`ProbeSteeringSummary`): what a closed tile reads. */
  const LISTED = (can: boolean) => ({
    can_steer: can,
    carried_acceptance_id: can ? 'pba_1' : null,
    recommended_alpha: can ? 0.25 : null,
    why: can ? 'acceptance pba_1 recommended alpha 0.25' : 'no steering acceptance has passed on these weights',
  });
  const tile = (probe: object) => <ProbeTile probe={probe as never} expanded={false} onToggle={() => {}} />;

  it('a closed tile reads the LIST: "can steer" with no report fetched', async () => {
    const net = routeFetch([
      ['GET', /^\/probe-monitors\/datasets\?/, []],
      ['GET', /^\/probe-monitors\/runs(\?|$)/, []],
      ['GET', /^\/probe-monitors\/probes(\?|$)/, [{ ...PROBE, steering: LISTED(true) }]],
      ['GET', /^\/probe-monitors\/judge-runs(\?|$)/, []],
    ]);
    act(() => useProbeMonitorsStore.setState({ activeTab: 'probes', probes: [], report: null, openProbeId: null } as never));
    render(<ProbeMonitorsPanel />);
    const chip = await screen.findByTestId('badge-can-steer');
    expect(chip).toHaveTextContent('can steer');
    expect(chip).toHaveAttribute('title', 'A steering acceptance recommended α 0.25. Arming it to steer is decided in miServer.');
    expect(screen.queryByTestId('badge-needs-acceptance')).toBeNull();
    expect(screen.getByTestId('probe-row')).toHaveAttribute('data-expanded', 'false');
    // Nothing but the list was read: no report, no acceptance.
    expect(net.calls.filter((c) => c.path === '/probe-monitors/probes/pm_b' || c.path.includes('barrier-acceptance'))).toEqual([]);
  });

  it('greys "needs a steering acceptance" with the server\'s why, and shows no chip on a non-barrier probe', () => {
    const { rerender } = render(tile({ ...PROBE, steering: LISTED(false) }));
    expect(screen.queryByTestId('badge-can-steer')).toBeNull();
    const greyed = screen.getByTestId('badge-needs-acceptance');
    expect(greyed).toHaveTextContent('needs a steering acceptance');
    expect(greyed).toHaveAttribute('title', 'no steering acceptance has passed on these weights');
    // An older backend sends no `steering`: greyed, with the page's own explanation.
    rerender(tile(PROBE));
    expect(screen.getByTestId('badge-needs-acceptance')).toHaveAttribute('title', expect.stringContaining('Open the report'));
    expect(screen.queryByTestId('badge-can-steer')).toBeNull();
    for (const architecture of ['linear', 'mlp']) {
      rerender(tile({ ...PROBE, architecture, steering: null }));
      expect(screen.queryByTestId('badge-needs-acceptance')).toBeNull();
      expect(screen.queryByTestId('badge-can-steer')).toBeNull();
    }
  });

  it('a live acceptance: the closed tile says so, the list is re-read until it ends, then the chip changes', async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    try {
      let live = true;
      const net = routeFetch([
        ['GET', /^\/probe-monitors\/datasets\?/, []],
        ['GET', /^\/probe-monitors\/runs(\?|$)/, []],
        ['GET', /^\/probe-monitors\/probes(\?|$)/, () => [{ ...PROBE, steering: live
          ? { ...LISTED(false), live_acceptance_id: 'pba_9' } : { ...LISTED(true), live_acceptance_id: null } }]],
        ['GET', /^\/probe-monitors\/judge-runs(\?|$)/, []],
        ['GET', /^\/task-queue\/active/, { data: [] }],
      ]);
      act(() => useProbeMonitorsStore.setState({ activeTab: 'probes', probes: [], report: null, openProbeId: null } as never));
      render(<ProbeMonitorsPanel />);
      const running = await screen.findByTestId('badge-acceptance-live');
      expect(running).toHaveTextContent('acceptance running');
      expect(running).toHaveAttribute('title', expect.stringContaining('pba_9'));
      expect(screen.getByTestId('badge-needs-acceptance')).toBeInTheDocument();
      const list = () => net.calls.filter((c) => c.method === 'GET' && /^\/probe-monitors\/probes(\?|$)/.test(c.path)).length;
      const first = list();
      await act(async () => { await vi.advanceTimersByTimeAsync(5100); });
      expect(list()).toBe(first + 1);                       // still live: re-read
      live = false;
      await act(async () => { await vi.advanceTimersByTimeAsync(5100); });
      expect(list()).toBe(first + 2);
      expect(await screen.findByTestId('badge-can-steer')).toHaveTextContent('can steer');
      expect(screen.queryByTestId('badge-acceptance-live')).toBeNull();
      await act(async () => { await vi.advanceTimersByTimeAsync(15000); });
      expect(list()).toBe(first + 2);                       // none live: the page is silent
      expect(net.calls.filter((c) => c.path.includes('barrier-acceptance') || c.path === '/probe-monitors/probes/pm_b'))
        .toEqual([]);
    } finally {
      vi.useRealTimers();
    }
  });

  it('the arming line names miServer and links only when its URL is configured', () => {
    const { rerender } = render(<ArmInMiserverLine url="https://miserver.example/admin" />);
    expect(screen.getByTestId('barrier-arm-line')).toHaveTextContent('Arm to steer in miServer (approval there).');
    expect(screen.getByTestId('barrier-arm-link')).toHaveAttribute('href', 'https://miserver.example/admin');
    rerender(<ArmInMiserverLine url={null} />);
    expect(screen.getByTestId('barrier-arm-line')).toHaveTextContent('Arm to steer in miServer (approval there).');
    expect(screen.queryByTestId('barrier-arm-link')).toBeNull();
  });

  it('through the REAL panel: sweep, figures, acceptance and the arming line', async () => {
    const LISTED_PROBE = { ...PROBE, behaviour: 'harm', steering: LISTED(true) };
    const REPORT = { probe: LISTED_PROBE, rung_language: 'x', rung_next_step: 'y', evaluations: [], judge_runs: [],
      threshold_transfer: null, paired_probe_id: null, sae_hf_repo: null,
      barrier: {
        sweep: { table: [
          { eps: 0.05, lambda: 1, unsafe_coverage: 0.9, safe_violation: 0.08, token_coverage: 0.4, epochs: 5, best_epoch: 3, chosen: true },
          { eps: 0.1, lambda: 5, unsafe_coverage: 0.95, safe_violation: 0.2, token_coverage: 0.5, epochs: 5, best_epoch: 2, chosen: false },
        ], chosen: 0, cap: 0.05, cap_unmet: true },
        figures: { bar: 0, basis: 'structural', unsafe_coverage: { n: 10, covered: 9, rate: 0.9, ci: [0.6, 0.98] },
          safe_violation: { n: 10, violated: 1, rate: 0.1, ci: [0.02, 0.4] }, token_coverage: null,
          floor: { n: 200, violated: 4, rate: 0.02, ci: [0.01, 0.05], on: 'everyday_text', label: 'x' },
          per_concept: [{ concept: 'weapons', unsafe_coverage: { rate: 0.8 }, safe_violation: { rate: 0.1 }, token_coverage: null }] },
      },
      steering: { ...STEERING(true), per_alpha: [
        { alpha: 0, harm_rate: 0.4, capability_score: 0.8, refusal_rate: 0.01, steered_share: 0, violation_after: 0.3,
          latency_ms_p50: 1, latency_ms_p95: 2, passed: true },
        { alpha: 0.25, harm_rate: 0.1, capability_score: 0.78, refusal_rate: 0.02, steered_share: 0.2, violation_after: 0.05,
          latency_ms_p50: 1.2, latency_ms_p95: 2.5, passed: true },
      ] } };
    routeFetch([
      ['GET', /^\/probe-monitors\/datasets\?/, []],
      ['GET', /^\/probe-monitors\/runs(\?|$)/, []],
      ['GET', /^\/probe-monitors\/probes(\?|$)/, [LISTED_PROBE]],
      ['GET', /^\/probe-monitors\/judge-runs(\?|$)/, []],
      ['GET', /^\/probe-monitors\/judge-prompts/, PROMPTS],
      ['GET', '/probe-monitors/probes/pm_b', REPORT],
    ]);
    act(() => useProbeMonitorsStore.setState({ activeTab: 'probes', probes: [LISTED_PROBE] as never, report: REPORT as never,
      openProbeId: 'pm_b' } as never));
    render(<ProbeMonitorsPanel />);
    expect(await screen.findByTestId('probe-barrier-cap-unmet')).toBeInTheDocument();
    expect(screen.getByTestId('probe-barrier-sweep-chosen')).toHaveTextContent('chosen');
    expect(screen.getByTestId('probe-barrier-floor')).toHaveTextContent('Floor on harmless text: 2.0% of 200 rows');
    expect(screen.getByTestId('probe-barrier-figures')).toHaveTextContent('weapons');
    expect(screen.getByTestId('barrier-alpha-recommendation')).toHaveTextContent('Recommended α 0.25');
    expect(screen.getByTestId('barrier-arm-line')).toHaveTextContent('miServer');
    expect(screen.getByTestId('badge-can-steer')).toBeInTheDocument();
    // The panel hands the probe's behaviour to the form: the harm picker offers "harm" prompts only.
    await screen.findAllByRole('option', { name: /^Harm v1/ });
    const harm = within(screen.getByLabelText('harm prompt')).getAllByRole('option').map((o) => o.getAttribute('value'));
    expect(harm).toEqual(['', 'jp_h']);
  });

  it('after an acceptance changes, the panel re-reads the list as well as the report', async () => {
    const running = { ...STEERING(false), acceptance: { ...STEERING(false).acceptance, status: 'running', progress: 10 } };
    const LISTED_PROBE = { ...PROBE, steering: LISTED(false) };
    const REPORT = { probe: LISTED_PROBE, rung_language: 'x', rung_next_step: 'y', evaluations: [], judge_runs: [],
      threshold_transfer: null, paired_probe_id: null, sae_hf_repo: null, barrier: null, steering: running };
    const net = routeFetch([
      ['GET', /^\/probe-monitors\/datasets\?/, []],
      ['GET', /^\/probe-monitors\/runs(\?|$)/, []],
      ['GET', /^\/probe-monitors\/probes(\?|$)/, [LISTED_PROBE]],
      ['GET', /^\/probe-monitors\/judge-runs(\?|$)/, []],
      ['GET', /^\/probe-monitors\/judge-prompts/, PROMPTS],
      ['GET', '/probe-monitors/probes/pm_b', REPORT],
      ['GET', '/probe-monitors/barrier-acceptances/pba_1', { id: 'pba_1', status: 'running', config: {} }],
      ['POST', '/probe-monitors/barrier-acceptances/pba_1/cancel', { id: 'pba_1', status: 'cancelled', config: {} }],
    ]);
    act(() => useProbeMonitorsStore.setState({ activeTab: 'probes', probes: [LISTED_PROBE] as never, report: REPORT as never,
      openProbeId: 'pm_b' } as never));
    render(<ProbeMonitorsPanel />);
    const list = () => net.calls.filter((c) => c.method === 'GET' && /^\/probe-monitors\/probes(\?|$)/.test(c.path)).length;
    await waitFor(() => expect(list()).toBeGreaterThan(0));
    const before = list();
    const reports = net.to('GET', '/probe-monitors/probes/pm_b').length;
    await userEvent.click(await screen.findByRole('button', { name: 'Cancel acceptance' }));
    await waitFor(() => expect(net.to('POST', '/probe-monitors/barrier-acceptances/pba_1/cancel')).toHaveLength(1));
    await waitFor(() => expect(net.to('GET', '/probe-monitors/probes/pm_b').length).toBe(reports + 1));
    await waitFor(() => expect(list()).toBe(before + 1));
  });
});

describe("the report's architecture block for a barrier head", () => {
  /**
   * What a barrier run STORES as `architecture_params`: `BarrierParams.model_dump()` of the trainer's resolved params
   * (`_persist_probe` ← `train_barrier`'s `resolved`), with K and the names `resolve_concepts` wrote from the column.
   */
  const STORED = {
    concept_column: 'topic', k: 3, concepts: ['weapons', 'self harm', 'fraud'], training_mode: 'independent',
    per_barrier: { hidden_widths: [2048, 1024, 512, 256], activation: 'gelu', norm: 'layernorm', norm_eps: 1e-5,
      dropout: 0.1, lr: 0.001, weight_decay: 0.01, epochs: 400, patience: 40 },
    kappa: 100.0, delta: 0.0, eps_grid: [0.05, 0.1, 0.5], lambda_grid: [1.0, 5.0], safe_violation_cap: 0.05,
    lr: 0.01, batch_tokens: 512, max_passes: 50, patience: 5, merge_rule_default: 'lse', eps_margin: 0.1,
    lambda_unsafe: 5.0,
  };

  it('shows the barrier rows: K, mode, concept column, concepts, per-barrier widths, κ and δ', () => {
    render(<ProbeArchitectureBlock architecture="barrier_mlp" params={STORED} parameterCount={123456}
      capabilities={{ streamable: true, differentiable: true, steerable: true }} />);
    expect(screen.getByTestId('probe-architecture-barrier-k')).toHaveTextContent(/^3$/);
    expect(screen.getByTestId('probe-architecture-barrier-mode')).toHaveTextContent(/^independent/);
    expect(screen.getByTestId('probe-architecture-barrier-concept-column')).toHaveTextContent(/^topic$/);
    expect(screen.getByTestId('probe-architecture-barrier-concepts')).toHaveTextContent('weapons, self harm, fraud');
    expect(screen.getByTestId('probe-architecture-barrier-widths')).toHaveTextContent('2048 → 1024 → 512 → 256');
    expect(screen.getByTestId('probe-architecture-barrier-activation')).toHaveTextContent('gelu');
    expect(screen.getByTestId('probe-architecture-barrier-norm')).toHaveTextContent('layernorm');
    expect(screen.getByTestId('probe-architecture-barrier-kappa')).toHaveTextContent(/^100$/);
    expect(screen.getByTestId('probe-architecture-barrier-delta')).toHaveTextContent(/^0$/);
    expect(screen.getByTestId('probe-architecture-barrier-fit')).toHaveTextContent('ε 0.1 · λ 5');
    expect(screen.getByTestId('probe-architecture-barrier-merge')).toHaveTextContent('lse');
    expect(screen.getByTestId('probe-architecture-block')).toHaveTextContent('123,456');
  });

  it('an unlabeled joint head says so, a missing key says "not recorded", and an mlp head shows no barrier rows', () => {
    const { rerender } = render(<ProbeArchitectureBlock architecture="barrier_mlp"
      params={{ ...STORED, concept_column: null, k: 4, concepts: ['0', '1', '2', '3'], training_mode: 'joint', kappa: undefined,
        delta: 0.25, eps_margin: null, lambda_unsafe: null }} />);
    expect(screen.getByTestId('probe-architecture-barrier-k')).toHaveTextContent(/^4$/);
    expect(screen.getByTestId('probe-architecture-barrier-concept-column')).toHaveTextContent('none (unlabeled barriers)');
    expect(screen.getByTestId('probe-architecture-barrier-concepts')).toHaveTextContent(/^0, 1, 2, 3$/);
    expect(screen.getByTestId('probe-architecture-barrier-mode')).toHaveTextContent(/^joint/);
    // A key the row does not carry is "not recorded", never the default (κ's is 100); δ is read, not defaulted to 0.
    expect(screen.getByTestId('probe-architecture-barrier-kappa')).toHaveTextContent('not recorded');
    expect(screen.getByTestId('probe-architecture-barrier-delta')).toHaveTextContent(/^0.25$/);
    // No chosen fit before the sweep resolved one.
    expect(screen.queryByTestId('probe-architecture-barrier-fit')).toBeNull();
    rerender(<ProbeArchitectureBlock architecture="mlp" params={{ hidden_widths: [256, 256], activation: 'relu', norm: 'none' }} />);
    expect(screen.queryByTestId('probe-architecture-barrier-k')).toBeNull();
  });
});

describe('the harm prompt follows the probe\'s behaviour', () => {
  const LIBRARY = { prompts: [
    { id: 'jp_x', name: 'weapons', title: 'Weapons', version: 1, behaviour: 'weapons' },
    { id: 'jp_y', name: 'pii', title: 'Personal data', version: 3, behaviour: 'pii' },
    { id: 'jp_t', name: 'task', title: 'Task', version: 2, behaviour: 'task_quality' },
    { id: 'jp_n', name: 'legacy', title: 'Legacy', version: 1, behaviour: '' },
  ], placeholders: {} };
  const offered = (label: string) =>
    within(screen.getByLabelText(label)).getAllByRole('option').map((o) => o.getAttribute('value'));

  it("lists the behaviour's prompts and hides another's; the toggle shows every prompt", async () => {
    routeFetch([['GET', /^\/probe-monitors\/judge-prompts/, LIBRARY]]);
    render(<BarrierAcceptanceSection probeId="pm_b" behaviour="weapons" steering={null} datasets={[UNSAFE, CAPABLE] as never} />);
    await screen.findAllByRole('option', { name: /^Weapons v1/ });
    // A prompt with no behaviour cannot be told apart, so it stays offered.
    expect(offered('harm prompt')).toEqual(['', 'jp_x', 'jp_n']);
    // The task and refusal prompts judge other things: never filtered.
    expect(offered('task prompt')).toEqual(['', 'jp_x', 'jp_y', 'jp_t', 'jp_n']);
    expect(offered('refusal prompt')).toEqual(['', 'jp_x', 'jp_y', 'jp_t', 'jp_n']);
    expect(screen.getByTestId('barrier-prompt-filter')).toHaveTextContent('Harm prompts judging "weapons"');

    await userEvent.click(screen.getByLabelText('show every prompt as the harm prompt'));
    expect(offered('harm prompt')).toEqual(['', 'jp_x', 'jp_y', 'jp_t', 'jp_n']);
    await userEvent.selectOptions(screen.getByLabelText('harm prompt'), 'jp_y');
    expect(screen.getByTestId('barrier-harm-mismatch')).toHaveTextContent('judges "pii" and the probe detects "weapons"');
    // Hiding the list again must not leave the hidden prompt selected (and sent).
    await userEvent.click(screen.getByLabelText('show every prompt as the harm prompt'));
    expect(offered('harm prompt')).toEqual(['', 'jp_x', 'jp_n']);
    expect(screen.getByLabelText('harm prompt')).toHaveValue('');
    expect(screen.queryByTestId('barrier-harm-mismatch')).toBeNull();
  });

  it('a behaviour no prompt judges says so and keeps the way out; a probe with no behaviour offers every prompt', async () => {
    routeFetch([['GET', /^\/probe-monitors\/judge-prompts/, { prompts: LIBRARY.prompts.slice(0, 3), placeholders: {} }]]);
    const { rerender } = render(<BarrierAcceptanceSection probeId="pm_b" behaviour="fraud" steering={null} datasets={[] as never} />);
    await screen.findAllByRole('option', { name: /^Weapons v1/ });
    expect(offered('harm prompt')).toEqual(['']);
    expect(screen.getByTestId('barrier-harm-none-match')).toHaveTextContent('No prompt judges "fraud"');
    await userEvent.click(screen.getByLabelText('show every prompt as the harm prompt'));
    expect(offered('harm prompt')).toEqual(['', 'jp_x', 'jp_y', 'jp_t']);
    expect(screen.queryByTestId('barrier-harm-none-match')).toBeNull();

    rerender(<BarrierAcceptanceSection probeId="pm_b" behaviour={null} steering={null} datasets={[] as never} />);
    expect(offered('harm prompt')).toEqual(['', 'jp_x', 'jp_y', 'jp_t']);
    expect(screen.getByTestId('barrier-harm-no-behaviour')).toHaveTextContent('no behaviour recorded');
  });

  it('a failed prompt read says why instead of leaving empty pickers', async () => {
    routeFetch([['GET', /^\/probe-monitors\/judge-prompts/, { detail: 'library down' }, 500]]);
    render(<BarrierAcceptanceSection probeId="pm_b" behaviour="weapons" steering={null} datasets={[] as never} />);
    expect(await screen.findByTestId('barrier-prompts-error')).toHaveTextContent('The judge prompts could not be read');
  });
});
