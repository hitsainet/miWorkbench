/**
 * 054 FTASKS 6.x. MUTATION CONTROLS:
 *   * drop the control-seed clause of runBlockedReason -> "no control seed" fails
 *   * drop the gate clause                              -> "gate blocks" fails
 *   * drop control_seed from the save payload           -> "save sends the recipe" fails
 */
import { describe, expect, it, vi, beforeEach } from 'vitest';
import { render, screen, fireEvent, waitFor } from '@testing-library/react';
import { SwapDemoCard } from './SwapDemoCard';
import { GateContext } from './gateState';
import type { JLensSwapDemo } from '../../types/jlens';

vi.mock('../../api/jlens', () => ({
  jlensApi: { listSwapDemos: vi.fn(), saveSwapDemo: vi.fn(), runSwapDemo: vi.fn() },
}));
import { jlensApi } from '../../api/jlens';

const demo = (over: Partial<JLensSwapDemo> = {}): JLensSwapDemo => ({
  id: 'd1', name: 'names', model_id: 'm', lens_slug: 'lens', lens_sha256: 'a'.repeat(64), pair_source: {},
  layers: [20], bases: ['unembedding'], positions: 'last', alpha: 1, control_seed: 7, created_at: null,
  runs: [{ id: 'r1', method: {}, gate: null, created_at: null, dispatches: [{
    group: 'g', basis: 'unembedding', direction: 'a_to_b', direction_token: ' A', target_token: ' B', n_trials: 8,
    task_id: 't1', result: { state: 'SUCCESS', n_trials: 8, separated_from_control: true,
      intervened_top1: { hits: 7, n: 8, rate: 0.875, ci95_low: 0.53, ci95_high: 0.98 },
      control_top1: { hits: 0, n: 8, rate: 0, ci95_low: 0, ci95_high: 0.32 } } }] }],
  ...over,
});

const gate = (state: string) => ({
  slug: 'lens', gate: { state, applies: true } as never, standing: [], acknowledge: () => {},
});

beforeEach(() => vi.clearAllMocks());

describe('SwapDemoCard', () => {
  it('test_cannot_run_without_control_or_gate_state: no control seed', async () => {
    vi.mocked(jlensApi.listSwapDemos).mockResolvedValue({ demos: [demo({ control_seed: null })], total: 1 });
    render(<SwapDemoCard modelId="m" artifactId="lens" />);
    const btn = await screen.findByRole('button', { name: /^run$/i });
    expect(btn).toBeDisabled();
    expect(screen.getByText(/no control seed/i)).toBeInTheDocument();
  });

  it('test_cannot_run_without_control_or_gate_state: gate blocks', async () => {
    vi.mocked(jlensApi.listSwapDemos).mockResolvedValue({ demos: [demo()], total: 1 });
    render(
      <GateContext.Provider value={gate('no_go')}>
        <SwapDemoCard modelId="m" artifactId="lens" />
      </GateContext.Provider>,
    );
    expect(await screen.findByRole('button', { name: /^run$/i })).toBeDisabled();
    expect(screen.getByText(/gate blocks/i)).toBeInTheDocument();
  });

  it('runs with a seed and an open gate, and shows both rates with n and separation', async () => {
    vi.mocked(jlensApi.listSwapDemos).mockResolvedValue({ demos: [demo()], total: 1 });
    vi.mocked(jlensApi.runSwapDemo).mockResolvedValue({ run_id: 'r2', interventions: 4 });
    render(
      <GateContext.Provider value={gate('go')}>
        <SwapDemoCard modelId="m" artifactId="lens" />
      </GateContext.Provider>,
    );
    const btn = await screen.findByRole('button', { name: /^run$/i });
    expect(btn).toBeEnabled();
    expect(screen.getByText(/88% \[53–98\] \(7\/8\)/)).toBeInTheDocument();
    expect(screen.getByText(/0% \[0–32\] \(0\/8\)/)).toBeInTheDocument();
    expect(screen.getByText('yes')).toBeInTheDocument();
    fireEvent.click(btn);
    await waitFor(() => expect(jlensApi.runSwapDemo).toHaveBeenCalledTimes(1));
    expect(vi.mocked(jlensApi.runSwapDemo).mock.calls[0][0]).toBe('d1');
  });

  it('save sends the recipe with its control seed, and needs one', async () => {
    vi.mocked(jlensApi.listSwapDemos).mockResolvedValue({ demos: [], total: 0 });
    vi.mocked(jlensApi.saveSwapDemo).mockResolvedValue(demo());
    render(<SwapDemoCard modelId="m" artifactId="lens" />);
    fireEvent.change(screen.getByLabelText('Demo name'), { target: { value: 'n' } });
    fireEvent.change(screen.getByLabelText('Pairs'), { target: { value: '{"pair_id":"p","group":"g"}' } });
    const save = screen.getByRole('button', { name: /save demo/i });
    expect(save).toBeDisabled();
    fireEvent.change(screen.getByLabelText('Control seed'), { target: { value: '11' } });
    fireEvent.change(screen.getByLabelText('Band layers'), { target: { value: '20, 21' } });
    fireEvent.click(save);
    await waitFor(() => expect(jlensApi.saveSwapDemo).toHaveBeenCalledTimes(1));
    const body = vi.mocked(jlensApi.saveSwapDemo).mock.calls[0][0];
    expect(body.control_seed).toBe(11);
    expect(body.layers).toEqual([20, 21]);
    expect(body.artifact_id).toBe('lens');
    expect(body.pair_source).toEqual({ kind: 'inline', rows: [{ pair_id: 'p', group: 'g' }] });
  });

  it('a miDataworks version and split are sent as a midataworks pair source', async () => {
    vi.mocked(jlensApi.listSwapDemos).mockResolvedValue({ demos: [], total: 0 });
    vi.mocked(jlensApi.saveSwapDemo).mockResolvedValue(demo());
    render(<SwapDemoCard modelId="m" artifactId="lens" />);
    fireEvent.change(screen.getByLabelText('Demo name'), { target: { value: 'n' } });
    fireEvent.change(screen.getByLabelText('Control seed'), { target: { value: '11' } });
    fireEvent.change(screen.getByLabelText('Pairs miDataworks version'), { target: { value: ' dv_pairs_1 ' } });
    fireEvent.change(screen.getByLabelText('Pairs split'), { target: { value: 'test' } });
    fireEvent.click(screen.getByRole('button', { name: /save demo/i }));
    await waitFor(() => expect(jlensApi.saveSwapDemo).toHaveBeenCalledTimes(1));
    expect(vi.mocked(jlensApi.saveSwapDemo).mock.calls[0][0].pair_source)
      .toEqual({ kind: 'midataworks', version_id: 'dv_pairs_1', split: 'test' });
  });

  it('G-C: the multi-token acknowledgement travels on save and run, and a split answer is named', async () => {
    vi.mocked(jlensApi.listSwapDemos).mockResolvedValue({ demos: [demo()], total: 1 });
    vi.mocked(jlensApi.saveSwapDemo).mockResolvedValue(
      demo({ token_check: 'checked', multi_token_answers: [{ answer: ' Juniper', n_tokens: 2, ids: [1, 2] }] }));
    vi.mocked(jlensApi.runSwapDemo).mockResolvedValue({ run_id: 'r2', interventions: 4 });
    render(
      <GateContext.Provider value={gate('go')}>
        <SwapDemoCard modelId="m" artifactId="lens" />
      </GateContext.Provider>,
    );
    fireEvent.change(screen.getByLabelText('Demo name'), { target: { value: 'n' } });
    fireEvent.change(screen.getByLabelText('Control seed'), { target: { value: '1' } });
    fireEvent.change(screen.getByLabelText('Pairs'), { target: { value: '{"pair_id":"p"}' } });
    fireEvent.click(screen.getByRole('button', { name: /save demo/i }));
    await waitFor(() => expect(jlensApi.saveSwapDemo).toHaveBeenCalledTimes(1));
    expect(vi.mocked(jlensApi.saveSwapDemo).mock.calls[0][0].acknowledge_multi_token).toBeUndefined();
    expect(await screen.findByText(/' Juniper' = 2/)).toBeInTheDocument();
    fireEvent.click(screen.getByTestId('swap-demo-ack-multi-token'));
    fireEvent.click(screen.getByRole('button', { name: /save demo/i }));
    await waitFor(() => expect(jlensApi.saveSwapDemo).toHaveBeenCalledTimes(2));
    expect(vi.mocked(jlensApi.saveSwapDemo).mock.calls[1][0].acknowledge_multi_token).toBe(true);
    fireEvent.click(await screen.findByRole('button', { name: /^run$/i }));
    await waitFor(() => expect(jlensApi.runSwapDemo).toHaveBeenCalledTimes(1));
    expect(vi.mocked(jlensApi.runSwapDemo).mock.calls[0]).toEqual(['d1', 'auto', true]);
  });
});
