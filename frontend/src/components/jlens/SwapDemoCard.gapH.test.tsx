/**
 * G-H/G-L (2026-12-21): a swap-demo dispatch whose figures were never kept answers RESULT_EXPIRED; the card says so,
 * with the server's message and the way to measure again, and shows no figure. Control: drop the RESULT_EXPIRED branch
 * of the separated cell -> the "expired" assertion fails.
 */
import { describe, expect, it, vi } from 'vitest';
import { render, screen } from '@testing-library/react';
import { SwapDemoCard } from './SwapDemoCard';
import { GateContext } from './gateState';
import type { JLensSwapDemo } from '../../types/jlens';

vi.mock('../../api/jlens', () => ({
  jlensApi: { listSwapDemos: vi.fn(), saveSwapDemo: vi.fn(), runSwapDemo: vi.fn() },
}));
import { jlensApi } from '../../api/jlens';

const MESSAGE = 'This dispatch finished, but its figures were never kept on the run. Run the demo again.';
const expired: JLensSwapDemo = {
  id: 'd1', name: 'names', model_id: 'm', lens_slug: 'lens', lens_sha256: 'a'.repeat(64), pair_source: {},
  layers: [20], bases: ['unembedding'], positions: 'last', alpha: 1, control_seed: 7, created_at: null,
  runs: [{ id: 'r1', method: {}, gate: null, created_at: null, dispatches: [{
    group: 'g', basis: 'unembedding', direction: 'a_to_b', direction_token: ' A', target_token: ' B', n_trials: 8,
    task_id: 't1', result: { state: 'RESULT_EXPIRED', figures_kept: false, message: MESSAGE,
      next: 'run_jlens_swap_demo' } }] }],
};

describe('SwapDemoCard G-H', () => {
  it('an expired dispatch reads expired, with the message, never pending and never a figure', async () => {
    vi.mocked(jlensApi.listSwapDemos).mockResolvedValue({ demos: [expired], total: 1 });
    render(
      <GateContext.Provider value={{ slug: 'lens', gate: { state: 'go', applies: true } as never, standing: [],
        acknowledge: () => {} }}>
        <SwapDemoCard modelId="m" artifactId="lens" />
      </GateContext.Provider>,
    );
    expect(await screen.findByText('expired')).toBeInTheDocument();
    expect(screen.getByTestId('swap-run-expired-r1')).toHaveTextContent(MESSAGE);
    expect(screen.queryByText('pending')).toBeNull();
    expect(screen.queryByText('RESULT_EXPIRED')).toBeNull();
    expect(screen.queryByText(/%/)).toBeNull();
  });
});
