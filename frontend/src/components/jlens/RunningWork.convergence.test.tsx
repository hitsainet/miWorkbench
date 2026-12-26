/**
 * A running fit's convergence survives a reload (2026-12-15): with no live heartbeat in `entity_info`, the counts and
 * "delta vs threshold · converges ~N (est.)" come from the task row's own `progress_detail`.
 *
 * NEGATIVE CONTROLS (run 2026-12-15): make `fitDetail` ignore `row.progress_detail` -> the reload tests fail; drop the
 * `fit-convergence` span from RunningWork -> "shows delta vs threshold" fails.
 */
import { describe, expect, it, vi, beforeEach } from 'vitest';
import { render, screen, waitFor } from '@testing-library/react';
import { RunningWork, counts } from './RunningWork';
import { describeFitConvergence, fitDetail } from './fitConvergence';
import { TaskType } from '../../types/taskQueue';

vi.mock('../../api/taskQueue', () => ({ getActiveTasks: vi.fn(), getTaskById: vi.fn() }));
import { getActiveTasks } from '../../api/taskQueue';

const DETAIL = {
  kind: 'jlens_fit', prompts_seen: 461, total_prompts: 500, last_delta: 0.0026, convergence_delta: 0.002,
  delta_ratio: 1.3, stop_rule: 'window_mean', stop_window: 10, converged: false, split_half_delta: 0.03,
  prompts_skipped: 0, projected_converged_at_prompt: 600,
};

const row = (over: Partial<any> = {}) => ({
  id: 'tq_1', task_id: 't1', task_type: TaskType.JLENS_FIT, entity_id: 'm_gemma', entity_type: 'model',
  status: 'running', progress: 92.2, error_message: null, retry_params: null, retry_count: 0, can_retry: false,
  created_at: null, started_at: null, completed_at: null, updated_at: null, entity_info: null, ...over,
});

beforeEach(() => vi.clearAllMocks());

describe('fit convergence from the task row', () => {
  it('counts fall back to the row reading when there is no live heartbeat', () => {
    expect(counts(row({ progress_detail: DETAIL }))).toBe('92.2% · 461/500');
  });

  it('prefers the live reading over the row', () => {
    const live = { ...DETAIL, prompts_seen: 470 };
    expect(fitDetail(row({ progress_detail: DETAIL, entity_info: { name: 'g', progress_detail: live } }))).toBe(live);
  });

  it('ignores a reading that is not a fit', () => {
    expect(fitDetail(row({ entity_info: { name: 'g', progress_detail: { kind: 'probe_evaluation' } } }))).toBeNull();
  });

  it('describes delta vs threshold and labels the projection an estimate', () => {
    expect(describeFitConvergence(DETAIL)).toBe('delta 2.60e-3 / 2.0e-3 (1.30×) · converges ~600 (est.)');
    expect(describeFitConvergence({ ...DETAIL, converged: true })).toBe('delta 2.60e-3 / 2.0e-3 (1.30×) · converged');
    expect(describeFitConvergence({ ...DETAIL, last_delta: null })).toBeNull();
  });

  it('shows delta vs threshold after a reload', async () => {
    vi.mocked(getActiveTasks).mockResolvedValue({ data: [row({ progress_detail: DETAIL })] } as any);
    render(<RunningWork modelId="m_gemma" />);
    await waitFor(() => expect(screen.getByTestId('fit-convergence')).toHaveTextContent('converges ~600 (est.)'));
    expect(screen.getByText('92.2% · 461/500')).toBeInTheDocument();
  });
});
