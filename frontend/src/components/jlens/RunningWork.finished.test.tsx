/**
 * UI/MCP parity for Part C gap 3 (review, 2026-12-13): `get_task_status` answers a finished J-space task's own
 * `result`; the J-Lens panel's running-work strip reads the same `GET /task-queue/{id}` when a row leaves the
 * active list and shows the kept result.
 *
 * MUTATION CONTROLS (recorded in the review notes):
 *   * drop the `settle(gone)` call             -> "lists a finished task's result" fails
 *   * drop the `status !== 'completed'` check  -> "a failed task is not listed" fails
 */
import { describe, expect, it, vi, beforeEach } from 'vitest';
import { render, screen, waitFor, act } from '@testing-library/react';
import { RunningWork } from './RunningWork';
import { TaskType } from '../../types/taskQueue';

vi.mock('../../api/taskQueue', () => ({ getActiveTasks: vi.fn(), getTaskById: vi.fn() }));
import { getActiveTasks, getTaskById } from '../../api/taskQueue';

const row = (over: Partial<any> = {}) => ({
  id: 'tq_acq', task_id: 'c-acq-1', task_type: TaskType.JLENS_ACQUIRE, entity_id: 'm_llama',
  entity_type: 'model', status: 'running', progress: 50, error_message: null, retry_params: null,
  retry_count: 0, can_retry: false, created_at: null, started_at: null, completed_at: null, updated_at: null,
  entity_info: null, ...over,
});

beforeEach(() => {
  vi.clearAllMocks();
  vi.useFakeTimers({ shouldAdvanceTime: true });
});

async function finishWith(entry: any) {
  vi.mocked(getActiveTasks).mockResolvedValueOnce({ data: [row()] } as any).mockResolvedValue({ data: [] } as any);
  vi.mocked(getTaskById).mockResolvedValue({ data: entry } as any);
  render(<RunningWork modelId="m_llama" />);
  await waitFor(() => expect(screen.getByText('Downloading a published lens')).toBeInTheDocument());
  await act(async () => {
    await vi.advanceTimersByTimeAsync(5100);
  });
}

describe('RunningWork finished results', () => {
  it("lists a finished task's result, read by the row's id", async () => {
    await finishWith(row({ status: 'completed', result: { bytes_identical: true, weight_identity: 'unverified' } }));
    await waitFor(() => expect(screen.getByLabelText('Finished J-space work')).toBeInTheDocument());
    expect(getTaskById).toHaveBeenCalledTimes(1);
    expect(getTaskById).toHaveBeenCalledWith('tq_acq');
    expect(screen.getByText(/"bytes_identical": true/)).toBeInTheDocument();
  });

  it('a failed task is not listed as a finished result', async () => {
    await finishWith(row({ status: 'failed', result: { stale: 1 } }));
    await waitFor(() => expect(getTaskById).toHaveBeenCalledTimes(1));
    expect(screen.queryByLabelText('Finished J-space work')).toBeNull();
  });
});
