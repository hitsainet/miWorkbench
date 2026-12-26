/**
 * Cancel on a queued/running J-Space row (2026-12-13): a queued readout sat for hours with no control.
 * MUTATION CONTROL: make the button's onClick a no-op -> "calls the J-lens cancel route" fails.
 */
import { describe, expect, it, vi, beforeEach } from 'vitest';
import { fireEvent, render, screen, waitFor } from '@testing-library/react';

const mockStore = {
  activeTasks: [] as any[],
  activeLoading: false,
  activeError: null as string | null,
  fetchActiveTasks: vi.fn(),
};
vi.mock('../../stores/taskQueueStore', () => ({ useTaskQueueStore: () => mockStore }));
const cancelTask = vi.fn();
vi.mock('../../api/jlens', () => ({ jlensApi: { cancelTask: (id: string) => cancelTask(id) } }));

import { ActiveOperationsSection } from './ActiveOperationsSection';

function row(o: Record<string, any>) {
  return {
    id: 'tq_2d91b78335b9', task_id: '9b6fb60b', task_type: 'jlens_readout', entity_id: 'm_1',
    entity_type: 'model', status: 'queued', progress: null, error_message: null, retry_params: null,
    retry_count: 0, can_retry: false, created_at: new Date().toISOString(), started_at: null,
    completed_at: null, updated_at: null, entity_info: null, ...o,
  };
}

describe('Active Operations cancel', () => {
  beforeEach(() => { cancelTask.mockReset().mockResolvedValue({ cancelled: true }); mockStore.fetchActiveTasks.mockReset(); });

  it('calls the J-lens cancel route with the Celery id, once, then refreshes', async () => {
    mockStore.activeTasks = [row({})];
    render(<ActiveOperationsSection />);
    fireEvent.click(screen.getByTestId('active-op-cancel-tq_2d91b78335b9'));
    await waitFor(() => expect(cancelTask).toHaveBeenCalledTimes(1));
    expect(cancelTask).toHaveBeenCalledWith('9b6fb60b');
    await waitFor(() => expect(mockStore.fetchActiveTasks.mock.calls.length).toBeGreaterThan(1));
  });

  it('offers no cancel on a row that is not J-space', () => {
    mockStore.activeTasks = [row({ task_type: 'training', id: 'tq_t' })];
    render(<ActiveOperationsSection />);
    expect(screen.queryByTestId('active-op-cancel-tq_t')).toBeNull();
  });
});

describe('Active Operations wait reason', () => {
  // MUTATION CONTROL: drop the waiting_for_gpu line from the row -> this fails.
  it('shows why a queued job is not starting', () => {
    mockStore.activeTasks = [row({ entity_info: { name: 'band report', waiting_for_gpu: {
      stage: 'waiting_for_gpu', reason: 'waiting for GPU 0 (RTX 3090): it is leased by jlens_band_report:a1:b1',
      until: '2026-12-13T18:20:12Z' } } })];
    render(<ActiveOperationsSection />);
    expect(screen.getByTestId('active-op-waiting').textContent).toContain(
      'Waiting for a GPU: waiting for GPU 0 (RTX 3090): it is leased by jlens_band_report:a1:b1 (until');
  });
});
