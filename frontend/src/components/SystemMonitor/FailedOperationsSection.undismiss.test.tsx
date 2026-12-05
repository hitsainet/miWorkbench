/**
 * B 121 (ENH014-PD1-B121, train W-ENH014b): a dismissed failure can be listed again from the System Monitor, the UI
 * half of `manage_failed_tasks(action="undismiss")`. The real section and the real store; only the network
 * (`api/taskQueue`) is mocked.
 *
 * Controls (record `0xcc/reviews/train_w-enh014b_2026-11-30.md`): the Undo bar's render removed → the offer test red;
 * the store's `undismissFailedTask` call sending the dismissal again (or another id) → the payload test red; the
 * `lastDismissed` set on success removed → the offer test red; the empty state's `{undoBar}` removed → the last-row
 * test red.
 */
import { describe, it, expect, vi, beforeEach } from 'vitest';
import { render, screen, fireEvent, waitFor } from '@testing-library/react';

const getFailedTasks = vi.fn();
const dismissFailedTask = vi.fn();
const undismissFailedTask = vi.fn();
vi.mock('../../api/taskQueue', () => ({
  getFailedTasks: (...a: unknown[]) => getFailedTasks(...a),
  dismissFailedTask: (...a: unknown[]) => dismissFailedTask(...a),
  undismissFailedTask: (...a: unknown[]) => undismissFailedTask(...a),
  dismissAllFailedTasks: vi.fn(),
  deleteTask: vi.fn(),
  retryTask: vi.fn(),
  getActiveTasks: vi.fn(),
  getTasks: vi.fn(),
}));

import { FailedOperationsSection } from './FailedOperationsSection';
import { useTaskQueueStore } from '../../stores/taskQueueStore';

function failure(id: string, name: string) {
  return {
    id, task_id: id, task_type: 'training', entity_id: `ent_${id}`, entity_type: 'training', status: 'failed',
    progress: 0, can_retry: false, retry_count: 0, error_message: 'boom', entity_info: { name },
    completed_at: '2026-11-29T09:00:00Z',
  };
}

async function dismiss(title = /Clear from this list/) {
  fireEvent.click(screen.getAllByTitle(title)[0]);
  fireEvent.click(screen.getByText('Confirm?'));
}

beforeEach(() => {
  vi.clearAllMocks();
  useTaskQueueStore.setState({ failedTasks: [], failedError: null, failedLoading: false, lastDismissed: null });
  dismissFailedTask.mockResolvedValue(undefined);
  undismissFailedTask.mockResolvedValue(undefined);
});

describe('FailedOperationsSection undismiss (B 121)', () => {
  it('offers Undo after a dismissal, naming the failure, and not before', async () => {
    const rows = [failure('t_a', 'run alpha'), failure('t_b', 'run beta')];
    getFailedTasks.mockResolvedValue({ data: rows });
    render(<FailedOperationsSection />);
    await screen.findByText('run alpha');
    expect(screen.queryByTestId('failed-ops-undo')).toBeNull();
    await dismiss();
    expect(await screen.findByTestId('failed-ops-undo')).toHaveTextContent('Dismissed run alpha.');
  });

  it('Undo sends ONE restore of exactly the dismissed failure, then re-reads the server list', async () => {
    const rows = [failure('t_a', 'run alpha'), failure('t_b', 'run beta')];
    getFailedTasks.mockResolvedValue({ data: rows });
    render(<FailedOperationsSection />);
    await screen.findByText('run alpha');
    await dismiss();
    await waitFor(() => expect(dismissFailedTask).toHaveBeenCalledWith('training', 't_a'));
    const reads = getFailedTasks.mock.calls.length;
    fireEvent.click(await screen.findByTestId('failed-ops-undo-button'));
    await waitFor(() => expect(undismissFailedTask).toHaveBeenCalledTimes(1));
    expect(undismissFailedTask).toHaveBeenCalledWith('training', 't_a');
    await waitFor(() => expect(getFailedTasks.mock.calls.length).toBeGreaterThan(reads));
    await waitFor(() => expect(screen.queryByTestId('failed-ops-undo')).toBeNull());
    expect(await screen.findByText('run alpha')).toBeInTheDocument();
  });

  it('dismissing the LAST failure still offers Undo in the empty state', async () => {
    getFailedTasks.mockResolvedValue({ data: [failure('t_a', 'run alpha')] });
    render(<FailedOperationsSection />);
    await screen.findByText('run alpha');
    await dismiss();
    expect(await screen.findByText('No failed operations')).toBeInTheDocument();
    expect(screen.getByTestId('failed-ops-undo-button')).toBeInTheDocument();
  });

  it('a refused restore keeps the Undo and says why', async () => {
    getFailedTasks.mockResolvedValue({ data: [failure('t_a', 'run alpha'), failure('t_b', 'run beta')] });
    undismissFailedTask.mockRejectedValue(new Error('server said no'));
    render(<FailedOperationsSection />);
    await screen.findByText('run alpha');
    await dismiss();
    fireEvent.click(await screen.findByTestId('failed-ops-undo-button'));
    expect(await screen.findByText('server said no')).toBeInTheDocument();
    expect(screen.getByTestId('failed-ops-undo')).toBeInTheDocument();
  });

  it('a failed dismissal offers no Undo', async () => {
    getFailedTasks.mockResolvedValue({ data: [failure('t_a', 'run alpha')] });
    dismissFailedTask.mockRejectedValue(new Error('nope'));
    render(<FailedOperationsSection />);
    await screen.findByText('run alpha');
    await dismiss();
    expect(await screen.findByText('nope')).toBeInTheDocument();
    expect(screen.queryByTestId('failed-ops-undo')).toBeNull();
  });
});
