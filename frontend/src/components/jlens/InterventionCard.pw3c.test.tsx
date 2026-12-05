/**
 * ENH-014 PW3c FR-3c.9 (A 98): Cancel on a running intervention. The real `api/jlens.ts`
 * and `api/models.ts` run against a fetch spy; the test asserts the method, the path, the
 * body and that the click made exactly one request, and that the button goes at the run's
 * terminal state. A cancelled run must not render a verdict (it has no trials).
 */

import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import { act, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { routeFetch } from '../../test/fetchRoutes';
import { InterventionCard } from './InterventionCard';
import { useSystemMonitorStore } from '../../stores/systemMonitorStore';

beforeEach(() => {
  useSystemMonitorStore.setState({ gpuList: { gpu_count: 0, gpus: [] } } as never);
  vi.spyOn(window, 'confirm').mockReturnValue(true);
});
afterEach(() => {
  vi.useRealTimers();
  vi.restoreAllMocks();
});

describe('A 98: Cancel on a running intervention', () => {
  it('shows Cancel only while the run is in flight and sends one bodiless cancel', async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    const f = routeFetch([
      {
        method: 'POST',
        path: '/jlens/token-check',
        body: [{ token: ' Paris', ids: [12], n_tokens: 1, usable: true, detail: 'one token' }],
      },
      { method: 'POST', path: '/jlens/interventions', status: 202, body: { task_id: 't-int', model_id: 'm_1', queue: 'extraction' } },
      {
        method: 'POST',
        path: '/jlens/tasks/t-int/cancel',
        body: { task_id: 't-int', cancelled: true, was_running: true, detail: 'Cancellation requested.' },
      },
      {
        method: 'GET',
        path: '/models/tasks/t-int',
        body: {
          task_id: 't-int',
          state: 'SUCCESS',
          ready: true,
          successful: true,
          failed: false,
          result: { status: 'cancelled', detail: 'stopped before the first trial' },
        },
      },
    ]);
    render(
      <InterventionCard
        modelId="m_1"
        prompt="The capital of France is"
        pinned={[' Paris']}
        layers={[1, 2]}
        artifactId={null}
      />
    );
    fireEvent.click(screen.getByRole('button', { name: /intervene/i }));
    expect(screen.queryByRole('button', { name: /cancel intervention/i })).toBeNull();
    const run = screen.getByRole('button', { name: /run with control/i });
    await waitFor(() => expect(run).not.toBeDisabled());
    fireEvent.click(run);

    const cancel = await screen.findByRole('button', { name: /cancel intervention/i });
    const from = f.requests().length;
    fireEvent.click(cancel);
    await screen.findByText('Cancellation requested.');
    expect(f.requests().slice(from)).toEqual([
      { method: 'POST', path: '/jlens/tasks/t-int/cancel', body: undefined },
    ]);

    await act(async () => {
      await vi.advanceTimersByTimeAsync(4000);
    });
    await waitFor(() => expect(screen.queryByRole('button', { name: /cancel intervention/i })).toBeNull());
    expect(screen.getByRole('alert').textContent).toMatch(/returned without building: cancelled/);
    expect(screen.queryByTestId('intervention-result')).toBeNull();
  });
});
