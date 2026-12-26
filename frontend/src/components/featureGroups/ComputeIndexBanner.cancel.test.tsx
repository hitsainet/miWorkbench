/**
 * ENH-014 PW3c FR-3c.4 (sweep row A 72): Cancel while feature grouping runs.
 *
 * The route `POST /feature-groups/runs/{run_id}/cancel` and the MCP tool `cancel_feature_grouping` existed; the
 * operator's banner had no way to stop the run. This drives the real banner over the real store and the real
 * `api/featureGroups.ts` function, spying only on `fetch`.
 *
 * NEGATIVE CONTROL (recorded in the PW3c review notes): delete the `await cancelFeatureGrouping(runId);` line in
 * featureGroupsStore.cancelCompute -> "posts one cancel for the running run" fails.
 */

import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import { act, fireEvent, render, screen, waitFor } from '@testing-library/react';

vi.mock('../../config/api', () => ({
  API_BASE_URL: 'http://localhost:8000',
  WS_URL: '',
  WS_PATH: '/ws/socket.io',
}));

import { ComputeIndexBanner } from './ComputeIndexBanner';
import { useFeatureGroupsStore } from '../../stores/featureGroupsStore';

const BASE = 'http://localhost:8000/api/v1';

function json(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), { status, headers: { 'Content-Type': 'application/json' } });
}

function seed(status: Record<string, unknown> | null, computeProgress: { progress: number; stage: string } | null) {
  useFeatureGroupsStore.setState({
    extractionId: 'extr_1',
    status: status as never,
    computeProgress,
    error: null,
    // Socket "connected" so fetchStatus never starts the 3 s poll timer in a test.
    isWebSocketConnected: true,
    pollTimer: null,
  });
}

const COMPUTING = {
  status: 'computing', run_id: 'fgr_run_1', progress: 40, params: null,
  feature_count: null, group_count: null, error_message: null, computed_at: null,
};

describe('ComputeIndexBanner — Cancel a running grouping (A 72)', () => {
  let fetchSpy: ReturnType<typeof vi.spyOn>;

  beforeEach(() => {
    fetchSpy = vi.spyOn(globalThis, 'fetch');
  });
  afterEach(() => {
    fetchSpy.mockRestore();
  });

  it('posts one cancel for the running run, then re-reads the status and drops the button', async () => {
    fetchSpy.mockImplementation(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      if (url.endsWith('/feature-groups/runs/fgr_run_1/cancel') && init?.method === 'POST') {
        return json({ id: 'fgr_run_1', status: 'cancelled', message: 'cancel requested' });
      }
      if (url.endsWith('/extractions/extr_1/feature-groups/status')) {
        return json({ ...COMPUTING, status: 'cancelled', error_message: 'cancelled by operator' });
      }
      return json({ detail: `unexpected ${url}` }, 500);
    });
    seed(COMPUTING, { progress: 40, stage: 'tfidf' });
    render(<ComputeIndexBanner />);

    await act(async () => {
      fireEvent.click(screen.getByRole('button', { name: /^cancel$/i }));
    });

    await waitFor(() => expect(screen.getByText('Cluster index cancelled')).toBeInTheDocument());
    expect(screen.queryByRole('button', { name: /cancel/i })).not.toBeInTheDocument();

    const calls = fetchSpy.mock.calls.map(([u, i]) => [String(u), (i as RequestInit | undefined)?.method ?? 'GET']);
    const cancels = calls.filter(([, m]) => m === 'POST');
    expect(cancels).toEqual([[`${BASE}/feature-groups/runs/fgr_run_1/cancel`, 'POST']]);
    const cancelInit = fetchSpy.mock.calls.find(([u]) => String(u).endsWith('/cancel'))![1] as RequestInit;
    expect(cancelInit.body).toBeUndefined();
    // Everything sent, in order: the one cancel, then the status read that shows the terminal state.
    expect(calls).toEqual([
      [`${BASE}/feature-groups/runs/fgr_run_1/cancel`, 'POST'],
      [`${BASE}/extractions/extr_1/feature-groups/status`, 'GET'],
    ]);
  });

  it('shows the route\'s refusal and keeps the run on screen', async () => {
    fetchSpy.mockResolvedValue(json({ detail: 'already completed; nothing to cancel' }, 409));
    seed(COMPUTING, null);
    render(<ComputeIndexBanner />);
    await act(async () => {
      fireEvent.click(screen.getByRole('button', { name: /^cancel$/i }));
    });
    expect(await screen.findByText('already completed; nothing to cancel')).toBeInTheDocument();
    expect(fetchSpy).toHaveBeenCalledTimes(1);
  });

  it('offers no Cancel on a terminal state or a run without an id', () => {
    fetchSpy.mockResolvedValue(json({}));
    seed({ ...COMPUTING, status: 'completed', feature_count: 10, group_count: 2 }, null);
    const { unmount } = render(<ComputeIndexBanner />);
    expect(screen.queryByRole('button', { name: /cancel/i })).not.toBeInTheDocument();
    unmount();

    seed({ ...COMPUTING, status: 'failed', error_message: 'boom' }, null);
    const second = render(<ComputeIndexBanner />);
    expect(screen.queryByRole('button', { name: /cancel/i })).not.toBeInTheDocument();
    second.unmount();

    // Queued locally (progress set) before the worker created the run row: nothing to name yet.
    seed(null, { progress: 0, stage: 'queued' });
    render(<ComputeIndexBanner />);
    expect(screen.getByText('Building cluster index…')).toBeInTheDocument();
    expect(screen.queryByRole('button', { name: /cancel/i })).not.toBeInTheDocument();
    expect(fetchSpy).not.toHaveBeenCalled();
  });
});
