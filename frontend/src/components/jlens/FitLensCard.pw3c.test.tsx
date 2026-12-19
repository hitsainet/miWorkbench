/**
 * ENH-014 PW3c FR-3c.9 on the fit card: "Build template lens" (A 99) and Cancel on a
 * running fit (A 98). The real `api/jlens.ts` and `api/models.ts` run against a fetch
 * spy; each test asserts the method, the path, the exact JSON body and that the click
 * made exactly one request. The card is mounted by JLensPanel (FitLensCard.test.tsx
 * asserts that).
 */

import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import { act, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { routeFetch } from '../../test/fetchRoutes';
import { FitLensCard, MIN_FIT_PROMPTS } from './FitLensCard';
import { useSystemMonitorStore } from '../../stores/systemMonitorStore';

beforeEach(() => {
  useSystemMonitorStore.setState({ gpuList: { gpu_count: 0, gpus: [] } } as never);
  vi.spyOn(window, 'confirm').mockReturnValue(true);
});
afterEach(() => {
  vi.useRealTimers();
  vi.restoreAllMocks();
});

const BASELINE = Array.from({ length: 8 }, (_, i) => `Baseline context ${i}`);

describe('A 99: Build template lens', () => {
  it('posts the phrases, contexts, baseline and layers as typed', async () => {
    const f = routeFetch([
      { method: 'POST', path: '/jlens/template-lens', status: 202, body: { task_id: 't-tpl', model_id: 'm_1', status: 'queued' } },
    ]);
    render(<FitLensCard modelId="m_1" onFitted={vi.fn()} />);
    fireEvent.click(screen.getByRole('button', { name: /build template lens…/i }));
    fireEvent.change(screen.getByLabelText(/^Phrases/), {
      target: { value: 'New York :: I flew into || The Yankees play in\n\nice cream :: For dessert we had' },
    });
    fireEvent.change(screen.getByLabelText(/^Baseline contexts/), { target: { value: BASELINE.join('\n') } });
    fireEvent.change(screen.getByLabelText(/^Template layers/), { target: { value: '2, 3' } });
    fireEvent.change(screen.getByLabelText(/^Filter words/), { target: { value: 'the, a' } });

    fireEvent.click(screen.getByRole('button', { name: /^build template lens$/i }));
    await screen.findByRole('button', { name: /cancel template-lens build/i });
    expect(f.requests()).toEqual([
      {
        method: 'POST',
        path: '/jlens/template-lens',
        body: {
          model_id: 'm_1',
          vocabulary: {
            'New York': ['I flew into', 'The Yankees play in'],
            'ice cream': ['For dessert we had'],
          },
          baseline_contexts: BASELINE,
          layers: [2, 3],
          ridge: 0.1,
          filter_words: ['the', 'a'],
          gpu: 'auto',
        },
      },
    ]);
  });

  it('refuses a baseline below eight contexts without a request', () => {
    const f = routeFetch([]);
    render(<FitLensCard modelId="m_1" onFitted={vi.fn()} />);
    fireEvent.click(screen.getByRole('button', { name: /build template lens…/i }));
    fireEvent.change(screen.getByLabelText(/^Phrases/), { target: { value: 'New York :: I flew into' } });
    fireEvent.change(screen.getByLabelText(/^Baseline contexts/), { target: { value: BASELINE.slice(0, 7).join('\n') } });
    fireEvent.change(screen.getByLabelText(/^Template layers/), { target: { value: '2' } });
    const build = screen.getByRole('button', { name: /^build template lens$/i });
    expect(build).toBeDisabled();
    fireEvent.click(build);
    expect(f.writes()).toEqual([]);
    expect(screen.getByText(/needs 8 to 512 contexts; it has 7/)).toBeTruthy();
  });
});

describe('A 98: Cancel on a running fit', () => {
  it('shows Cancel only while the fit runs, sends one bodiless cancel, and never calls a cancelled fit "Fitted"', async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    const onFitted = vi.fn();
    const f = routeFetch([
      { method: 'POST', path: '/jlens/fit', status: 202, body: { task_id: 't-fit', model_id: 'm_1', queue: 'extraction' } },
      {
        method: 'POST',
        path: '/jlens/tasks/t-fit/cancel',
        body: { task_id: 't-fit', cancelled: true, was_running: true, detail: 'Cancellation requested. A running fit stops at its next prompt boundary.' },
      },
      {
        method: 'GET',
        path: '/models/tasks/t-fit',
        body: {
          task_id: 't-fit',
          state: 'SUCCESS',
          ready: true,
          successful: true,
          failed: false,
          result: { status: 'cancelled', model_id: 'm_1', detail: 'cancelled after 12 of 100 prompts' },
        },
      },
    ]);
    render(<FitLensCard modelId="m_1" onFitted={onFitted} />);
    fireEvent.click(screen.getByRole('button', { name: /fit a lens/i }));
    expect(screen.queryByRole('button', { name: /cancel fit/i })).toBeNull();

    fireEvent.change(screen.getByLabelText(/one prompt per line/i), {
      target: { value: Array.from({ length: MIN_FIT_PROMPTS }, (_, i) => `prompt ${i}`).join('\n') },
    });
    fireEvent.change(screen.getByLabelText(/corpus name/i), { target: { value: 'corpus-100' } });
    fireEvent.change(screen.getByLabelText(/^probe prompt/i), { target: { value: 'The capital of France is' } });
    fireEvent.change(screen.getByLabelText(/expected intermediate/i), { target: { value: ' Paris' } });
    fireEvent.click(screen.getByRole('button', { name: /^fit$/i }));

    const cancel = await screen.findByRole('button', { name: /cancel fit/i });
    const from = f.requests().length;
    fireEvent.click(cancel);
    await screen.findByText(/Cancellation requested/);
    expect(f.requests().slice(from)).toEqual([
      { method: 'POST', path: '/jlens/tasks/t-fit/cancel', body: undefined },
    ]);

    // The poll sees the terminal state: the button goes, and the cancelled
    // return is reported as what it is.
    await act(async () => {
      await vi.advanceTimersByTimeAsync(5000);
    });
    await waitFor(() => expect(screen.queryByRole('button', { name: /cancel fit/i })).toBeNull());
    expect(screen.getByRole('alert').textContent).toMatch(/returned without building: cancelled/);
    expect(screen.queryByText(/^Fitted\./)).toBeNull();
    expect(onFitted).not.toHaveBeenCalled();
  });
});
