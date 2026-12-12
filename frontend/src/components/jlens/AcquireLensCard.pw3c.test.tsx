/**
 * ENH-014 PW3c on the published-lens card: validate an uploaded J-space document before
 * import (FR-3c.6, A 91) and Cancel on a running download (FR-3c.9, A 98). The real
 * `api/jlens.ts` and `api/models.ts` run against a fetch spy; each test asserts the method,
 * the path, the exact JSON body and that the click made exactly one request. JLensPanel
 * mounts the card (JLensPanel.test.tsx reaches it through `jlens-acquire`).
 */

import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import { act, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { routeFetch } from '../../test/fetchRoutes';
import { AcquireLensCard } from './AcquireLensCard';
import { useSystemMonitorStore } from '../../stores/systemMonitorStore';

const PREVIEW = {
  repo_id: 'org/lenses',
  revision: 'abc123def4567890',
  candidates: [
    {
      path: 'tiny/jlens.pt',
      size_bytes: 265_429_252,
      has_config: true,
      has_convergence: true,
      fits_envelope: true,
      envelope_detail: 'within a full fit',
    },
  ],
};

function mount() {
  render(<AcquireLensCard modelId="m_1" modelRepoId="org/tiny-lm" weightsPresent hasArtifact={false} />);
  fireEvent.click(screen.getByRole('button', { name: /Browse/ }));
}

function upload(text: string, name = 'watchlist.json') {
  const file = new File([text], name, { type: 'application/json' });
  fireEvent.change(screen.getByLabelText(/document file/i), { target: { files: [file] } });
}

beforeEach(() => {
  useSystemMonitorStore.setState({ gpuList: { gpu_count: 0, gpus: [] } } as never);
  vi.spyOn(window, 'confirm').mockReturnValue(true);
});
afterEach(() => {
  vi.useRealTimers();
  vi.restoreAllMocks();
});

const WATCHLIST = {
  kind: 'mistudio.jlens-watchlist/v1',
  name: 'capitals',
  concepts: [' Paris'],
};

describe('A 91: validate a J-space document before import', () => {
  it('posts the uploaded document itself, once, and names the kind this build read', async () => {
    const f = routeFetch([
      { method: 'POST', path: '/jlens/documents/validate', body: { kind: WATCHLIST.kind, document: WATCHLIST } },
    ]);
    mount();
    upload(JSON.stringify(WATCHLIST));
    fireEvent.click(screen.getByRole('button', { name: /validate document/i }));

    const verdict = await screen.findByTestId('jlens-document-verdict');
    expect(verdict.textContent).toBe(`Readable by this build as ${WATCHLIST.kind}. Nothing was stored.`);
    expect(f.requests()).toEqual([{ method: 'POST', path: '/jlens/documents/validate', body: WATCHLIST }]);
  });

  it("shows the route's refusal of an unknown kind", async () => {
    routeFetch([
      {
        method: 'POST',
        path: '/jlens/documents/validate',
        status: 422,
        body: { detail: "unknown kind 'mistudio.jlens-watchlist/v2'" },
      },
    ]);
    mount();
    upload(JSON.stringify({ ...WATCHLIST, kind: 'mistudio.jlens-watchlist/v2' }));
    fireEvent.click(screen.getByRole('button', { name: /validate document/i }));
    expect((await screen.findByTestId('jlens-document-verdict')).textContent).toBe(
      "Not readable by this build: unknown kind 'mistudio.jlens-watchlist/v2'"
    );
  });

  it('refuses a file that is not a JSON object without a request', async () => {
    const f = routeFetch([]);
    mount();
    upload('[1, 2, 3]', 'list.json');
    fireEvent.click(screen.getByRole('button', { name: /validate document/i }));
    expect((await screen.findByTestId('jlens-document-verdict')).textContent).toBe('list.json is not a JSON object.');
    upload('not json', 'notes.json');
    fireEvent.click(screen.getByRole('button', { name: /validate document/i }));
    await waitFor(() =>
      expect(screen.getByTestId('jlens-document-verdict').textContent).toBe('notes.json is not JSON.')
    );
    expect(f.writes()).toEqual([]);
  });
});

describe('A 98: Cancel on a running download', () => {
  it('shows Cancel only while the download runs, sends one bodiless cancel, and drops it at the terminal state', async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    const f = routeFetch([
      { method: 'POST', path: '/jlens/acquire/preview', body: PREVIEW },
      { method: 'POST', path: '/jlens/acquire', status: 202, body: { task_id: 't-acq', model_id: 'm_1', queue: 'extraction' } },
      {
        method: 'POST',
        path: '/jlens/tasks/t-acq/cancel',
        body: { task_id: 't-acq', cancelled: true, was_running: false, detail: 'Task had not started; it will not run.' },
      },
      {
        method: 'GET',
        path: '/models/tasks/t-acq',
        body: { task_id: 't-acq', state: 'REVOKED', ready: true, successful: false, failed: true, error: 'revoked' },
      },
    ]);
    mount();
    fireEvent.click(screen.getByRole('button', { name: /Look inside/ }));
    await screen.findByText(/1 candidate/);
    fireEvent.click(screen.getAllByRole('radio')[0]);
    expect(screen.queryByRole('button', { name: /cancel download/i })).toBeNull();
    fireEvent.click(screen.getByTestId('jlens-acquire-run'));

    const cancel = await screen.findByRole('button', { name: /cancel download/i });
    const from = f.requests().length;
    fireEvent.click(cancel);
    await screen.findByText('Task had not started; it will not run.');
    expect(f.requests().slice(from)).toEqual([
      { method: 'POST', path: '/jlens/tasks/t-acq/cancel', body: undefined },
    ]);

    await act(async () => {
      await vi.advanceTimersByTimeAsync(5000);
    });
    await waitFor(() => expect(screen.queryByRole('button', { name: /cancel download/i })).toBeNull());
  });
});
