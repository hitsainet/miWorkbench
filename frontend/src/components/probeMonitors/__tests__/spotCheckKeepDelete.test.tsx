/**
 * ENH-014 PW3a FR-3a.13 (sweep B 74, 76): Keep (pin) and Delete on a spot-check's report, through the section that
 * mounts it and the real API client: exactly ONE request each, its method, path and body (FR-3.0.6). A running check
 * offers no Delete, and the server's 409 `running` is shown when it refuses.
 *
 * Controls (PW3a record): the Keep button's onClick emptied; the Delete button's onClick emptied: each red here.
 */
import { describe, it, expect, beforeEach, vi } from 'vitest';
import { render, screen, fireEvent, waitFor } from '@testing-library/react';
import { installFetchRecorder } from '../../../test/fetchRecorder';
import { SpotCheckSection } from '../SpotCheckSection';

const PROMPTS = [{ id: 'jp_1', key: 'pii/v1', title: 'PII', archived: false }];
const check = (id: string, status: string, pinned = false) => ({
  id, behaviour: 'pii', prompt_id: 'jp_1', prompt_key: 'pii/v1', endpoint: 'http://j/v1', model: 'judge', status,
  progress: 1, error_message: null, partial: false, parse_failures: 0, metrics: null, pinned,
  excerpts_expire_at: null, created_at: null, sample_spec: {},
});

function world(checks: unknown[], deleteStatus = 204) {
  return installFetchRecorder([
    { method: 'GET', path: '/probe-monitors/spot-checks/availability', body: { available: true, reason: null, url: null } },
    { method: 'GET', path: '/probe-monitors/spot-checks', body: { spot_checks: checks } },
    { method: 'POST', path: '/probe-monitors/spot-checks/psc_done/pin', body: check('psc_done', 'completed', true) },
    { method: 'DELETE', path: '/probe-monitors/spot-checks/psc_done', status: deleteStatus,
      body: deleteStatus === 409 ? { detail: { code: 'running', message: 'cancel the spot-check before deleting it' } } : undefined },
  ]);
}

async function open(id: string) {
  fireEvent.click(await screen.findByRole('button', { name: id }));
}

describe('spot-check Keep and Delete', () => {
  beforeEach(() => vi.spyOn(window, 'confirm').mockReturnValue(true));

  it('Keep posts one pin with pinned true', async () => {
    const net = world([check('psc_done', 'completed')]);
    render(<SpotCheckSection behaviourKey="pii" prompts={PROMPTS} />);
    await open('psc_done');
    fireEvent.click(screen.getByRole('button', { name: /^keep excerpts$/i }));
    await waitFor(() => expect(net.to('POST', /\/pin$/)).toHaveLength(1));
    expect(net.to('POST', /\/pin$/)[0]).toEqual({
      method: 'POST', path: '/probe-monitors/spot-checks/psc_done/pin', query: '', body: { pinned: true },
    });
  });

  it('a pinned check offers to stop keeping, and sends pinned false', async () => {
    const net = world([check('psc_done', 'completed', true)]);
    render(<SpotCheckSection behaviourKey="pii" prompts={PROMPTS} />);
    await open('psc_done');
    fireEvent.click(screen.getByRole('button', { name: /stop keeping excerpts/i }));
    await waitFor(() => expect(net.to('POST', /\/pin$/)).toHaveLength(1));
    expect(net.to('POST', /\/pin$/)[0].body).toEqual({ pinned: false });
  });

  it('Delete sends one DELETE after a confirmation naming the recorded text, and closes the report', async () => {
    const net = world([check('psc_done', 'completed')]);
    render(<SpotCheckSection behaviourKey="pii" prompts={PROMPTS} />);
    await open('psc_done');
    fireEvent.click(screen.getByRole('button', { name: /delete spot-check/i }));
    await waitFor(() => expect(net.to('DELETE', /spot-checks\//)).toHaveLength(1));
    expect(net.to('DELETE', /spot-checks\//)[0]).toEqual({
      method: 'DELETE', path: '/probe-monitors/spot-checks/psc_done', query: '', body: undefined,
    });
    expect(window.confirm).toHaveBeenCalledWith(expect.stringContaining('recorded user text'));
    await waitFor(() => expect(screen.queryByRole('button', { name: /delete spot-check/i })).not.toBeInTheDocument());
  });

  it('shows the server refusal of a delete', async () => {
    world([check('psc_done', 'completed')], 409);
    render(<SpotCheckSection behaviourKey="pii" prompts={PROMPTS} />);
    await open('psc_done');
    fireEvent.click(screen.getByRole('button', { name: /delete spot-check/i }));
    expect(await screen.findByText(/cancel the spot-check before deleting it/i)).toBeInTheDocument();
  });

  it('a running check offers no Delete', async () => {
    world([check('psc_run', 'running')]);
    render(<SpotCheckSection behaviourKey="pii" prompts={PROMPTS} />);
    await open('psc_run');
    expect(screen.queryByRole('button', { name: /delete spot-check/i })).not.toBeInTheDocument();
  });
});
