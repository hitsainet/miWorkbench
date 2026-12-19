/**
 * Cancel beside a circuit's faithfulness run (A 32) and calibration (A 29): one POST to the stage's cancel
 * route with no body, shown only while the stage is pending or running.
 */

import { describe, it, expect, vi, afterEach } from 'vitest';
import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { CircuitStageCancelButton } from './CircuitStageCancelButton';

interface Call { method: string; path: string; body: unknown }

function routeFetch(status = 200, json: unknown = {}) {
  const calls: Call[] = [];
  vi.spyOn(globalThis, 'fetch').mockImplementation(async (input, init) => {
    const u = new URL(String(input), 'http://localhost');
    calls.push({ method: (init?.method ?? 'GET').toUpperCase(), path: u.pathname + u.search, body: init?.body });
    return new Response(JSON.stringify(json), { status, headers: { 'Content-Type': 'application/json' } });
  });
  return calls;
}

afterEach(() => { vi.restoreAllMocks(); });

describe('CircuitStageCancelButton', () => {
  it.each([
    ['faithfulness', 'Cancel faithfulness run', '/api/v1/circuits/crc-1/faithfulness/cancel'],
    ['calibration', 'Cancel calibration', '/api/v1/circuits/crc-1/calibration/cancel'],
  ] as const)('%s: one POST to its cancel route, no body', async (stage, label, path) => {
    const calls = routeFetch(200, { circuit_id: 'crc-1', was_running: true, message: 'ok' });
    const onCancelled = vi.fn();
    render(<CircuitStageCancelButton circuitId="crc-1" stage={stage} status="running" onCancelled={onCancelled} />);
    fireEvent.click(screen.getByRole('button', { name: label }));
    await waitFor(() => expect(onCancelled).toHaveBeenCalledTimes(1));
    expect(calls).toEqual([{ method: 'POST', path, body: undefined }]);
  });

  it('shows while pending too', () => {
    render(<CircuitStageCancelButton circuitId="crc-1" stage="calibration" status="pending" onCancelled={() => {}} />);
    expect(screen.getByRole('button', { name: 'Cancel calibration' })).toBeInTheDocument();
  });

  it.each(['completed', 'failed', 'cancelled', 'no_band', null])('is absent when the stage is %s', (status) => {
    render(<CircuitStageCancelButton circuitId="crc-1" stage="faithfulness" status={status} onCancelled={() => {}} />);
    expect(screen.queryByRole('button', { name: /Cancel/ })).toBeNull();
  });

  it('a 409 (nothing running) is shown, not swallowed', async () => {
    routeFetch(409, { detail: 'circuit faithfulness is completed — nothing to cancel' });
    const onCancelled = vi.fn();
    render(<CircuitStageCancelButton circuitId="crc-1" stage="faithfulness" status="running" onCancelled={onCancelled} />);
    fireEvent.click(screen.getByRole('button', { name: 'Cancel faithfulness run' }));
    expect(await screen.findByText(/nothing to cancel/)).toBeInTheDocument();
    expect(onCancelled).not.toHaveBeenCalled();
  });
});
