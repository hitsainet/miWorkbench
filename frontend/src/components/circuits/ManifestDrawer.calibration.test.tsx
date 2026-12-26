/**
 * Reproduce for a calibration manifest (ENH-014 FR-3c.2, sweep A 18). The drawer reproduced only edge-batch
 * manifests; a calibration manifest now reproduces through its own route, with no body (the re-run uses the
 * GPU request the original calibration was submitted with, so no card is offered). The real client runs
 * against a spied `fetch`: one POST, its path, no body; an edge-batch manifest still goes to the validation route.
 */

import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { ManifestDrawer } from './ManifestDrawer';
import { useSystemMonitorStore } from '../../stores/systemMonitorStore';

interface Call { method: string; path: string; body: unknown }

const CALIBRATION = {
  id: 'cman-1', kind: 'calibration', discovery_run_id: null, circuit_id: 'crc-1', parent_manifest_id: null,
  payload: { gpu: { request: 'auto' } }, created_at: '',
};
const EDGE_BATCH = {
  id: 'man-1', kind: 'edge_batch', discovery_run_id: 'run-1', circuit_id: null, parent_manifest_id: null,
  payload: { edges: [], seeds: [0] }, created_at: '',
};
const REPRODUCTION = { id: 'vman_r', kind: 'reproduction', parent_manifest_id: 'cman-1', circuit_id: 'crc-1',
  discovery_run_id: null, payload: {}, created_at: '' };

function routeFetch() {
  const calls: Call[] = [];
  vi.spyOn(globalThis, 'fetch').mockImplementation(async (input, init) => {
    const u = new URL(String(input), 'http://localhost');
    const method = (init?.method ?? 'GET').toUpperCase();
    calls.push({ method, path: u.pathname + u.search, body: init?.body });
    let json: unknown = { detail: 'no route' };
    let status = 404;
    if (method === 'GET' && u.pathname === '/api/v1/validation-manifests/cman-1') { status = 200; json = CALIBRATION; }
    if (method === 'GET' && u.pathname === '/api/v1/validation-manifests/man-1') { status = 200; json = EDGE_BATCH; }
    if (method === 'GET' && u.pathname === '/api/v1/validation-manifests') { status = 200; json = { manifests: [REPRODUCTION] }; }
    if (method === 'POST') { status = 202; json = { reproduces: 'cman-1', reproduce_of: 'man-1', task_id: 't', status: 'queued' }; }
    return new Response(JSON.stringify(json), { status, headers: { 'Content-Type': 'application/json' } });
  });
  return { calls, writes: () => calls.filter((c) => c.method !== 'GET') };
}

beforeEach(() => {
  useSystemMonitorStore.setState({ gpuList: { gpu_count: 1, gpus: [] } } as never);
});
afterEach(() => { vi.restoreAllMocks(); });

describe('ManifestDrawer reproduce by kind', () => {
  it('a calibration manifest: one POST to the calibration reproduce route, no body, no card offered', async () => {
    const net = routeFetch();
    render(<ManifestDrawer manifestId="cman-1" onClose={() => {}} />);
    expect(await screen.findByText('Calibration manifest')).toBeInTheDocument();
    expect(screen.queryByLabelText(/^GPU/)).toBeNull();

    fireEvent.click(screen.getByRole('button', { name: /Reproduce/ }));
    await waitFor(() => expect(net.writes()).toHaveLength(1));
    expect(net.writes()[0]).toEqual({
      method: 'POST', path: '/api/v1/circuits/calibration-manifests/cman-1/reproduce', body: undefined,
    });
    // The child reproduction is found on the circuit's manifests (it has no discovery run).
    expect(await screen.findByText(/Reproduction complete/)).toBeInTheDocument();
    expect(net.calls.some((c) => c.path === '/api/v1/validation-manifests?circuit_id=crc-1')).toBe(true);
  });

  it('an edge-batch manifest still reproduces through the validation route with its card', async () => {
    const net = routeFetch();
    render(<ManifestDrawer manifestId="man-1" onClose={() => {}} />);
    fireEvent.click(await screen.findByRole('button', { name: /Reproduce/ }));
    await waitFor(() => expect(net.writes()).toHaveLength(1));
    expect(net.writes()[0]).toEqual({
      method: 'POST', path: '/api/v1/validation-manifests/man-1/reproduce', body: JSON.stringify({ gpu: 'auto' }),
    });
  });
});
