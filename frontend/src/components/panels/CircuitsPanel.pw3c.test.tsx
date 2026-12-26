/**
 * ENH-014 PW3c circuit actions, reached through the REAL panel (CircuitsPanel → CircuitsListTab →
 * CircuitDetail), so each test fails if its mount line in CircuitsPanel.tsx is removed, not only if the new
 * component breaks. Only the network is faked (`fetch` is spied); stores and API clients are real.
 *
 * Each test asserts the ONE write its action makes: method, path and exact body. Reads (the list, the circuit,
 * manifests, active jobs) answer from the router and are not counted.
 */

import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import { fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import { CircuitsPanel } from './CircuitsPanel';
import { useSAEsStore } from '../../stores/saesStore';
import { useSystemMonitorStore } from '../../stores/systemMonitorStore';
import { SAEStatus } from '../../types/sae';

interface Call { method: string; path: string; body: unknown }

const CIRCUIT = {
  id: 'crc-1', name: 'Humor circuit', granularity: 'feature', layers: [11], member_count: 1, edge_count: 0,
  rung: 2, rung_language: 'causally validated', rung_next_step: '', promoted: false, model_id: null,
  version: 4, updated_at: '', narrative: null,
  saes: [{ layer: 11, mistudio_sae_id: 'sae_11' }],
  members: [{ layer: 11, member_kind: 'feature_ref', feature: { feature_idx: 5, strength: 1.5 } }],
  edges: [], budget: null,
  faithfulness: null, faithfulness_status: 'running',
  calibration: { onset: 0.2, sweet_spot: 0.4, cliff: 0.6, provisional: true, manifest_ref: 'cman-1' },
  calibration_status: 'running',
  discovery: null, discovery_run_id: 'run-1', created_at: '',
};
const CAL_MANIFEST = { id: 'cman-1', kind: 'calibration', circuit_id: 'crc-1', discovery_run_id: null,
  parent_manifest_id: null, payload: {}, created_at: '' };

let patchStatus: number;

function routeFetch() {
  const calls: Call[] = [];
  vi.spyOn(globalThis, 'fetch').mockImplementation(async (input, init) => {
    const u = new URL(String(input), 'http://localhost');
    const method = (init?.method ?? 'GET').toUpperCase();
    const body = init?.body !== undefined ? JSON.parse(String(init.body)) : undefined;
    calls.push({ method, path: u.pathname + u.search, body });
    const p = u.pathname;
    let status = 200;
    let json: unknown;
    if (method === 'GET' && p === '/api/v1/circuits') json = { circuits: [CIRCUIT], total: 1 };
    else if (method === 'GET' && p === '/api/v1/circuits/crc-1') json = CIRCUIT;
    else if (method === 'GET' && p === '/api/v1/validation-manifests/cman-1') json = CAL_MANIFEST;
    else if (method === 'GET' && p === '/api/v1/validation-manifests') json = { manifests: [] };
    else if (method === 'GET' && p === '/api/v1/operations/active-jobs') json = { jobs: [{ kind: 'steering_record', id: 'srr_1', status: 'running' }] };
    else if (method === 'PATCH') {
      status = patchStatus;
      json = patchStatus === 200 ? { ...CIRCUIT, version: 5 } : { detail: 'Circuit crc-1 was modified concurrently' };
    } else if (method === 'POST' && p === '/api/v1/circuits/steering-samples') {
      status = 202; json = { record_run_id: 'srr_1', task_id: 't', status: 'queued' };
    } else if (method === 'POST') { status = 202; json = { status: 'queued' }; }
    else { status = 404; json = { detail: `no route ${method} ${p}` }; }
    return new Response(JSON.stringify(json), { status, headers: { 'Content-Type': 'application/json' } });
  });
  return { calls, writes: () => calls.filter((c) => c.method !== 'GET') };
}

beforeEach(() => {
  patchStatus = 200;
  useSAEsStore.setState({
    saes: [{ id: 'sae_11', name: 'L11 SAE', layer: 11, status: SAEStatus.READY, model_id: 'm_1' }],
  } as never);
  useSystemMonitorStore.setState({ gpuList: { gpu_count: 1, gpus: [] } } as never);
});
afterEach(() => { vi.restoreAllMocks(); });

async function openCircuit() {
  render(<CircuitsPanel />);
  fireEvent.click(await screen.findByText('Humor circuit'));
  await screen.findByRole('button', { name: /Edit structure/ });
}

describe('CircuitsPanel PW3c mounts', () => {
  it('New circuit (A 17): one POST /circuits from the list tab', async () => {
    const net = routeFetch();
    render(<CircuitsPanel />);
    fireEvent.click(await screen.findByRole('button', { name: /New circuit/ }));
    const form = screen.getByTestId('new-circuit-form');
    fireEvent.change(within(form).getByLabelText('Name'), { target: { value: 'Hand' } });
    fireEvent.change(within(form).getByLabelText('SAE row 1 SAE'), { target: { value: 'sae_11' } });
    fireEvent.change(within(form).getByLabelText('Member 1 layer'), { target: { value: '11' } });
    fireEvent.change(within(form).getByLabelText('Member 1 feature index'), { target: { value: '5' } });
    fireEvent.change(within(form).getByLabelText('Member 1 strength'), { target: { value: '0.3' } });
    fireEvent.click(within(form).getByRole('button', { name: /Create circuit/ }));
    await waitFor(() => expect(net.writes()).toHaveLength(1));
    expect(net.writes()[0]).toEqual({
      method: 'POST', path: '/api/v1/circuits', body: {
        name: 'Hand', granularity: 'feature', steering_scope: 'all', saes: [{ layer: 11, sae_id: 'sae_11' }],
        members: [{ layer: 11, member_kind: 'feature_ref', feature: { feature_idx: 5, strength: 0.3 } }],
        edges: [], model_id: 'm_1',
      },
    });
  });

  it('Edit structure (A 24): one PATCH with the members and expected_version', async () => {
    const net = routeFetch();
    await openCircuit();
    fireEvent.click(screen.getByRole('button', { name: /Edit structure/ }));
    fireEvent.change(screen.getByLabelText('Strength of L11 #5'), { target: { value: '0.9' } });
    fireEvent.click(screen.getByRole('button', { name: /Save structure/ }));
    await waitFor(() => expect(net.writes()).toHaveLength(1));
    expect(net.writes()[0]).toEqual({
      method: 'PATCH', path: '/api/v1/circuits/crc-1', body: {
        members: [{ layer: 11, member_kind: 'feature_ref', feature: { feature_idx: 5, strength: 0.9 } }],
        expected_version: 4,
      },
    });
  });

  it('Cancel faithfulness run (A 32): one POST beside the running faithfulness run', async () => {
    const net = routeFetch();
    await openCircuit();
    fireEvent.click(screen.getByRole('button', { name: 'Cancel faithfulness run' }));
    await waitFor(() => expect(net.writes()).toHaveLength(1));
    expect(net.writes()[0]).toEqual({ method: 'POST', path: '/api/v1/circuits/crc-1/faithfulness/cancel', body: undefined });
  });

  it('Cancel calibration (A 29): one POST beside the running calibration', async () => {
    const net = routeFetch();
    await openCircuit();
    fireEvent.click(screen.getByRole('button', { name: 'Cancel calibration' }));
    await waitFor(() => expect(net.writes()).toHaveLength(1));
    expect(net.writes()[0]).toEqual({ method: 'POST', path: '/api/v1/circuits/crc-1/calibration/cancel', body: undefined });
  });

  it('Reproduce a calibration manifest (A 18): opened from the circuit, one POST to its reproduce route', async () => {
    const net = routeFetch();
    await openCircuit();
    fireEvent.click(screen.getByRole('button', { name: /Calibration manifest/ }));
    const dialog = await screen.findByRole('dialog');
    await within(dialog).findByText('Calibration manifest');
    fireEvent.click(within(dialog).getByRole('button', { name: /Reproduce/ }));
    await waitFor(() => expect(net.writes()).toHaveLength(1));
    expect(net.writes()[0]).toEqual({
      method: 'POST', path: '/api/v1/circuits/calibration-manifests/cman-1/reproduce', body: undefined,
    });
  });

  it('Record steering samples (A 20) and Cancel (A 21) on the circuit view', async () => {
    const net = routeFetch();
    await openCircuit();
    const card = screen.getByTestId('steering-samples-card');
    fireEvent.click(within(card).getByRole('button', { name: 'Show' }));
    fireEvent.change(within(card).getByLabelText(/^Prompts/), { target: { value: 'Hello' } });
    fireEvent.click(within(card).getByRole('button', { name: 'Record steering samples' }));
    fireEvent.click(await within(card).findByRole('button', { name: 'Cancel recording' }));
    await waitFor(() => expect(net.writes()).toHaveLength(2));
    expect(net.writes()).toEqual([
      { method: 'POST', path: '/api/v1/circuits/steering-samples', body: {
        artifact: { kind: 'circuit', circuit_id: 'crc-1' }, dials: [0.4, 0.6, 1.0], prompts: ['Hello'],
        max_tokens: 80, seed: 0, controls: true, gpu: 'auto' } },
      { method: 'POST', path: '/api/v1/circuits/steering-samples/srr_1/cancel', body: undefined },
    ]);
  });

  it('the name edit reads a 409 from its status (the detail does not contain "409")', async () => {
    routeFetch();
    patchStatus = 409;
    await openCircuit();
    fireEvent.click(screen.getByTitle('Edit name & narrative'));
    fireEvent.change(screen.getByLabelText('Circuit name'), { target: { value: 'Renamed' } });
    fireEvent.click(screen.getByRole('button', { name: /^Save$/ }));
    expect(await screen.findByText(/This circuit changed since you opened it/)).toBeInTheDocument();
  });
});
