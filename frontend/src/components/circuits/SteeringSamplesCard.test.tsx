/**
 * "Record steering samples" (A 20) and its Cancel (A 21). `fetch` is spied so the real client runs; the
 * card's reads (the circuit's manifests, the active recordings) answer from the router, and each test
 * asserts the ONE write the action makes: method, path and exact body.
 */

import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { SteeringSamplesCard } from './SteeringSamplesCard';
import { useSystemMonitorStore } from '../../stores/systemMonitorStore';

interface Call { method: string; path: string; body: unknown }

const MANIFEST = {
  id: 'vman_1', kind: 'steering_samples', circuit_id: 'crc-1', discovery_run_id: null, parent_manifest_id: null,
  created_at: '2026-11-30T08:00:00', payload: {
    dials: [0.4], prompts: ['Tell me about a wedding'],
    transcripts: [{ prompt_index: 0, prompt: 'Tell me about a wedding', unsteered_output: 'A ceremony.',
      samples: [{ dial: 0.4, steered_output: 'A ceremony, with a clown.' }] }],
  },
};

let active: { jobs: { kind: string; id: string; status: string }[]; errors?: { kind: string; error: string }[] };
let manifests: unknown[];

function routeFetch() {
  const calls: Call[] = [];
  vi.spyOn(globalThis, 'fetch').mockImplementation(async (input, init) => {
    const u = new URL(String(input), 'http://localhost');
    const method = (init?.method ?? 'GET').toUpperCase();
    const call = { method, path: u.pathname + u.search,
      body: init?.body !== undefined ? JSON.parse(String(init.body)) : undefined };
    calls.push(call);
    let json: unknown = { detail: 'no route' };
    let status = 404;
    if (method === 'GET' && u.pathname === '/api/v1/validation-manifests') { status = 200; json = { manifests }; }
    if (method === 'GET' && u.pathname === '/api/v1/operations/active-jobs') { status = 200; json = active; }
    if (method === 'POST' && u.pathname === '/api/v1/circuits/steering-samples') {
      status = 202; json = { record_run_id: 'srr_1', task_id: 't', status: 'queued' };
    }
    if (method === 'POST' && u.pathname === '/api/v1/circuits/steering-samples/srr_1/cancel') {
      status = 200; json = { id: 'srr_1', status: 'cancelled', was_running: true, message: '' };
    }
    return new Response(JSON.stringify(json), { status, headers: { 'Content-Type': 'application/json' } });
  });
  return { calls, writes: () => calls.filter((c) => c.method !== 'GET') };
}

beforeEach(() => {
  active = { jobs: [{ kind: 'steering_record', id: 'srr_1', status: 'running' }] };
  manifests = [];
  useSystemMonitorStore.setState({ gpuList: { gpu_count: 1, gpus: [] } } as never);
});
afterEach(() => { vi.restoreAllMocks(); });

function openAndFill() {
  render(<SteeringSamplesCard circuitId="crc-1" />);
  fireEvent.click(screen.getByRole('button', { name: 'Show' }));
  fireEvent.change(screen.getByLabelText('Dials'), { target: { value: '0.4, 0.8' } });
  fireEvent.change(screen.getByLabelText(/^Prompts/), { target: { value: 'Tell me about a wedding\n\nAnd a wake\n' } });
  fireEvent.change(screen.getByLabelText('Max tokens'), { target: { value: '60' } });
  fireEvent.change(screen.getByLabelText('Seed'), { target: { value: '3' } });
}

describe('SteeringSamplesCard', () => {
  it('Record sends one POST /circuits/steering-samples with the circuit artifact and the form', async () => {
    const net = routeFetch();
    openAndFill();
    fireEvent.click(screen.getByRole('button', { name: 'Record steering samples' }));
    expect(await screen.findByRole('button', { name: 'Cancel recording' })).toBeInTheDocument();

    expect(net.writes()).toEqual([{
      method: 'POST',
      path: '/api/v1/circuits/steering-samples',
      body: {
        artifact: { kind: 'circuit', circuit_id: 'crc-1' },
        dials: [0.4, 0.8],
        prompts: ['Tell me about a wedding', 'And a wake'],
        max_tokens: 60,
        seed: 3,
        controls: true,
        gpu: 'auto',
      },
    }]);
  });

  it('control arms are on by default; unticked, the request says controls false (057 FR-057.22)', async () => {
    const net = routeFetch();
    openAndFill();
    expect(screen.getByLabelText('Control arms')).toBeChecked();
    fireEvent.click(screen.getByLabelText('Control arms'));
    fireEvent.click(screen.getByRole('button', { name: 'Record steering samples' }));
    expect(await screen.findByRole('button', { name: 'Cancel recording' })).toBeInTheDocument();
    expect(net.writes()).toHaveLength(1);
    expect((net.writes()[0].body as { controls: boolean }).controls).toBe(false);
  });

  it('the generation cap counts the control arms, as the server does', async () => {
    const net = routeFetch();
    openAndFill();
    // 8 prompts x (1 + 5 dials + 3 arms) = 72 > 64: refused before sending, naming the arms.
    fireEvent.change(screen.getByLabelText('Dials'), { target: { value: '0.2, 0.4, 0.6, 0.8, 1.0' } });
    fireEvent.change(screen.getByLabelText(/^Prompts/), { target: { value: 'a\nb\nc\nd\ne\nf\ng\nh' } });
    fireEvent.click(screen.getByRole('button', { name: 'Record steering samples' }));
    expect(await screen.findByText(/3 control arms/)).toBeInTheDocument();
    expect(net.writes()).toHaveLength(0);
    // Without the arms the same request is 48 generations and is sent.
    fireEvent.click(screen.getByLabelText('Control arms'));
    fireEvent.click(screen.getByRole('button', { name: 'Record steering samples' }));
    expect(await screen.findByRole('button', { name: 'Cancel recording' })).toBeInTheDocument();
    expect(net.writes()).toHaveLength(1);
  });

  it('Cancel sends one POST to the run\'s cancel route, no body, and disappears', async () => {
    const net = routeFetch();
    openAndFill();
    fireEvent.click(screen.getByRole('button', { name: 'Record steering samples' }));
    fireEvent.click(await screen.findByRole('button', { name: 'Cancel recording' }));
    await waitFor(() => expect(screen.queryByRole('button', { name: 'Cancel recording' })).toBeNull());

    const writes = net.writes();
    expect(writes).toHaveLength(2);
    expect(writes[1]).toEqual({ method: 'POST', path: '/api/v1/circuits/steering-samples/srr_1/cancel', body: undefined });
  });

  it('polls the recording and drops Cancel once it is no longer listed, then shows the transcripts', async () => {
    const net = routeFetch();
    active = { jobs: [] };
    openAndFill();
    manifests = [MANIFEST];
    fireEvent.click(screen.getByRole('button', { name: 'Record steering samples' }));
    expect(await screen.findByText('The recording has ended.')).toBeInTheDocument();
    expect(screen.queryByRole('button', { name: 'Cancel recording' })).toBeNull();
    expect(await screen.findByText('A ceremony, with a clown.', { exact: false })).toBeInTheDocument();
    expect(net.calls.some((c) => c.path === '/api/v1/operations/active-jobs?kind=steering_record')).toBe(true);
  });

  it('a poll whose source could not be read keeps Cancel (unknown is not finished)', async () => {
    routeFetch();
    active = { jobs: [], errors: [{ kind: 'steering_record', error: 'OperationalError' }] };
    openAndFill();
    fireEvent.click(screen.getByRole('button', { name: 'Record steering samples' }));
    expect(await screen.findByRole('button', { name: 'Cancel recording' })).toBeInTheDocument();
    await new Promise((r) => setTimeout(r, 50));
    expect(screen.getByRole('button', { name: 'Cancel recording' })).toBeInTheDocument();
    expect(screen.queryByText('The recording has ended.')).toBeNull();
  });

  it('too many generations is refused before sending', async () => {
    const net = routeFetch();
    render(<SteeringSamplesCard circuitId="crc-1" />);
    fireEvent.click(screen.getByRole('button', { name: 'Show' }));
    fireEvent.change(screen.getByLabelText('Dials'), { target: { value: '0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8' } });
    fireEvent.change(screen.getByLabelText(/^Prompts/), { target: { value: 'a\nb\nc\nd\ne\nf\ng\nh' } });
    fireEvent.click(screen.getByRole('button', { name: 'Record steering samples' }));
    expect(await screen.findByText(/at most 64/)).toBeInTheDocument();
    expect(net.writes()).toHaveLength(0);
  });
});
