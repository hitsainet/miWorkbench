/**
 * The circuit structure editor (ENH-014 FR-3c.1, sweep A 24 / A 25 / A 26) sends one PATCH carrying EXACTLY the
 * field groups the operator changed plus `expected_version`, and never `faithfulness`.
 *
 * `fetch` is spied, so the real `circuitsApi.update` runs and the assertion reads the request on the wire:
 * method, path, the exact JSON body, and that exactly one write was made.
 */

import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { CircuitStructureEditor } from './CircuitStructureEditor';
import { useSAEsStore } from '../../stores/saesStore';
import { SAEStatus } from '../../types/sae';
import type { Circuit } from '../../types/circuits';

interface Call { method: string; path: string; body: unknown }

function routeFetch(handler: (c: Call) => [number, unknown]) {
  const calls: Call[] = [];
  vi.spyOn(globalThis, 'fetch').mockImplementation(async (input, init) => {
    const u = new URL(String(input), 'http://localhost');
    const call = {
      method: (init?.method ?? 'GET').toUpperCase(),
      path: u.pathname + u.search,
      body: init?.body !== undefined ? JSON.parse(String(init.body)) : undefined,
    };
    calls.push(call);
    const [status, json] = handler(call);
    return new Response(JSON.stringify(json), { status, headers: { 'Content-Type': 'application/json' } });
  });
  return { calls, writes: () => calls.filter((c) => c.method !== 'GET') };
}

const SAE_A = { layer: 11, mistudio_sae_id: 'sae_a', hook_type: 'resid_post', n_features: 16384 };
const SAE_NULL = { layer: 12, mistudio_sae_id: null };
const MEMBERS = [
  { layer: 11, member_kind: 'feature_ref', feature: { feature_idx: 5, strength: 1.5, label: 'parody', max_activation: 10 } },
  { layer: 12, member_kind: 'feature_ref', feature: { feature_idx: 7, strength: -0.5, label: null } },
  { layer: 12, member_kind: 'feature_ref', feature: { feature_idx: 9, strength: 0.75 } },
];
const EDGES = [
  { up: { layer: 11, kind: 'feature', feature_idx: 5 }, down: { layer: 12, kind: 'feature', feature_idx: 7 },
    type: 'computed', rung: 2, tested_and_failed: [], effect_size: 0.8 },
  { up: { layer: 11, kind: 'feature', feature_idx: 5 }, down: { layer: 12, kind: 'feature', feature_idx: 9 },
    type: 'persistence', rung: 0, tested_and_failed: [] },
];
const BUDGET = { formula_id: 'freq-budget/sim-alloc/per-layer@1', layers: {}, intensity: 1, intensity_range: [0, 2] };

function circuit(over: Partial<Circuit> = {}): Circuit {
  return {
    id: 'crc-1', name: 'Humor', granularity: 'feature', layers: [11, 12], member_count: 2, edge_count: 2,
    rung: 2, rung_language: '', rung_next_step: '', promoted: false, model_id: null, version: 7, updated_at: '',
    narrative: null, saes: [SAE_A, SAE_NULL], members: MEMBERS, edges: EDGES, budget: BUDGET,
    faithfulness: { necessity: 0.99, sufficiency: 0 }, faithfulness_status: 'completed',
    calibration: null, calibration_status: null, discovery: null, discovery_run_id: null, created_at: '',
    ...over,
  } as unknown as Circuit;
}

let onSaved: ReturnType<typeof vi.fn>;

beforeEach(() => {
  onSaved = vi.fn();
  useSAEsStore.setState({
    saes: [
      { id: 'sae_a', name: 'A', status: SAEStatus.READY, layer: 11, model_id: 'm_1' },
      { id: 'sae_b', name: 'B', status: SAEStatus.READY, layer: 12, model_id: 'm_1' },
      { id: 'sae_c', name: 'C', status: SAEStatus.READY, layer: 11, model_id: 'm_1' },
    ],
  } as never);
});
afterEach(() => { vi.restoreAllMocks(); });

function open(c: Circuit = circuit()) {
  const net = routeFetch((call) => (call.method === 'PATCH' ? [200, { ...c, version: 8 }] : [404, { detail: 'no route' }]));
  render(<CircuitStructureEditor circuit={c} onSaved={onSaved} />);
  fireEvent.click(screen.getByRole('button', { name: /Edit structure/ }));
  return net;
}

async function saveAndGetBody(net: ReturnType<typeof routeFetch>) {
  fireEvent.click(screen.getByRole('button', { name: /Save structure/ }));
  await waitFor(() => expect(onSaved).toHaveBeenCalledTimes(1));
  expect(net.writes()).toHaveLength(1);
  expect(net.calls).toHaveLength(1);
  const [w] = net.writes();
  expect(w.method).toBe('PATCH');
  expect(w.path).toBe('/api/v1/circuits/crc-1');
  return w.body as Record<string, unknown>;
}

describe('CircuitStructureEditor PATCH (A 24, A 25, A 26)', () => {
  it('a strength edit sends every member with that strength changed, and the version', async () => {
    const net = open();
    fireEvent.change(screen.getByLabelText('Strength of L12 #7'), { target: { value: '-0.25' } });
    const body = await saveAndGetBody(net);
    expect(body).toEqual({
      members: [MEMBERS[0], { ...MEMBERS[1], feature: { ...MEMBERS[1].feature, strength: -0.25 } }, MEMBERS[2]],
      expected_version: 7,
    });
  });

  it('removing an edge sends the remaining edges only, and the version', async () => {
    const net = open();
    fireEvent.click(screen.getByLabelText('Remove edge L11:f5 → L12:f7'));
    const body = await saveAndGetBody(net);
    expect(body).toEqual({ edges: [EDGES[1]], expected_version: 7 });
  });

  it('a granularity change sends granularity only, and the version', async () => {
    const net = open();
    fireEvent.change(screen.getByLabelText('Granularity'), { target: { value: 'cluster' } });
    expect(await saveAndGetBody(net)).toEqual({ granularity: 'cluster', expected_version: 7 });
  });

  it('repairs a null-SAE layer: the unchanged ref as it was, the picked layer as {layer, mistudio_sae_id}', async () => {
    const net = open();
    fireEvent.change(screen.getByLabelText('SAE for layer 12'), { target: { value: 'sae_b' } });
    expect(await saveAndGetBody(net)).toEqual({
      saes: [SAE_A, { layer: 12, mistudio_sae_id: 'sae_b' }],
      expected_version: 7,
    });
  });

  it('the dial envelope sends the budget with its other keys kept, and the version', async () => {
    const net = open();
    fireEvent.change(screen.getByLabelText('Dial (intensity)'), { target: { value: '0.4' } });
    fireEvent.change(screen.getByLabelText('Highest dial'), { target: { value: '0.8' } });
    expect(await saveAndGetBody(net)).toEqual({
      budget: { ...BUDGET, intensity: 0.4, intensity_range: [0, 0.8] },
      expected_version: 7,
    });
  });

  it('several groups at once: exactly those groups, never faithfulness', async () => {
    const net = open();
    fireEvent.change(screen.getByLabelText('Strength of L11 #5'), { target: { value: '2' } });
    fireEvent.change(screen.getByLabelText('Granularity'), { target: { value: 'cluster' } });
    const body = await saveAndGetBody(net);
    expect(Object.keys(body).sort()).toEqual(['expected_version', 'granularity', 'members']);
    expect(body).not.toHaveProperty('faithfulness');
  });
});

describe('CircuitStructureEditor refusals', () => {
  it('nothing changed: nothing is sent', async () => {
    const net = open();
    fireEvent.click(screen.getByRole('button', { name: /Save structure/ }));
    expect(await screen.findByText('Nothing changed.')).toBeInTheDocument();
    expect(net.calls).toHaveLength(0);
  });

  it('re-picking one layer while another has no SAE is refused before sending', async () => {
    const net = open();
    fireEvent.change(screen.getByLabelText('SAE for layer 11'), { target: { value: 'sae_c' } });
    fireEvent.click(screen.getByRole('button', { name: /Save structure/ }));
    expect(await screen.findByText(/L12 has none/)).toBeInTheDocument();
    expect(net.calls).toHaveLength(0);
  });

  it('an unordered dial range is refused before sending', async () => {
    const net = open();
    fireEvent.change(screen.getByLabelText('Lowest dial'), { target: { value: '1.5' } });
    fireEvent.change(screen.getByLabelText('Highest dial'), { target: { value: '1' } });
    fireEvent.click(screen.getByRole('button', { name: /Save structure/ }));
    expect(await screen.findByText(/must be ordered/)).toBeInTheDocument();
    expect(net.calls).toHaveLength(0);
  });

  it('a 409 keeps the editor open and says the circuit changed', async () => {
    routeFetch(() => [409, { detail: 'Circuit crc-1 was modified concurrently (expected version 7, current 8)' }]);
    render(<CircuitStructureEditor circuit={circuit()} onSaved={onSaved} />);
    fireEvent.click(screen.getByRole('button', { name: /Edit structure/ }));
    fireEvent.change(screen.getByLabelText('Granularity'), { target: { value: 'cluster' } });
    fireEvent.click(screen.getByRole('button', { name: /Save structure/ }));
    expect(await screen.findByText(/This circuit changed since you opened it/)).toBeInTheDocument();
    expect(onSaved).not.toHaveBeenCalled();
    expect(screen.getByTestId('circuit-structure-editor')).toBeInTheDocument();
  });
});
