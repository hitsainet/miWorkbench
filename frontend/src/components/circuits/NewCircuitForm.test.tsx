/**
 * "New circuit" (ENH-014 FR-3c.1, sweep A 17) posts the hand-assembled circuit as `create_circuit` does.
 * `fetch` is spied so the real `circuitsApi.create` runs: one POST /api/v1/circuits with the exact body.
 */

import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { NewCircuitForm } from './NewCircuitForm';
import { useSAEsStore } from '../../stores/saesStore';
import { SAEStatus } from '../../types/sae';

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
  return calls;
}

let onCreated: ReturnType<typeof vi.fn>;

beforeEach(() => {
  onCreated = vi.fn();
  useSAEsStore.setState({
    saes: [
      { id: 'sae_11', name: 'L11 SAE', status: SAEStatus.READY, layer: 11, model_id: 'm_1' },
      { id: 'sae_12', name: 'L12 SAE', status: SAEStatus.READY, layer: 12, model_id: 'm_1' },
    ],
  } as never);
});
afterEach(() => { vi.restoreAllMocks(); });

const type = (label: string, value: string) => fireEvent.change(screen.getByLabelText(label), { target: { value } });

function fillTwoLayerCircuit() {
  render(<NewCircuitForm onCreated={onCreated} />);
  fireEvent.click(screen.getByRole('button', { name: /New circuit/ }));
  type('Name', 'Humor L11-L12');
  type('Narrative (optional)', 'Parody into comedians.');
  type('SAE row 1 SAE', 'sae_11');            // adopts the SAE's own layer
  fireEvent.click(screen.getByRole('button', { name: /Add layer/ }));
  type('SAE row 2 SAE', 'sae_12');
  type('Member 1 layer', '11');
  type('Member 1 feature index', '5576');
  type('Member 1 strength', '0.3');
  type('Member 1 label', 'parody');
  fireEvent.click(screen.getByRole('button', { name: /Add member/ }));
  type('Member 2 layer', '12');
  type('Member 2 feature index', '5754');
  type('Member 2 strength', '-0.2');
  fireEvent.click(screen.getByRole('button', { name: /Add edge/ }));
  type('Edge 1 upstream layer', '11');
  type('Edge 1 upstream feature', '5576');
  type('Edge 1 downstream layer', '12');
  type('Edge 1 downstream feature', '5754');
}

describe('NewCircuitForm create (A 17)', () => {
  it('sends one POST /circuits with saes, members, edges, granularity and the SAEs\' model', async () => {
    const calls = routeFetch(() => [201, { id: 'crc-new' }]);
    fillTwoLayerCircuit();
    fireEvent.click(screen.getByRole('button', { name: /Create circuit/ }));
    await waitFor(() => expect(onCreated).toHaveBeenCalledTimes(1));

    expect(calls).toHaveLength(1);
    expect(calls[0].method).toBe('POST');
    expect(calls[0].path).toBe('/api/v1/circuits');
    expect(calls[0].body).toEqual({
      name: 'Humor L11-L12',
      narrative: 'Parody into comedians.',
      granularity: 'feature',
      steering_scope: 'all',
      saes: [{ layer: 11, sae_id: 'sae_11' }, { layer: 12, sae_id: 'sae_12' }],
      members: [
        { layer: 11, member_kind: 'feature_ref', feature: { feature_idx: 5576, strength: 0.3, label: 'parody' } },
        { layer: 12, member_kind: 'feature_ref', feature: { feature_idx: 5754, strength: -0.2 } },
      ],
      edges: [{ up: { layer: 11, feature_idx: 5576 }, down: { layer: 12, feature_idx: 5754 } }],
      model_id: 'm_1',
    });
    // The form closes on success.
    expect(screen.queryByTestId('new-circuit-form')).toBeNull();
  });

  it('a chosen granularity is sent as chosen', async () => {
    const calls = routeFetch(() => [201, { id: 'crc-new' }]);
    fillTwoLayerCircuit();
    type('Granularity', 'cluster');
    fireEvent.click(screen.getByRole('button', { name: /Create circuit/ }));
    await waitFor(() => expect(onCreated).toHaveBeenCalledTimes(1));
    expect(calls).toHaveLength(1);
    expect((calls[0].body as { granularity: string }).granularity).toBe('cluster');
  });

  it('a chosen steering scope is sent as create_circuit\'s steering_scope (057 FR-057.16)', async () => {
    const calls = routeFetch(() => [201, { id: 'crc-new' }]);
    fillTwoLayerCircuit();
    const select = screen.getByLabelText('Steering scope') as HTMLSelectElement;
    expect(Array.from(select.options).map((o) => [o.value, o.text])).toEqual([
      ['all', 'All positions'], ['generated', 'Generated only']]);
    type('Steering scope', 'generated');
    fireEvent.click(screen.getByRole('button', { name: /Create circuit/ }));
    await waitFor(() => expect(onCreated).toHaveBeenCalledTimes(1));
    expect(calls).toHaveLength(1);
    expect((calls[0].body as { steering_scope: string }).steering_scope).toBe('generated');
  });

  it('a member with no strength is refused before sending', async () => {
    const calls = routeFetch(() => [201, {}]);
    render(<NewCircuitForm onCreated={onCreated} />);
    fireEvent.click(screen.getByRole('button', { name: /New circuit/ }));
    type('Name', 'x');
    type('SAE row 1 SAE', 'sae_11');
    type('Member 1 layer', '11');
    type('Member 1 feature index', '1');
    fireEvent.click(screen.getByRole('button', { name: /Create circuit/ }));
    expect(await screen.findByText(/needs a strength/)).toBeInTheDocument();
    expect(calls).toHaveLength(0);
  });

  it('shows the server\'s contract violation and keeps the form', async () => {
    routeFetch(() => [422, { detail: 'member at layer 13 has no SAE ref' }]);
    fillTwoLayerCircuit();
    fireEvent.click(screen.getByRole('button', { name: /Create circuit/ }));
    expect(await screen.findByText('member at layer 13 has no SAE ref')).toBeInTheDocument();
    expect(onCreated).not.toHaveBeenCalled();
    expect(screen.getByTestId('new-circuit-form')).toBeInTheDocument();
  });
});
