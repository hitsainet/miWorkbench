/**
 * SAE names (operator request 2026-12-14): the SAE card renames an SAE through `PATCH /saes/{id}` (the same route
 * as MCP `manage_sae rename`), and offers "use suggested name" with the answer's `suggested_name`.
 *
 * Controls (2026-12-14, restored from saved bytes): the card's `updateSAE(sae.id, request)` call replaced by a
 * resolved promise, and the suggested-name button's `use_suggested_name: true` changed to false: each red here.
 */
import { describe, it, expect, beforeEach } from 'vitest';
import { screen, fireEvent, waitFor } from '@testing-library/react';
import { renderWithProviders as render } from '../../test/renderWithProviders';
import { installFetchRecorder } from '../../test/fetchRecorder';
import { SAECard } from './SAECard';
import { useSAEsStore } from '../../stores/saesStore';
import { SAE, SAESource, SAEStatus } from '../../types/sae';

const SUGGESTED = 'gemma-2-2b · L20 resid · JumpReLU L0≈71 · 16k · Gemma Scope';
const sae = {
  id: 'sae_1', name: 'layer_20/width_16k/average_l0_71', description: null, source: SAESource.HUGGINGFACE,
  status: SAEStatus.READY, hf_repo_id: 'google/gemma-scope-2b-pt-res', hf_filepath: 'layer_20/width_16k/average_l0_71',
  layer: 20, n_features: 16384, sae_metadata: {}, suggested_name: SUGGESTED, progress: 100,
  created_at: '2026-12-14T00:00:00Z', updated_at: '2026-12-14T00:00:00Z',
} as unknown as SAE;

describe('SAECard rename', () => {
  beforeEach(() => useSAEsStore.setState({ saes: [sae], error: null } as never));

  it('renames inline with one PATCH carrying the typed name', async () => {
    const net = installFetchRecorder([{ method: 'PATCH', path: '/saes/sae_1', body: { ...sae, name: 'mine' } }]);
    render(<SAECard sae={sae} onDelete={() => {}} />);
    fireEvent.click(screen.getByRole('button', { name: /rename sae/i }));
    fireEvent.change(screen.getByLabelText(/sae name/i), { target: { value: 'mine' } });
    fireEvent.click(screen.getByRole('button', { name: /^save$/i }));
    await waitFor(() => expect(net.to('PATCH', '/saes/sae_1')).toHaveLength(1));
    expect(net.to('PATCH', '/saes/sae_1')[0].body).toEqual({ name: 'mine' });
    await waitFor(() => expect(useSAEsStore.getState().saes[0].name).toBe('mine'));
  });

  it('applies the suggested name with use_suggested_name', async () => {
    const net = installFetchRecorder([{ method: 'PATCH', path: '/saes/sae_1', body: { ...sae, name: SUGGESTED } }]);
    render(<SAECard sae={sae} onDelete={() => {}} />);
    fireEvent.click(screen.getByRole('button', { name: /use suggested name/i }));
    await waitFor(() => expect(net.to('PATCH', '/saes/sae_1')).toHaveLength(1));
    expect(net.to('PATCH', '/saes/sae_1')[0].body).toEqual({ use_suggested_name: true });
  });

  it('changes the description with the name in one PATCH (debt B item 2)', async () => {
    const net = installFetchRecorder([
      { method: 'PATCH', path: '/saes/sae_1', body: { ...sae, description: 'layer 20 residual, for steering' } },
    ]);
    render(<SAECard sae={sae} onDelete={() => {}} />);
    fireEvent.click(screen.getByRole('button', { name: /rename sae/i }));
    fireEvent.change(screen.getByLabelText(/sae description/i), { target: { value: 'layer 20 residual, for steering' } });
    fireEvent.click(screen.getByRole('button', { name: /^save$/i }));
    await waitFor(() => expect(net.to('PATCH', '/saes/sae_1')).toHaveLength(1));
    expect(net.to('PATCH', '/saes/sae_1')[0].body).toEqual({
      name: sae.name, description: 'layer 20 residual, for steering',
    });
    await waitFor(() => expect(useSAEsStore.getState().saes[0].description).toBe('layer 20 residual, for steering'));
  });

  it('clears a description with an empty string', async () => {
    const described = { ...sae, description: 'old words' } as SAE;
    useSAEsStore.setState({ saes: [described] } as never);
    const net = installFetchRecorder([{ method: 'PATCH', path: '/saes/sae_1', body: { ...sae, description: null } }]);
    render(<SAECard sae={described} onDelete={() => {}} />);
    fireEvent.click(screen.getByRole('button', { name: /rename sae/i }));
    expect(screen.getByLabelText(/sae description/i)).toHaveValue('old words');
    fireEvent.change(screen.getByLabelText(/sae description/i), { target: { value: '' } });
    fireEvent.click(screen.getByRole('button', { name: /^save$/i }));
    await waitFor(() => expect(net.to('PATCH', '/saes/sae_1')).toHaveLength(1));
    expect(net.to('PATCH', '/saes/sae_1')[0].body).toEqual({ name: sae.name, description: '' });
  });

  it('offers no suggestion when the name already is the suggestion', () => {
    installFetchRecorder([]);
    render(<SAECard sae={{ ...sae, name: SUGGESTED }} onDelete={() => {}} />);
    expect(screen.queryByRole('button', { name: /use suggested name/i })).toBeNull();
  });
});
