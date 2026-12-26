/**
 * ENH-014 PW3a FR-3a.4 (sweep B 88): "Import from file" on the SAEs panel, `POST /saes/import/file` through
 * `saesStore.importFromFile` (which had no caller) and the real API client: exactly ONE request, its body the form's
 * fields with the backend's format values (FR-3.0.6).
 *
 * Controls (PW3a record): the `<ImportSAEFromFile />` mount removed from SAEsPanel; the form's `importFromFile(request)`
 * call replaced by a resolved promise: each red here.
 */
import { describe, it, expect, beforeEach } from 'vitest';
import { screen, fireEvent, waitFor } from '@testing-library/react';
import { renderWithProviders as render } from '../../test/renderWithProviders';
import { installFetchRecorder } from '../../test/fetchRecorder';
import { SAEsPanel } from './SAEsPanel';
import { useSAEsStore } from '../../stores/saesStore';

function world(status = 200, body: unknown = { id: 'sae_new', name: 'my sae', status: 'ready' }) {
  return installFetchRecorder([
    { method: 'GET', path: '/saes', body: { data: [], pagination: { skip: 0, limit: 20, total: 0, has_more: false } } },
    { method: 'POST', path: '/saes/import/file', status, body },
  ]);
}

async function fill() {
  fireEvent.click(await screen.findByRole('button', { name: /import from file/i }));
  fireEvent.change(screen.getByLabelText(/server path/i), { target: { value: '/data/saes/l3' } });
  fireEvent.change(screen.getByLabelText(/^name$/i), { target: { value: 'my sae' } });
  fireEvent.change(screen.getByLabelText(/^layer/i), { target: { value: '3' } });
  fireEvent.click(screen.getByRole('button', { name: /import sae/i }));
}

describe('SAEsPanel import from file', () => {
  beforeEach(() => useSAEsStore.setState({ saes: [], error: null } as never));

  it('posts one import with the path, name, layer and the backend default format', async () => {
    const net = world();
    render(<SAEsPanel />);
    await fill();
    await waitFor(() => expect(net.to('POST', '/saes/import/file')).toHaveLength(1));
    expect(net.to('POST', '/saes/import/file')[0].body).toEqual({
      file_path: '/data/saes/l3', name: 'my sae', format: 'community_standard', layer: 3,
    });
    await screen.findByText(/imported my sae/i);
    expect(net.unmatched.filter((c) => c.method !== 'GET')).toEqual([]);
  });

  it('shows the server refusal of a path outside the data directories', async () => {
    world(400, { detail: 'path outside the trusted data roots' });
    render(<SAEsPanel />);
    await fill();
    expect((await screen.findAllByText(/outside the trusted data roots/i)).length).toBeGreaterThan(0);
  });
});
