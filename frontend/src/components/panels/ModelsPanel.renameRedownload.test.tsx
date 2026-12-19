/**
 * ENH-014 PW3a FR-3a.2 (sweep B 3, 10): Rename (`PATCH /models/{id}` `{name}`, `api/models.ts updateModel`, which
 * had no caller) and Re-download (`POST /models/{id}/redownload` `{quantization}`) from the Models panel, through the
 * real store and API client. Each asserts the method, path and JSON body of exactly ONE request (FR-3.0.6).
 *
 * Controls (PW3a record): ModelsPanel's `onRename={handleRename}` removed, and `onRedownload={handleRedownload}`
 * removed: each red here.
 */
import { describe, it, expect, beforeEach, vi } from 'vitest';
import { screen, fireEvent, waitFor } from '@testing-library/react';
import { renderWithProviders as render } from '../../test/renderWithProviders';
import { installFetchRecorder } from '../../test/fetchRecorder';
import { ModelsPanel } from './ModelsPanel';
import { useModelsStore } from '../../stores/modelsStore';

const ready = {
  id: 'm_1', name: 'tiny-llama', repo_id: 'org/tiny', status: 'ready', quantization: 'FP16',
  params_count: 1000, created_at: '2026-11-30T00:00:00',
};

function world() {
  return installFetchRecorder([
    { method: 'GET', path: '/models', body: { data: [ready] } },
    { method: 'PATCH', path: '/models/m_1', body: { ...ready, name: 'renamed' } },
    { method: 'POST', path: '/models/m_1/redownload', status: 202,
      body: { model_id: 'm_1', old_quantization: 'FP16', new_quantization: 'Q8', status: 'downloading' } },
  ]);
}

describe('ModelsPanel rename and re-download', () => {
  beforeEach(() => {
    useModelsStore.setState({ models: [], error: null } as never);
    vi.spyOn(window, 'confirm').mockReturnValue(true);
  });

  it('Rename sends one PATCH carrying only the new name', async () => {
    const net = world();
    render(<ModelsPanel />);
    fireEvent.click(await screen.findByRole('button', { name: /^rename$/i }));
    fireEvent.change(screen.getByLabelText(/new name/i), { target: { value: 'renamed' } });
    fireEvent.click(screen.getByRole('button', { name: /save name/i }));
    await waitFor(() => expect(net.to('PATCH', '/models/m_1')).toHaveLength(1));
    expect(net.to('PATCH', '/models/m_1')[0]).toEqual({ method: 'PATCH', path: '/models/m_1', query: '', body: { name: 'renamed' } });
    await screen.findByText('renamed');
    expect(net.unmatched.filter((c) => c.method !== 'GET')).toEqual([]);
  });

  it('Re-download sends one POST with the chosen quantization, after a confirmation naming the deleted files', async () => {
    const net = world();
    render(<ModelsPanel />);
    fireEvent.click(await screen.findByRole('button', { name: /^re-download$/i }));
    fireEvent.change(screen.getByLabelText(/^quantization$/i), { target: { value: 'Q8' } });
    fireEvent.click(screen.getByRole('button', { name: /start re-download/i }));
    await waitFor(() => expect(net.to('POST', '/models/m_1/redownload')).toHaveLength(1));
    expect(net.to('POST', '/models/m_1/redownload')[0].body).toEqual({ quantization: 'Q8' });
    expect(window.confirm).toHaveBeenCalledWith(expect.stringContaining('deleted'));
    expect(net.unmatched.filter((c) => c.method !== 'GET')).toEqual([]);
  });

  it('Re-download sends nothing when the operator does not confirm', async () => {
    const net = world();
    vi.mocked(window.confirm).mockReturnValue(false);
    render(<ModelsPanel />);
    fireEvent.click(await screen.findByRole('button', { name: /^re-download$/i }));
    fireEvent.click(screen.getByRole('button', { name: /start re-download/i }));
    await new Promise((r) => setTimeout(r, 20));
    expect(net.to('POST', '/models/m_1/redownload')).toEqual([]);
  });
});
