/**
 * ENH-014 PW3a FR-3a.7 (sweep B 11, 13): "Compute dashboard data" in the Push dialog
 * (`POST /neuronpedia/compute-dashboard-data`, `api/neuronpedia.computeDashboardData`, which had no caller) and Delete
 * on the export history (`DELETE /neuronpedia/export/{job_id}`, `neuronpediaExportStore.deleteExport`, which had no
 * caller), through the real store and API client: exactly ONE request each, method, path and body (FR-3.0.6).
 *
 * Controls (PW3a record): the compute button's onClick emptied; the Delete button's onClick emptied: each red here.
 */
import { describe, it, expect, beforeEach, vi } from 'vitest';
import { screen, fireEvent, waitFor } from '@testing-library/react';
import { renderWithProviders as render } from '../../test/renderWithProviders';
import { installFetchRecorder } from '../../test/fetchRecorder';
import { PushToNeuronpedia } from './PushToNeuronpedia';
import { ExportToNeuronpedia } from './ExportToNeuronpedia';
import { useNeuronpediaExportStore } from '../../stores/neuronpediaExportStore';

const sae = { id: 'sae_1', name: 'L3 SAE', status: 'ready' } as never;

function world() {
  return installFetchRecorder([
    { method: 'GET', path: '/neuronpedia/local-status', body: { configured: true, db_url_set: true, connected: true } },
    { method: 'POST', path: '/neuronpedia/compute-dashboard-data',
      body: { job_id: 'job_9', features_computed: 0, status: 'queued', message: 'Dashboard data computation queued' } },
    { method: 'DELETE', path: '/neuronpedia/export/npx_done', body: { message: 'Export job npx_done deleted' } },
  ]);
}

describe('Neuronpedia dashboard data and export delete', () => {
  beforeEach(() => {
    vi.spyOn(window, 'confirm').mockReturnValue(true);
    useNeuronpediaExportStore.setState({
      currentJob: null, error: null,
      exportJobs: [
        { id: 'npx_done', saeId: 'sae_1', status: 'completed', createdAt: '2026-11-30T00:00:00', featureCount: 10 },
        { id: 'npx_running', saeId: 'sae_1', status: 'computing', createdAt: '2026-11-30T00:00:00', featureCount: 10 },
      ],
    } as never);
  });

  it('Compute dashboard data posts one request for every feature of the SAE', async () => {
    const net = world();
    render(<PushToNeuronpedia sae={sae} isOpen onClose={vi.fn()} />);
    fireEvent.click(await screen.findByRole('button', { name: /compute dashboard data/i }));
    await waitFor(() => expect(net.to('POST', '/neuronpedia/compute-dashboard-data')).toHaveLength(1));
    expect(net.to('POST', '/neuronpedia/compute-dashboard-data')[0].body).toEqual({
      sae_id: 'sae_1', include_logit_lens: true, include_histograms: true, include_top_tokens: true, force_recompute: false,
    });
    expect(window.confirm).toHaveBeenCalledWith(expect.stringContaining('GPU'));
    await screen.findByText('Dashboard data computation queued');
    expect(net.unmatched.filter((c) => c.method !== 'GET')).toEqual([]);
  });

  it('Compute dashboard data sends nothing unless confirmed', async () => {
    const net = world();
    vi.mocked(window.confirm).mockReturnValue(false);
    render(<PushToNeuronpedia sae={sae} isOpen onClose={vi.fn()} />);
    fireEvent.click(await screen.findByRole('button', { name: /compute dashboard data/i }));
    await new Promise((r) => setTimeout(r, 20));
    expect(net.to('POST', '/neuronpedia/compute-dashboard-data')).toEqual([]);
  });

  it('Delete is offered on a finished export only and sends one DELETE', async () => {
    const net = world();
    render(<ExportToNeuronpedia sae={sae} isOpen onClose={vi.fn()} />);
    const deletes = await screen.findAllByRole('button', { name: /^delete$/i });
    expect(deletes).toHaveLength(1); // the running export offers none
    fireEvent.click(deletes[0]);
    await waitFor(() => expect(net.to('DELETE', /^\/neuronpedia\/export\//)).toHaveLength(1));
    expect(net.to('DELETE', /^\/neuronpedia\/export\//)[0]).toEqual({
      method: 'DELETE', path: '/neuronpedia/export/npx_done', query: '', body: undefined,
    });
    await waitFor(() => expect(useNeuronpediaExportStore.getState().exportJobs.map((j) => j.id)).toEqual(['npx_running']));
  });
});
