/**
 * ENH-014 PW3a FR-3a.1 (sweep B 8, 9): Cancel on a running activation extraction and Retry on a failed one, through
 * `modelsStore.cancelExtractionAction` / `retryExtractionAction` (which had no caller) and the real API client.
 * Each test asserts the method, path and JSON body of exactly ONE request to the route (FR-3.0.6).
 *
 * Controls (PW3a record): the Cancel button's onClick emptied, and the Retry button's onClick emptied: each red here.
 */
import { describe, it, expect, beforeEach, vi } from 'vitest';
import { screen, fireEvent, waitFor } from '@testing-library/react';
import { renderWithProviders as render } from '../../test/renderWithProviders';
import { installFetchRecorder } from '../../test/fetchRecorder';
import { ExtractionListModal } from './ExtractionListModal';
import { useModelsStore } from '../../stores/modelsStore';
import { useDatasetsStore } from '../../stores/datasetsStore';

const model = { id: 'm_1', name: 'tiny', status: 'ready' } as never;

function row(id: string, status: string) {
  return {
    extraction_id: id, model_id: 'm_1', dataset_id: 'ds_1', status,
    layer_indices: [3], hook_types: ['residual'], max_samples: 10, created_at: '2026-11-30T00:00:00',
  };
}

function world() {
  return installFetchRecorder([
    { method: 'GET', path: '/models/m_1/extractions',
      body: { model_id: 'm_1', model_name: 'tiny', count: 2,
              extractions: [row('ext_running', 'extracting'), row('ext_failed', 'failed'), row('ext_done', 'completed')] } },
    { method: 'POST', path: '/models/m_1/extractions/ext_running/cancel',
      body: { extraction_id: 'ext_running', status: 'cancelled', message: 'ok' } },
    { method: 'POST', path: '/models/m_1/extractions/ext_failed/retry',
      body: { original_extraction_id: 'ext_failed', new_extraction_id: 'ext_new', job_id: 'j', status: 'queued', message: 'ok' } },
  ]);
}

describe('ExtractionListModal cancel and retry', () => {
  beforeEach(() => {
    useModelsStore.setState({ models: [model] } as never);
    useDatasetsStore.setState({ datasets: [{ id: 'ds_1', name: 'ds' }] } as never);
    vi.spyOn(window, 'confirm').mockReturnValue(true);
  });

  it('offers Cancel only on the running extraction and Retry only on the failed one', async () => {
    world();
    render(<ExtractionListModal model={model} onClose={vi.fn()} onSelectExtraction={vi.fn()} />);
    await screen.findByText('ext_running');
    expect(screen.getAllByRole('button', { name: /^cancel$/i })).toHaveLength(1);
    expect(screen.getAllByRole('button', { name: /^retry$/i })).toHaveLength(1);
  });

  it('Cancel posts one cancel request for that extraction, with no body', async () => {
    const net = world();
    render(<ExtractionListModal model={model} onClose={vi.fn()} onSelectExtraction={vi.fn()} />);
    await screen.findByText('ext_running');
    fireEvent.click(screen.getByRole('button', { name: /^cancel$/i }));
    await waitFor(() => expect(net.to('POST', /\/cancel$/)).toHaveLength(1));
    expect(net.to('POST', /\/cancel$/)).toEqual([
      { method: 'POST', path: '/models/m_1/extractions/ext_running/cancel', query: '', body: undefined },
    ]);
    expect(window.confirm).toHaveBeenCalledWith(expect.stringContaining('discarded'));
    expect(net.unmatched).toEqual([]);
  });

  it('Cancel sends nothing when the operator does not confirm', async () => {
    const net = world();
    vi.mocked(window.confirm).mockReturnValue(false);
    render(<ExtractionListModal model={model} onClose={vi.fn()} onSelectExtraction={vi.fn()} />);
    await screen.findByText('ext_running');
    fireEvent.click(screen.getByRole('button', { name: /^cancel$/i }));
    await new Promise((r) => setTimeout(r, 20));
    expect(net.to('POST', /\/cancel$/)).toEqual([]);
  });

  it('Retry posts one retry request with an empty body (the original settings)', async () => {
    const net = world();
    render(<ExtractionListModal model={model} onClose={vi.fn()} onSelectExtraction={vi.fn()} />);
    await screen.findByText('ext_running');
    fireEvent.click(screen.getByRole('button', { name: /^retry$/i }));
    await waitFor(() => expect(net.to('POST', /\/retry$/)).toHaveLength(1));
    expect(net.to('POST', /\/retry$/)).toEqual([
      { method: 'POST', path: '/models/m_1/extractions/ext_failed/retry', query: '', body: {} },
    ]);
    expect(net.unmatched).toEqual([]);
  });
});
