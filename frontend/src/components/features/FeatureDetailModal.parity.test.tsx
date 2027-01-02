/**
 * ENH-014 PW3a FR-3a.9 and FR-3a.10 (sweep A 77, A 56), through the real hook, API client and modal:
 *  - "Run NLP analysis" on the NLP tab queues the analysis of THIS feature: `POST /features/{id}/analyze-nlp`, no body;
 *  - "Cancel" beside a running enhanced-labeling job: `POST /enhanced-labeling/{job_id}/cancel`, no body (the job was
 *    startable and not stoppable from the UI); not offered once the job is done.
 * Each asserts the method, path and body of exactly ONE request (FR-3.0.6).
 *
 * Controls (PW3a record): the Run button's onClick emptied; the Cancel button's onClick emptied: each red here.
 */
import { describe, it, expect, vi } from 'vitest';
import { screen, fireEvent, waitFor } from '@testing-library/react';
import { renderWithProviders as render } from '../../test/renderWithProviders';
import { installFetchRecorder } from '../../test/fetchRecorder';
import { FeatureDetailModal } from './FeatureDetailModal';
import { useFeaturesStore } from '../../stores/featuresStore';

function seed() {
  const now = new Date().toISOString();
  useFeaturesStore.setState({
    selectedFeature: {
      id: 'feat_1', neuron_index: 7, name: 'a label', description: null, label_source: 'auto',
      activation_frequency: 0.4, max_activation: 5, mean_activation: 2, is_favorite: false, star_color: null,
      notes: null, created_at: now, updated_at: now,
    },
    featureExamples: [],
    fetchFeatureDetail: vi.fn().mockResolvedValue(undefined),
    fetchFeatureExamples: vi.fn().mockResolvedValue(undefined),
    setStarColor: vi.fn().mockResolvedValue(undefined),
  } as never);
}

const job = (status: string) => ({
  id: 'elj_1', feature_id: 'feat_1', status, phase: status === 'running' ? 'pass1' : null,
  examples_completed: 2, examples_total: 10, created_at: '2026-11-30T00:00:00',
});

function world(latestStatus: string | null) {
  return installFetchRecorder([
    { method: 'GET', path: '/features/feat_1/label/enhanced/latest', body: latestStatus ? job(latestStatus) : null },
    { method: 'POST', path: '/features/feat_1/analyze-nlp', status: 202,
      body: { task_id: 't1', extraction_job_id: 'extr_1', status: 'queued', message: 'NLP analysis queued for feature feat_1' } },
    { method: 'POST', path: '/enhanced-labeling/elj_1/cancel', body: { id: 'elj_1', status: 'cancelled', message: 'stopping' } },
  ]);
}

describe('FeatureDetailModal: one-feature NLP run and enhanced-labeling cancel', () => {
  it('Run NLP analysis posts one request for this feature, with no body', async () => {
    seed();
    const net = world(null);
    render(<FeatureDetailModal featureId="feat_1" trainingId={null} onClose={vi.fn()} />);
    fireEvent.click(screen.getByRole('button', { name: /nlp analysis/i }));
    fireEvent.click(screen.getByRole('button', { name: /run nlp analysis/i }));
    await waitFor(() => expect(net.to('POST', /analyze-nlp$/)).toHaveLength(1));
    expect(net.to('POST', /analyze-nlp$/)).toEqual([
      { method: 'POST', path: '/features/feat_1/analyze-nlp', query: '', body: undefined },
    ]);
    await screen.findByText('NLP analysis queued for feature feat_1');
    expect(net.unmatched.filter((c) => c.method !== 'GET')).toEqual([]);
  });

  it('Cancel on a running enhanced-labeling job posts one cancel and shows it cancelled', async () => {
    seed();
    const net = world('running');
    render(<FeatureDetailModal featureId="feat_1" trainingId={null} onClose={vi.fn()} />);
    fireEvent.click(await screen.findByRole('button', { name: /^cancel$/i }));
    await waitFor(() => expect(net.to('POST', /\/cancel$/)).toHaveLength(1));
    expect(net.to('POST', /\/cancel$/)).toEqual([
      { method: 'POST', path: '/enhanced-labeling/elj_1/cancel', query: '', body: undefined },
    ]);
    await screen.findByText('Enhanced labeling cancelled');
    expect(screen.queryByRole('button', { name: /^cancel$/i })).not.toBeInTheDocument();
  });

  it('offers no Cancel when the latest job has finished', async () => {
    seed();
    const net = world('completed');
    render(<FeatureDetailModal featureId="feat_1" trainingId={null} onClose={vi.fn()} />);
    await waitFor(() => expect(net.to('GET', '/features/feat_1/label/enhanced/latest')).toHaveLength(1));
    await new Promise((r) => setTimeout(r, 20));
    expect(screen.queryByRole('button', { name: /^cancel$/i })).not.toBeInTheDocument();
  });
});
