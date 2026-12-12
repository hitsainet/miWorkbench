/**
 * ENH-014 PW3b (FR-3b.12; sweep row A 9): the member-pair drill-down is MOUNTED on a cluster-to-cluster candidate of a
 * discovery run, with the run's capture, and calls the API once with the edge. Control: the mount line in
 * CircuitsPanel removed → red.
 */
import { describe, it, expect, vi, beforeEach } from 'vitest';
import { fireEvent, render, screen, waitFor } from '@testing-library/react';

vi.mock('../../api/circuits', () => ({
  circuitsApi: {
    list: vi.fn(), get: vi.fn(), exportUrl: vi.fn(() => '#'), listCaptures: vi.fn(), listDiscoveries: vi.fn(),
    getDiscovery: vi.fn(), buildFromDiscovery: vi.fn(), importDefinition: vi.fn(), listManifests: vi.fn(),
  },
  refineClusterEdge: vi.fn(),
}));

import { circuitsApi, refineClusterEdge } from '../../api/circuits';
import { CircuitsPanel } from './CircuitsPanel';

const api = circuitsApi as unknown as Record<string, ReturnType<typeof vi.fn>>;
const refine = refineClusterEdge as unknown as ReturnType<typeof vi.fn>;

const RUN = {
  id: 'run-abcdef12', capture_run_id: 'cap-7', status: 'completed', progress: 100, params: null, report: null,
  candidate_count: 1,
  candidates: [{
    up: { layer: 3, feature_idx: null, cluster_profile_id: 'cp_up', cluster_name: 'Up' },
    down: { layer: 7, feature_idx: null, cluster_profile_id: 'cp_down', cluster_name: 'Down' },
    granularity: 'cluster', stats: { pmi: 1.2, support: 30, null_pct: 99 }, replicated_heldout: true,
    attribution: null, orderings: null,
  }],
  attribution_status: null, validation_status: null, created_at: '', updated_at: '',
};

beforeEach(() => {
  vi.clearAllMocks();
  api.list.mockResolvedValue({ circuits: [], total: 0 });
  api.listCaptures.mockResolvedValue({ captures: [] });
  api.listDiscoveries.mockResolvedValue({ discoveries: [RUN] });
  api.getDiscovery.mockResolvedValue(RUN);
  api.listManifests.mockResolvedValue({ manifests: [] });
  refine.mockResolvedValue({
    members_tested: { up: 1, down: 1 }, pairs_tested: 1, null_capped: false, member_pairs: [], excluded_members: [],
    replication_rate: { tested: 0, replicated: 0 }, evidence_note: 'association only',
  });
});

describe('the member-pair drill-down on a discovery run', () => {
  it('is offered on a cluster-to-cluster candidate and sends the edge once', async () => {
    render(<CircuitsPanel />);
    fireEvent.click(await screen.findByText('Open discovery runs'));
    fireEvent.click(await screen.findByText('run-abcd'));
    fireEvent.click(await screen.findByText('Member pairs'));
    await waitFor(() => expect(refine).toHaveBeenCalledTimes(1));
    expect(refine).toHaveBeenCalledWith({
      capture_run_id: 'cap-7', up_cluster_profile_id: 'cp_up', up_layer: 3, down_cluster_profile_id: 'cp_down',
      down_layer: 7,
    });
  });
});
