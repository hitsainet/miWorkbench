/**
 * ENH-014 PW3b (FR-3b.12; sweep row A 9): the member-pair drill-down sends ONE
 * `POST /api/v1/circuit-discovery/refine-cluster-edge` naming the two clusters and their layers, and renders the
 * measured pairs with the association-only note. A feature-level endpoint shows no drill-down.
 */
import { describe, it, expect, beforeEach } from 'vitest';
import { fireEvent, render, screen } from '@testing-library/react';
import { RefineClusterEdge } from './RefineClusterEdge';
import { recordFetch } from '../../test/recordFetch';

const ANSWER = {
  members_tested: { up: 2, down: 2 }, pairs_tested: 3, null_capped: false,
  member_pairs: [{ up: { layer: 3, feature_idx: 11 }, down: { layer: 7, feature_idx: 22 },
    stats: { pmi: 2.5, lift: 3, n_ud: 40, n_up: 50, n_down: 60, n_tokens: 1000, spearman: null },
    p_value: 0.01, pooled_p: 0.01, replicated: true }],
  excluded_members: [{ layer: 3, feature_idx: 12, reason: 'below support floor' }],
  replication_rate: { tested: 1, replicated: 1 },
  evidence_note: 'Tier-1 association statistics restricted to the two clusters.',
};

let rec: ReturnType<typeof recordFetch>;
beforeEach(() => {
  rec = recordFetch(() => ({ body: ANSWER }));
});

describe('RefineClusterEdge', () => {
  it('posts the edge once and shows each measured pair', async () => {
    render(<RefineClusterEdge captureRunId="cap-1" up={{ layer: 3, cluster_profile_id: 'cp_u' }}
      down={{ layer: 7, cluster_profile_id: 'cp_d' }} />);
    fireEvent.click(screen.getByText('Member pairs'));
    await screen.findByText(/f11 → f22/);
    expect(rec.writes()).toEqual([{
      method: 'POST', path: '/api/v1/circuit-discovery/refine-cluster-edge',
      body: { capture_run_id: 'cap-1', up_cluster_profile_id: 'cp_u', up_layer: 3, down_cluster_profile_id: 'cp_d',
        down_layer: 7 },
    }]);
    expect(screen.getByText(/association statistics/)).toBeInTheDocument();
    expect(screen.getByText(/f12/)).toBeInTheDocument();
  });

  it('offers nothing for a feature-level endpoint', () => {
    const { container } = render(<RefineClusterEdge captureRunId="cap-1" up={{ layer: 3, feature_idx: 1 }}
      down={{ layer: 7, cluster_profile_id: 'cp_d' }} />);
    expect(container).toBeEmptyDOMElement();
    expect(rec.calls).toHaveLength(0);
  });
});
