/**
 * RefineClusterEdge (ENH-014 PW3b, FR-3b.12; sweep row A 9) — the member-pair drill-down on one cluster-to-cluster
 * discovery candidate (Appendix A.4). The route existed with a parity reason that said "UI drill-down"; the
 * drill-down did not exist.
 *
 * A cluster edge's figure was measured on a max over members, so it cannot be apportioned to member pairs by
 * arithmetic; this MEASURES each pair (one `POST /circuit-discovery/refine-cluster-edge`, CPU statistics over the
 * stored capture, nothing written). The result is association evidence (rung 1 at best), and the copy says so
 * (IDL-35: "causal" only from rung 2).
 */

import { useState } from 'react';
import { ClusterEdgeRefinement, refineClusterEdge } from '../../api/circuits';
import type { DiscoveryNodeRef } from '../../types/circuits';

export function RefineClusterEdge({
  captureRunId,
  up,
  down,
}: {
  captureRunId: string;
  up: DiscoveryNodeRef;
  down: DiscoveryNodeRef;
}) {
  const [result, setResult] = useState<ClusterEdgeRefinement | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [running, setRunning] = useState(false);

  if (!up.cluster_profile_id || !down.cluster_profile_id) return null;

  const run = async () => {
    setRunning(true);
    setError(null);
    try {
      setResult(
        await refineClusterEdge({
          capture_run_id: captureRunId,
          up_cluster_profile_id: up.cluster_profile_id as string,
          up_layer: up.layer,
          down_cluster_profile_id: down.cluster_profile_id as string,
          down_layer: down.layer,
        }),
      );
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Refinement failed');
    } finally {
      setRunning(false);
    }
  };

  return (
    <div className="mt-1 font-sans whitespace-normal">
      <button
        onClick={() => void run()}
        disabled={running}
        className="text-[10px] text-violet-400 underline hover:text-violet-300 disabled:opacity-50"
      >
        {running ? 'Measuring member pairs…' : 'Member pairs'}
      </button>
      {error && <p className="text-[10px] text-red-400">{error}</p>}
      {result && (
        <div className="mt-1 space-y-1 text-[10px] text-slate-600 dark:text-slate-400" aria-label="Member pairs">
          <p>
            {result.member_pairs.length} of {result.pairs_tested} pairs survive
            {result.null_capped ? ' (null test capped: a subset)' : ''}; replicated{' '}
            {result.replication_rate.replicated}/{result.replication_rate.tested} held-out.
          </p>
          <ul>
            {result.member_pairs.map((p) => (
              <li key={`${p.up.feature_idx}-${p.down.feature_idx}`} className="font-mono">
                f{p.up.feature_idx} → f{p.down.feature_idx}: PMI {p.stats.pmi.toFixed(2)}, support {p.stats.n_ud}
                {p.replicated ? ', replicated' : ''}
              </li>
            ))}
          </ul>
          {result.excluded_members.length > 0 && (
            <p>Not tested (below the support floor): {result.excluded_members.map((m) => `f${m.feature_idx}`).join(', ')}</p>
          )}
          <p className="italic">{result.evidence_note}</p>
        </div>
      )}
    </div>
  );
}
