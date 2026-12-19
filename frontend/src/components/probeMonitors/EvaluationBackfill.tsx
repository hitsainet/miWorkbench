/**
 * "Backfill truncation" on an evaluation recorded before ENH-010 G5 (ENH-014 PW3c FR-3c.12, sweep B 60). CPU only:
 * the server re-renders every stored row and writes the truncation mask only when every row gives the same
 * scored-token count, then recomputes the rung; otherwise it refuses with the counts and writes nothing.
 */
import { useState } from 'react';

import { probeMonitorsApi, type TruncationBackfill } from '../../api/probeMonitors';
import type { ProbeEvaluation } from '../../types/probeMonitor';

interface Props {
  probeId: string;
  evaluation: ProbeEvaluation;
  onDone: () => void;
}

export function EvaluationBackfill({ probeId, evaluation, onDone }: Props) {
  const [busy, setBusy] = useState(false);
  const [answer, setAnswer] = useState<TruncationBackfill | null>(null);
  const [error, setError] = useState<string | null>(null);

  if (evaluation.metrics?.truncation && !answer) return null;
  return (
    <div className="flex flex-wrap items-center gap-2 text-xs text-slate-300" data-testid="evaluation-backfill">
      <span className="text-amber-300">This evaluation has no truncation record (recorded before it was kept).</span>
      <button type="button" disabled={busy} className="underline"
        onClick={async () => {
          setBusy(true);
          setError(null);
          try {
            setAnswer(await probeMonitorsApi.backfillTruncation(probeId, evaluation.id));
            onDone();
          } catch (e) {
            setError(e instanceof Error ? e.message : String(e));
          } finally {
            setBusy(false);
          }
        }}>
        Backfill truncation
      </button>
      {answer ? (
        <span role="status">
          {answer.status === 'already_recorded'
            ? 'Already recorded.'
            : `Backfilled: ${answer.truncated ?? 0} of ${answer.rows ?? 0} rows were cut at the length limit; the rung was recomputed.`}
        </span>
      ) : null}
      {error ? <span role="alert" className="text-red-400">{error}</span> : null}
    </div>
  );
}
