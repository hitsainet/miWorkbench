/**
 * Batch score beside the single score box (ENH-014 PW3c FR-3c.13, sweep B 65): paste several texts, one per line;
 * each becomes one queued forward pass (`POST /probes/{id}/score-batch`, capped by the runtime setting
 * `probe_score_batch_cap`, which the server enforces). The results are read back on request, each through the
 * single score's read; the verdict is the server's (`fires`), never recomputed here.
 */
import { useState } from 'react';

import { probeMonitorsApi } from '../../api/probeMonitors';
import type { ProbeScoreTask } from '../../types/probeMonitor';

const verdict = (fires: boolean | null | undefined) => (fires == null ? 'no bar yet' : fires ? 'fires' : 'does not fire');

export function ProbeBatchScore({ probeId }: { probeId: string }) {
  const [text, setText] = useState('');
  const [busy, setBusy] = useState(false);
  const [queued, setQueued] = useState<{ texts: string[]; tasks: { index: number; task_id: string }[] } | null>(null);
  const [results, setResults] = useState<ProbeScoreTask[]>([]);
  const [error, setError] = useState<string | null>(null);
  const lines = text.split('\n').map((line) => line.trim()).filter(Boolean);

  return (
    <section className="mt-4 rounded-card border border-slate-700 bg-slate-950/40 p-3 text-xs text-slate-300" aria-label="Score several texts">
      <p className="text-sm font-medium text-slate-200">Score several texts</p>
      <label className="mt-1 block">
        Texts, one per line
        <textarea
          rows={4}
          aria-label="Batch score texts"
          value={text}
          onChange={(e) => setText(e.target.value)}
          className="mt-1 w-full rounded-control border border-slate-600 bg-slate-950 px-2 py-1.5 text-xs text-slate-200"
        />
      </label>
      <button
        type="button"
        disabled={busy || lines.length === 0}
        className="mt-2 rounded-control border border-emerald-700 px-2 py-1 text-xs text-emerald-200 disabled:cursor-not-allowed disabled:border-slate-700 disabled:text-slate-500"
        onClick={async () => {
          setBusy(true);
          setError(null);
          setResults([]);
          try {
            const answer = await probeMonitorsApi.scoreBatch(probeId, lines.map((line) => ({ text: line })));
            setQueued({ texts: lines, tasks: answer.tasks });
          } catch (e) {
            setError(e instanceof Error ? e.message : String(e));
          } finally {
            setBusy(false);
          }
        }}
      >
        {busy ? 'Queueing…' : `Score ${lines.length || 'no'} text(s)`}
      </button>
      {error ? <p role="alert" className="mt-1 text-red-400">{error}</p> : null}
      {queued ? (
        <div className="mt-2" data-testid="batch-score-queued">
          <p>
            {queued.tasks.length} score task(s) queued.{' '}
            <button
              type="button"
              className="text-sky-400 underline"
              onClick={async () => {
                try {
                  setResults(await Promise.all(queued.tasks.map((t) => probeMonitorsApi.getScoreResult(probeId, t.task_id))));
                } catch (e) {
                  setError(e instanceof Error ? e.message : String(e));
                }
              }}
            >
              Read results
            </button>
          </p>
          {results.length ? (
            <ul aria-label="Batch score results">
              {results.map((r, i) => (
                <li key={r.task_id} data-testid={`batch-score-${i}`}>
                  <span className="text-slate-400">{queued.texts[queued.tasks[i]?.index ?? i]}</span>:{' '}
                  {r.status === 'SUCCESS' && r.result
                    ? `${r.result.aggregate.toFixed(3)} (${verdict(r.result.fires)})`
                    : r.status === 'FAILURE'
                      ? `failed: ${r.error || 'the scoring task failed'}`
                      : `${r.status}: queued or running`}
                </li>
              ))}
            </ul>
          ) : null}
        </div>
      ) : null}
    </section>
  );
}
