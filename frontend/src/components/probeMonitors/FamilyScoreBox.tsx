/**
 * "Score text" with the whole family (ENH-014 PW3c FR-3c.11, sweep B 21): one input per line, one queued task per
 * input, each scoring every member of the default blend set with one model load. The results are read back on
 * request; every number and every verdict is the server's.
 */
import { useState } from 'react';

import { useProbeFamiliesStore } from '../../stores/probeFamiliesStore';
import type { FamilyScoreQueued, FamilyScoreTaskResult } from '../../types/probeFamily';

const fired = (fires: boolean | null) => (fires == null ? 'no bar yet' : fires ? 'fires' : 'does not fire');

export function FamilyScoreBox({ behaviourKey, model }: { behaviourKey: string; model: string | null }) {
  const { scoreFamilyBatch, readFamilyScores, busy } = useProbeFamiliesStore();
  const [text, setText] = useState('');
  const [queued, setQueued] = useState<{ texts: string[]; answer: FamilyScoreQueued } | null>(null);
  const [results, setResults] = useState<FamilyScoreTaskResult[]>([]);
  const lines = text.split('\n').map((line) => line.trim()).filter(Boolean);

  return (
    <section aria-label="Score text with the family" className="space-y-1 text-xs text-slate-300">
      <h5 className="font-semibold text-slate-200">Score text with the family</h5>
      <label className="block">
        Texts, one per line
        <textarea
          aria-label="Family score texts"
          rows={3}
          value={text}
          onChange={(e) => setText(e.target.value)}
          className="mt-1 w-full rounded-control border border-slate-700 bg-slate-900 text-xs"
        />
      </label>
      <button
        type="button"
        disabled={busy || lines.length === 0}
        className="rounded-control border border-emerald-700 px-2 py-1 text-emerald-200 disabled:text-slate-500"
        onClick={async () => {
          setResults([]);
          const answer = await scoreFamilyBatch(behaviourKey, model, lines);
          if (answer) setQueued({ texts: lines, answer });
        }}
      >
        Score {lines.length || 'no'} text(s)
      </button>
      <p className="text-[11px] text-slate-500">Queues GPU work: every member scores every text.</p>
      {queued ? (
        <div data-testid="family-score-queued">
          <p>
            {queued.answer.submitted} task(s) queued on {queued.answer.model ?? 'the family model'} for{' '}
            {queued.answer.members.length} member(s).{' '}
            <button
              type="button"
              className="text-sky-400 underline"
              onClick={async () => setResults(await readFamilyScores(behaviourKey, queued.answer.tasks.map((t) => t.task_id)))}
            >
              Read results
            </button>
          </p>
          {results.length ? (
            <ul aria-label="Family score results">
              {results.map((r, i) => (
                <li key={r.task_id} data-testid={`family-score-${i}`}>
                  <span className="text-slate-400">{queued.texts[queued.answer.tasks[i]?.index ?? i]}</span>:{' '}
                  {r.status === 'SUCCESS' && r.result
                    ? r.result.members.map((m) => `${m.probe_id} ${m.aggregate.toFixed(3)} (${fired(m.fires)})`).join('; ')
                    : r.status === 'FAILURE'
                      ? `failed: ${r.error ?? 'the scoring task failed'}`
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
