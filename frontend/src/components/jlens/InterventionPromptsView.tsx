/**
 * Demo gaps G2 and G3 (2026-12-19): a credited intervention run's prompts, one row each, and a re-run on them.
 *
 * The UI twin of `get_jlens_intervention_prompts`, `delete_jlens_intervention_prompts` and
 * `run_jlens_intervention(prompts_from_record_key=...)`. The prompts are kept beside the lens, never in its published
 * `interventions.json`; a run made before they were kept answers 404 and says so.
 */

import { useCallback, useEffect, useState } from 'react';
import { jlensApi } from '../../api/jlens';
import type { JLensInterventionPromptRow, JLensInterventionPromptsPage, JLensRerunRecipe } from '../../types/jlens';

const PAGE = 50;

type PromptsApi = Pick<typeof jlensApi, 'getInterventionPrompts' | 'deleteInterventionPrompts' | 'intervene'>;

interface InterventionPromptsViewProps {
  recordKey: string;
  modelId: string;
  /** The lens the run was credited to: a re-run is credited to it again. */
  slug: string;
  rerun?: JLensRerunRecipe | null;
  api?: PromptsApi;
}

function rank(r: number | null) {
  return r === null ? '>50' : String(r);
}

function hits(top1: boolean | null, top5: boolean | null) {
  return top1 ? 'top-1' : top5 ? 'top-5' : '—';
}

export function InterventionPromptsView({ recordKey, modelId, slug, rerun, api = jlensApi }: InterventionPromptsViewProps) {
  const [page, setPage] = useState<JLensInterventionPromptsPage | null>(null);
  const [offset, setOffset] = useState(0);
  const [error, setError] = useState<string | null>(null);
  const [extra, setExtra] = useState('');
  const [started, setStarted] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  const read = useCallback(async () => {
    setError(null);
    try {
      setPage(await api.getInterventionPrompts(recordKey, offset, PAGE));
    } catch (err) {
      setPage(null);
      setError(err instanceof Error ? err.message : 'Could not read the prompts.');
    }
  }, [api, recordKey, offset]);

  useEffect(() => {
    void read();
  }, [read]);

  const remove = async () => {
    setBusy(true);
    try {
      await api.deleteInterventionPrompts(recordKey);
      setPage(null);
      setError('The kept prompts were deleted; the record and its figures stay.');
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Could not delete the prompts.');
    } finally {
      setBusy(false);
    }
  };

  const runAgain = async () => {
    if (!rerun || !page || page.rows.length === 0) return;
    setBusy(true);
    try {
      const more = extra
        .split('\n')
        .map((p) => p.trim())
        .filter(Boolean);
      const accepted = await api.intervene({
        model_id: modelId,
        // Required by the route and ignored when prompts are given: the run's first prompt.
        prompt: page.rows[0].prompt,
        primitive: rerun.primitive,
        layers: rerun.layers,
        direction_token: rerun.direction_token,
        ...(rerun.target_token ? { target_token: rerun.target_token } : {}),
        ...(rerun.strength !== null ? { strength: rerun.strength } : {}),
        ...(rerun.k !== null ? { k: rerun.k } : {}),
        ...(rerun.control_seed !== null ? { control_seed: rerun.control_seed } : {}),
        ...(rerun.direction_basis ? { direction_basis: rerun.direction_basis } : {}),
        ...(rerun.positions !== null ? { positions: rerun.positions } : {}),
        artifact_id: slug,
        prompts_from_record_key: recordKey,
        ...(more.length ? { prompts: more } : {}),
      });
      setStarted(accepted.task_id);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'The re-run was refused.');
    } finally {
      setBusy(false);
    }
  };

  const row = (r: JLensInterventionPromptRow) => (
    <tr key={r.index} data-testid={`jlens-prompts-row-${r.index}`} className="align-top">
      <td className="pr-2 font-mono">{r.index}</td>
      <td className="max-w-[24rem] whitespace-pre-wrap break-words pr-2">{r.prompt}</td>
      <td className="pr-2">{rank(r.baseline_rank)} <span className="text-slate-500">{r.baseline_top_token ?? ''}</span></td>
      <td className="pr-2">{rank(r.intervened_rank)} <span className="text-slate-500">{r.intervened_top_token ?? ''}</span></td>
      <td className="pr-2">{rank(r.control_rank)} <span className="text-slate-500">{r.control_top_token ?? ''}</span></td>
      <td className="pr-2">{hits(r.intervened_hit_top1, r.intervened_hit_top5)}</td>
      <td>{hits(r.control_hit_top1, r.control_hit_top5)}</td>
    </tr>
  );

  return (
    <div className="ml-5 space-y-1 text-[11px] text-slate-700 dark:text-slate-300" data-testid={`jlens-prompts-${recordKey}`}>
      {error && <p className="text-amber-700 dark:text-amber-400" role="alert">{error}</p>}
      {page && (
        <>
          <p>
            {page.n_prompts} prompts{page.stale ? ' (the lens changed since this run)' : ''}. Ranks are of the target
            (0 = top-1; &gt;50 outside the examined top 50), with each arm&apos;s top-1 token.
          </p>
          <table className="text-left">
            <thead>
              <tr className="text-slate-500">
                <th className="pr-2">#</th>
                <th className="pr-2">prompt</th>
                <th className="pr-2">baseline</th>
                <th className="pr-2">intervened</th>
                <th className="pr-2">control</th>
                <th className="pr-2">intervened hit</th>
                <th>control hit</th>
              </tr>
            </thead>
            <tbody>{page.rows.map(row)}</tbody>
          </table>
          <div className="flex flex-wrap items-center gap-2">
            <button type="button" disabled={offset === 0} onClick={() => setOffset(Math.max(0, offset - PAGE))}>
              Previous
            </button>
            <button
              type="button"
              disabled={offset + PAGE >= page.n_prompts}
              onClick={() => setOffset(offset + PAGE)}
              data-testid={`jlens-prompts-next-${recordKey}`}
            >
              Next
            </button>
            <button
              type="button"
              disabled={busy}
              onClick={() => void remove()}
              data-testid={`jlens-prompts-delete-${recordKey}`}
              className="text-red-600 dark:text-red-400"
            >
              Delete kept prompts
            </button>
          </div>
          {rerun ? (
            <div className="space-y-1">
              <textarea
                value={extra}
                onChange={(e) => setExtra(e.target.value)}
                placeholder="More prompts to append, one per line (optional)"
                aria-label={`More prompts for ${recordKey}`}
                rows={3}
                className="w-full rounded-control border border-slate-300 bg-white px-2 py-1 dark:border-slate-600 dark:bg-slate-900"
              />
              <button
                type="button"
                disabled={busy || !modelId}
                onClick={() => void runAgain()}
                data-testid={`jlens-prompts-rerun-${recordKey}`}
                className="rounded-control border border-slate-300 px-2 py-0.5 dark:border-slate-600"
              >
                Run again on these prompts
              </button>
              {started && (
                <span role="status" data-testid={`jlens-prompts-rerun-started-${recordKey}`}>
                  {' '}Queued as {started.slice(0, 8)}… (it may wait for the operator).
                </span>
              )}
            </div>
          ) : (
            <p className="text-slate-500">This record cannot be restated as a run (a raw vector or a clamp).</p>
          )}
        </>
      )}
    </div>
  );
}
