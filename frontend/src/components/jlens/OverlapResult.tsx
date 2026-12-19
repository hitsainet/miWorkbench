/**
 * An overlap check's result (052 FR-052.9, FR-052.15): per evaluation set, how many of its rows also appear in the
 * lens's fitting corpus, with up to ten row ids; whether the fitting rows were stored, re-derived or could not be
 * checked; miDataworks' own counts when it recorded them; and, when the finding blocks a run, "Acknowledge and run"
 * with a REQUIRED reason. It reads either a stored report or the `jlens_eval_overlap` refusal's facts.
 */

import { useState } from 'react';
import { HelpLink } from '../help/HelpLink';

export interface OverlapView {
  fit_hashes: string;
  fit_hashes_reason?: string | null;
  sets: { name: string; source?: string; rows: number; overlap: number; sample_row_ids: number[] }[];
  midataworks_report?: Record<string, unknown> | null;
  acknowledged?: { reason: string; by: string; at: string } | null;
  blocked?: boolean;
  omitted_sets?: { name: string | null; source?: string | null; reason: string }[];
}

interface Props {
  result: OverlapView;
  /** Shown only when the result blocks a run; called with the typed reason. */
  onAcknowledge?: (reason: string) => void;
  busy?: boolean;
}

export function OverlapResult({ result, onAcknowledge, busy }: Props) {
  const [reason, setReason] = useState('');
  const blocked = result.blocked ?? (result.fit_hashes === 'not_checked' || result.sets.some((s) => s.overlap > 0));
  const counts = (result.midataworks_report?.counts ?? null) as Record<string, number> | null;
  return (
    <div className="space-y-1 rounded-control border border-slate-200 p-2 text-[11px] dark:border-slate-700"
         data-testid="jlens-overlap-result">
      <p className="flex items-center gap-1 font-medium text-slate-700 dark:text-slate-300">
        Overlap with the fitting corpus <HelpLink topic="jlens-overlap" />
      </p>
      {result.fit_hashes === 'not_checked' ? (
        <p className="text-amber-700 dark:text-amber-400" data-testid="jlens-overlap-not-checked">
          The fitting corpus could not be checked: {result.fit_hashes_reason ?? 'no fitting rows are recorded'}.
        </p>
      ) : (
        <p className="text-slate-500">Fitting rows: {result.fit_hashes === 'rederived' ? 're-derived from the dataset' : 'recorded with the lens'}.</p>
      )}
      <ul>
        {result.sets.map((s) => (
          <li key={s.name} className={s.overlap > 0 ? 'text-red-600 dark:text-red-400' : 'text-slate-600 dark:text-slate-400'}>
            {s.name}: {s.overlap} of {s.rows} rows overlap
            {s.sample_row_ids.length > 0 && <> (rows {s.sample_row_ids.join(', ')})</>}
          </li>
        ))}
      </ul>
      {(result.omitted_sets ?? []).length > 0 && (
        <ul className="text-amber-700 dark:text-amber-400" data-testid="jlens-overlap-omitted">
          {(result.omitted_sets ?? []).map((o, i) => (
            <li key={`${o.name ?? 'set'}-${i}`}>
              {o.name ?? 'A set'}: not checked, its rows could not be read ({o.reason})
            </li>
          ))}
        </ul>
      )}
      {counts && (
        <p className="text-slate-500" data-testid="jlens-overlap-midataworks">
          miDataworks found {counts.exact ?? 0} exact, {counts.near ?? 0} near and {counts.containment ?? 0} contained
          (recorded only).
        </p>
      )}
      {result.acknowledged && (
        <p className="text-slate-600 dark:text-slate-400">
          Acknowledged by {result.acknowledged.by}: {result.acknowledged.reason}
        </p>
      )}
      {blocked && !result.acknowledged && onAcknowledge && (
        <div className="flex flex-wrap items-center gap-2">
          <input aria-label="Reason the overlap is acceptable" value={reason} onChange={(e) => setReason(e.target.value)}
                 placeholder="why this overlap is acceptable"
                 className="flex-1 rounded-control border border-slate-300 px-2 py-1 text-xs dark:border-slate-600 dark:bg-slate-900" />
          <button type="button" disabled={busy || reason.trim() === ''} onClick={() => onAcknowledge(reason.trim())}
                  className="rounded-control bg-amber-600 px-2 py-1 text-xs font-medium text-white disabled:bg-slate-300">
            Acknowledge and run
          </button>
        </div>
      )}
    </div>
  );
}
