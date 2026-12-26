/**
 * 057 FR-057.33 (X38): the probe run's split audit card. Before a run trains, every evaluation and calibration view is
 * checked against the training split: no shared group key (the view's group column, else `pair_id`) and no shared
 * exact text. A run that leaked was refused at submit (`group_leak`), so a stored audit has passed — or could not be
 * read (`checked: false`), which is never shown as passed. Counts only: the audit holds no row text.
 */
import type { ProbeSplitAudit } from '../../types/probeMonitor';

const KEY_SOURCE: Record<string, string> = {
  group_column: 'the group column',
  pair_id: 'the pair id',
  text_digest: 'exact text only (no group key)',
};

export function SplitAuditCard({ audit }: { audit: ProbeSplitAudit | null | undefined }) {
  if (audit === undefined) return null;
  if (audit === null) {
    return (
      <p className="mt-2 text-xs text-slate-500" data-testid="split-audit">
        Split audit: not run (a run from before the group-split check)
      </p>
    );
  }
  if (audit.checked === false) {
    return (
      <p className="mt-2 text-xs text-amber-300" data-testid="split-audit">
        Split audit: not checked — {audit.reason ?? 'the views could not be read'}
      </p>
    );
  }
  const views = Object.entries(audit.views ?? {});
  const source = audit.group_key_source ? KEY_SOURCE[audit.group_key_source] ?? audit.group_key_source : 'unknown';
  return (
    <div className="mt-2 rounded-control border border-slate-700 p-2 text-xs text-slate-300" data-testid="split-audit">
      <p>
        Split audit: {audit.passed ? 'no evaluation or calibration view shares a group or a text with training' : 'views share rows with training'}
        {' '}· grouped by {source}
        {audit.group_column ? ` (${audit.group_column})` : ''}
        {audit.train_rows != null ? ` · ${audit.train_rows.toLocaleString()} training rows` : ''}
      </p>
      {views.length ? (
        <ul className="mt-1 space-y-0.5 text-slate-400">
          {views.map(([id, v]) => (
            <li key={id} data-testid={`split-audit-view-${id}`}>
              {v.name ?? id} ({v.role}): {v.rows.toLocaleString()} rows, {v.overlap_groups} shared groups,{' '}
              {v.overlap_digests} shared texts{v.passed ? '' : ' — leak'}
            </li>
          ))}
        </ul>
      ) : null}
    </div>
  );
}
