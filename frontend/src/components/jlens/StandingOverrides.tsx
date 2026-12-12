/**
 * A lens's override grants, newest first, each with Revoke while it stands (050 FR-050.14, FR-050.18; FTASKS 7.4;
 * the UI twins of `list_jlens_overrides` and `revoke_jlens_override`).
 *
 * REVOKING STOPS NEW RUNS ONLY. A run already queued under the grant carries its approval id and finishes; the
 * revocation is itself an append-only record with its reason and time, so the list keeps a revoked grant and shows
 * `revoked_at` rather than dropping it. A grant voided by a lens change reads "no longer stands" with no revocation:
 * it was bound to the old file's digest. Like the grant, a revoke from this browser is the operator's and is written
 * at once.
 */
import { useCallback, useEffect, useState } from 'react';

import { jlensApi } from '../../api/jlens';
import type { JLensOverrideRecord } from '../../types/jlens';
import { HelpLink } from '../help/HelpLink';
import { PATH_CLASS_LABEL } from './overrideLabels';

type Api = Pick<typeof jlensApi, 'listOverrides' | 'revokeOverride'>;

export interface StandingOverridesProps {
  slug: string;
  /** Bumped by the card after a grant, so the list re-reads. */
  refreshKey?: number;
  /** After a revocation: the card re-reads the gate. */
  onChanged?: () => void;
  api?: Api;
}

function labelOf(pathClass: string): string {
  return (PATH_CLASS_LABEL as Record<string, string>)[pathClass] ?? pathClass;
}

function Row({ row, onRevoke }: { row: JLensOverrideRecord; onRevoke: (id: string, reason: string) => Promise<void> }) {
  const [revoking, setRevoking] = useState(false);
  const [reason, setReason] = useState('');
  const [busy, setBusy] = useState(false);
  const label = labelOf(row.path_class);
  const id = row.approval_id;

  const state = row.revoked_at
    ? `revoked ${row.revoked_at}${row.revoke_reason ? ` — ${row.revoke_reason}` : ''}`
    : row.standing === false
      ? 'no longer stands (the lens file changed since it was granted)'
      : 'stands';

  return (
    <li className="rounded-control border border-slate-200 p-2 dark:border-slate-700" data-testid={`jlens-override-${id}`}>
      <p className="text-[11px] text-slate-700 dark:text-slate-300">
        <strong>{label}</strong> · granted {row.approved_at ?? 'at an unrecorded time'}
        {row.requested_by ? ` · asked by ${row.requested_by}` : ''} · <span data-testid={`jlens-override-state-${id}`}>{state}</span>
      </p>
      <p className="text-[11px] text-slate-600 dark:text-slate-400">Reason: {row.reason}</p>
      {!row.revoked_at && row.standing !== false && (
        revoking ? (
          <div className="mt-1 flex flex-wrap items-center gap-2">
            <label htmlFor={`jlens-revoke-reason-${id}`} className="sr-only">
              Why the override ends
            </label>
            <input
              id={`jlens-revoke-reason-${id}`}
              type="text"
              placeholder="Why the override ends (mandatory)"
              value={reason}
              maxLength={2000}
              onChange={(e) => setReason(e.target.value)}
              className="min-w-0 flex-1 rounded-control border border-slate-300 bg-white px-2 py-1 text-xs dark:border-slate-600 dark:bg-slate-900"
            />
            <button
              type="button"
              disabled={reason.trim() === '' || busy}
              title={reason.trim() === '' ? 'A reason is mandatory.' : undefined}
              onClick={async () => {
                setBusy(true);
                try {
                  await onRevoke(id, reason.trim());
                } finally {
                  setBusy(false);
                }
              }}
              className="rounded-control bg-red-600 px-2 py-1 text-xs font-medium text-white hover:bg-red-700 disabled:cursor-not-allowed disabled:bg-slate-300 dark:disabled:bg-slate-700"
            >
              Confirm revoke
            </button>
            <button
              type="button"
              onClick={() => setRevoking(false)}
              className="rounded-control border border-slate-300 px-2 py-1 text-xs dark:border-slate-600"
            >
              Keep
            </button>
          </div>
        ) : (
          <button
            type="button"
            onClick={() => setRevoking(true)}
            className="mt-1 rounded-control border border-red-300 px-2 py-1 text-xs text-red-700 hover:bg-red-50 dark:border-red-800 dark:text-red-400 dark:hover:bg-red-950"
          >
            Revoke…
          </button>
        )
      )}
    </li>
  );
}

export function StandingOverrides({ slug, refreshKey = 0, onChanged, api = jlensApi }: StandingOverridesProps) {
  const [rows, setRows] = useState<JLensOverrideRecord[] | null>(null);
  const [failure, setFailure] = useState<string | null>(null);

  const read = useCallback(async () => {
    setFailure(null);
    try {
      const answer = await api.listOverrides(slug);
      setRows(answer.overrides);
    } catch (error) {
      setFailure(error instanceof Error ? error.message : String(error));
    }
  }, [api, slug]);

  useEffect(() => {
    void read();
  }, [read, refreshKey]);

  const revoke = async (approvalId: string, reason: string) => {
    setFailure(null);
    try {
      await api.revokeOverride(approvalId, reason);
      await read();
      onChanged?.();
    } catch (error) {
      setFailure(error instanceof Error ? error.message : String(error));
    }
  };

  return (
    <div className="space-y-1" data-testid="jlens-overrides">
      <p className="flex items-center gap-2 text-xs font-medium text-slate-700 dark:text-slate-300">
        Overrides <HelpLink topic="jlens-override" />
      </p>
      {failure && (
        <p className="text-[11px] text-red-600 dark:text-red-400" role="alert">
          {failure}
        </p>
      )}
      {rows !== null && rows.length === 0 && (
        <p className="text-[11px] text-slate-500 dark:text-slate-500" data-testid="jlens-overrides-empty">
          None recorded for this lens.
        </p>
      )}
      {rows !== null && rows.length > 0 && (
        <ul className="space-y-1">
          {rows.map((row) => (
            <Row key={row.approval_id} row={row} onRevoke={revoke} />
          ))}
        </ul>
      )}
    </div>
  );
}
