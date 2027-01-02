/**
 * "Approve all settings changes (N)" (ENH-006 D79, operator 2026-10-29; built in miWorkbench by decision
 * ENH014-PW3B-D1, 2026-11-30), on the banner and the Approvals page, as miServer, miDataworks and miForge build it.
 *
 * Drawn only when TWO OR MORE settings-change requests wait (`SETTINGS_CHANGE_TOOLS`); one waiting request is decided
 * on its own card. The button never approves directly: it opens a confirm that lists, for EVERY request, what changes
 * (the setting's key and the value it would take, or that it goes back to its default) and who asked. Confirming
 * sends ONE call with exactly those ids (`POST /mcp/approvals/approve-batch`, kind `settings`); the server approves
 * each through the same path as a single approve and refuses the whole batch if any id is no longer a waiting
 * settings change.
 *
 * Settings changes only: code rules have their own batch (D81), and the two kinds are never mixed. There is no
 * "reject all". Every field from a request is a text node.
 */
import { useState } from 'react';
import { CheckCheck } from 'lucide-react';
import { APIError } from '../../api/client';
import type { ApproveBatchResult } from '../../api/featureGroups';
import { useApprovalsStore } from '../../stores/approvalsStore';
import type { ApprovalRequest } from '../../types/featureGroups';
import { asText } from './ApprovalCard';
import { actionLabel, askedBy, SETTINGS_CHANGE_TOOLS } from './approvalLabels';

/** The batch button appears at this many waiting settings changes, not fewer. */
export const SETTINGS_BATCH_MIN = 2;

export interface SettingsLine {
  id: string;
  action: string;
  change: string;
  askedBy: string;
}

/** What the confirm shows for one request: the route-filed payload's key, and its value or the reset. */
export function settingsLine(r: ApprovalRequest): SettingsLine {
  const p = (r.payload ?? {}) as Record<string, unknown>;
  const key = asText(p.key ?? '') || 'an unnamed setting';
  const change =
    p._method === 'DELETE' ? `${key} goes back to its default` : `${key} becomes ${asText(p.value ?? '(no value)')}`;
  return { id: r.id, action: actionLabel(r.tool_name), change, askedBy: askedBy(r.requested_by) };
}

function failure(e: unknown): string {
  if (e instanceof APIError) return e.detail;
  if (e instanceof Error) return e.message;
  return String(e);
}

export function ApproveAllSettings({ pending }: { pending: ApprovalRequest[] }) {
  const changes = pending.filter((r) => SETTINGS_CHANGE_TOOLS.has(r.tool_name));
  const [confirming, setConfirming] = useState<ApprovalRequest[] | null>(null);
  const [busy, setBusy] = useState(false);
  const [outcome, setOutcome] = useState<ApproveBatchResult | null>(null);
  const [problem, setProblem] = useState<string | null>(null);

  const n = changes.length;
  if (n < SETTINGS_BATCH_MIN && confirming === null && outcome === null && problem === null) return null;

  // The confirm lists a SNAPSHOT: exactly the requests shown are the ones sent, even if the poll changes the list.
  const open = () => {
    setOutcome(null);
    setProblem(null);
    setConfirming(changes);
  };
  const confirm = async () => {
    if (!confirming) return;
    setBusy(true);
    setProblem(null);
    try {
      const result = await useApprovalsStore.getState().approveBatch('settings', confirming.map((r) => r.id));
      setOutcome(result);
      setConfirming(null);
    } catch (e) {
      setProblem(failure(e));
    } finally {
      setBusy(false);
    }
  };

  const lines = (confirming ?? []).map(settingsLine);
  const failed = outcome?.results.filter((r) => r.status !== 'approved') ?? [];
  const approved = (outcome?.results.length ?? 0) - failed.length;

  return (
    <div className="space-y-2" data-testid="approve-all-settings">
      {n >= SETTINGS_BATCH_MIN && confirming === null && (
        <button
          type="button"
          onClick={open}
          data-testid="approve-all-settings-button"
          className="flex items-center gap-1 px-3 py-1.5 text-xs bg-emerald-600 hover:bg-emerald-700 text-white rounded-control"
        >
          <CheckCheck className="w-3 h-3" aria-hidden="true" /> Approve all settings changes ({n})
        </button>
      )}
      {confirming !== null && (
        <div
          role="dialog"
          aria-modal="false"
          aria-labelledby="approve-all-settings-title"
          data-testid="approve-all-settings-confirm"
          className="border border-amber-300 dark:border-amber-800 bg-white dark:bg-slate-900 rounded-control p-3 space-y-2"
        >
          <h3 id="approve-all-settings-title" className="text-sm font-medium text-slate-900 dark:text-slate-100">
            Approve these {lines.length} settings changes?
          </h3>
          <p className="text-xs text-slate-600 dark:text-slate-400">
            Each lets the agent that asked make this change once. Nothing changes until it calls again.
          </p>
          <ul className="space-y-1 text-xs text-slate-700 dark:text-slate-300" data-testid="approve-all-settings-list">
            {lines.map((l) => (
              <li key={l.id} data-testid="approve-all-settings-item" className="border-b border-slate-100 dark:border-slate-800 pb-1">
                <span className="font-medium">{l.action}</span> · {l.change} · {l.askedBy}
              </li>
            ))}
          </ul>
          {problem && (
            <p className="text-xs text-red-600 dark:text-red-400" role="alert" data-testid="approve-all-settings-problem">
              Nothing was approved: {problem}
            </p>
          )}
          <div className="flex gap-2">
            <button
              type="button"
              onClick={() => void confirm()}
              disabled={busy}
              data-testid="approve-all-settings-confirm-button"
              className="px-3 py-1.5 text-xs bg-emerald-600 hover:bg-emerald-700 disabled:opacity-50 text-white rounded-control"
            >
              {busy ? 'Approving…' : `Approve these ${lines.length} settings changes`}
            </button>
            <button
              type="button"
              onClick={() => {
                setConfirming(null);
                setProblem(null);
              }}
              disabled={busy}
              className="px-3 py-1.5 text-xs bg-slate-200 dark:bg-slate-700 text-slate-800 dark:text-slate-200 rounded-control"
            >
              Cancel
            </button>
          </div>
        </div>
      )}
      {outcome && (
        <div role="status" className="text-xs text-slate-700 dark:text-slate-300" data-testid="approve-all-settings-outcome">
          <p>
            Approved {approved} of {outcome.results.length} settings changes together (batch{' '}
            <span className="font-mono">{outcome.batch_id}</span>).
          </p>
          {failed.length > 0 && (
            <ul className="text-red-600 dark:text-red-400">
              {failed.map((f) => (
                <li key={f.id}>
                  Not approved: <span className="font-mono">{f.id}</span> — {asText(f.error ?? 'failed')}
                </li>
              ))}
            </ul>
          )}
          <button type="button" onClick={() => setOutcome(null)} className="underline">
            Dismiss
          </button>
        </div>
      )}
    </div>
  );
}
