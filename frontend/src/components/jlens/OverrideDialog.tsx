/**
 * Override a blocked J-lens gate for ONE use (050 FR-050.13 to .16, FR-050.18; FTASKS 7.4; the UI twin of
 * `request_jlens_override`).
 *
 * WHY A DIALOG AND A REASON. A lens whose gate is none, NO-GO or stale refuses interventions, watchlists,
 * annotation, decomposition and exports (`jlens_ungated`). The operator may still run one use of it, and that
 * decision is a record: the server writes it as an append-only event bound to the lens file's digest and the use,
 * so a changed lens voids it. A grant without its reasoning is not a record, so the reason is mandatory here as it
 * is on the route.
 *
 * FROM THE UI THE GRANT IS WRITTEN AT ONCE (D20): this browser is the operator. An agent's request for the same
 * thing waits in the approvals queue instead, and this dialog never sends an agent header. The server, not this
 * card, decides whether the use is blocked: `not_needed` and `standing` are shown as the server said them.
 */
import { useEffect, useRef, useState } from 'react';
import { AlertTriangle, Loader2 } from 'lucide-react';

import { jlensApi } from '../../api/jlens';
import type { JLensGateBlock, JLensOverrideGrant, JLensPathClass } from '../../types/jlens';
import { HelpLink } from '../help/HelpLink';
import { GATE_STATE_LABEL, PATH_CLASS_LABEL } from './overrideLabels';

type Api = Pick<typeof jlensApi, 'requestOverride'>;

const GRANT_TEXT: Record<JLensOverrideGrant['status'], string> = {
  granted: 'Override recorded. This use of the lens runs now; the gate still shows the decision it rests on.',
  standing: 'An override for this lens file and use already stands; nothing new was written.',
  not_needed: 'The gate does not block this use, so no override was written.',
};

export interface OverrideDialogProps {
  slug: string;
  /** The lens's gate block as last read, for the heading only; the server decides. */
  gate?: JLensGateBlock | null;
  onClose: () => void;
  /** After the server answered: the card re-reads the gate and the standing list. */
  onDone: (grant: JLensOverrideGrant) => void;
  /** The use preselected when opened from a blocked card ("Acknowledge ungated…"). */
  initialUse?: JLensPathClass;
  api?: Api;
}

export function OverrideDialog({ slug, gate, onClose, onDone, initialUse, api = jlensApi }: OverrideDialogProps) {
  const [use, setUse] = useState<JLensPathClass | ''>(initialUse ?? '');
  const [reason, setReason] = useState('');
  const [busy, setBusy] = useState(false);
  const [failure, setFailure] = useState<string | null>(null);
  const [grant, setGrant] = useState<JLensOverrideGrant | null>(null);
  const cancelRef = useRef<HTMLButtonElement>(null);

  useEffect(() => {
    cancelRef.current?.focus();
    const onKey = (event: KeyboardEvent) => {
      if (event.key === 'Escape' && !busy) onClose();
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [onClose, busy]);

  const blocked = !use
    ? 'Choose the use this override is for.'
    : reason.trim() === ''
      ? 'A reason is mandatory: an override without its reasoning is not a record.'
      : null;

  const submit = async () => {
    if (blocked || !use) return;
    setBusy(true);
    setFailure(null);
    try {
      const answer = await api.requestOverride({ slug, path_class: use, reason: reason.trim() });
      setGrant(answer);
      onDone(answer);
    } catch (error) {
      setFailure(error instanceof Error ? error.message : String(error));
    } finally {
      setBusy(false);
    }
  };

  const state = gate?.state ?? 'none';
  const inputClass =
    'w-full rounded-control border border-slate-300 bg-white px-2 py-1.5 text-xs text-slate-900 dark:border-slate-600 dark:bg-slate-900 dark:text-slate-100';

  return (
    <div
      className="fixed inset-0 z-50 flex items-start justify-center overflow-y-auto bg-black/60 p-4"
      data-testid="jlens-override-backdrop"
    >
      <div
        role="dialog"
        aria-modal="true"
        aria-labelledby="jlens-override-title"
        className="mt-12 w-full max-w-lg rounded-card border border-slate-200 bg-white p-4 text-sm text-slate-800 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-200"
        data-testid="jlens-override-dialog"
      >
        <h2 id="jlens-override-title" className="mb-1 text-base font-semibold">
          Override the gate of {slug}
        </h2>
        <p className="mb-3 text-[11px] text-slate-600 dark:text-slate-400" data-testid="jlens-override-state">
          Gate: {GATE_STATE_LABEL[state] ?? state}. An override lets ONE use of this lens file run while its gate
          blocks it. It is recorded with your reason, stands until you revoke it, and ends by itself if the lens file
          changes. It does not change the gate decision. <HelpLink topic="jlens-override" />
        </p>

        {grant ? (
          <div data-testid="jlens-override-outcome">
            <p className="mb-3" role="status">{GRANT_TEXT[grant.status]}</p>
            <div className="flex justify-end">
              <button
                type="button"
                ref={cancelRef}
                onClick={onClose}
                className="rounded-control border border-slate-300 px-3 py-1.5 text-xs dark:border-slate-600"
              >
                Close
              </button>
            </div>
          </div>
        ) : (
          <div className="space-y-2">
            <div>
              <label htmlFor="jlens-override-use" className="mb-1 block text-xs text-slate-600 dark:text-slate-400">
                Use
              </label>
              <select
                id="jlens-override-use"
                value={use}
                onChange={(e) => setUse(e.target.value as JLensPathClass | '')}
                className={inputClass}
              >
                <option value="">Choose…</option>
                {(Object.keys(PATH_CLASS_LABEL) as JLensPathClass[]).map((k) => (
                  <option key={k} value={k}>
                    {PATH_CLASS_LABEL[k]}
                  </option>
                ))}
              </select>
            </div>
            <div>
              <label htmlFor="jlens-override-reason" className="mb-1 block text-xs text-slate-600 dark:text-slate-400">
                Reason (mandatory)
              </label>
              <textarea
                id="jlens-override-reason"
                rows={3}
                maxLength={2000}
                value={reason}
                onChange={(e) => setReason(e.target.value)}
                className={inputClass}
              />
            </div>
            {failure !== null && (
              <p className="flex items-start gap-2 text-[11px] text-red-600 dark:text-red-400" role="alert">
                <AlertTriangle className="mt-0.5 h-3.5 w-3.5 shrink-0" aria-hidden="true" />
                {failure}
              </p>
            )}
            {blocked && (
              <p className="text-[11px] text-amber-700 dark:text-amber-400" data-testid="jlens-override-blocked">
                {blocked}
              </p>
            )}
            <div className="flex justify-end gap-2">
              <button
                type="button"
                ref={cancelRef}
                onClick={onClose}
                disabled={busy}
                className="rounded-control border border-slate-300 px-3 py-1.5 text-xs disabled:opacity-50 dark:border-slate-600"
              >
                Cancel
              </button>
              <button
                type="button"
                onClick={() => void submit()}
                disabled={Boolean(blocked) || busy}
                title={blocked ?? undefined}
                className="rounded-control bg-amber-600 px-3 py-1.5 text-xs font-medium text-white hover:bg-amber-700 disabled:cursor-not-allowed disabled:bg-slate-300 dark:disabled:bg-slate-700"
              >
                {busy ? (
                  <span className="flex items-center gap-1">
                    <Loader2 className="h-3 w-3 animate-spin" /> Recording…
                  </span>
                ) : (
                  'Record override'
                )}
              </button>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
