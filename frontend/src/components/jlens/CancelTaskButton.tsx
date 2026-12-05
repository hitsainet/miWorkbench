/**
 * Cancel one running J-space task (ENH-014 FR-3c.9, A 98; the twin of `cancel_jlens_task`).
 *
 * ONE COMPONENT, ONE CLIENT FUNCTION, for every J-lens card that starts a task. The
 * route is cooperative: it writes "cancelled" to the task's row and a running task
 * stops at its next checkpoint (one prompt, for a fit), because a solo-pool revoke is
 * never delivered. So the button says "requested", never "cancelled", until the
 * card's own poll sees the terminal state.
 *
 * RENDERS NOTHING WITHOUT A TASK. The card passes `taskId` only while its run is
 * cancellable and clears it on the run's terminal state, which is what makes the
 * button disappear (FPRD §4).
 */

import { useEffect, useState } from 'react';
import { Square } from 'lucide-react';
import { jlensApi } from '../../api/jlens';

interface CancelTaskButtonProps {
  /** The Celery task id the start route returned; null when nothing is cancellable. */
  taskId: string | null;
  /** What runs, for the label and the confirmation: "fit", "download", "intervention". */
  what: string;
  /** Told the server's answer, so the card can stop polling a task that never started. */
  onRequested?: (answer: { cancelled: boolean; was_running: boolean }) => void;
}

export function CancelTaskButton({ taskId, what, onRequested }: CancelTaskButtonProps) {
  const [busy, setBusy] = useState(false);
  const [note, setNote] = useState<string | null>(null);
  const [requested, setRequested] = useState(false);

  // A new task is a new decision.
  useEffect(() => {
    setNote(null);
    setRequested(false);
  }, [taskId]);

  if (!taskId) return null;

  const cancel = async () => {
    if (
      !window.confirm(
        `Cancel this ${what}? The work it has done so far is lost; a running task stops at its next checkpoint.`
      )
    ) {
      return;
    }
    setBusy(true);
    try {
      const answer = await jlensApi.cancelTask(taskId);
      setNote(answer.detail);
      setRequested(answer.cancelled);
      onRequested?.(answer);
    } catch (err) {
      setNote(err instanceof Error ? err.message : 'The cancel was refused.');
    } finally {
      setBusy(false);
    }
  };

  return (
    <span className="inline-flex flex-wrap items-center gap-2">
      <button
        type="button"
        onClick={() => void cancel()}
        disabled={busy || requested}
        className="flex items-center gap-1 rounded-control border border-red-300 px-2 py-1 text-xs text-red-700 hover:bg-red-50 disabled:opacity-50 dark:border-red-700 dark:text-red-300 dark:hover:bg-red-950/40"
      >
        <Square className="h-3 w-3" />
        {requested ? 'Cancel requested' : `Cancel ${what}`}
      </button>
      {note && (
        <span className="text-[11px] text-slate-500 dark:text-slate-400" role="status">
          {note}
        </span>
      )}
    </span>
  );
}
