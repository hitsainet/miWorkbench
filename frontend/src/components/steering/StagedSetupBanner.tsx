/**
 * The notice shown after a staged steering setup was applied (2026-12-05): who staged it, that Generate is the one
 * step left, and a way back to the setup it replaced.
 */
import { Inbox, RotateCcw, X } from 'lucide-react';
import { useSteeringStore } from '../../stores/steeringStore';

export function StagedSetupBanner() {
  const notice = useSteeringStore((s) => s.stagedSetupNotice);
  const previous = useSteeringStore((s) => s.previousSetup);
  const restore = useSteeringStore((s) => s.restorePreviousSetup);
  const dismiss = useSteeringStore((s) => s.dismissStagedSetupNotice);
  if (!notice) return null;
  return (
    <div role="status" className="p-4 bg-emerald-500/10 border border-emerald-500/30 rounded-card flex items-center justify-between gap-3">
      <div className="flex items-center gap-2 text-emerald-700 dark:text-emerald-300">
        <Inbox className="w-5 h-5 shrink-0" />
        <div>
          <span className="font-medium">Staged setup from {notice.staged_by} applied — press Generate</span>
          {notice.note && <span className="block text-sm text-slate-500">{notice.note}</span>}
        </div>
      </div>
      <div className="flex items-center gap-2">
        {previous && (
          <button type="button" onClick={restore}
            className="flex items-center gap-1 px-3 py-1.5 text-sm rounded-control border border-slate-400/40 hover:bg-slate-500/10">
            <RotateCcw className="w-4 h-4" /> Restore previous setup
          </button>
        )}
        <button type="button" onClick={dismiss} aria-label="Dismiss staged setup notice"
          className="p-1 text-slate-500 hover:text-slate-300">
          <X className="w-4 h-4" />
        </button>
      </div>
    </div>
  );
}
