/**
 * Active Operations Section
 *
 * Displays currently running or queued background operations.
 * Part of the System Monitor for operation visibility.
 */

import { useEffect, useState } from 'react';
import { Clock, RefreshCw, XCircle } from 'lucide-react';
import { jlensApi } from '../../api/jlens';
import { useTaskQueueStore } from '../../stores/taskQueueStore';
import { formatDuration, formatJobTimestamp } from '../../utils/formatters';
import { describeViewRows, describeViewRowsDetail } from '../probeMonitors/gpuJobText';
import { describeBundleStage, type BundleStageDetail } from '../probeMonitors/wspText';
import { describeFitConvergence, fitDetail } from '../jlens/fitConvergence';

const TASK_TYPE_LABELS: Record<string, string> = {
  download: 'Download',
  training: 'Training',
  extraction: 'Extraction',
  tokenization: 'Tokenization',
  labeling: 'Labeling',
  neuronpedia_push: 'Neuronpedia Push',
  // J-space work rendered as the raw enum string — `jlens_fit` — because these
  // were never added. A fit is the longest-running job in the product and it
  // named itself worse than anything else in this list.
  jlens_fit: 'J-Lens fit',
  jlens_band_report: 'J-Lens band report',
  jlens_intervention: 'J-Lens intervention',
  jlens_readout: 'J-Lens readout',
  jlens_probe: 'J-Lens probe',
  // Long probe GPU jobs (2026-11-27): they ran for hours with no row at all.
  probe_evaluation: 'Probe evaluation',
  wsp_heldout_capture: 'WSP held-out capture',
  probe_definition_build: 'Probe definition build',
  // Train W-2 (2026-11-28): the rest of a probe's WSP work, each on its own row.
  wsp_bundle_build: 'WSP bundle build',
  wsp_experiment_evaluation: 'WSP experiment evaluation',
  wsp_candidate_import: 'WSP candidate import',
};

const ENTITY_TYPE_LABELS: Record<string, string> = {
  model: 'Model',
  dataset: 'Dataset',
  training: 'Training',
  extraction: 'Extraction',
  labeling: 'Labeling',
  neuronpedia: 'Neuronpedia',
  probe_monitor: 'Probe',
};

/**
 * "Elapsed 2h 51m" for work that has STARTED, "Queued 2h 58m" for work that has
 * not, and a heartbeat age when one is known.
 *
 * THE TWO CLOCKS ARE DIFFERENT AND MUST NOT BE CONFLATED. `created_at` is when
 * the job was enqueued; `started_at` is when a worker picked it up. An LFM2 fit
 * waited three hours behind gemma, so measuring elapsed from `created_at` would
 * have reported a four-hour fit after one hour of work.
 *
 * Falls back to the raw creation timestamp when nothing better is known, rather
 * than inventing a duration from a missing field.
 */
export function elapsedLabel(task: {
  status: string;
  started_at?: string | null;
  created_at?: string | null;
  entity_info?: { seconds_since_heartbeat?: number } | null;
}): string {
  const beat = task.entity_info?.seconds_since_heartbeat;
  const beatText =
    typeof beat === 'number' ? ` · beat ${formatDuration(beat)} ago` : '';

  if (task.started_at) {
    const secs = (Date.now() - Date.parse(task.started_at)) / 1000;
    if (Number.isFinite(secs) && secs >= 0) {
      return `Elapsed ${formatDuration(secs)}${beatText}`;
    }
  }
  if (task.created_at) {
    const secs = (Date.now() - Date.parse(task.created_at)) / 1000;
    if (Number.isFinite(secs) && secs >= 0) {
      // NOT "elapsed": this job has not started, and calling its wait "elapsed"
      // is the conflation above.
      return `Queued ${formatDuration(secs)}`;
    }
    return `Created: ${formatJobTimestamp(task.created_at) ?? '—'}`;
  }
  return '';
}

export interface WaitingForGpu {
  stage?: string;
  reason?: string;
  until?: string | null;
}

/** "Waiting for a GPU: <reason> (until 18:20:12)". `until` is when the first other job's lease runs out. */
export function waitingLabel(w: WaitingForGpu): string {
  const until = w.until ? new Date(w.until) : null;
  const when = until && !Number.isNaN(until.getTime()) ? ` (until ${until.toLocaleTimeString()})` : '';
  return `Waiting for a GPU: ${w.reason ?? 'no reason recorded'}${when}`;
}

export function ActiveOperationsSection() {
  const { activeTasks, activeLoading, activeError, fetchActiveTasks } = useTaskQueueStore();

  // Fetch active tasks on mount and every 5 seconds (paused while tab hidden)
  useEffect(() => {
    fetchActiveTasks();
    const interval = setInterval(() => {
      if (document.visibilityState === 'visible') {
        fetchActiveTasks();
      }
    }, 5000);
    return () => clearInterval(interval);
  }, [fetchActiveTasks]);

  // CANCEL (2026-12-13). A queued J-Lens readout sat here for hours after its MCP caller gave up, with no control
  // to stop it. J-space rows cancel through the same cooperative route as `cancel_jlens_task`: the row is marked
  // cancelled and the worker discards the message when it reaches it. Deleting the row instead would leave the
  // job queued and running unseen, so the backend refuses that (409) and this offers Cancel.
  const [cancelling, setCancelling] = useState<Record<string, boolean>>({});
  const [cancelError, setCancelError] = useState<string | null>(null);
  const cancelTask = async (taskId: string) => {
    setCancelling((c) => ({ ...c, [taskId]: true }));
    setCancelError(null);
    try {
      await jlensApi.cancelTask(taskId);
      await fetchActiveTasks();
    } catch (e) {
      setCancelError(e instanceof Error ? e.message : String(e));
    } finally {
      setCancelling((c) => ({ ...c, [taskId]: false }));
    }
  };

  const getTaskTypeLabel = (type: string): string => TASK_TYPE_LABELS[type] || type;
  const getEntityTypeLabel = (type: string): string => ENTITY_TYPE_LABELS[type] || type;

  const getStatusBadge = (status: string) => {
    // ORPHANED FIRST. This badge was binary — anything that was not 'running'
    // fell through to amber "Queued" — so a job whose worker had died rendered
    // as one merely waiting its turn. That is the exact confusion the backend
    // janitor removed, still on screen.
    if (status === 'orphaned') {
      return (
        <span className="px-2 py-0.5 bg-red-500/20 border border-red-500/30 rounded-full text-xs font-medium text-red-300">
          Stopped reporting
        </span>
      );
    }
    if (status === 'running') {
      return (
        <span className="px-2 py-0.5 bg-emerald-500/20 border border-emerald-500/30 rounded-full text-xs font-medium text-emerald-300 flex items-center gap-1.5">
          <div className="w-1.5 h-1.5 bg-emerald-400 rounded-full animate-pulse" />
          Running
        </span>
      );
    }
    return (
      <span className="px-2 py-0.5 bg-amber-500/20 border border-amber-500/30 rounded-full text-xs font-medium text-amber-300">
        Queued
      </span>
    );
  };

  if (activeTasks.length === 0 && !activeLoading) {
    return (
      <div className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-card p-6">
        <div className="flex items-center gap-3 mb-4">
          <Clock className="w-5 h-5 text-emerald-400" />
          <h2 className="text-lg font-semibold text-slate-900 dark:text-slate-100">Active Operations</h2>
        </div>
        <p className="text-slate-500 text-center py-8">No active operations</p>
      </div>
    );
  }

  return (
    <div className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-card p-6">
      <div className="flex items-center justify-between mb-4">
        <div className="flex items-center gap-3">
          <Clock className="w-5 h-5 text-emerald-400" />
          <h2 className="text-lg font-semibold text-slate-900 dark:text-slate-100">Active Operations</h2>
          <span className="px-2 py-1 bg-emerald-500/10 border border-emerald-500/30 rounded-full text-xs text-emerald-300">
            {activeTasks.length}
          </span>
        </div>
        <button
          onClick={() => fetchActiveTasks()}
          disabled={activeLoading}
          className="text-slate-600 dark:text-slate-400 hover:text-slate-700 dark:hover:text-slate-300 transition-colors disabled:opacity-50"
          title="Refresh"
        >
          <RefreshCw className={`w-4 h-4 ${activeLoading ? 'animate-spin' : ''}`} />
        </button>
      </div>

      {cancelError && (
        <div className="mb-4 p-3 bg-red-500/10 border border-red-500/30 rounded-control text-red-400 text-sm">
          Cancel failed: {cancelError}
        </div>
      )}

      {activeError && (
        <div className="mb-4 p-3 bg-red-500/10 border border-red-500/30 rounded-control text-red-400 text-sm">
          {activeError}
        </div>
      )}

      <div className="space-y-3">
        {activeTasks.map((task) => (
          <div
            key={task.id}
            className="bg-slate-100 dark:bg-slate-800/50 border border-slate-300 dark:border-slate-700 rounded-card p-4"
          >
            <div className="flex items-start justify-between gap-4">
              <div className="flex-1 min-w-0">
                <div className="flex items-center gap-2 mb-1">
                  {getStatusBadge(task.status)}
                  <span className="px-2 py-0.5 bg-emerald-500/20 border border-emerald-500/30 rounded-full text-xs font-medium text-emerald-300">
                    {getTaskTypeLabel(task.task_type)}
                  </span>
                  <span className="px-2 py-0.5 bg-slate-100 dark:bg-slate-700 rounded-full text-xs text-slate-700 dark:text-slate-300">
                    {getEntityTypeLabel(task.entity_type)}
                  </span>
                </div>
                <div className="text-sm font-medium text-slate-900 dark:text-slate-100 truncate">
                  {task.entity_info?.name || task.entity_id}
                </div>
                {task.entity_info?.repo_id && (
                  <div className="text-xs text-slate-500 font-mono truncate mt-0.5">
                    {task.entity_info.repo_id}
                  </div>
                )}
                {task.entity_info?.details && (
                  <div className="text-xs text-slate-500 truncate mt-0.5">
                    {task.entity_info.details}
                  </div>
                )}
                {/* Why a queued job is not starting (2026-12-13): the GPU hand-off's wait reason. */}
                {task.status === 'queued' && task.entity_info?.waiting_for_gpu ? (
                  <div className="text-xs text-amber-400 truncate mt-0.5" data-testid="active-op-waiting">
                    {waitingLabel(task.entity_info.waiting_for_gpu)}
                  </div>
                ) : null}
                {/* A WSP bundle build's reading (train W-2): its stage k of n. */}
                {(task.entity_info?.progress_detail as { kind?: string } | undefined)?.kind === 'wsp_bundle_build' ? (
                  <div className="text-xs text-slate-500 truncate mt-0.5" data-testid="active-op-bundle-stage">
                    {describeBundleStage(task.entity_info!.progress_detail as unknown as BundleStageDetail)}
                  </div>
                ) : null}
                {/* A probe evaluation's or capture's reading: view k of n, rows x of y. */}
                {/* A J-Lens fit's convergence: delta vs threshold and the projected prompt count (an estimate),
                    from the live state or, after a reload with none, the task row's own reading. */}
                {describeFitConvergence(fitDetail(task)) ? (
                  <div className="text-xs text-slate-500 truncate mt-0.5" data-testid="active-op-fit-convergence">
                    {describeFitConvergence(fitDetail(task))}
                  </div>
                ) : null}
                {task.entity_info?.progress_detail &&
                  !['wsp_bundle_build', 'jlens_fit'].includes(
                    String((task.entity_info.progress_detail as { kind?: string }).kind)) && (
                  <div className="text-xs text-slate-500 truncate mt-0.5" data-testid="active-op-view-rows">
                    {describeViewRows(task.entity_info.progress_detail)}
                    {describeViewRowsDetail(task.entity_info.progress_detail)
                      ? ` · ${describeViewRowsDetail(task.entity_info.progress_detail)}`
                      : ''}
                  </div>
                )}
                <div className="text-xs text-slate-500 mt-1">
                  {elapsedLabel(task)}
                </div>
                {task.retry_count > 0 && (
                  <div className="text-xs text-amber-400 mt-1">
                    Retry attempt: {task.retry_count + 1}
                  </div>
                )}
              </div>

              {task.task_type.startsWith('jlens_') && task.task_id &&
                (task.status === 'queued' || task.status === 'running') && (
                <button
                  onClick={() => cancelTask(task.task_id!)}
                  disabled={!!cancelling[task.task_id]}
                  data-testid={`active-op-cancel-${task.id}`}
                  title={task.status === 'queued' ? 'Cancel: it will not run' : 'Cancel: it stops at its next checkpoint'}
                  className="flex items-center gap-1 px-2 py-1 text-xs text-red-300 border border-red-500/30 rounded-control hover:bg-red-500/10 disabled:opacity-50"
                >
                  <XCircle className="w-3.5 h-3.5" />
                  {cancelling[task.task_id] ? 'Cancelling…' : 'Cancel'}
                </button>
              )}

              {/* Progress indicator */}
              {task.progress !== null && task.progress !== undefined && (
                <div className="text-right">
                  <div className="text-lg font-semibold text-emerald-400">
                    {task.progress.toFixed(1)}%
                  </div>
                  <div className="text-xs text-slate-500">Progress</div>
                </div>
              )}
            </div>

            {/* Progress bar */}
            {task.progress !== null && task.progress !== undefined && (
              <div className="mt-3">
                <div className="w-full bg-slate-100 dark:bg-slate-700 rounded-full h-1.5 overflow-hidden">
                  <div
                    className="bg-emerald-500 h-full transition-all duration-300 ease-out"
                    style={{ width: `${Math.min(100, Math.max(0, task.progress))}%` }}
                  />
                </div>
              </div>
            )}
          </div>
        ))}
      </div>
    </div>
  );
}
