/**
 * One WSP job while it is queued or running, from its own task-queue row (`GET /task-queue/active`, the reading
 * Active Operations shows). A held-out capture is drawn by the probe tile's own `ProbeGpuJobProgress` (set k of n,
 * rows x of y); a bundle build says its stage; an evaluation or an import says it is under way.
 */
import { ProgressBar } from '../common/ProgressBar';
import type { TaskQueueEntry } from '../../types/taskQueue';
import { ProbeGpuJobProgress } from './GpuJobProgress';
import { describeBundleStage, jobStateWord, WSP_JOB_TYPES, type BundleStageDetail } from './wspText';

export function WspJobLine({ task }: { task: TaskQueueEntry }) {
  if (task.task_type === 'wsp_heldout_capture') return <ProbeGpuJobProgress task={task} />;
  const what = WSP_JOB_TYPES[task.task_type as keyof typeof WSP_JOB_TYPES] ?? 'Working';
  const detail = task.entity_info?.progress_detail as unknown as BundleStageDetail | undefined;
  const state = jobStateWord(String(task.status));
  return (
    <div className="mt-2" data-testid="wsp-job" data-task-type={task.task_type} data-status={task.status}>
      <p className={`text-xs ${task.status === 'running' ? 'text-emerald-300' : task.status === 'orphaned' ? 'text-red-300' : 'text-amber-300'}`}>
        {what} — {state}
        {task.status === 'running' && detail?.kind === 'wsp_bundle_build' ? `, ${describeBundleStage(detail)}` : ''}
        {task.status === 'queued' ? ', waiting for the WSP worker' : ''}
      </p>
      {task.status === 'running' ? (
        <ProgressBar progress={task.progress ?? 0} showPercentage={false} className="mt-1" />
      ) : null}
    </div>
  );
}
