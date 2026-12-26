/**
 * J-lens consumer checks (ENH-016 053 FR-8): the UI twin of `run_jlens_consumer_checks`.
 *
 * miServer validates a lens at mount itself. This runs what only miWorkbench can: CROSS_IMPLEMENTATION (its readout of
 * each case beside miServer's, through the same lens bytes) and ROUND_TRIP on what miServer served. miServer is located
 * first: when it is absent, lacks these bytes or does not mount them, the answer is `not_run` with miServer's reason
 * and the next step, and both classes stay DEFERRED. Otherwise a GPU task is queued (it may wait for the operator) and
 * followed to its end; the result is written into the lens's validation report.
 */

import { useEffect, useRef, useState } from 'react';
import { Loader2 } from 'lucide-react';
import { jlensApi, type JLensConsumerChecksAnswer } from '../../api/jlens';
import { getTaskStatus } from '../../api/models';
import { AUTO_GPU, GpuRequest, GpuSelect } from '../common/GpuSelect';
import { CancelTaskButton } from './CancelTaskButton';
import { returnedWithoutBuilding } from './taskOutcome';

const POLL_MS = 5000;

type ConsumerChecksApi = Pick<typeof jlensApi, 'runConsumerChecks'>;

interface ConsumerChecksCardProps {
  /** The lens (artifact slug); '' when this model has none. */
  slug: string;
  api?: ConsumerChecksApi;
  taskStatus?: typeof getTaskStatus;
}

type Phase =
  | { kind: 'idle' }
  | { kind: 'not_run'; answer: JLensConsumerChecksAnswer }
  | { kind: 'running'; taskId: string }
  | { kind: 'failed'; reason: string }
  | { kind: 'finished' };

function nextTool(answer: JLensConsumerChecksAnswer): string | null {
  const first = answer.next?.[0];
  return first && typeof first.tool === 'string' ? first.tool : null;
}

export function ConsumerChecksCard({ slug, api = jlensApi, taskStatus = getTaskStatus }: ConsumerChecksCardProps) {
  const [gpu, setGpu] = useState<GpuRequest>(AUTO_GPU);
  const [phase, setPhase] = useState<Phase>({ kind: 'idle' });
  const [open, setOpen] = useState(false);
  const timer = useRef<ReturnType<typeof setTimeout> | null>(null);
  useEffect(() => () => { if (timer.current) clearTimeout(timer.current); }, []);
  useEffect(() => { setPhase({ kind: 'idle' }); }, [slug]);

  const running = phase.kind === 'running';
  const blocked = !slug
    ? 'No J-lens artifact for this model: the consumer checks test a lens. Fit or download one first.'
    : running
      ? 'The consumer checks are already running.'
      : null;

  const follow = (taskId: string) => {
    timer.current = setTimeout(async () => {
      try {
        const st = await taskStatus(taskId);
        if (st.state === 'SUCCESS') {
          const stopped = returnedWithoutBuilding(st.result);
          setPhase(stopped ? { kind: 'failed', reason: stopped } : { kind: 'finished' });
          return;
        }
        if (st.state === 'FAILURE' || st.state === 'REVOKED') {
          setPhase({ kind: 'failed', reason: st.error ?? 'Failed with no reported reason.' });
          return;
        }
        follow(taskId);
      } catch (err) {
        setPhase({ kind: 'failed', reason: err instanceof Error ? err.message : 'Lost track of the task.' });
      }
    }, POLL_MS);
  };

  const start = async () => {
    if (blocked) return;
    try {
      const answer = await api.runConsumerChecks(slug, gpu);
      if (answer.status === 'not_run' || !answer.task_id) {
        setPhase({ kind: 'not_run', answer });
        return;
      }
      setPhase({ kind: 'running', taskId: answer.task_id });
      follow(answer.task_id);
    } catch (err) {
      setPhase({ kind: 'failed', reason: err instanceof Error ? err.message : 'The consumer checks were refused.' });
    }
  };

  const labelClass = 'mb-1 block text-xs text-slate-600 dark:text-slate-400';
  const inputClass =
    'w-full rounded-control border border-slate-300 bg-white px-2 py-1.5 text-xs text-slate-900 dark:border-slate-600 dark:bg-slate-900 dark:text-slate-100';

  return (
    <section
      className="rounded-card border border-slate-200 bg-white p-3 dark:border-slate-700 dark:bg-slate-800"
      data-testid="jlens-consumer-checks"
    >
      <div className="flex flex-wrap items-center gap-2">
        <span className="text-xs font-medium text-slate-600 dark:text-slate-400">Consumer checks</span>
        <span className="text-[10px] text-slate-500">
          this lens read out here and by miServer, compared (CROSS_IMPLEMENTATION, ROUND_TRIP)
        </span>
        <button
          type="button"
          onClick={() => setOpen((v) => !v)}
          disabled={!slug}
          data-testid="jlens-consumer-checks-open"
          className="ml-auto rounded-control border border-slate-300 px-2 py-1 text-xs text-slate-700 hover:bg-slate-100 disabled:opacity-50 dark:border-slate-600 dark:text-slate-300 dark:hover:bg-slate-700"
        >
          {open || running ? 'Close' : 'Run…'}
        </button>
      </div>

      <div className="mt-2 space-y-2">
        {(open || running) && (<>
          <GpuSelect
            id="jlens-consumer-checks-gpu"
            label="GPU"
            value={gpu}
            onChange={setGpu}
            disabled={running}
            labelClassName={labelClass}
            selectClassName={`${inputClass} disabled:opacity-50`}
          />
          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              onClick={() => void start()}
              disabled={Boolean(blocked)}
              title={blocked ?? undefined}
              data-testid="jlens-consumer-checks-run"
              className="rounded-control bg-emerald-600 px-3 py-1.5 text-sm font-medium text-white hover:bg-emerald-700 disabled:cursor-not-allowed disabled:bg-slate-300 dark:disabled:bg-slate-700"
            >
              {running ? (
                <span className="flex items-center gap-1">
                  <Loader2 className="h-3 w-3 animate-spin" /> Running…
                </span>
              ) : (
                'Run consumer checks'
              )}
            </button>
            <CancelTaskButton taskId={running ? phase.taskId : null} what="consumer checks" />
          </div>
        </>)}
        {phase.kind === 'not_run' && (
          <p className="text-[11px] text-amber-700 dark:text-amber-400" role="status" data-testid="jlens-consumer-checks-not-run">
            Not run: {phase.answer.reason ?? 'miServer cannot run them now.'} Both checks stay deferred.
            {nextTool(phase.answer) && <> Next: <span className="font-mono">{nextTool(phase.answer)}</span>.</>}
          </p>
        )}
        {phase.kind === 'running' && (
          <p className="text-[11px] text-slate-600 dark:text-slate-300" role="status" data-testid="jlens-consumer-checks-running">
            Running — queued as {phase.taskId.slice(0, 8)}…
          </p>
        )}
        {phase.kind === 'failed' && (
          <p className="text-[11px] text-red-600 dark:text-red-400" role="alert" data-testid="jlens-consumer-checks-failed">
            {phase.reason}
          </p>
        )}
        {phase.kind === 'finished' && (
          <p className="text-[11px] text-emerald-700 dark:text-emerald-400" role="status" data-testid="jlens-consumer-checks-finished">
            Written into the lens&apos;s validation report.
          </p>
        )}
      </div>
    </section>
  );
}
