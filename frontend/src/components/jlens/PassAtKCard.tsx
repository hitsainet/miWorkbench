/**
 * J-lens pass@k (ENH-016 B3): the UI twin of `start_jlens_pass_at_k` and `get_jlens_pass_at_k`.
 *
 * Shows the lens's ACCEPTANCE GATE as recorded in its validation.json (its multihop pass@10 against the logit lens's,
 * and the verdict) and the pass@k table per evaluation set — pass@1, pass@5, pass@10 and the AUC for the J-lens and
 * the logit-lens baseline. A run is started here (GPU; it may wait for the operator) and followed to its end. A failed
 * set is shown with its reason, never as an empty row; nothing measured reads "not measured", never zero.
 */

import { useCallback, useEffect, useRef, useState } from 'react';
import { Loader2 } from 'lucide-react';
import { jlensApi } from '../../api/jlens';
import { getTaskStatus } from '../../api/models';
import { AUTO_GPU, GpuRequest, GpuSelect } from '../common/GpuSelect';
import { CancelTaskButton } from './CancelTaskButton';
import { returnedWithoutBuilding } from './taskOutcome';
import { HelpLink } from '../help/HelpLink';
import {
  JLENS_REPLICATION_SETS,
  type JLensAcceptanceGate,
  type JLensPassAtKAnswer,
  type JLensPassAtKFigures,
  type JLensPairedInterval,
  type JLensSixSetRow,
} from '../../types/jlens';

const POLL_MS = 5000;

type PassAtKApi = Pick<typeof jlensApi, 'startPassAtK' | 'getPassAtK'>;

interface PassAtKCardProps {
  modelId: string;
  /** The lens (artifact slug); '' when this model has none. */
  slug: string;
  api?: PassAtKApi;
  taskStatus?: typeof getTaskStatus;
}

type Phase =
  | { kind: 'idle' }
  | { kind: 'running'; taskId: string }
  | { kind: 'failed'; reason: string }
  | { kind: 'finished' };

const fmt = (v: number | undefined) => (typeof v === 'number' ? v.toFixed(3) : '—');
const signed = (v: number) => `${v >= 0 ? '+' : ''}${v.toFixed(3)}`;

/** 057 FR-057.27: the paired interval of lens minus logit lens that decides the gate. */
function IntervalText({ interval }: { interval: JLensPairedInterval }) {
  return (
    <>
      paired difference {signed(interval.diff)}, 95% interval [{signed(interval.low)}, {signed(interval.high)}]{' '}
      ({interval.excludes_zero ? 'excludes 0' : 'includes 0'}; {interval.n} items, {interval.resamples} resamples)
    </>
  );
}

/** 057 FR-057.27: every set's pass@10 and its interval, reported beside the gate; never deciding it. */
function SixSets({ rows }: { rows: Record<string, JLensSixSetRow> }) {
  return (
    <table className="mt-1 w-full text-[11px] text-slate-700 dark:text-slate-300" data-testid="jlens-passk-six-sets">
      <thead>
        <tr className="text-slate-500">
          <th className="pr-2 text-left font-normal">set</th>
          <th className="pr-2 text-right font-normal">lens pass@10</th>
          <th className="pr-2 text-right font-normal">logit pass@10</th>
          <th className="text-left font-normal">paired interval (lens − logit)</th>
        </tr>
      </thead>
      <tbody>
        {Object.entries(rows).map(([name, row]) => (
          <tr key={name} data-testid={`jlens-passk-six-${name}`}>
            <td className="pr-2 font-mono">{name}</td>
            {row.status !== 'measured' ? (
              <td colSpan={3}>{row.status}</td>
            ) : (
              <>
                <td className="pr-2 text-right">{fmt(row.jlens_pass_at_10)}</td>
                <td className="pr-2 text-right">{fmt(row.logit_pass_at_10)}</td>
                <td>{row.interval ? <IntervalText interval={row.interval} /> : 'no per-item values'}</td>
              </>
            )}
          </tr>
        ))}
      </tbody>
    </table>
  );
}

function GateLine({ gate, testId }: { gate: JLensAcceptanceGate; testId: string }) {
  return (
    <p
      className={`text-[11px] ${gate.passed ? 'text-emerald-700 dark:text-emerald-400' : 'text-red-600 dark:text-red-400'}`}
      data-testid={testId}
      title={gate.rule}
    >
      Acceptance ({gate.set} pass@{gate.k}): lens {fmt(gate.jlens_pass_at_10)} vs logit lens {fmt(gate.logit_pass_at_10)} —{' '}
      {gate.passed ? 'accepted' : 'not accepted'}
      {gate.interval ? (
        <span className="block" data-testid={`${testId}-interval`}>
          <IntervalText interval={gate.interval} />; passes only when the lower bound is above 0
        </span>
      ) : (
        <span className="block" data-testid={`${testId}-old-rule`}>
          Recorded under the old rule (lens pass@10 above the logit lens&apos;s, no interval): re-measure.
        </span>
      )}
    </p>
  );
}

function Row({ name, lens, figures }: { name: string; lens: string; figures?: JLensPassAtKFigures }) {
  return (
    <tr data-testid={`jlens-passk-row-${name}-${lens}`}>
      <td className="pr-2 font-mono">{name}</td>
      <td className="pr-2">{lens}</td>
      <td className="pr-2 text-right">{fmt(figures?.pass_at_1)}</td>
      <td className="pr-2 text-right">{fmt(figures?.pass_at_5)}</td>
      <td className="pr-2 text-right">{fmt(figures?.pass_at_10)}</td>
      <td className="text-right">{fmt(figures?.auc)}</td>
    </tr>
  );
}

export function PassAtKCard({ modelId, slug, api = jlensApi, taskStatus = getTaskStatus }: PassAtKCardProps) {
  const [answer, setAnswer] = useState<JLensPassAtKAnswer | null>(null);
  const [readError, setReadError] = useState<string | null>(null);
  const [gpu, setGpu] = useState<GpuRequest>(AUTO_GPU);
  const [phase, setPhase] = useState<Phase>({ kind: 'idle' });
  // THE RUN CONTROLS OPEN ON REQUEST, as the Replication card's do: the panel keeps every
  // <select> out of its scrolling region until the operator asks for one (JLensPanel layout rule).
  const [open, setOpen] = useState(false);
  const timer = useRef<ReturnType<typeof setTimeout> | null>(null);
  useEffect(() => () => { if (timer.current) clearTimeout(timer.current); }, []);

  const reread = useCallback(async () => {
    if (!slug) return;
    setReadError(null);
    try {
      setAnswer(await api.getPassAtK(slug));
    } catch (err) {
      setReadError(err instanceof Error ? err.message : 'Could not read the pass@k report.');
    }
  }, [slug, api]);

  useEffect(() => {
    setAnswer(null);
    void reread();
  }, [reread]);

  const running = phase.kind === 'running';
  const blocked = !modelId
    ? 'Select a model first.'
    : !slug
      ? 'No J-lens artifact for this model: pass@k measures a lens. Fit or download one first.'
      : running
        ? 'A pass@k run is already running.'
        : null;

  const follow = (taskId: string) => {
    timer.current = setTimeout(async () => {
      try {
        const st = await taskStatus(taskId);
        if (st.state === 'SUCCESS') {
          const stopped = returnedWithoutBuilding(st.result);
          setPhase(stopped ? { kind: 'failed', reason: stopped } : { kind: 'finished' });
          void reread();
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
      const accepted = await api.startPassAtK({ slug, gpu });
      setPhase({ kind: 'running', taskId: accepted.task_id });
      follow(accepted.task_id);
    } catch (err) {
      setPhase({ kind: 'failed', reason: err instanceof Error ? err.message : 'The pass@k run was refused.' });
    }
  };

  const report = answer?.report ?? null;
  const labelClass = 'mb-1 block text-xs text-slate-600 dark:text-slate-400';
  const inputClass =
    'w-full rounded-control border border-slate-300 bg-white px-2 py-1.5 text-xs text-slate-900 dark:border-slate-600 dark:bg-slate-900 dark:text-slate-100';

  return (
    <section
      className="rounded-card border border-slate-200 bg-white p-3 dark:border-slate-700 dark:bg-slate-800"
      data-testid="jlens-passk"
    >
      <div className="flex flex-wrap items-center gap-2">
        <span className="text-xs font-medium text-slate-600 dark:text-slate-400">pass@k</span>
        <span className="text-[10px] text-slate-500">this lens and the logit lens on the reference&apos;s six sets</span>
        <HelpLink topic="jlens-pass-at-k" />
        <button
          type="button"
          onClick={() => setOpen((v) => !v)}
          disabled={!modelId}
          data-testid="jlens-passk-open"
          className="ml-auto rounded-control border border-slate-300 px-2 py-1 text-xs text-slate-700 hover:bg-slate-100 disabled:opacity-50 dark:border-slate-600 dark:text-slate-300 dark:hover:bg-slate-700"
        >
          {open || running ? 'Close' : 'Measure…'}
        </button>
      </div>

      <div className="mt-2 space-y-2">
        {answer?.acceptance ? (
          <GateLine gate={answer.acceptance} testId="jlens-passk-acceptance" />
        ) : (
          answer && (
            <p className="text-[11px] text-slate-500" data-testid="jlens-passk-acceptance-none">
              No acceptance gate recorded: this lens was validated before the pass@k gate.
            </p>
          )
        )}
        {(report?.gate?.six_sets ?? answer?.acceptance?.six_sets) && (
          <SixSets rows={(report?.gate?.six_sets ?? answer?.acceptance?.six_sets)!} />
        )}
        {readError && <p className="text-[11px] text-red-600 dark:text-red-400" role="alert">{readError}</p>}

        {report ? (
          <div data-testid="jlens-passk-table">
            <p className="text-[10px] text-slate-500">
              Sets at reference commit <span className="font-mono">{report.eval_sets_commit.slice(0, 10)}</span>; both lenses
              over layers {report.layers.length ? `${report.layers[0]}–${report.layers[report.layers.length - 1]}` : '—'};{' '}
              {report.created_at}
            </p>
            <table className="mt-1 w-full text-[11px] text-slate-700 dark:text-slate-300">
              <thead>
                <tr className="text-slate-500">
                  <th className="pr-2 text-left font-normal">set</th>
                  <th className="pr-2 text-left font-normal">lens</th>
                  <th className="pr-2 text-right font-normal">pass@1</th>
                  <th className="pr-2 text-right font-normal">pass@5</th>
                  <th className="pr-2 text-right font-normal">pass@10</th>
                  <th className="text-right font-normal">AUC</th>
                </tr>
              </thead>
              <tbody>
                {JLENS_REPLICATION_SETS.filter((name) => report.sets[name]).map((name) => {
                  const entry = report.sets[name];
                  if (entry.status !== 'measured' || !entry.lenses) {
                    return (
                      <tr key={name} data-testid={`jlens-passk-failed-${name}`}>
                        <td className="pr-2 font-mono">{name}</td>
                        <td colSpan={5} className="text-red-600 dark:text-red-400">
                          failed: {entry.reason ?? 'no reason recorded'}
                        </td>
                      </tr>
                    );
                  }
                  return [
                    <Row key={`${name}-j`} name={name} lens="J-lens" figures={entry.lenses.jlens} />,
                    <Row key={`${name}-l`} name={name} lens="logit lens" figures={entry.lenses.logit} />,
                  ];
                })}
              </tbody>
            </table>
          </div>
        ) : (
          answer && (
            <p className="text-[11px] text-slate-500" data-testid="jlens-passk-none">
              Not measured for this lens file yet.
            </p>
          )
        )}

        {(open || running) && (<>
        <GpuSelect
          id="jlens-passk-gpu"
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
            className="rounded-control bg-emerald-600 px-3 py-1.5 text-sm font-medium text-white hover:bg-emerald-700 disabled:cursor-not-allowed disabled:bg-slate-300 dark:disabled:bg-slate-700"
          >
            {running ? (
              <span className="flex items-center gap-1">
                <Loader2 className="h-3 w-3 animate-spin" /> Running…
              </span>
            ) : (
              'Measure pass@k'
            )}
          </button>
          <CancelTaskButton taskId={running ? phase.taskId : null} what="pass@k run" />
        </div>
        </>)}
        {phase.kind === 'running' && (
          <p className="text-[11px] text-slate-600 dark:text-slate-300" role="status" data-testid="jlens-passk-running">
            Running — queued as {phase.taskId.slice(0, 8)}…
          </p>
        )}
        {phase.kind === 'failed' && (
          <p className="text-[11px] text-red-600 dark:text-red-400" role="alert" data-testid="jlens-passk-failed">
            {phase.reason}
          </p>
        )}
        {phase.kind === 'finished' && (
          <p className="text-[11px] text-emerald-700 dark:text-emerald-400" role="status" data-testid="jlens-passk-finished">
            Report written.
          </p>
        )}
      </div>
    </section>
  );
}
