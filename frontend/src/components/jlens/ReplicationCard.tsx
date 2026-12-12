/**
 * J-lens replication run (050 FTASKS 7.3; FR-050.24 to .29): the UI twin of `start_jlens_replication_run` and
 * `list_jlens_replication_reports`.
 *
 * Five states, each said as such: COST (what one readout costs, asked of the server, before anything runs), START
 * (the form: the sets, each with the miWorkbench dataset that holds it, and the REQUIRED reference commit), RUNNING
 * (the queued task, followed to its end), FAILED (a refusal or a failed task, with the server's reason, never
 * swallowed) and FINISHED (the stored reports, newest first, a failed set kept with its reason).
 *
 * The server refuses an unpinned set before queuing and names it (FR-050.27); this card does not pre-judge which
 * datasets are pinned, it shows the refusal. The report is written whether its figures are favourable or not.
 */

import { useCallback, useEffect, useRef, useState } from 'react';
import { Loader2 } from 'lucide-react';
import { jlensApi, type JLensCostEstimate } from '../../api/jlens';
import { getDatasets } from '../../api/datasets';
import { getTaskStatus } from '../../api/models';
import { useModelsStore } from '../../stores/modelsStore';
import { AUTO_GPU, GpuRequest, GpuSelect } from '../common/GpuSelect';
import { CancelTaskButton } from './CancelTaskButton';
import { returnedWithoutBuilding } from './taskOutcome';
import { HelpLink } from '../help/HelpLink';
import {
  JLENS_REPLICATION_SETS,
  type JLensReplicationReport,
} from '../../types/jlens';

const POLL_MS = 5000;
const COMMIT_RE = /^[0-9a-f]{7,40}$/;

type ReplicationApi = Pick<typeof jlensApi, 'startReplicationRun' | 'listReplicationReports' | 'costEstimate'>;

interface ReplicationCardProps {
  modelId: string;
  /** The lens (artifact slug) to measure; '' when this model has none. */
  slug: string;
  /** Injected in tests; the real clients otherwise. */
  api?: ReplicationApi;
  listDatasets?: () => Promise<{ id: string; name: string }[]>;
  taskStatus?: typeof getTaskStatus;
}

type Phase =
  | { kind: 'idle' }
  | { kind: 'running'; taskId: string }
  | { kind: 'failed'; reason: string }
  | { kind: 'finished' };

const defaultListDatasets = async () => (await getDatasets({ limit: 500 })).data;

export function ReplicationCard({
  modelId,
  slug,
  api = jlensApi,
  listDatasets = defaultListDatasets,
  taskStatus = getTaskStatus,
}: ReplicationCardProps) {
  const [open, setOpen] = useState(false);
  const [datasets, setDatasets] = useState<{ id: string; name: string }[]>([]);
  const [chosen, setChosen] = useState<Record<string, string>>({});
  const [commit, setCommit] = useState('');
  const [gpu, setGpu] = useState<GpuRequest>(AUTO_GPU);
  const [phase, setPhase] = useState<Phase>({ kind: 'idle' });
  const [reports, setReports] = useState<JLensReplicationReport[] | null>(null);
  const [readError, setReadError] = useState<string | null>(null);
  const [estimate, setEstimate] = useState<JLensCostEstimate | null>(null);

  const timer = useRef<ReturnType<typeof setTimeout> | null>(null);
  useEffect(() => () => { if (timer.current) clearTimeout(timer.current); }, []);

  const model = useModelsStore((s) => s.models.find((m) => m.id === modelId));
  const dModel = model?.architecture_config?.hidden_size;
  const nLayers = model?.architecture_config?.num_hidden_layers;

  const reread = useCallback(async () => {
    if (!slug) return;
    setReadError(null);
    try {
      setReports((await api.listReplicationReports(slug)).reports);
    } catch (err) {
      setReadError(err instanceof Error ? err.message : 'Could not read the replication reports.');
    }
  }, [slug, api]);

  useEffect(() => {
    setReports(null);
    if (!open) return;
    void reread();
    listDatasets().then(setDatasets).catch(() => setDatasets([]));
    // listDatasets is a stable default or a test stub.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [open, reread]);

  // COST: one readout, priced by the server (never computed here, so the UI and the tool quote the same figure).
  useEffect(() => {
    setEstimate(null);
    if (!open || !dModel || !nLayers) return;
    let cancelled = false;
    api
      .costEstimate({ operation: 'readout', d_model: dModel, n_layers: nLayers })
      .then((e) => { if (!cancelled) setEstimate(e); })
      .catch(() => { if (!cancelled) setEstimate(null); });
    return () => { cancelled = true; };
  }, [open, dModel, nLayers, api]);

  const sets = JLENS_REPLICATION_SETS.filter((n) => chosen[n]).map((name) => ({ name, dataset_id: chosen[name] }));
  const running = phase.kind === 'running';
  const blocked = !modelId
    ? 'Select a model first.'
    : !slug
      ? 'No J-lens artifact for this model: a replication run measures a lens. Fit or download one first.'
      : sets.length === 0
        ? 'Choose at least one evaluation set and the dataset that holds it.'
        : !COMMIT_RE.test(commit.trim())
          ? 'The reference commit is required (7 to 40 hexadecimal characters): a figure without it cannot be compared later.'
          : running
            ? 'A replication run is already running.'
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
          void reread();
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
      const accepted = await api.startReplicationRun({
        slug,
        sets,
        reference_commit: commit.trim(),
        gpu,
      });
      setPhase({ kind: 'running', taskId: accepted.task_id });
      follow(accepted.task_id);
    } catch (err) {
      setPhase({ kind: 'failed', reason: err instanceof Error ? err.message : 'The replication run was refused.' });
    }
  };

  const inputClass =
    'w-full rounded-control border border-slate-300 bg-white px-2 py-1.5 text-xs text-slate-900 dark:border-slate-600 dark:bg-slate-900 dark:text-slate-100';
  const labelClass = 'mb-1 block text-xs text-slate-600 dark:text-slate-400';

  return (
    <section
      className="rounded-card border border-slate-200 bg-white p-3 dark:border-slate-700 dark:bg-slate-800"
      data-testid="jlens-replication"
    >
      <div className="flex flex-wrap items-center gap-2">
        <span className="text-xs font-medium text-slate-600 dark:text-slate-400">Replication run</span>
        <span className="text-[10px] text-slate-500">this lens over the reference&apos;s evaluation sets</span>
        <HelpLink topic="jlens-replication" />
        <button
          type="button"
          onClick={() => setOpen((v) => !v)}
          disabled={!modelId}
          className="ml-auto rounded-control border border-slate-300 px-2 py-1 text-xs text-slate-700 hover:bg-slate-100 disabled:opacity-50 dark:border-slate-600 dark:text-slate-300 dark:hover:bg-slate-700"
        >
          {open ? 'Close' : 'Replication…'}
        </button>
      </div>

      {open && (
        <div className="mt-3 space-y-3">
          <p className="text-[11px] text-slate-600 dark:text-slate-400" data-testid="jlens-replication-cost" title={estimate?.basis}>
            {estimate
              ? `Estimated cost per prompt (order of magnitude): ${estimate.order_of_magnitude_seconds} s, peak ${estimate.order_of_magnitude_peak_bytes} bytes plus the resident model; the run reads every row of each set. ${estimate.basis}`
              : 'No cost estimate: this model’s dimensions are not recorded.'}
          </p>

          <fieldset className="space-y-1" disabled={running}>
            <legend className={labelClass}>Evaluation sets — the dataset holding each (downloaded at a recorded commit)</legend>
            {JLENS_REPLICATION_SETS.map((name) => (
              <div key={name} className="grid grid-cols-3 items-center gap-2">
                <label htmlFor={`jlens-replication-set-${name}`} className="text-[11px] text-slate-700 dark:text-slate-300">
                  {name}
                </label>
                <select
                  id={`jlens-replication-set-${name}`}
                  value={chosen[name] ?? ''}
                  onChange={(e) => setChosen((c) => ({ ...c, [name]: e.target.value }))}
                  className={`${inputClass} col-span-2`}
                >
                  <option value="">not run</option>
                  {datasets.map((d) => (
                    <option key={d.id} value={d.id}>{d.name}</option>
                  ))}
                </select>
              </div>
            ))}
          </fieldset>
          <div>
            <label htmlFor="jlens-replication-commit" className={labelClass}>
              Reference commit (required)
            </label>
            <input
              id="jlens-replication-commit"
              type="text"
              value={commit}
              onChange={(e) => setCommit(e.target.value)}
              disabled={running}
              className={`${inputClass} font-mono`}
            />
          </div>
          <GpuSelect
            id="jlens-replication-gpu"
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
                'Start replication run'
              )}
            </button>
            <CancelTaskButton taskId={running ? phase.taskId : null} what="replication run" />
          </div>
          {blocked && !running && (
            <p className="text-[11px] text-amber-700 dark:text-amber-400" data-testid="jlens-replication-blocked">{blocked}</p>
          )}
          {phase.kind === 'running' && (
            <p className="text-[11px] text-slate-600 dark:text-slate-300" role="status" data-testid="jlens-replication-running">
              Running — queued as {phase.taskId.slice(0, 8)}…
            </p>
          )}
          {phase.kind === 'failed' && (
            <p className="text-[11px] text-red-600 dark:text-red-400" role="alert" data-testid="jlens-replication-failed">
              {phase.reason}
            </p>
          )}
          {phase.kind === 'finished' && (
            <p className="text-[11px] text-emerald-700 dark:text-emerald-400" role="status" data-testid="jlens-replication-finished">
              Report written.
            </p>
          )}

          {readError && <p className="text-[11px] text-red-600 dark:text-red-400" role="alert">{readError}</p>}
          <div data-testid="jlens-replication-reports">
            <p className="text-xs font-medium text-slate-700 dark:text-slate-300">Reports, newest first</p>
            {reports && reports.length === 0 && (
              <p className="text-[11px] text-slate-500">None recorded for this lens.</p>
            )}
            <ul className="space-y-1">
              {(reports ?? []).map((r) => (
                <li key={r.report_id ?? r.created_at ?? r.reference_commit} className="text-[11px] text-slate-700 dark:text-slate-300">
                  <span className="font-mono">{r.report_id ?? 'legacy-unbound'}</span>
                  {r.created_at ? ` · ${r.created_at}` : ''} · reference {r.reference_commit} ·{' '}
                  {r.complete ? 'complete' : 'incomplete'}
                  {(r.sets ?? [])
                    .filter((s) => s.status === 'failed')
                    .map((s) => (
                      <span key={s.name} className="block pl-3 text-red-600 dark:text-red-400">
                        {s.name} failed: {s.reason ?? 'no reason recorded'}
                      </span>
                    ))}
                </li>
              ))}
            </ul>
          </div>
        </div>
      )}
    </section>
  );
}
