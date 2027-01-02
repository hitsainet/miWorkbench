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
import { APIError } from '../../api/client';
import { OverlapResult, type OverlapView } from './OverlapResult';
import { unavailableReason } from './FitSourcePicker';
import {
  JLENS_REPLICATION_SETS,
  type JLensReplicationReport,
} from '../../types/jlens';

const POLL_MS = 5000;
const COMMIT_RE = /^[0-9a-f]{7,40}$/;
/** ENH-016 B3: the set's vendored copy (docs/schemas/jlens-eval-sets) at its pinned commit; no dataset needed. */
export const VENDORED = '__vendored__';
/** 052: an option naming a miDataworks `replication_eval` version is `dw:<version id>`. */
export const VERSION_PREFIX = 'dw:';

type ReplicationApi = Pick<typeof jlensApi, 'startReplicationRun' | 'listReplicationReports' | 'costEstimate'>;

interface ReplicationCardProps {
  modelId: string;
  /** The lens (artifact slug) to measure; '' when this model has none. */
  slug: string;
  /** Injected in tests; the real clients otherwise. */
  api?: ReplicationApi;
  listDatasets?: () => Promise<{ id: string; name: string }[]>;
  taskStatus?: typeof getTaskStatus;
  /** 052: miDataworks' `replication_eval` versions (rejects 503/502 when it is not connected / did not answer). */
  listVersions?: typeof jlensApi.listMidataworksSets;
  /** 052: the overlap check alone. */
  checkOverlap?: typeof jlensApi.runOverlapCheck;
  /** 052: the lens's stored overlap checks, newest first (`list_jlens_overlap_checks`). */
  listChecks?: typeof jlensApi.listOverlapChecks;
}

type Phase =
  | { kind: 'idle' }
  | { kind: 'running'; taskId: string }
  | { kind: 'failed'; reason: string }
  | { kind: 'overlap'; result: OverlapView }
  | { kind: 'finished' };

const defaultListDatasets = async () => (await getDatasets({ limit: 500 })).data;

export function ReplicationCard({
  modelId,
  slug,
  api = jlensApi,
  listDatasets = defaultListDatasets,
  taskStatus = getTaskStatus,
  listVersions = jlensApi.listMidataworksSets,
  checkOverlap = jlensApi.runOverlapCheck,
  listChecks = jlensApi.listOverlapChecks,
}: ReplicationCardProps) {
  const [lastCheck, setLastCheck] = useState<OverlapView | null>(null);
  const [versions, setVersions] = useState<{ version_id: string; label: string }[]>([]);
  const [versionsUnavailable, setVersionsUnavailable] = useState<string | null>(null);
  const [checked, setChecked] = useState<OverlapView | null>(null);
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
    // 052 FR-052.11: the newest stored overlap check of this lens.
    if (slug) {
      Promise.resolve()
        .then(() => listChecks(slug))
        .then((a) => setLastCheck((a.reports?.[0] as unknown as OverlapView) ?? null))
        .catch(() => setLastCheck(null));
    }
    // 052 FR-052.8: miDataworks versions for each set; with it absent the dataset path stays as it was.
    listVersions({ model_id: model?.repo_id, set_kind: 'replication_eval' })
      .then((a) => {
        setVersionsUnavailable(null);
        setVersions((a.items ?? []).map((v) => ({ version_id: v.version_id, label: `miDataworks ${v.version_id}` })));
      })
      .catch((err) => { setVersions([]); setVersionsUnavailable(unavailableReason(err)); });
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

  const sets = JLENS_REPLICATION_SETS.filter((n) => chosen[n]).map((name) =>
    chosen[name] === VENDORED
      ? { name }
      : chosen[name].startsWith(VERSION_PREFIX)
        ? { name, version_id: chosen[name].slice(VERSION_PREFIX.length) }
        : { name, dataset_id: chosen[name] });
  const running = phase.kind === 'running';
  const blocked = !modelId
    ? 'Select a model first.'
    : !slug
      ? 'No J-lens artifact for this model: a replication run measures a lens. Fit or download one first.'
      : sets.length === 0
        ? 'Choose at least one evaluation set: its vendored copy, or a dataset that holds it.'
        : commit.trim() !== '' && !COMMIT_RE.test(commit.trim())
          ? 'The reference commit is 7 to 40 hexadecimal characters (leave it empty for the vendored sets\' commit).'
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

  const start = async (overlapReason?: string) => {
    if (blocked) return;
    try {
      const accepted = await api.startReplicationRun({
        slug,
        sets,
        ...(commit.trim() ? { reference_commit: commit.trim() } : {}),
        gpu,
        ...(overlapReason ? { acknowledge_overlap: true, overlap_reason: overlapReason } : {}),
      });
      setPhase({ kind: 'running', taskId: accepted.task_id });
      follow(accepted.task_id);
    } catch (err) {
      // 052 FR-052.9: an overlap refusal carries its counts; show them with "Acknowledge and run".
      if (err instanceof APIError && err.data?.code === 'jlens_eval_overlap') {
        setPhase({ kind: 'overlap', result: { ...(err.data as unknown as OverlapView), blocked: true } });
        return;
      }
      setPhase({ kind: 'failed', reason: err instanceof Error ? err.message : 'The replication run was refused.' });
    }
  };

  const runCheck = async () => {
    if (!slug || sets.length === 0) return;
    try {
      setChecked(await checkOverlap({ slug, sets }));
    } catch (err) {
      setPhase({ kind: 'failed', reason: err instanceof Error ? err.message : 'The overlap check failed.' });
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
            <legend className={labelClass}>Evaluation sets — the vendored copy (pinned commit) or a dataset downloaded at a recorded commit</legend>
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
                  <option value={VENDORED}>vendored (pinned)</option>
                  {versions.map((v) => (
                    <option key={v.version_id} value={`${VERSION_PREFIX}${v.version_id}`}>{v.label}</option>
                  ))}
                  {datasets.map((d) => (
                    <option key={d.id} value={d.id}>{d.name}</option>
                  ))}
                </select>
              </div>
            ))}
            {versionsUnavailable && (
              <p className="text-[11px] text-slate-500" data-testid="jlens-replication-versions-unavailable">
                miDataworks versions: {versionsUnavailable}. The vendored copy and downloaded datasets still work.
              </p>
            )}
          </fieldset>
          <div>
            <label htmlFor="jlens-replication-commit" className={labelClass}>
              Reference commit (empty: the vendored sets&apos; commit)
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
            <button
              type="button"
              onClick={() => void runCheck()}
              disabled={!slug || sets.length === 0 || running}
              className="rounded-control border border-slate-300 px-2 py-1 text-xs text-slate-700 disabled:opacity-50 dark:border-slate-600 dark:text-slate-300"
            >
              Check overlap
            </button>
            <CancelTaskButton taskId={running ? phase.taskId : null} what="replication run" />
          </div>
          {phase.kind === 'overlap' && (
            <OverlapResult result={phase.result} onAcknowledge={(reason) => void start(reason)} />
          )}
          {checked && phase.kind !== 'overlap' && <OverlapResult result={checked} />}
          {!checked && lastCheck && phase.kind !== 'overlap' && (
            <div data-testid="jlens-overlap-last">
              <p className="text-[11px] text-slate-500">Last stored overlap check:</p>
              <OverlapResult result={lastCheck} />
            </div>
          )}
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
