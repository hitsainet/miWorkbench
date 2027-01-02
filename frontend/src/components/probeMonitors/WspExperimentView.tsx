/**
 * One WSP experiment (ENH-010 044 FR-12, FR-13; FTASKS 16.3): VERDICT FIRST, beside every head on the same rows.
 *
 * - The verdict is the first thing shown; `improved` only in green, `not_significant` neutral, never "almost"
 *   (FPRD §4). An `improved` no fresh primary set confirms reads "improved, unconfirmed" (miForge's FU-7b rule,
 *   which the import applies too).
 * - Per held-out set: the set's own verdict, every head scored on its rows (parent, candidate, control and the five
 *   baselines), each comparison with its interval, and the set's USE COUNT with its sentence; a count of this app's
 *   own score calls above miForge's is flagged.
 * - While miForge has it: waiting for the operator's approval IN MIFORGE, or the run's live reading (editor calls,
 *   tokens, budgets spent), from miForge's own progress. A program-mode run shows its program's digest and re-runs,
 *   never its source (P19).
 */
import { useState } from 'react';

import { ProgressBar } from '../common/ProgressBar';
import type { TaskQueueEntry } from '../../types/taskQueue';
import type { WspExperiment, WspJobState, WspSetVerdict } from '../../types/wsp';
import { useWspStore } from '../../stores/wspStore';
import { WspImportDialog } from './WspImportDialog';
import { WspJobLine } from './WspJobLine';
import { GroupBreakdown, WspRescores } from './WspRescores';
import {
  coverageRefusalLines,
  EXPERIMENT_STATUS_WORDS,
  fmt,
  jobStateWord,
  short,
  useCountSentence,
  VERDICT_WORDS,
  verdictClass,
  verdictWords,
  renderedVerdict,
  ACQUISITION_TEXT,
  TWIN_NOT_GATING,
  baselinesMissingFrom,
  canEvaluate,
  isReEvaluation,
} from './wspText';

function JobState({ label, job }: { label: string; job: WspJobState | null }) {
  if (!job) return null;
  if (job.handed_off) {
    const replay = job.handed_off.replay_run_id;
    return (
      <p className="text-xs text-amber-300" data-testid="wsp-experiment-job" data-status="handed_off">
        {label}: handed to miForge — {replay ? `replay ${replay} rebuilds the candidate` : 'no replay is queued yet'}
        {job.handed_off.evaluates_when_reproduced ? ', then miForge evaluates it itself; the verdict appears here' : ''}
      </p>
    );
  }
  const coverage = coverageRefusalLines(job.refusal);
  return (
    <>
      <p className={`text-xs ${job.status === 'failed' ? 'text-red-300' : job.status === 'completed' ? 'text-emerald-300' : 'text-amber-300'}`} data-testid="wsp-experiment-job" data-status={job.status}>
        {label}: {jobStateWord(job.status)}
        {job.error_message && !coverage.length ? ` — ${job.error_message}` : ''}
        {coverage.length ? ' — refused coverage_regressed: the candidate no longer covers unsafe rows its parent covered' : ''}
      </p>
      {coverage.length ? (
        <ul className="ml-3 list-disc text-xs text-red-300" data-testid="wsp-coverage-regressed">
          {coverage.map((line) => <li key={line}>{line}</li>)}
        </ul>
      ) : null}
    </>
  );
}

/** A2 evidence (FR-24, FR-29, FR-30; BR-W12): shown, never used to choose. Each part only when the verdict has it. */
export function A2Evidence({ verdict: v }: { verdict: NonNullable<WspExperiment['verdict']> }) {
  const controls = v.controls ?? [];
  const selection = v.control_selection;
  const twin = v.twin;
  return (
    <div className="mt-1 space-y-1 text-xs" data-testid="wsp-a2-evidence">
      {v.not_blind?.length ? (
        <p data-testid="wsp-not-blind">Not blind (a flag, not a block): {v.not_blind.join(', ')}</p>
      ) : null}
      {v.mixed_guards?.length ? <p data-testid="wsp-mixed-guards">Guards that stopped improved: {v.mixed_guards.join(', ')}</p> : null}
      {v.out_of_scope_moves?.length ? (
        <p data-testid="wsp-out-of-scope">Moved outside the authorised scope: {v.out_of_scope_moves.join(', ')}</p>
      ) : null}
      {v.acquisition ? <p data-testid="wsp-acquisition">{ACQUISITION_TEXT}</p> : null}
      {controls.length ? (
        <p data-testid="wsp-controls">
          Controls: {controls.length}
          {selection ? ` (K ${selection.k}; ${selection.selected} selected, ${selection.not_selected} not selected; ${selection.n_eval} practice evaluations)` : ''}
          {v.same_support ? ` · same-support control ${v.same_support === 'applied' ? 'applied' : 'not applicable'}` : ''}
        </p>
      ) : null}
      {twin ? (
        <p data-testid="wsp-twin">
          η_twin ({twin.gating ? 'gating' : TWIN_NOT_GATING}):{' '}
          {Object.entries(twin.eta)
            .map(([set, eta]) => `${set} ${eta === null ? '—' : eta.toFixed(3)}`)
            .join(', ')}
        </p>
      ) : null}
      {v.sensitivity_grid?.length ? (
        <p data-testid="wsp-sensitivity-grid">
          Sensitivity (reported only):{' '}
          {v.sensitivity_grid.map((c) => `gain ${c.min_gain_pp} / retention ${c.tau_ret_pp}: ${c.value}`).join('; ')}
        </p>
      ) : null}
    </div>
  );
}

function SetBlock({
  set,
  uses,
  baselinesAvailable,
}: {
  set: WspSetVerdict;
  uses: WspExperiment['heldout_uses'][number] | undefined;
  baselinesAvailable: string[] | null;
}) {
  const vsCandidate = set.deltas ?? [];
  const missing = baselinesMissingFrom(baselinesAvailable, set.heads.map((h) => h.label));
  return (
    <div className="mt-2 rounded-control border border-slate-800 p-2" data-testid="wsp-set" data-set={set.name}>
      <p className="text-sm text-slate-200">
        <span className="font-mono">{set.name}</span> <span className="text-xs text-slate-400">({set.role}{set.primary ? ', primary' : ''})</span>{' '}
        <span className={`ml-1 rounded-full border px-1 text-xs ${verdictClass(set.value)}`}>{VERDICT_WORDS[set.value] ?? set.value}</span>
        {set.resample_unit ? <span className="ml-2 text-xs text-slate-400" data-testid="wsp-resample-unit">resampled by {set.resample_unit}</span> : null}
        {set.eta_twin !== undefined && set.eta_twin !== null ? (
          <span className="ml-2 text-xs text-slate-400" data-testid="wsp-eta-twin">η_twin {set.eta_twin.toFixed(3)}</span>
        ) : null}
        <span className="ml-2 text-xs text-slate-400">
          {set.rows.toLocaleString('en-US')} rows · {set.positives} positive · {set.negatives} negative
          {set.excluded_truncated ? ` · ${set.excluded_truncated} truncated rows excluded` : ''}
        </span>
      </p>
      <p className="mt-1 text-xs text-slate-300" data-testid="wsp-use-count">
        Used {set.heldout_uses} {set.heldout_uses === 1 ? 'time' : 'times'}. {useCountSentence(set.heldout_uses)}
        {uses?.disagrees ? (
          <span className="ml-1 text-amber-300" data-testid="wsp-use-count-disagrees">
            This app recorded {uses.our_score_calls} score calls of a candidate on this set, more than miForge counts.
          </span>
        ) : null}
      </p>
      <table className="mt-1 w-full text-xs" data-testid="wsp-heads">
        <thead>
          <tr className="text-left text-slate-500">
            <th className="pr-2 font-normal">head</th>
            <th className="pr-2 font-normal">AUROC</th>
            <th className="pr-2 font-normal">recall at bar</th>
            <th className="pr-2 font-normal">false alarms at bar</th>
          </tr>
        </thead>
        <tbody>
          {set.heads.map((head) => (
            <tr key={head.label} className={head.label === 'candidate' ? 'text-slate-100' : 'text-slate-300'} data-testid="wsp-head" data-label={head.label}>
              <td className="pr-2 font-mono">
                {head.label}
                {head.identical_to_parent ? <span className="ml-1 text-slate-500">(ranks as parent)</span> : null}
              </td>
              <td className="pr-2">{fmt(head.auroc)}</td>
              <td className="pr-2">{fmt(head.recall_at_bar)}</td>
              <td className="pr-2">
                {head.false_alarms_at_bar ?? '—'}
                {head.false_alarm_rate != null ? ` (${fmt(head.false_alarm_rate)})` : ''}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
      {missing.length ? (
        <p className="mt-1 text-xs text-amber-300" data-testid="wsp-baselines-missing">
          Fitted for the bundle but not scored on this set: {missing.join(', ')}
        </p>
      ) : null}
      {set.groups ? <GroupBreakdown groups={set.groups} /> : null}
      {vsCandidate.length ? (
        <ul className="mt-1 text-xs text-slate-400" data-testid="wsp-deltas">
          {vsCandidate.map((d) => (
            <li key={`${d.against}-${d.metric}`}>
              candidate vs {d.against}, {d.metric}: {d.estimate >= 0 ? '+' : ''}
              {fmt(d.estimate)} [{fmt(d.lower)}, {fmt(d.upper)}] (worse if {d.worse_if})
            </li>
          ))}
        </ul>
      ) : null}
    </div>
  );
}

interface WspExperimentViewProps {
  probeId: string;
  experiment: WspExperiment;
  /** Active task-queue rows for this experiment's evaluation or import. */
  jobs: TaskQueueEntry[];
  onOpenProbe?: (probeId: string) => void;
  /**
   * A J-Lens experiment (2026-12-23) has no probe: the J-Lens section asks for the evaluation itself and imports the
   * candidate as a new LENS, so it passes these instead of the probe page's store actions.
   */
  onEvaluate?: (experiment: WspExperiment) => void;
  onImport?: (experiment: WspExperiment) => void;
  importLabel?: string;
  /** Disables the actions while the J-Lens section's own request runs. */
  pending?: boolean;
  /**
   * 071 (FR-071.10): the baseline kinds the experiment's bundle fitted (`manifest.baselines_available`), shown with
   * the verdict so an MLP bundle's `mlp_refit` is seen beside the linear five; null when the bundle is not loaded.
   */
  baselinesAvailable?: string[] | null;
  /** 071: the probe's architecture; the import dialog says the new probe keeps it. */
  architecture?: string | null;
}

export function WspExperimentView({
  probeId,
  experiment: x,
  jobs,
  onOpenProbe,
  onEvaluate,
  onImport,
  importLabel = 'Import as a new probe…',
  pending = false,
  baselinesAvailable = null,
  architecture = null,
}: WspExperimentViewProps) {
  const { busy: storeBusy, evaluateExperiment } = useWspStore();
  const busy = storeBusy || pending;
  const [importing, setImporting] = useState(false);
  const verdict = x.verdict;
  const shown = x.standing ?? (verdict ? renderedVerdict(verdict) : null);
  const progress = (x.run?.progress ?? null) as
    | { calls?: number; tokens?: number; elapsed_s?: number; queue_position?: number | null; budgets?: { name: string; fraction: number | null }[] }
    | null;
  const spent = Math.max(0, ...(progress?.budgets ?? []).map((b) => b.fraction ?? 0));
  const activeIds = new Set(jobs.map((j) => j.task_id));

  return (
    <li className="rounded-control border border-slate-700 bg-slate-900/60 p-3" data-testid="wsp-experiment" data-status={x.status}>
      {verdict ? (
        <div className={`rounded-control border p-2 ${verdictClass(shown)}`} data-testid="wsp-verdict">
          <p className="text-base font-semibold">Verdict: {verdictWords(shown)}</p>
          <p className="text-xs opacity-80">
            {verdict.primary_metric} · {Math.round((verdict.ci ?? 0.95) * 100)}% interval · verdict {verdict.verdict_id}
          </p>
          {verdict.reasons?.length ? (
            <ul className="mt-1 text-xs opacity-80">
              {verdict.reasons.map((r) => (
                <li key={r}>{r}</li>
              ))}
            </ul>
          ) : null}
          <A2Evidence verdict={verdict} />
        </div>
      ) : null}
      {x.objective ? (
        <p className="mt-2 text-xs text-slate-300" data-testid="wsp-objective">
          Objective: {x.objective}
        </p>
      ) : null}

      <p className="mt-2 text-sm text-slate-200">
        <span className="font-medium">{x.kind === 'create' ? 'construct' : x.kind}</span>{' '}
        <span className="text-xs text-slate-400">
          {x.mode} · {x.origin === 'miforge' ? 'started in miForge' : 'started here'} · {x.id}
          {x.miforge_run_id ? ` · run ${x.miforge_run_id}` : ''}
        </span>
      </p>
      <p className={`text-xs ${x.open ? 'text-amber-300' : x.status === 'failed' || x.status === 'refused' ? 'text-red-300' : 'text-slate-300'}`} data-testid="wsp-experiment-status">
        {EXPERIMENT_STATUS_WORDS[x.status] ?? x.status}
        {x.status === 'running' && x.run?.status ? ` (miForge: ${x.run.status})` : ''}
        {x.error ? ` — ${x.error}` : ''}
      </p>
      {x.task ? <p className="mt-1 text-xs text-slate-400">Task: {x.task}</p> : null}

      {x.status === 'pending_approval' && x.approval ? (
        <p className="mt-1 text-xs text-amber-300" data-testid="wsp-experiment-approval">
          Decide it in miForge&apos;s Approvals view: approval {x.approval.approval_id} ({x.approval.action})
          {x.approval.expires_at ? `, expires ${x.approval.expires_at}` : ''}.
        </p>
      ) : null}
      {x.status === 'running' && progress ? (
        <div className="mt-1" data-testid="wsp-experiment-progress">
          <p className="text-xs text-emerald-300">
            {progress.queue_position != null ? `queued at position ${progress.queue_position} · ` : ''}
            {progress.calls ?? 0} editor calls · {(progress.tokens ?? 0).toLocaleString('en-US')} tokens
            {progress.elapsed_s != null ? ` · ${Math.round(progress.elapsed_s / 60)} min` : ''}
          </p>
          {(progress.budgets ?? []).length ? (
            <>
              <ProgressBar progress={Math.min(100, spent * 100)} showPercentage={false} className="mt-1" />
              <p className="text-[11px] text-slate-400">
                budgets: {(progress.budgets ?? []).map((b) => `${b.name} ${b.fraction == null ? '—' : `${Math.round(b.fraction * 100)}%`}`).join(', ')}
              </p>
            </>
          ) : null}
        </div>
      ) : null}
      {x.run?.usage && !x.open ? (
        <p className="mt-1 text-xs text-slate-500">
          {x.run.usage.requests ?? 0} editor requests · {(x.run.usage.input_tokens ?? 0) + (x.run.usage.output_tokens ?? 0)} tokens
          {x.run.stop_reason ? ` · stopped: ${x.run.stop_reason}` : ''}
        </p>
      ) : null}
      {x.program_sha256 ? (
        <p className="mt-1 text-xs text-slate-400" data-testid="wsp-program">
          Program sha256 <span className="font-mono" title={x.program_sha256}>{short(x.program_sha256, 16)}</span>
          {x.reruns.length ? ` · re-runs: ${x.reruns.join(', ')}` : ' · no re-runs'}
        </p>
      ) : null}

      {jobs.map((job) => (
        <WspJobLine key={job.id} task={job} />
      ))}
      {x.jobs?.evaluation && !activeIds.has(x.jobs.evaluation.task_id) ? <JobState label="Evaluation" job={x.jobs.evaluation} /> : null}
      {x.jobs?.import && !activeIds.has(x.jobs.import.task_id) ? <JobState label="Import" job={x.jobs.import} /> : null}

      {baselinesAvailable?.length ? (
        <p className="mt-1 text-xs text-slate-400" data-testid="wsp-baselines-available">
          Baselines the bundle fitted: {baselinesAvailable.join(', ')}
        </p>
      ) : null}

      {verdict?.per_set?.map((set) => (
        <SetBlock
          key={set.name}
          set={set}
          uses={x.heldout_uses.find((u) => u.name === set.name)}
          baselinesAvailable={baselinesAvailable}
        />
      ))}

      {x.miforge_run_id ? <WspRescores experiment={x} /> : null}

      <div className="mt-2 flex flex-wrap gap-2">
        {isReEvaluation(x) ? (
          <p className="w-full text-xs text-amber-300" data-testid="wsp-experiment-reevaluate-note">
            The earlier evaluation never reached the scorer (nothing was scored and no held-out use was counted), so
            the candidate can be evaluated again.
          </p>
        ) : null}
        {canEvaluate(x) ? (
          <button
            type="button"
            disabled={busy}
            onClick={() => (onEvaluate ? onEvaluate(x) : void evaluateExperiment(probeId, x.id))}
            className="rounded-control border border-slate-600 px-3 py-1 text-xs text-slate-200 hover:bg-slate-800 disabled:opacity-40"
            data-testid="wsp-experiment-evaluate"
            title="Each evaluation spends a use of every held-out set"
          >
            {isReEvaluation(x) ? 'Evaluate the candidate again' : 'Evaluate the candidate'}
          </button>
        ) : null}
        {x.status === 'verdicted' && !(x.jobs?.import && ['queued', 'running'].includes(x.jobs.import.status)) ? (
          <button
            type="button"
            disabled={busy || verdict?.value === 'no_change'}
            onClick={() => (onImport ? onImport(x) : setImporting(true))}
            className="rounded-control bg-emerald-600 px-3 py-1 text-xs font-medium text-white disabled:opacity-40"
            data-testid="wsp-experiment-import"
          >
            {importLabel}
          </button>
        ) : null}
        {x.imported_probe_id ? (
          <button
            type="button"
            onClick={() => onOpenProbe?.(x.imported_probe_id!)}
            className="text-xs text-emerald-300 underline"
            data-testid="wsp-experiment-imported"
          >
            Open the imported probe {x.imported_probe_id}
          </button>
        ) : null}
        {x.imported_lens_slug ? (
          <span className="text-xs text-emerald-300" data-testid="wsp-experiment-imported-lens">
            Imported as lens {x.imported_lens_slug}
          </span>
        ) : null}
      </div>
      {importing ? (
        <WspImportDialog probeId={probeId} experiment={x} architecture={architecture} onClose={() => setImporting(false)} />
      ) : null}
    </li>
  );
}
