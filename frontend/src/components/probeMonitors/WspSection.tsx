/**
 * "Weight-space experiments" on a probe's page (ENH-010 044 FR-16, US-1; FTASKS 16.1–16.4; train W-2, 2026-11-28).
 *
 * ⚠ WHY THIS EXISTS (operator, 2026-11-28): held-out captures, bundles, experiments and candidate imports ran with no
 * UI showing their progress or completion. This section shows each one's state — queued, running, done, failed and
 * why — from the server: a job's own task-queue row while it runs (the reading Active Operations shows, handed in by
 * the panel's `useProbeGpuJobs`), and the capture, bundle and experiment rows once it ends.
 *
 * It reloads every 5 s while anything here is under way, and once more when one of its jobs leaves the active list.
 */
import { useEffect, useMemo, useState } from 'react';
import { ChevronDown, ChevronRight } from 'lucide-react';

import type { ProbeDataset } from '../../types/probeMonitor';
import type { TaskQueueEntry } from '../../types/taskQueue';
import { useWspStore } from '../../stores/wspStore';
import { WspBundles } from './WspBundles';
import { WspCaptures } from './WspCaptures';
import { WspCandidateImport } from './WspCandidateImport';
import { WspExperimentForm } from './WspExperimentForm';
import { WspExperimentView } from './WspExperimentView';
import type { WspExperimentQuery } from '../../types/wsp';
import { isWspJob, phaseRefusalHint, searchProblemOf } from './wspText';

export const WSP_POLL_MS = 5000;

/** The experiments page size, as the list route's default. */
const EXPERIMENT_PAGE = 20;
/** The statuses the search offers (`services/wsp_experiments.py`). */
const EXPERIMENT_STATUSES = [
  'importing_bundle',
  'pending_approval',
  'running',
  'evaluating',
  'awaiting_evaluation',
  'verdicted',
  'imported',
  'no_change',
  'refused',
  'failed',
  'cancelled',
];

interface WspSectionProps {
  probeId: string;
  /** Every probe dataset view, to name the sets and find the source datasets. */
  datasets: ProbeDataset[];
  /** The view the probe's run trained on (its practice rows' source). */
  trainViewId: string | null;
  /** The probe's active task-queue rows (`useProbeGpuJobs`). */
  jobs?: TaskQueueEntry[];
  onOpenProbe?: (probeId: string) => void;
  /** Open on first render (a test, or a deep link). */
  initiallyOpen?: boolean;
  /** 071: the probe's head architecture (`linear` for a pre-069 row); an imported candidate keeps it. */
  architecture?: string | null;
}

export function WspSection({
  probeId,
  datasets,
  trainViewId,
  jobs = [],
  onOpenProbe,
  initiallyOpen = false,
  architecture = null,
}: WspSectionProps) {
  const [open, setOpen] = useState(initiallyOpen);
  const {
    probeId: loaded,
    captures,
    bundles,
    experiments,
    miforge,
    refusal,
    load,
    clearRefusal,
    experimentQuery,
    experimentsTotal,
    experimentsElsewhere,
    setExperimentQuery,
  } = useWspStore();
  const [search, setSearch] = useState(experimentQuery.search ?? '');
  const [searchProblem, setSearchProblem] = useState<string | null>(null);
  const page = experimentQuery.offset ?? 0;
  const mine = loaded === probeId;
  const wspJobs = jobs.filter(isWspJob);
  const jobKey = wspJobs.map((j) => `${j.task_id}:${j.status}`).join(',');

  const live =
    mine &&
    (captures.some((c) => !c.superseded_at && (c.status === 'pending' || c.status === 'running')) ||
      bundles.some((b) => b.status === 'building') ||
      experiments.some((x) => x.open || x.jobs?.import?.status === 'queued' || x.jobs?.import?.status === 'running'));

  useEffect(() => {
    if (open) void load(probeId);
  }, [open, probeId, jobKey, load]);

  useEffect(() => {
    if (!open || !(live || wspJobs.length)) return undefined;
    const timer = window.setInterval(() => void load(probeId), WSP_POLL_MS);
    return () => window.clearInterval(timer);
  }, [open, live, wspJobs.length, probeId, load]);

  const names = useMemo(() => Object.fromEntries(datasets.map((d) => [d.id, d.name])), [datasets]);
  const sources = useMemo(() => {
    const viewIds = new Set<string>([...(trainViewId ? [trainViewId] : []), ...(mine ? captures.map((c) => c.dataset_id) : [])]);
    const seen = new Map<string, string>();
    for (const view of datasets.filter((d) => viewIds.has(d.id))) {
      if (!seen.has(view.dataset_id)) seen.set(view.dataset_id, view.name);
    }
    return [...seen].map(([datasetId, label]) => ({ datasetId, label }));
  }, [datasets, trainViewId, captures, mine]);

  const readyCapture = mine && captures.some((c) => !c.superseded_at && c.status === 'ready' && c.role !== 'calibration');

  return (
    <section className="mt-4 rounded-control border border-slate-800 p-3" data-testid="wsp-section">
      <button
        type="button"
        onClick={() => setOpen(!open)}
        aria-expanded={open}
        className="flex items-center gap-1 text-sm font-medium text-slate-200"
        data-testid="wsp-section-toggle"
      >
        {open ? <ChevronDown className="h-4 w-4" /> : <ChevronRight className="h-4 w-4" />}
        Weight-space experiments
        {wspJobs.length ? <span className="ml-2 text-xs text-amber-300">{wspJobs.length} under way</span> : null}
      </button>
      {open && mine ? (
        <div className="mt-2">
          {refusal ? (
            <p className="rounded-control border border-red-900/60 bg-red-950/30 p-2 text-xs text-red-300" data-testid="wsp-refusal">
              {refusal.code}: {refusal.message}{' '}
              <button type="button" onClick={() => clearRefusal()} className="ml-1 underline">
                dismiss
              </button>
              {phaseRefusalHint(refusal) ? (
                <span className="block text-amber-300" data-testid="wsp-refusal-setting" data-setting={refusal.setting ?? ''}>
                  {phaseRefusalHint(refusal)}
                </span>
              ) : null}
            </p>
          ) : null}
          <WspCaptures
            probeId={probeId}
            captures={captures}
            jobs={wspJobs.filter((j) => j.task_type === 'wsp_heldout_capture')}
            datasetNames={names}
          />
          <WspBundles
            probeId={probeId}
            bundles={bundles}
            jobs={wspJobs.filter((j) => j.task_type === 'wsp_bundle_build')}
            canBuild={readyCapture}
            sources={sources}
          />
          <div className="mt-4" data-testid="wsp-experiments">
            <p className="text-xs uppercase text-slate-400">Experiments</p>
            {miforge && !miforge.reachable ? (
              <p className="mt-1 text-xs text-amber-300" data-testid="wsp-miforge-unreachable">
                miForge is not reachable, so experiments cannot be started or refreshed: {miforge.reason}
              </p>
            ) : null}
            <form
              className="mt-1 flex flex-wrap items-center gap-2"
              data-testid="wsp-experiment-search"
              onSubmit={(event) => {
                event.preventDefault();
                const text = search.trim();
                const problem = searchProblemOf(text);
                setSearchProblem(problem);
                if (problem) return;
                void setExperimentQuery(probeId, { search: text, offset: undefined });
              }}
            >
              <input
                aria-label="Find by miForge run or candidate id"
                className="w-64 rounded-control border border-slate-700 bg-slate-900 px-2 py-1 text-xs text-slate-200"
                placeholder="miForge run (wsp_…) or candidate (wspc_…)"
                value={search}
                onChange={(event) => setSearch(event.target.value)}
              />
              <select
                aria-label="Experiment status"
                className="rounded-control border border-slate-700 bg-slate-900 px-2 py-1 text-xs text-slate-200"
                value={experimentQuery.status ?? ''}
                onChange={(event) =>
                  void setExperimentQuery(probeId, { status: event.target.value || undefined, offset: undefined })
                }
              >
                <option value="">any status</option>
                {EXPERIMENT_STATUSES.map((s) => (
                  <option key={s} value={s}>
                    {s}
                  </option>
                ))}
              </select>
              <select
                aria-label="Experiment kind"
                className="rounded-control border border-slate-700 bg-slate-900 px-2 py-1 text-xs text-slate-200"
                value={experimentQuery.kind ?? ''}
                onChange={(event) =>
                  void setExperimentQuery(probeId, {
                    kind: (event.target.value || undefined) as WspExperimentQuery['kind'],
                    offset: undefined,
                  })
                }
              >
                <option value="">any kind</option>
                <option value="repair">repair</option>
                <option value="construct">construct</option>
                <option value="inspect">inspect</option>
              </select>
              <select
                aria-label="Experiment mode"
                className="rounded-control border border-slate-700 bg-slate-900 px-2 py-1 text-xs text-slate-200"
                value={experimentQuery.mode ?? ''}
                onChange={(event) =>
                  void setExperimentQuery(probeId, {
                    mode: (event.target.value || undefined) as WspExperimentQuery['mode'],
                    offset: undefined,
                  })
                }
              >
                <option value="">any mode</option>
                <option value="session">session</option>
                <option value="program">program</option>
              </select>
              <button type="submit" className="rounded-control bg-slate-700 px-2 py-1 text-xs text-slate-100">
                Find
              </button>
              {experimentsTotal !== null ? (
                <span className="text-xs text-slate-400" data-testid="wsp-experiments-count">
                  {experimentsTotal === 0 ? 0 : page + 1}–{page + experiments.length} of {experimentsTotal}
                </span>
              ) : null}
            </form>
            {searchProblem ? (
              <p className="mt-1 text-xs text-amber-300" data-testid="wsp-experiment-search-problem">
                {searchProblem}
              </p>
            ) : null}
            {experiments.length === 0 ? (
              <p className="mt-1 text-sm text-slate-400">
                {experimentQuery.search || experimentQuery.status ? 'No experiment matches.' : 'No experiment yet.'}
              </p>
            ) : null}
            {mine && experiments.length === 0 && experimentsElsewhere.length > 0 ? (
              <ul className="mt-1 space-y-1 text-xs text-slate-300" data-testid="wsp-experiments-elsewhere">
                {experimentsElsewhere.map((row) => (
                  <li key={row.id}>
                    Held by probe {row.probe_id ?? 'unknown'}: experiment {row.id} ({row.kind ?? 'unknown kind'},{' '}
                    {row.status ?? 'unknown status'}
                    {row.verdict ? `, ${row.verdict}` : ''})
                  </li>
                ))}
              </ul>
            ) : null}
            <ul className="mt-1 space-y-2">
              {experiments.map((x) => (
                <WspExperimentView
                  key={x.id}
                  probeId={probeId}
                  experiment={x}
                  jobs={wspJobs.filter(
                    (j) => j.task_id === x.evaluation_task_id || j.task_id === (x.import_acknowledgement as { task_id?: string } | null)?.task_id,
                  )}
                  onOpenProbe={onOpenProbe}
                  baselinesAvailable={bundles.find((b) => b.bundle_id === x.bundle_id)?.manifest?.baselines_available ?? null}
                  architecture={architecture}
                />
              ))}
            </ul>
            {experimentsTotal !== null && (page > 0 || page + experiments.length < experimentsTotal) ? (
              <div className="mt-2 flex gap-2">
                <button
                  type="button"
                  disabled={page === 0}
                  className="rounded-control bg-slate-800 px-2 py-1 text-xs text-slate-200 disabled:opacity-40"
                  data-testid="wsp-experiments-newer"
                  onClick={() => void setExperimentQuery(probeId, { offset: Math.max(page - EXPERIMENT_PAGE, 0) })}
                >
                  Newer
                </button>
                <button
                  type="button"
                  disabled={page + experiments.length >= experimentsTotal}
                  className="rounded-control bg-slate-800 px-2 py-1 text-xs text-slate-200 disabled:opacity-40"
                  data-testid="wsp-experiments-more"
                  onClick={() => void setExperimentQuery(probeId, { offset: page + EXPERIMENT_PAGE })}
                >
                  Older
                </button>
              </div>
            ) : null}
            {miforge?.reachable !== false ? <WspExperimentForm probeId={probeId} bundles={bundles} /> : null}
          </div>
          {/* ENH-014 PW3a FR-3a.21: a candidate from its files (miForge need not be reachable from here). */}
          <WspCandidateImport probeId={probeId} architecture={architecture} />
        </div>
      ) : null}
    </section>
  );
}
