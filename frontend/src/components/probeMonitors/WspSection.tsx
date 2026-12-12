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
import { isWspJob } from './wspText';

export const WSP_POLL_MS = 5000;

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
}

export function WspSection({ probeId, datasets, trainViewId, jobs = [], onOpenProbe, initiallyOpen = false }: WspSectionProps) {
  const [open, setOpen] = useState(initiallyOpen);
  const { probeId: loaded, captures, bundles, experiments, miforge, refusal, load, clearRefusal } = useWspStore();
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
            {experiments.length === 0 ? <p className="mt-1 text-sm text-slate-400">No experiment yet.</p> : null}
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
                />
              ))}
            </ul>
            {miforge?.reachable !== false ? <WspExperimentForm probeId={probeId} bundles={bundles} /> : null}
          </div>
          {/* ENH-014 PW3a FR-3a.21: a candidate from its files (miForge need not be reachable from here). */}
          <WspCandidateImport probeId={probeId} />
        </div>
      ) : null}
    </section>
  );
}
