/**
 * Probe Monitors panel (Feature 032 FR-14).
 *
 * Tabs: Datasets / Runs / Probes / Judge / Judge prompts / Behaviours.
 *
 * ⚠ EVERY NUMBER HERE COMES FROM THE SERVER, INCLUDING THE RUNG'S WORDING. Nothing is
 * derived, averaged or rounded into existence in this file. A refused evaluation renders
 * its REASON rather than a zero — see `MetricsTable`.
 */
import { useEffect, useState } from 'react';
import { AlertTriangle, Loader2, Radar, X } from 'lucide-react';

import { MetricsTable } from '../probeMonitors/MetricsTable';
import { ProbeExportSection } from '../probeMonitors/ProbeExportSection';
import { ProbeArchitectureBlock } from '../probeMonitors/ArchitectureFields';
import { identityOf } from '../probeMonitors/probeIdentity';
import { DatasetsTab } from '../probeMonitors/DatasetsTab';
import { ProbeRunForm } from '../probeMonitors/ProbeRunForm';
import { RungChip } from '../probeMonitors/RungChip';
import { useModelsStore } from '../../stores/modelsStore';
import { probeMonitorsApi } from '../../api/probeMonitors';
import { JudgeRunForm } from '../probeMonitors/JudgeRunForm';
import { JudgeRunHeading, JudgeRunResults } from '../probeMonitors/JudgeRunResults';
import { JudgeRunLiveProgress } from '../probeMonitors/LiveProgress';
import { JudgePromptsTab } from '../probeMonitors/JudgePromptsTab';
import { BehavioursTab } from '../probeMonitors/BehavioursTab';
import { ProbeBehaviourEditor } from '../probeMonitors/ProbeBehaviourEditor';
import { conceptOf, labelSeparation } from '../probeMonitors/probeConcept';
import { ProbeActions } from '../probeMonitors/ProbeActions';
import { ProbeBatchScore } from '../probeMonitors/ProbeBatchScore';
import { ThresholdDial } from '../probeMonitors/ThresholdDial';
import { CalibrationSizeLine } from '../probeMonitors/CalibrationSizeLine';
import { EverydayTextLine, NonsenseTextLine } from '../probeMonitors/EverydayTextLine';
import { CatchRateLine } from '../probeMonitors/CatchRateLine';
import { TransferCaution } from '../probeMonitors/TransferCaution';
import { ProbeTile } from '../probeMonitors/ProbeTile';
import { BarrierSection } from '../probeMonitors/BarrierSection';
import { BarrierAcceptanceSection } from '../probeMonitors/BarrierAcceptanceSection';
import { WspLineage } from '../probeMonitors/WspLineage';
import { WspSection } from '../probeMonitors/WspSection';
import { RunTile } from '../probeMonitors/RunTile';
import { SweepGrid } from '../probeMonitors/SweepGrid';
import { useProbeMonitorWebSocket } from '../../hooks/useProbeMonitorWebSocket';
import { useProbeGpuJobs } from '../../hooks/useProbeGpuJobs';
import {
  DEFAULT_RUN_FILTER,
  runFilterActive,
  useProbeMonitorsStore,
  type ProbeTab,
} from '../../stores/probeMonitorsStore';
import { ArchitectureFilter, useArchitectureFilters } from '../probeMonitors/ArchitectureFilter';
import { ProbeListFilters } from '../probeMonitors/ProbeListFilters';
import { DEFAULT_PROBE_FILTER, filterProbes, type ProbeListFilter } from '../probeMonitors/probeListFilter';

/** The run states the Runs tab's status filter offers (`ProbeRunStatus`; the same as `list_probe_training_runs`). */
const RUN_STATUSES = ['pending', 'running', 'completed', 'failed', 'cancelled'];

const TABS: { id: ProbeTab; label: string }[] = [
  { id: 'datasets', label: 'Datasets' },
  { id: 'runs', label: 'Runs' },
  { id: 'probes', label: 'Probes' },
  { id: 'judge', label: 'Judge' },
  { id: 'judge-prompts', label: 'Judge prompts' },
  { id: 'behaviours', label: 'Behaviours' },
];

export function ProbeMonitorsPanel() {
  const {
    activeTab,
    setActiveTab,
    datasets,
    runs,
    runFilter,
    filteredRuns,
    setRunFilter,
    probes,
    judgeRuns,
    report,
    openProbeId,
    isLoading,
    error,
    clearError,
    loadDatasets,
    loadRuns,
    loadProbes,
    loadJudgeRuns,
    openReport,
    closeReport,
    cancelRun,
    deleteRun,
    submitJudgeRun,
    cancelJudgeRun,
    evaluateProbe,
    recalibrateProbe,
    scoreProbe,
  } = useProbeMonitorsStore();

  const [followedRun, setFollowedRun] = useState<string | null>(null);
  // Operator request 2026-12-29: every list mixing probe heads filters by architecture (values from the registry).
  const architectureFilters = useArchitectureFilters();
  const [probeFilter, setProbeFilter] = useState<ProbeListFilter>(DEFAULT_PROBE_FILTER);
  const shownProbes = filterProbes(probes, probeFilter, architectureFilters);
  const shownRuns = filteredRuns ?? runs;
  useProbeMonitorWebSocket(followedRun);

  const fetchModels = useModelsStore((state) => state.fetchModels);
  useEffect(() => {
    void loadRuns();
    void loadDatasets();
    // The tiles name the model a run read; without this they show a bare `m_…` id.
    void fetchModels();
  }, [loadRuns, loadDatasets, fetchModels]);

  /**
   * ⚠ THE LIST REFRESHES WHILE ANYTHING IS LIVE, AND IT DID NOT BEFORE.
   *
   * `loadRuns()` ran once on mount and the WebSocket hook follows ONE run, so a list containing a
   * running job sat frozen at whatever stage it was at when the panel opened. With stages that
   * legitimately take fifteen minutes — `pooled_capture` is a single forward pass over 8,000 rows
   * — a stale tile is indistinguishable from a stuck job, which is exactly the question an
   * operator opens this panel to answer.
   *
   * Polled rather than pushed because the list is many runs and the channel is per-run; 5 s is
   * well inside the 60 s at which the server heartbeats, so the bar moves when the server says it
   * does. The interval is torn down the moment nothing is live, so an idle panel is silent.
   */
  const anyLive = runs.some((run) =>
    ['pending', 'running', 'cancelling'].includes(run.status)
  );
  useEffect(() => {
    if (!anyLive) return undefined;
    const timer = setInterval(() => void loadRuns(), 5000);
    return () => clearInterval(timer);
  }, [anyLive, loadRuns]);

  useEffect(() => {
    if (activeTab === 'probes') void loadProbes();
    if (activeTab === 'judge') void loadJudgeRuns();
  }, [activeTab, loadProbes, loadJudgeRuns]);

  // Long probe GPU jobs (evaluations, WSP captures) by probe, read from the task queue so a reload or a job
  // started from MCP is still seen. When one ends, the probe's results changed: reload them (2026-11-27).
  const gpuJobs = useProbeGpuJobs(activeTab === 'probes', (probeId) => {
    void loadProbes();
    if (openProbeId === probeId) void openReport(probeId);
  });

  // 070 (debt, D48): while a barrier probe's steering acceptance is live, the Probes list is re-read every 5 s, so a
  // closed tile's chip changes when the acceptance ends (the list carries `steering`); silent once none is live.
  const anyAcceptanceLive = probes.some((probe) => Boolean(probe.steering?.live_acceptance_id));
  useEffect(() => {
    if (activeTab !== 'probes' || !anyAcceptanceLive) return undefined;
    const timer = setInterval(() => void loadProbes(), 5000);
    return () => clearInterval(timer);
  }, [activeTab, anyAcceptanceLive, loadProbes]);

  // The Judge tab refreshes while a judge run is live, as the Runs list does: the server writes a
  // reading every few seconds, and a list loaded once showed 0% for a run that was 60% through.
  const anyJudgeLive = judgeRuns.some((run) => ['pending', 'running'].includes(run.status));
  useEffect(() => {
    if (activeTab !== 'judge' || !anyJudgeLive) return undefined;
    const timer = setInterval(() => void loadJudgeRuns(), 5000);
    return () => clearInterval(timer);
  }, [activeTab, anyJudgeLive, loadJudgeRuns]);

  // Follow whichever run is live, so the socket carries its progress.
  useEffect(() => {
    const live = runs.find((run) => run.status === 'running' || run.status === 'pending');
    setFollowedRun(live ? live.id : null);
  }, [runs]);

  // A probe VIEW's display name: its config is what distinguishes five views of one repo
  // ("anthropic_hh_balanced"), and the bare name repeats the repo for every row.
  const datasetNames = Object.fromEntries(
    datasets.map((d) => [d.id, d.config || d.name])
  );
  const { models } = useModelsStore();
  const modelNames = Object.fromEntries(models.map((m) => [m.id, m.name]));

  /*
   * A probe knows its RUN, not its model or its corpus — so a probe tile that showed only what the
   * probe row carries could not say what it detects or what it reads. Both are one hop away
   * through the run the panel has already loaded, so the tile gets them without another request.
   */
  const runsById = Object.fromEntries(runs.map((run) => [run.id, run]));
  const modelNameForRun = (runId: string) => {
    const run = runsById[runId];
    return run ? modelNames[run.model_id] ?? run.model_id : null;
  };
  /*
   * ⚠ THE CONCEPT, NOT THE VIEW NAME. This used to return `datasetNames[...]`, which is
   * `config || name` — and the training view's config is literally "training", so every
   * tile read "detects training". `conceptOf` reads the label mapping's positive side,
   * which is what the probe was actually fitted to separate.
   */
  const datasetsById = Object.fromEntries(datasets.map((d) => [d.id, d]));
  const trainViewForRun = (runId: string) => {
    const run = runsById[runId];
    if (!run) return null;
    return conceptOf(datasetsById[run.train_dataset_id]) ?? run.train_dataset_id;
  };
  /*
   * The labels themselves, both sides. `trainViewForRun` names only what the probe fires ON;
   * a probe is a boundary, and the same positive label against a different negative one is a
   * different detector. `labelSeparation` returns null rather than half a contrast.
   */
  const labelsForRun = (runId: string) => {
    const run = runsById[runId];
    if (!run) return null;
    return labelSeparation(datasetsById[run.train_dataset_id]);
  };

  return (
    <div className="p-6" data-testid="probe-monitors-panel">
      <header className="mb-4 flex items-center gap-3">
        <Radar className="h-6 w-6 text-emerald-400" aria-hidden="true" />
        <div>
          <h1 className="text-xl font-semibold text-slate-100">Probe Monitors</h1>
          <p className="text-sm text-slate-400">
            A readout over one layer's residual stream (linear, MLP or attention), evaluated
            on data it was not fitted on.
          </p>
        </div>
      </header>

      {error ? (
        <div
          className="mb-4 flex items-start gap-2 rounded-control border border-amber-700 bg-amber-950/40 p-3 text-sm text-amber-200"
          data-testid="probe-error"
        >
          <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" aria-hidden="true" />
          {/* VERBATIM. A 422 here names both class counts, and rewording it would lose
              the numbers a user needs to fix their mapping. */}
          <span className="flex-1">{error}</span>
          <button type="button" onClick={clearError} className="text-amber-300 hover:text-amber-100">
            <X className="h-4 w-4" />
          </button>
        </div>
      ) : null}

      <nav className="mb-4 flex gap-1 border-b border-slate-700" role="tablist">
        {TABS.map((tab) => (
          <button
            key={tab.id}
            type="button"
            role="tab"
            aria-selected={activeTab === tab.id}
            onClick={() => setActiveTab(tab.id)}
            className={`px-3 py-2 text-sm ${
              activeTab === tab.id
                ? 'border-b-2 border-emerald-500 text-slate-100'
                : 'text-slate-400 hover:text-slate-200'
            }`}
          >
            {tab.label}
          </button>
        ))}
      </nav>

      {isLoading ? (
        <p className="mb-3 flex items-center gap-2 text-sm text-slate-400">
          <Loader2 className="h-4 w-4 animate-spin" aria-hidden="true" /> Loading…
        </p>
      ) : null}

      {activeTab === 'datasets' ? <DatasetsTab /> : null}

      {activeTab === 'runs' ? (
        <section data-testid="tab-runs">
          <div className="mb-4">
            <ProbeRunForm onSubmitted={() => void loadRuns()} />
          </div>
          <div className="mb-3 flex flex-wrap items-center gap-3" data-testid="run-filters">
            <ArchitectureFilter
              value={runFilter.architecture}
              onChange={(architecture) => void setRunFilter({ ...runFilter, architecture })}
              filters={architectureFilters}
              testId="run-filter-architecture"
            />
            <label className="text-xs text-slate-400">
              Status{' '}
              <select
                aria-label="Status"
                value={runFilter.status}
                onChange={(e) => void setRunFilter({ ...runFilter, status: e.target.value })}
                data-testid="run-filter-status"
                className="rounded-control border border-slate-700 bg-slate-900 px-1 py-0.5 text-xs text-slate-200"
              >
                <option value="">Any</option>
                {RUN_STATUSES.map((status) => (
                  <option key={status} value={status}>{status}</option>
                ))}
              </select>
            </label>
            <label className="text-xs text-slate-400">
              Model{' '}
              <select
                aria-label="Model"
                value={runFilter.modelId}
                onChange={(e) => void setRunFilter({ ...runFilter, modelId: e.target.value })}
                data-testid="run-filter-model"
                className="rounded-control border border-slate-700 bg-slate-900 px-1 py-0.5 text-xs text-slate-200"
              >
                <option value="">Any</option>
                {models.map((m) => (
                  <option key={m.id} value={m.id}>{m.name}</option>
                ))}
              </select>
            </label>
            {runFilterActive(runFilter) ? (
              <button
                type="button"
                className="text-xs text-slate-400 underline"
                onClick={() => void setRunFilter(DEFAULT_RUN_FILTER)}
              >
                Clear filters
              </button>
            ) : null}
          </div>
          {shownRuns.length === 0 ? (
            <p className="text-sm text-slate-400">
              {runFilterActive(runFilter) ? 'No probe runs match these filters.' : 'No probe runs yet.'}
            </p>
          ) : (
            <ul className="space-y-2">
              {shownRuns.map((run) => (
                <RunTile
                  key={run.id}
                  run={run}
                  modelNames={modelNames}
                  datasetNames={datasetNames}
                  onCancel={(id) => void cancelRun(id)}
                  onDelete={(id) => void deleteRun(id)}
                >
                  {/* No margin here: the tile places this beside the facts and owns the gap. */}
                  {run.layer_selection ? <SweepGrid selection={run.layer_selection} /> : null}
                </RunTile>
              ))}
            </ul>
          )}
        </section>
      ) : null}

      {activeTab === 'probes' ? (
        <section data-testid="tab-probes">
          {probes.length ? (
            <ProbeListFilters
              probes={probes}
              value={probeFilter}
              onChange={setProbeFilter}
              filters={architectureFilters}
            />
          ) : null}
          {probes.length === 0 ? (
            <p className="text-sm text-slate-400">No probes have been trained yet.</p>
          ) : shownProbes.length === 0 ? (
            <p className="text-sm text-slate-400">No probes match these filters.</p>
          ) : (
            <ul className="space-y-2">
              {shownProbes.map((probe) => (
                <ProbeTile
                  key={probe.id}
                  probe={probe}
                  modelName={modelNameForRun(probe.run_id)}
                  trainViewName={trainViewForRun(probe.run_id)}
                  labelSeparation={labelsForRun(probe.run_id)}
                  expanded={openProbeId === probe.id}
                  onToggle={() =>
                    openProbeId === probe.id ? closeReport() : void openReport(probe.id)
                  }
                  gpuJobs={gpuJobs[probe.id]}
                >
                  {openProbeId === probe.id && report ? (
                <div
                  className="mt-4 rounded-card border border-slate-700 bg-slate-900/80 p-4"
                  data-testid="probe-report"
                >
                  <div className="mb-3 flex items-start justify-between">
                    <RungChip
                      rung={report.probe.rung}
                      language={report.rung_language}
                      nextStep={report.rung_next_step}
                      reasons={report.probe.rung_reasons}
                    />
                    <button
                      type="button"
                      onClick={closeReport}
                      className="text-slate-400 hover:text-slate-200"
                      aria-label="Close report"
                    >
                      <X className="h-4 w-4" />
                    </button>
                  </div>
                  <ProbeBehaviourEditor
                    probeId={report.probe.id}
                    behaviour={report.probe.behaviour}
                    behaviourLabel={report.probe.behaviour_label}
                    onSaved={() => {
                      void openReport(report.probe.id);
                      void loadProbes();
                    }}
                  />
                  <MetricsTable
                    evaluations={report.evaluations}
                    datasetNames={datasetNames}
                  />
                  {report.judge_runs.length ? (
                    <div className="mt-3" data-testid="report-judge-runs">
                      <p className="text-xs uppercase text-slate-400">Compared with a judge</p>
                      {report.judge_runs.map((run) => (
                        <div key={run.id} className="mt-2 rounded-control border border-slate-800 p-2 text-sm">
                          <JudgeRunHeading run={run} />
                          <JudgeRunResults run={run} datasetNames={datasetNames} />
                        </div>
                      ))}
                    </div>
                  ) : null}
                  {/* The one statement that a probe's absolute score does not transfer between
                      distributions — server-assembled on every report since 032 and rendered
                      nowhere until the threshold became a dial. Its own component so it can be
                      TESTED rather than scraped: this panel is never rendered by a test. */}
                  <TransferCaution transfer={report.threshold_transfer} evaluations={report.evaluations} />
                  {/* Feature 040 S2 (FR-19): how many negatives the bar rests on, and what the target allows. */}
                  <CalibrationSizeLine size={report.calibration_size ?? null} />
                  {/* ENH-006 D82: false alarms on everyday text at the shipped bar — rung 2 needs few. */}
                  <EverydayTextLine check={report.everyday_text ?? null} />
                  {/* ENH-006 D84: the catch rate at the shipped bar on unseen tasks, and false alarms on
                      nonsense text — rung 2 needs both too. */}
                  <CatchRateLine check={report.catch_rate ?? null} />
                  <NonsenseTextLine check={report.nonsense_text ?? null} />
                  {report.paired_probe_id ? (
                    <p className="mt-3 text-xs text-slate-400">
                      Paired with{' '}
                      <button
                        type="button"
                        className="underline"
                        onClick={() => void openReport(report.paired_probe_id!)}
                      >
                        {report.paired_probe_id}
                      </button>{' '}
                      — the other variant at the same layer and rule.
                    </p>
                  ) : null}
                      <ProbeActions
                    probeId={report.probe.id}
                    concept={trainViewForRun(report.probe.run_id) ?? undefined}
                    rule={report.probe.rule}
                    datasets={datasets}
                    alreadyEvaluated={report.evaluations.map((e) => e.dataset_id)}
                    onEvaluate={async (ids) => {
                      const ok = await evaluateProbe(report.probe.id, ids);
                      if (ok) void loadProbes();
                      return ok;
                    }}
                    onScore={(input) => scoreProbe(report.probe.id, input)}
                    onPollScore={(taskId) =>
                      probeMonitorsApi.getScoreResult(report.probe.id, taskId)
                    }
                  />
                  {/* ENH-014 PW3c (B 65): several texts at once, beside the single score box. */}
                  <ProbeBatchScore probeId={report.probe.id} />

                  {/* The dial sits between the evidence and the export, because that is the
                      order the decision runs in: read what the probe does, choose where to cut
                      it, then publish. Above the export specifically, since committing a move
                      invalidates the cached definition the export section is about. */}
                  <ThresholdDial
                    probeId={report.probe.id}
                    currentThreshold={report.probe.threshold}
                    currentTargetFpr={report.probe.target_fpr}
                    onRecalibrate={(body) => recalibrateProbe(report.probe.id, body)}
                  />

              {/* 033: the export flow lives ON the report, because every refusal it can give is
                      about the evidence shown above it — the rung, and whether the SAE has a home. */}
                  {/* 069: what kind of head this is, before the export that carries it. */}
                  <ProbeArchitectureBlock
                    architecture={report.probe.architecture}
                    params={report.probe.architecture_params}
                    parameterCount={report.probe.parameter_count}
                    capabilities={report.probe.capabilities}
                  />
                  {/* 070: a barrier probe's sweep and figures, then its steering acceptance and where it is armed. */}
                  {report.probe.architecture === 'barrier_mlp' ? (
                    <>
                      <BarrierSection barrier={report.barrier} />
                      <BarrierAcceptanceSection
                        probeId={report.probe.id}
                        behaviour={report.probe.behaviour ?? null}
                        steering={report.steering}
                        datasets={datasets}
                        onChanged={() => {
                          // The report's `steering` AND the list item's (the tile's chip reads the list).
                          void openReport(report.probe.id);
                          void loadProbes();
                        }}
                      />
                    </>
                  ) : null}
                  <div className="mt-4">
                    <ProbeExportSection
                      probe={report.probe}
                      rungLanguage={report.rung_language}
                      rungNextStep={report.rung_next_step}
                      definitionBuiltAt={report.probe.definition_built_at ?? null}
                      definitionSha256={report.probe.definition_sha256 ?? null}
                      definitionBuild={report.probe.definition_build ?? null}
                      published={report.probe.published ?? []}
                      saeHfRepo={report.sae_hf_repo ?? null}
                      onBuilt={() => void openReport(report.probe.id)}
                      identity={identityOf(report.probe)}
                    />
                  </div>
                  {/* ENH-010 044 (train W-2): a derived probe's lineage, and the probe's weight-space work —
                      captures, bundles, experiments and imports, each with its state while it runs and after. */}
                  <WspLineage
                    derivedFrom={report.probe.derived_from}
                    experimentId={report.probe.wsp_experiment_id}
                    onOpenProbe={(id) => void openReport(id)}
                    architecture={report.probe.architecture ?? null}
                  />
                  <WspSection
                    probeId={report.probe.id}
                    datasets={datasets}
                    trainViewId={runsById[report.probe.run_id]?.train_dataset_id ?? null}
                    jobs={gpuJobs[report.probe.id]}
                    onOpenProbe={(id) => void openReport(id)}
                    architecture={report.probe.architecture ?? null}
                  />
                </div>
                  ) : null}
                </ProbeTile>
              ))}
            </ul>
          )}

        </section>
      ) : null}

      {activeTab === 'judge' ? (
        <section data-testid="tab-judge">
          <p className="mb-3 text-sm text-slate-400">
            {/* SAID PLAINLY. Rung 3 claims the two were measured on the same data, and
                nothing about the judge being right. */}
            A judge run is the <strong>baseline a probe is compared against</strong>, not a
            grader of the probe.
          </p>
          <JudgeRunForm
            datasets={datasets}
            probes={probes}
            busy={isLoading}
            onSubmit={(body) => void submitJudgeRun(body)}
          />
          {judgeRuns.length === 0 ? (
            <p className="text-sm text-slate-400">No judge runs yet.</p>
          ) : (
            <ul className="space-y-2">
              {judgeRuns.map((run) => (
                <li
                  key={run.id}
                  className="rounded-control border border-slate-700 bg-slate-900/60 p-3 text-sm"
                  data-testid="judge-row"
                >
                  <JudgeRunHeading run={run} />
                  <JudgeRunLiveProgress run={run} />
                  {/* Counted at the end: while live, the live line carries the count so far. */}
                  {run.status !== 'running' && run.status !== 'pending' ? (
                    <p className="text-xs text-slate-400">
                      {run.parse_failures > 0 ? (
                        <span className="text-amber-300">
                          {run.parse_failures} replies could not be parsed
                        </span>
                      ) : (
                        'every reply parsed'
                      )}
                    </p>
                  ) : null}
                  {run.error_message ? (
                    <p className="mt-1 text-xs text-amber-300">{run.error_message}</p>
                  ) : null}
                  <JudgeRunResults run={run} datasetNames={datasetNames} />
                  {run.status === 'running' || run.status === 'pending' ? (
                    <button
                      type="button"
                      onClick={() => void cancelJudgeRun(run.id)}
                      className="mt-2 rounded-control border border-slate-600 px-2 py-1 text-xs text-slate-300 hover:bg-slate-800"
                      data-testid="judge-cancel"
                    >
                      Stop
                    </button>
                  ) : null}
                </li>
              ))}
            </ul>
          )}
        </section>
      ) : null}

      {activeTab === 'judge-prompts' ? <JudgePromptsTab datasets={datasets} /> : null}
      {activeTab === 'behaviours' ? <BehavioursTab onOpenTab={(tab) => setActiveTab(tab as ProbeTab)} /> : null}
    </div>
  );
}
