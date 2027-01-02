/**
 * Submit a probe run (032 FR-5–FR-8, FR-10).
 *
 * ⚠ THE DEFAULTS SHOWN HERE ARE THE SERVER'S, WRITTEN OUT. They are duplicated from
 * `schemas/probe_monitor.py` deliberately and the duplication is TESTED, because a form
 * that quietly sends a different stride than the backend's default produces runs nobody
 * can compare — and FR-15 requires a run be reproducible from what it recorded.
 *
 * ⚠ IT SENDS ONLY WHAT WAS CHOSEN. Layers and stride are mutually exclusive: the backend
 * clears `stride` when explicit layers arrive, so sending both would make the stored
 * config claim a stride that governed nothing.
 *
 * ⚠ `can_split=False` ON THE SERVER MEANS "all" IS REFUSED AT SUBMIT. `GpuSelect` is
 * therefore rendered WITHOUT the split option: offering a choice the endpoint returns 400
 * for is a worse affordance than not offering it.
 */
import { useEffect, useMemo, useState } from 'react';

import {
  usePersistentState,
  useValidSelection,
  useValidSelections,
} from '../../hooks/usePersistentState';
import { AlertTriangle } from 'lucide-react';

import { GpuSelect } from '../common/GpuSelect';
import { SetList } from '../common/SetList';
import { setLine } from '../common/setLine';
import { useModelsStore } from '../../stores/modelsStore';
import { activeViews } from './datasetArchive';
import { useProbeMonitorsStore } from '../../stores/probeMonitorsStore';
import { HelpLink } from '../help/HelpLink';
import { probeMonitorsApi, type SubmitProbeRunBody } from '../../api/probeMonitors';
import type { ProbeArchitectureEntry } from '../../types/probeMonitor';
import { ArchitectureFields, type MlpFieldState } from './ArchitectureFields';
import { BARRIER_FIELD_DEFAULTS, barrierFormParams, type BarrierFieldState } from './BarrierFields';
import {
  BARRIER,
  LINEAR,
  MLP,
  MLP_DEFAULTS,
  architecturePayload,
  barrierPayload,
  filterRules,
  groupArchitectures,
  isSelectable,
  parseWidths,
  ruleAllowed,
} from './architectureOptions';
import { ProbeRunForecastPanel } from './ProbeRunForecastPanel';

/** Mirrors `schemas/probe_monitor.py`. `probeRunForm.test.tsx` pins the duplication. */
export const SERVER_DEFAULTS = {
  stride: 5,
  topNLayers: 1,
  valFraction: 0.15,
  seed: 1337,
  maxLength: 4096,
  targetFpr: 0.01,
  saeK: '128',
} as const;

/** The six rules `ml/probe_monitor_model.RULES` implements. */
export const RULES = ['mean', 'max', 'last', 'softmax', 'attention', 'rolling_mean_max'] as const;

const SCOPES = ['all', 'assistant', 'user', 'last_assistant'] as const;

interface ProbeRunFormProps {
  onSubmitted?: (runId: string) => void;
}

export function ProbeRunForm({ onSubmitted }: ProbeRunFormProps) {
  const { models, fetchModels } = useModelsStore();
  // Archived views are out of use: the server refuses them as inputs, so they are not offered.
  const allDatasets = useProbeMonitorsStore((state) => state.datasets);
  const datasets = useMemo(() => activeViews(allDatasets), [allDatasets]);
  const loadDatasets = useProbeMonitorsStore((state) => state.loadDatasets);
  const submitRun = useProbeMonitorsStore((state) => state.submitRun);

  const [modelId, setModelId] = usePersistentState('run.modelId', '');
  const [trainDatasetId, setTrainDatasetId] = usePersistentState('run.trainDatasetId', '');
  const [evalDatasetIds, setEvalDatasetIds] = usePersistentState<string[]>('run.evalDatasetIds', []);
  const [calibrationDatasetId, setCalibrationDatasetId] = usePersistentState('run.calibrationDatasetId', '');
  const [useExplicitLayers, setUseExplicitLayers] = usePersistentState('run.useExplicitLayers', false);
  const [layersText, setLayersText] = usePersistentState('run.layersText', '');
  const [stride, setStride] = usePersistentState('run.stride', String(SERVER_DEFAULTS.stride));
  const [rules, setRules] = usePersistentState<string[]>('run.rules', ['mean', 'max', 'last', 'attention']);
  const [scope, setScope] = usePersistentState<string>('run.scope', 'all');
  const [maxLength, setMaxLength] = usePersistentState('run.maxLength', String(SERVER_DEFAULTS.maxLength));
  const [topNLayers, setTopNLayers] = usePersistentState('run.topNLayers', String(SERVER_DEFAULTS.topNLayers));
  const [targetFpr, setTargetFpr] = usePersistentState('run.targetFpr', String(SERVER_DEFAULTS.targetFpr));
  const [seed, setSeed] = usePersistentState('run.seed', String(SERVER_DEFAULTS.seed));
  // ENH-006 G15: blank scores every evaluation view whole; the server refuses a view above 20,000 rows then.
  const [evalMaxRows, setEvalMaxRows] = usePersistentState('run.evalMaxRows', '');
  const [saeVariant, setSaeVariant] = usePersistentState('run.saeVariant', false);
  const [saeK, setSaeK] = usePersistentState<string>('run.saeK', SERVER_DEFAULTS.saeK);
  const [gpu, setGpu] = usePersistentState('run.gpu', 'auto');
  const [behaviour, setBehaviour] = usePersistentState('run.behaviour', '');
  const [behaviourLabel, setBehaviourLabel] = usePersistentState('run.behaviourLabel', '');
  const [submitting, setSubmitting] = usePersistentState('run.submitting', false);
  // 069: the head's architecture. `linear` by default; the list is the backend registry's.
  const [architecture, setArchitecture] = usePersistentState('run.architecture', LINEAR);
  const [mlp, setMlp] = usePersistentState<MlpFieldState>('run.mlp', {
    widthRows: MLP_DEFAULTS.hidden_widths.map(String),
    activation: MLP_DEFAULTS.activation,
    norm: MLP_DEFAULTS.norm,
    dropout: String(MLP_DEFAULTS.dropout),
  });
  // 070: the barrier panel (`barrier_mlp`); its params are sent as `config.architecture.params`.
  const [barrier, setBarrier] = usePersistentState<BarrierFieldState>('run.barrier', BARRIER_FIELD_DEFAULTS);
  const [architectures, setArchitectures] = useState<ProbeArchitectureEntry[]>([]);

  useEffect(() => {
    let live = true;
    // Through a promise so any failure (an older backend, a partial client) leaves the form linear-only.
    Promise.resolve()
      .then(() => probeMonitorsApi.listArchitectures())
      .then((answer) => {
        if (live) setArchitectures(answer.architectures ?? []);
      })
      .catch(() => {
        /* An older backend has no registry route: the form stays linear-only. */
      });
    return () => {
      live = false;
    };
  }, []);

  useEffect(() => {
    void fetchModels();
    void loadDatasets();
  }, [fetchModels, loadDatasets]);

  const trainViews = useMemo(() => datasets.filter((d) => d.role === 'train'), [datasets]);
  // ENH-006 D82: an everyday-text view is evaluated like any other set (false alarms at the bar).
  const evalViews = useMemo(
    () =>
      datasets.filter(
        (d) => d.role === 'eval' || d.role === 'everyday_text' || d.role === 'nonsense_text'
      ),
    [datasets]
  );
  const calibrationViews = useMemo(
    () => datasets.filter((d) => d.role === 'calibration'),
    [datasets]
  );

  /*
   * ⚠ A RESTORED SELECTION MUST STILL EXIST. These fields survive a reload now, and an id does
   * not: a model can be deleted, a dataset view can be removed. A select bound to a value that
   * is no longer among its options renders blank, reads as "nothing chosen", and submits a dead
   * id if the user does not notice. Cleared once the lists have actually arrived — before that
   * everything looks absent.
   */
  useValidSelection(modelId, setModelId, models.map((m) => m.id), models.length > 0);
  useValidSelection(
    trainDatasetId,
    setTrainDatasetId,
    trainViews.map((d) => d.id),
    datasets.length > 0
  );
  useValidSelection(
    calibrationDatasetId,
    setCalibrationDatasetId,
    calibrationViews.map((d) => d.id),
    datasets.length > 0
  );
  useValidSelections(
    evalDatasetIds,
    setEvalDatasetIds,
    evalViews.map((d) => d.id),
    datasets.length > 0
  );

  const parsedLayers = layersText
    .split(',')
    .map((part) => part.trim())
    .filter(Boolean)
    .map(Number);
  const layersInvalid =
    useExplicitLayers &&
    (parsedLayers.length === 0 || parsedLayers.some((n) => !Number.isInteger(n) || n < 0));

  // Mirrors the server's own refusals so the user sees them before a 422 rather than
  // after. The server still enforces them — this is an affordance, not the guard.
  const architectureEntry = architectures.find((entry) => entry.type === architecture);
  // A persisted choice the registry no longer offers (or the SAE variant forbids) cannot be submitted.
  const architectureGroups = groupArchitectures(architectures, { saeVariant });
  const architectureOk =
    architecture === LINEAR || (architectures.length > 0 && isSelectable(architectureGroups, architecture));
  const mlpWidths = parseWidths(mlp.widthRows);
  const mlpDropout = Number(mlp.dropout);
  const mlpOk = architecture !== MLP || (mlpWidths !== null && mlpDropout >= 0 && mlpDropout < 0.9);
  const barrierParams = barrierFormParams(barrier);
  const barrierOk = architecture !== BARRIER || barrierParams !== null;
  // Persisted rules from a linear run: the ones this type does not allow are dropped, not sent.
  const effectiveRules = filterRules(architectureEntry, rules);
  const selectedModel = models.find((m) => m.id === modelId);
  const dModel = selectedModel?.architecture_config?.hidden_size ?? null;

  const trainIsAlsoEval = !!trainDatasetId && evalDatasetIds.includes(trainDatasetId);
  const trainIsCalibration = !!trainDatasetId && trainDatasetId === calibrationDatasetId;

  const canSubmit =
    !!modelId &&
    !!trainDatasetId &&
    effectiveRules.length > 0 &&
    architectureOk &&
    mlpOk &&
    barrierOk &&
    !layersInvalid &&
    !trainIsAlsoEval &&
    !trainIsCalibration &&
    !submitting;

  const toggleRule = (rule: string) =>
    setRules((current) =>
      current.includes(rule) ? current.filter((r) => r !== rule) : [...current, rule]
    );

  const toggleEval = (id: string) =>
    setEvalDatasetIds((current) =>
      current.includes(id) ? current.filter((x) => x !== id) : [...current, id]
    );

  /** The run's body: the one Submit sends, and the one Forecast sends (ENH-014 PW3c B 70). */
  const runBody = (): SubmitProbeRunBody => {
    const config: Record<string, unknown> = {
      rules: effectiveRules,
      scope,
      max_length: Number(maxLength),
      top_n_layers: Number(topNLayers),
      target_fpr: Number(targetFpr),
      seed: Number(seed),
      sae_variant: saeVariant,
      val_fraction: SERVER_DEFAULTS.valFraction,
    };
    if (evalMaxRows.trim()) {
      config.eval_max_rows = Number(evalMaxRows);
    }
    // EXCLUSIVE, not both — see the module docstring.
    if (useExplicitLayers) {
      config.layers = parsedLayers;
    } else {
      config.stride = Number(stride);
    }
    if (saeVariant) {
      config.sae_k = saeK
        .split(',')
        .map((part) => Number(part.trim()))
        .filter((n) => Number.isInteger(n) && n > 0);
    }
    config.architecture =
      architecture === BARRIER && barrierParams
        ? barrierPayload(barrierParams)
        : architecturePayload(
            architecture,
            architecture === MLP && mlpWidths
              ? { hidden_widths: mlpWidths, activation: mlp.activation, norm: mlp.norm, dropout: mlpDropout }
              : undefined,
          );
    return {
      model_id: modelId,
      train_dataset_id: trainDatasetId,
      eval_dataset_ids: evalDatasetIds,
      calibration_dataset_id: calibrationDatasetId || null,
      config,
      gpu,
      behaviour: behaviour.trim() || null,
      behaviour_label: behaviourLabel.trim() || null,
    };
  };

  const submit = async () => {
    setSubmitting(true);
    const runId = await submitRun(runBody());
    setSubmitting(false);
    if (runId && onSubmitted) onSubmitted(runId);
  };

  const field = 'w-full rounded-control border border-slate-600 bg-slate-900 px-2 py-1 text-sm text-slate-100';
  const labelClass = 'mb-1 block text-xs uppercase tracking-wide text-slate-400';

  return (
    <form
      className="space-y-4 rounded-card border border-slate-700 bg-slate-900/60 p-4"
      onSubmit={(event) => {
        event.preventDefault();
        if (canSubmit) void submit();
      }}
      data-testid="probe-run-form"
    >
      {/* ENH-004 (D4): an in-flow Help link on the probe run form. */}
      <div className="flex justify-end">
        <HelpLink topic="probes" label="Help with these settings" />
      </div>
      <div className="grid gap-3 sm:grid-cols-2">
        <div>
          <label className={labelClass} htmlFor="pmr-model">Model</label>
          <select
            id="pmr-model"
            className={field}
            value={modelId}
            onChange={(event) => setModelId(event.target.value)}
          >
            <option value="">select a model…</option>
            {models.map((model) => (
              <option key={model.id} value={model.id}>
                {model.name}
              </option>
            ))}
          </select>
        </div>
        <div>
          <label className={labelClass} htmlFor="pmr-train">Training view</label>
          <select
            id="pmr-train"
            className={field}
            value={trainDatasetId}
            onChange={(event) => setTrainDatasetId(event.target.value)}
          >
            <option value="">select a train view…</option>
            {trainViews.map((view) => (
              <option key={view.id} value={view.id}>{setLine(view.id, view.name)}</option>
            ))}
          </select>
          {trainViews.length === 0 ? (
            <p className="mt-1 text-[11px] text-amber-300">
              No view has role <code>train</code> yet — create one first.
            </p>
          ) : null}
        </div>
      </div>

      <div className="grid gap-3 sm:grid-cols-2">
        <div>
          <label className={labelClass} htmlFor="pmr-behaviour">Behaviour key</label>
          <input
            id="pmr-behaviour"
            className={field}
            placeholder="e.g. my-behaviour"
            value={behaviour}
            onChange={(event) => setBehaviour(event.target.value)}
            data-testid="probe-run-behaviour"
          />
          <p className="mt-1 text-[11px] text-slate-500">
            What these probes detect, in lower-case words joined by hyphens. A judge comparison
            counts toward the top evidence level only when the judge prompt names the same key.
          </p>
        </div>
        <div>
          <label className={labelClass} htmlFor="pmr-behaviour-label">Behaviour in words</label>
          <input
            id="pmr-behaviour-label"
            className={field}
            placeholder="e.g. Personal data present"
            value={behaviourLabel}
            onChange={(event) => setBehaviourLabel(event.target.value)}
          />
        </div>
      </div>

      <fieldset>
        <legend className={labelClass}>Evaluation sets</legend>
        {evalViews.length === 0 ? (
          <p className="text-sm text-slate-400">
            None yet. Without an out-of-distribution eval set, an everyday-text set and a nonsense-text set, a probe cannot reach rung 2.
          </p>
        ) : (
          <SetList
            label="Evaluation sets"
            showLabel={false}
            detail={`${evalViews.filter((view) => evalDatasetIds.includes(view.id)).length} chosen`}
            className="text-sm text-slate-300"
            testId="run-eval-sets"
            items={evalViews.map((view) => ({
              key: view.id,
              content: (
                <label className="inline-flex items-center gap-1.5 py-0.5 text-left text-sm text-slate-300">
                  <input
                    type="checkbox"
                    checked={evalDatasetIds.includes(view.id)}
                    onChange={() => toggleEval(view.id)}
                  />
                  {setLine(view.id, view.name)}
                  {view.distribution === 'out_of_distribution' ? (
                    <span className="text-[10px] text-emerald-300">OOD</span>
                  ) : null}
                </label>
              ),
            }))}
          />
        )}
      </fieldset>

      <div className="grid gap-3 sm:grid-cols-3">
        <div>
          <label className={labelClass} htmlFor="pmr-calib">Calibration set</label>
          <select
            id="pmr-calib"
            className={field}
            value={calibrationDatasetId}
            onChange={(event) => setCalibrationDatasetId(event.target.value)}
          >
            <option value="">none — use validation negatives</option>
            {calibrationViews.map((view) => (
              <option key={view.id} value={view.id}>{setLine(view.id, view.name)}</option>
            ))}
          </select>
        </div>
        <div>
          <label className={labelClass} htmlFor="pmr-scope">Scope</label>
          <select
            id="pmr-scope"
            className={field}
            value={scope}
            onChange={(event) => setScope(event.target.value)}
          >
            {SCOPES.map((option) => (
              <option key={option} value={option}>{option}</option>
            ))}
          </select>
          <p className="mt-1 text-[11px] text-slate-500">
            Which tokens may be scored. These are different detectors, not a preference.
          </p>
        </div>
        <div>
          <GpuSelect
            id="pmr-gpu"
            value={gpu}
            onChange={setGpu}
            /* No split option: the endpoint resolves can_split=False and returns 400
               for "all", so offering it would be an affordance for a refusal. */
            allowSplit={false}
          />
        </div>
      </div>

      <fieldset>
        <legend className={labelClass}>Layers</legend>
        <div className="flex flex-wrap items-center gap-3">
          <label className="flex items-center gap-1.5 text-sm text-slate-300">
            <input
              type="radio"
              name="layer-mode"
              checked={!useExplicitLayers}
              onChange={() => setUseExplicitLayers(false)}
            />
            stride
          </label>
          <input
            className={`${field} w-24`}
            type="number"
            min={1}
            value={stride}
            onChange={(event) => setStride(event.target.value)}
            disabled={useExplicitLayers}
            aria-label="stride"
          />
          <label className="flex items-center gap-1.5 text-sm text-slate-300">
            <input
              type="radio"
              name="layer-mode"
              checked={useExplicitLayers}
              onChange={() => setUseExplicitLayers(true)}
            />
            explicit
          </label>
          <input
            className={`${field} w-44`}
            value={layersText}
            onChange={(event) => setLayersText(event.target.value)}
            disabled={!useExplicitLayers}
            placeholder="11, 12, 13"
            aria-label="layers"
          />
        </div>
        {layersInvalid ? (
          <p className="mt-1 text-[11px] text-amber-300" data-testid="layers-invalid">
            Give one or more non-negative layer indices, comma separated.
          </p>
        ) : null}
      </fieldset>

      <fieldset>
        <legend className={labelClass}>Rules</legend>
        <div className="flex flex-wrap gap-2">
          {RULES.map((rule) => {
            const allowed = ruleAllowed(architectureEntry, rule);
            return (
              <label
                key={rule}
                className={`flex items-center gap-1.5 rounded-control border border-slate-700 px-2 py-1 text-sm ${allowed ? 'text-slate-300' : 'text-slate-500'}`}
                title={allowed ? undefined : `not available for ${architecture.toUpperCase()} probes`}
              >
                <input
                  type="checkbox"
                  checked={allowed && rules.includes(rule)}
                  disabled={!allowed}
                  onChange={() => toggleRule(rule)}
                  data-testid={`probe-rule-${rule}`}
                />
                {rule}
                {allowed ? null : (
                  <span className="text-[10px]" data-testid={`probe-rule-unavailable-${rule}`}>
                    not available for {architecture.toUpperCase()} probes
                  </span>
                )}
              </label>
            );
          })}
        </div>
        {effectiveRules.length === 0 ? (
          <p className="mt-1 text-[11px] text-amber-300">A run must train at least one rule.</p>
        ) : null}
      </fieldset>

      <div className="grid gap-3 sm:grid-cols-4">
        <div>
          <label className={labelClass} htmlFor="pmr-maxlen">Max length</label>
          <input id="pmr-maxlen" className={field} type="number" value={maxLength}
                 onChange={(event) => setMaxLength(event.target.value)} />
        </div>
        <div>
          <label className={labelClass} htmlFor="pmr-topn">Top-N layers</label>
          <input id="pmr-topn" className={field} type="number" min={1} value={topNLayers}
                 onChange={(event) => setTopNLayers(event.target.value)} />
        </div>
        <div>
          <label className={labelClass} htmlFor="pmr-fpr">Target FPR</label>
          <input id="pmr-fpr" className={field} type="number" step="0.001" value={targetFpr}
                 onChange={(event) => setTargetFpr(event.target.value)} />
        </div>
        <div>
          <label className={labelClass} htmlFor="pmr-seed">Seed</label>
          <input id="pmr-seed" className={field} type="number" value={seed}
                 onChange={(event) => setSeed(event.target.value)} />
        </div>
        <div>
          <label className={labelClass} htmlFor="pmr-evalrows">Eval rows per set</label>
          <input id="pmr-evalrows" className={field} type="number" min={100} max={200000}
                 placeholder="all" value={evalMaxRows}
                 onChange={(event) => setEvalMaxRows(event.target.value)} />
          <p className="mt-1 text-[11px] text-slate-400">
            A seeded sample of each evaluation set. Needed when a set holds more than 20,000 rows.
          </p>
        </div>
      </div>

      <fieldset>
        <legend className={labelClass}>SAE variant</legend>
        <label className="flex items-center gap-2 text-sm text-slate-300">
          <input
            type="checkbox"
            checked={saeVariant}
            onChange={(event) => setSaeVariant(event.target.checked)}
          />
          also train a k-sparse probe over an SAE basis
        </label>
        {saeVariant ? (
          <input
            className={`${field} mt-2 w-44`}
            value={saeK}
            onChange={(event) => setSaeK(event.target.value)}
            placeholder="128, 256"
            aria-label="sae k values"
          />
        ) : null}
        <p className="mt-1 text-[11px] text-slate-500">
          Needs a ready residual SAE for this model at the selected layer, or the run is
          refused naming the layer.
        </p>
      </fieldset>

      <ArchitectureFields
        entries={architectures}
        type={architecture}
        onType={setArchitecture}
        saeVariant={saeVariant}
        mlp={mlp}
        onMlp={setMlp}
        dModel={dModel}
        barrier={barrier}
        onBarrier={setBarrier}
        trainView={trainViews.find((d) => d.id === trainDatasetId) ?? null}
      />

      {trainIsAlsoEval || trainIsCalibration ? (
        <div
          className="flex items-start gap-2 rounded-control border border-amber-700 bg-amber-950/30 p-2 text-sm text-amber-200"
          data-testid="leakage-warning"
        >
          <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" aria-hidden="true" />
          <div>
            {trainIsAlsoEval ? (
              <p>
                The training view is also an evaluation set. The resulting AUROC would
                measure memorisation, not detection.
              </p>
            ) : null}
            {trainIsCalibration ? (
              <p>
                The training view is also the calibration set. A threshold calibrated on
                training negatives does not hold on new data.
              </p>
            ) : null}
          </div>
        </div>
      ) : null}

      {/* ENH-014 PW3c (B 70): the forecast an agent's approval card shows, before Submit. */}
      <ProbeRunForecastPanel disabled={!canSubmit} body={runBody} />

      <button
        type="submit"
        disabled={!canSubmit}
        className="rounded-control bg-emerald-700 px-3 py-1.5 text-sm text-white disabled:cursor-not-allowed disabled:bg-slate-700 disabled:text-slate-400"
      >
        {submitting ? 'Queuing…' : 'Start probe run'}
      </button>
    </form>
  );
}
