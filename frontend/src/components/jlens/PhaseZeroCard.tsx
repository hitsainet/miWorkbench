/**
 * J-lens Phase 0: the band report and the GO / NO-GO record (ENH-014 FR-3c.8, A 89 and
 * A 93; the twins of `compute_jlens_band_report` and `record_jlens_gate`, BR-002/BR-003).
 *
 * THE BAND REPORT IS THE ONLY THING THAT MAKES BANDS APPEAR. Bands come from this model's
 * own measured profile or not at all: there is no boundaries field to supply and no
 * default anywhere (BR-002). The control seed is REQUIRED, because a report whose control
 * cannot be reproduced is not evidence.
 *
 * THE GATE TAKES FINDINGS, NOT SCORES (BR-003). The operator says whether the full
 * workspace claim set replicated; nothing here thresholds a metric. A rationale is
 * mandatory and this card refuses to submit without one, as `record_jlens_gate` does. The
 * worker refuses a gate with no band report to weigh, so the card says so first.
 * NO-GO is a complete, publishable outcome, not an error. Q-E2 (a): the gate stays
 * writable by both the operator and agents.
 */

import { useCallback, useEffect, useRef, useState } from 'react';
import { Loader2 } from 'lucide-react';
import { jlensApi } from '../../api/jlens';
import { getTaskStatus } from '../../api/models';
import { ABSENCE_CAVEAT } from '../../config/jspaceClaims';
import { AUTO_GPU, GpuRequest, GpuSelect } from '../common/GpuSelect';
import { CancelTaskButton } from './CancelTaskButton';
import { OverrideDialog } from './OverrideDialog';
import { GATE_STATE_LABEL } from './overrideLabels';
import { RUNG_LADDER } from './rungLadder';
import { StandingOverrides } from './StandingOverrides';
import { returnedWithoutBuilding } from './taskOutcome';
import { useGate } from './gateState';
import { HelpLink } from '../help/HelpLink';
import type { JLensReplicationReport, JLensStoredBandReport, JLensStoredGate } from '../../types/jlens';

const POLL_MS = 5000;

type Decision = 'GO' | 'GO_AT_LARGER_SCALE' | 'NO_GO';

/** The two findings each decision is recorded from (`decide_gate`). */
const FINDINGS: Record<Decision, { claim_set_replicated: boolean; larger_scale_indicated: boolean }> = {
  GO: { claim_set_replicated: true, larger_scale_indicated: false },
  GO_AT_LARGER_SCALE: { claim_set_replicated: false, larger_scale_indicated: true },
  NO_GO: { claim_set_replicated: false, larger_scale_indicated: false },
};

const DECISION_LABEL: Record<Decision, string> = {
  GO: 'GO — the full workspace claim set replicated on this model',
  GO_AT_LARGER_SCALE: 'GO at larger scale — it did not replicate here, and a larger model is indicated',
  NO_GO: 'NO-GO — it did not replicate (a complete, publishable outcome)',
};

export const GATE_CLAIMS =
  'The gate records findings, not scores: no single metric defines it, and next-token agreement is ' +
  'never scored (BR-004). A recorded decision without its reasoning is not a record.';

interface PhaseZeroCardProps {
  modelId: string;
  /** This model's artifact slug when an artifact directory exists, else ''. Reports live beside it. */
  artifactSlug: string;
}

const bounds = (b: Record<string, number> | null) =>
  b ? Object.entries(b).map(([k, v]) => `${k} L${v}`).join(', ') : 'no bands (the profile supports none)';

/** The band report's two LABELLED layer sets (053 FR-9): every analysed layer, and the paper's 25 points. */
function BandLayerSets({ sets, stored }: {
  sets: NonNullable<JLensStoredBandReport['layer_sets']>;
  stored: JLensStoredBandReport;
}) {
  return (
    <div className="space-y-0.5 text-[11px] text-slate-600 dark:text-slate-400" data-testid="jlens-band-sets">
      <p data-testid="jlens-band-set-every_layer">
        Every layer ({sets.every_layer.layers.length}): {bounds(sets.every_layer.boundaries)}
      </p>
      {sets.paper_25_point ? (
        <p data-testid="jlens-band-set-paper_25_point">
          Paper&apos;s 25 points (depth 0–100): {bounds(sets.paper_25_point.boundaries)}
        </p>
      ) : (
        <p data-testid="jlens-band-set-coincide">Paper&apos;s 25 points: the same set (25 layers or fewer).</p>
      )}
      <p className="text-slate-500">
        Prompts: {stored.prompts_source ?? 'not recorded'} · disjoint from the fit corpus:{' '}
        {stored.disjoint_from_fit_corpus === true ? 'yes' : stored.disjoint_from_fit_corpus === false ? 'no' : 'not checked'}
      </p>
    </div>
  );
}

export function PhaseZeroCard({ modelId, artifactSlug }: PhaseZeroCardProps) {
  const [open, setOpen] = useState(false);
  const [stored, setStored] = useState<JLensStoredBandReport | null>(null);
  const [gate, setGate] = useState<JLensStoredGate | null>(null);
  // 050 7.5: the lens's citable replication reports (newest first); a legacy-unbound report is never citable by a gate.
  const [reports, setReports] = useState<JLensReplicationReport[]>([]);
  const [readError, setReadError] = useState<string | null>(null);

  // Band-report form.
  const [promptsRaw, setPromptsRaw] = useState('');
  // Part C gap 6: or sample the prompts from a miWorkbench dataset (the server samples and names them).
  const [bandDatasetId, setBandDatasetId] = useState('');
  const [bandNPrompts, setBandNPrompts] = useState('100');
  const [bandSampleSeed, setBandSampleSeed] = useState('');
  const [seed, setSeed] = useState('');
  const [layersRaw, setLayersRaw] = useState('');
  const [useArtifact, setUseArtifact] = useState(true);
  // 053 FR-9: where the profiling prompts came from, and whether they are disjoint from the lens's fit corpus.
  const [promptsSource, setPromptsSource] = useState('free text');
  const [disjoint, setDisjoint] = useState<'unknown' | 'yes' | 'no'>('unknown');
  const [gpu, setGpu] = useState<GpuRequest>(AUTO_GPU);
  const [bandTask, setBandTask] = useState<string | null>(null);
  const [bandNote, setBandNote] = useState<string | null>(null);

  // Gate form.
  const [decision, setDecision] = useState<Decision | ''>('');
  const [rationale, setRationale] = useState('');
  const [reportId, setReportId] = useState('');
  const [gateTask, setGateTask] = useState<string | null>(null);
  const [gateNote, setGateNote] = useState<string | null>(null);

  // Overrides (050 FTASKS 7.4): the dialog, and a counter that makes the standing list re-read after a grant.
  const [overrideOpen, setOverrideOpen] = useState(false);
  const [overridesVersion, setOverridesVersion] = useState(0);

  const timers = useRef<ReturnType<typeof setTimeout>[]>([]);
  useEffect(() => () => timers.current.forEach(clearTimeout), []);
  // 050-2 review R-1: a gate recorded, or an override granted or revoked, here also changes the panel's banner and
  // governed cards; they read the gate once per lens, so they are told to read it again.
  const panelGate = useGate();

  const reread = useCallback(async () => {
    if (!artifactSlug) return;
    setReadError(null);
    try {
      const [b, g, r] = await Promise.all([
        jlensApi.getBandReport(artifactSlug),
        jlensApi.getGate(artifactSlug),
        // A lens with no reports, or an older server, cites none; it must not hide the band report and gate.
        jlensApi.listReplicationReports(artifactSlug).catch(() => ({ reports: [] })),
      ]);
      setStored(b);
      setGate(g);
      setReports(r.reports.filter((x) => x.report_id && x.report_id !== 'legacy-unbound'));
    } catch (err) {
      setReadError(err instanceof Error ? err.message : 'Could not read the stored report.');
    }
  }, [artifactSlug]);

  useEffect(() => {
    setStored(null);
    setGate(null);
    if (open) void reread();
  }, [open, reread]);

  /** Follow a queued task to its terminal state, then re-read what it stored. */
  const follow = (taskId: string, done: (text: string, ok: boolean) => void) => {
    const tick = setTimeout(async () => {
      try {
        const status = await getTaskStatus(taskId);
        if (status.state === 'SUCCESS') {
          const stopped = returnedWithoutBuilding(status.result);
          done(stopped ?? 'Recorded.', !stopped);
          if (!stopped) {
            void reread();
            panelGate.refresh?.();
          }
          return;
        }
        if (status.state === 'FAILURE' || status.state === 'REVOKED') {
          done(status.error ?? 'Failed with no reported reason.', false);
          return;
        }
        follow(taskId, done);
      } catch (err) {
        done(err instanceof Error ? err.message : 'Lost track of the task.', false);
      }
    }, POLL_MS);
    timers.current.push(tick);
  };

  const prompts = promptsRaw.split('\n').map((p) => p.trim()).filter(Boolean);
  const seedValue = Number.parseInt(seed, 10);
  const layerParts = layersRaw.trim() === '' ? [] : layersRaw.split(/[,\s]+/).filter(Boolean).map((p) => Number.parseInt(p, 10));
  const bandBlocked = !modelId
    ? 'Select a model first.'
    : !artifactSlug
      ? 'No J-lens artifact directory for this model: the band report is stored beside it. Fit or download a lens first.'
    : prompts.length === 0 && !bandDatasetId.trim()
      ? 'Give at least one profiling prompt, one per line, or a dataset id to sample from.'
      : prompts.length > 0 && bandDatasetId.trim()
        ? 'Give prompts or a dataset id, not both.'
      : bandDatasetId.trim() && !(Number(bandNPrompts) >= 1)
        ? 'The number of prompts to sample must be 1 or more.'
      : seed.trim() === '' || Number.isNaN(seedValue)
        ? 'A control seed is required: a report whose control cannot be reproduced is not evidence.'
        : layerParts.some((n) => Number.isNaN(n) || n < 0)
          ? 'Layers must be non-negative integers.'
          : bandTask
            ? 'A band report is already being measured.'
            : null;

  const computeBand = async () => {
    if (bandBlocked) return;
    setBandNote(null);
    try {
      const accepted = await jlensApi.computeBandReport({
        model_id: modelId,
        ...(bandDatasetId.trim()
          ? {
              dataset_id: bandDatasetId.trim(),
              n_prompts: Number(bandNPrompts),
              ...(bandSampleSeed.trim() ? { sample_seed: Number(bandSampleSeed) } : {}),
            }
          : { prompts }),
        control_seed: seedValue,
        ...(layerParts.length ? { layers: layerParts } : {}),
        use_artifact: useArtifact,
        gpu,
        // ENH-016 B5: stored beside the lens the panel reads through (a variant, or the default).
        ...(artifactSlug ? { lens_id: artifactSlug } : {}),
        // A sampled dataset is named by the server unless the operator typed a name.
        ...(bandDatasetId.trim() && (promptsSource.trim() === '' || promptsSource === 'free text')
          ? {}
          : { prompts_source: promptsSource.trim() || 'free text' }),
        disjoint_from_fit_corpus: disjoint === 'unknown' ? 'unknown' : disjoint === 'yes',
      });
      setBandTask(accepted.task_id);
      setBandNote(`Measuring — queued as ${accepted.task_id.slice(0, 8)}…`);
      follow(accepted.task_id, (text, ok) => {
        setBandTask(null);
        setBandNote(ok ? 'Band report stored.' : text);
      });
    } catch (err) {
      setBandNote(err instanceof Error ? err.message : 'The band report was refused.');
    }
  };

  const gateBlocked = !modelId
    ? 'Select a model first.'
    : !artifactSlug
      ? 'No J-lens artifact directory for this model: the gate is recorded beside it.'
      : !stored
        ? 'Compute a band report first: a gate decision without the evidence it weighs is not a record.'
        : !decision
          ? 'Choose GO, GO at larger scale or NO-GO.'
          : rationale.trim() === ''
            ? 'A rationale is mandatory.'
            : gateTask
              ? 'A gate record is already queued.'
              : null;

  const recordGate = async () => {
    if (gateBlocked || !decision) return;
    setGateNote(null);
    try {
      const accepted = await jlensApi.recordGate({
        model_id: modelId,
        ...FINDINGS[decision],
        rationale: rationale.trim(),
        replication_report_id: reportId.trim() || null,
        ...(artifactSlug ? { lens_id: artifactSlug } : {}),
      });
      setGateTask(accepted.task_id);
      setGateNote('Recording…');
      follow(accepted.task_id, (text, ok) => {
        setGateTask(null);
        setGateNote(ok ? 'Decision recorded.' : text);
      });
    } catch (err) {
      setGateNote(err instanceof Error ? err.message : 'The gate record was refused.');
    }
  };

  const inputClass =
    'w-full rounded-control border border-slate-300 bg-white px-2 py-1.5 text-xs text-slate-900 dark:border-slate-600 dark:bg-slate-900 dark:text-slate-100';
  const labelClass = 'mb-1 block text-xs text-slate-600 dark:text-slate-400';

  return (
    <section
      className="rounded-card border border-slate-200 bg-white p-3 dark:border-slate-700 dark:bg-slate-800"
      data-testid="jlens-phase-zero"
    >
      <div className="flex flex-wrap items-center gap-2">
        <span className="text-xs font-medium text-slate-600 dark:text-slate-400">Phase 0: bands and gate</span>
        <span className="text-[10px] text-slate-500 dark:text-slate-500">
          this model&apos;s own boundaries, then GO / NO-GO
        </span>
        <HelpLink topic="jlens-gate" />
        <button
          type="button"
          onClick={() => setOpen((v) => !v)}
          disabled={!modelId}
          className="ml-auto rounded-control border border-slate-300 px-2 py-1 text-xs text-slate-700 hover:bg-slate-100 disabled:opacity-50 dark:border-slate-600 dark:text-slate-300 dark:hover:bg-slate-700"
        >
          {open ? 'Close' : 'Phase 0…'}
        </button>
      </div>

      {open && (
        <div className="mt-3 space-y-4">
          {readError && (
            <p className="text-[11px] text-red-600 dark:text-red-400" role="alert">{readError}</p>
          )}

          {/* ── band report ── */}
          <div className="space-y-2">
            <p className="text-xs font-medium text-slate-700 dark:text-slate-300">Band report</p>
            <p className="text-[11px] text-slate-600 dark:text-slate-400" data-testid="jlens-band-stored">
              {stored
                ? stored.has_bands && stored.boundaries
                  ? `Stored: ${Object.entries(stored.boundaries).map(([k, v]) => `${k} L${v}`).join(', ')} · control seed ${stored.control_seed ?? 'unrecorded'} · ${stored.derivation}`
                  : `Stored, with no bands: ${stored.derivation || 'this model’s profile supports none'}.`
                : 'None stored for this model. Until one is, no bands are drawn.'}
            </p>
            {stored?.layer_sets && <BandLayerSets sets={stored.layer_sets} stored={stored} />}
            <div>
              <label htmlFor="jlens-band-prompts" className={labelClass}>
                Profiling prompts — one per line
              </label>
              <textarea
                id="jlens-band-prompts"
                rows={3}
                value={promptsRaw}
                onChange={(e) => setPromptsRaw(e.target.value)}
                className={`${inputClass} font-mono`}
              />
            </div>
            <div className="grid grid-cols-1 gap-2 sm:grid-cols-3">
              <div>
                <label htmlFor="jlens-band-dataset" className={labelClass}>
                  Or sample from dataset (id)
                </label>
                <input id="jlens-band-dataset" value={bandDatasetId} onChange={(e) => setBandDatasetId(e.target.value)}
                       className={inputClass} />
              </div>
              <div>
                <label htmlFor="jlens-band-n-prompts" className={labelClass}>Prompts to sample</label>
                <input id="jlens-band-n-prompts" type="number" min={1} value={bandNPrompts}
                       onChange={(e) => setBandNPrompts(e.target.value)} className={inputClass} />
              </div>
              <div>
                <label htmlFor="jlens-band-sample-seed" className={labelClass}>Sample seed</label>
                <input id="jlens-band-sample-seed" type="number" value={bandSampleSeed}
                       onChange={(e) => setBandSampleSeed(e.target.value)} className={inputClass} />
              </div>
            </div>
            <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
              <div>
                <label htmlFor="jlens-band-seed" className={labelClass}>
                  Control seed (required)
                </label>
                <input
                  id="jlens-band-seed"
                  type="text"
                  inputMode="numeric"
                  value={seed}
                  onChange={(e) => setSeed(e.target.value)}
                  className={inputClass}
                />
              </div>
              <div>
                <label htmlFor="jlens-band-layers" className={labelClass}>
                  Layers (blank: every layer)
                </label>
                <input
                  id="jlens-band-layers"
                  type="text"
                  value={layersRaw}
                  onChange={(e) => setLayersRaw(e.target.value)}
                  className={inputClass}
                />
              </div>
            </div>
            <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
              <div>
                <label htmlFor="jlens-band-prompts-source" className={labelClass}>
                  Prompts source — stored with the report
                </label>
                <input
                  id="jlens-band-prompts-source"
                  type="text"
                  value={promptsSource}
                  onChange={(e) => setPromptsSource(e.target.value)}
                  placeholder="e.g. dataset version, eval set, free text"
                  className={inputClass}
                />
              </div>
              <div>
                <label htmlFor="jlens-band-disjoint" className={labelClass}>
                  Disjoint from the lens&apos;s fit corpus?
                </label>
                <select
                  id="jlens-band-disjoint"
                  value={disjoint}
                  onChange={(e) => setDisjoint(e.target.value as 'unknown' | 'yes' | 'no')}
                  className={inputClass}
                >
                  <option value="unknown">Not checked</option>
                  <option value="yes">Yes</option>
                  <option value="no">No</option>
                </select>
              </div>
            </div>
            <label className="flex items-center gap-2 text-[11px] text-slate-600 dark:text-slate-400">
              <input
                type="checkbox"
                checked={useArtifact}
                onChange={(e) => setUseArtifact(e.target.checked)}
              />
              Use the fitted lens dictionary when one exists (effective dimensionality is recorded absent for the logit lens)
            </label>
            <GpuSelect
              id="jlens-band-gpu"
              label="GPU"
              value={gpu}
              onChange={setGpu}
              disabled={Boolean(bandTask)}
              allowSplit
              labelClassName={labelClass}
              selectClassName={`${inputClass} disabled:opacity-50`}
            />
            <div className="flex flex-wrap items-center gap-2">
              <button
                type="button"
                onClick={() => void computeBand()}
                disabled={Boolean(bandBlocked)}
                title={bandBlocked ?? undefined}
                className="rounded-control bg-emerald-600 px-3 py-1.5 text-sm font-medium text-white hover:bg-emerald-700 disabled:cursor-not-allowed disabled:bg-slate-300 dark:disabled:bg-slate-700"
              >
                {bandTask ? (
                  <span className="flex items-center gap-1">
                    <Loader2 className="h-3 w-3 animate-spin" /> Measuring…
                  </span>
                ) : (
                  'Compute band report'
                )}
              </button>
              <CancelTaskButton taskId={bandTask} what="band report" />
            </div>
            {bandBlocked && !bandTask && modelId && (
              <p className="text-[11px] text-amber-700 dark:text-amber-400">{bandBlocked}</p>
            )}
            {bandNote && <p className="text-[11px] text-slate-600 dark:text-slate-300" role="status">{bandNote}</p>}
          </div>

          {/* ── gate ── */}
          <fieldset className="space-y-2 rounded-control border border-slate-200 p-2 dark:border-slate-700">
            <legend className="px-1 text-xs font-medium text-slate-700 dark:text-slate-300">
              Phase-0 decision
            </legend>
            {gate?.decision && (
              <p className="text-[11px] text-slate-600 dark:text-slate-400" data-testid="jlens-gate-stored">
                Recorded: <strong>{gate.decision}</strong>
                {gate.blocking ? ' (blocking)' : ''} — {gate.rationale}
              </p>
            )}
            <p className="text-[10px] leading-snug text-slate-500 dark:text-slate-500" data-testid="jlens-gate-claims">
              {GATE_CLAIMS} {RUNG_LADDER} {ABSENCE_CAVEAT}
            </p>
            {(Object.keys(FINDINGS) as Decision[]).map((d) => (
              <label key={d} className="flex items-center gap-2 text-[11px] text-slate-700 dark:text-slate-300">
                <input
                  type="radio"
                  name="jlens-gate-decision"
                  value={d}
                  checked={decision === d}
                  onChange={() => setDecision(d)}
                />
                {DECISION_LABEL[d]}
              </label>
            ))}
            <div>
              <label htmlFor="jlens-gate-rationale" className={labelClass}>
                Rationale (mandatory)
              </label>
              <textarea
                id="jlens-gate-rationale"
                rows={3}
                value={rationale}
                onChange={(e) => setRationale(e.target.value)}
                className={inputClass}
              />
            </div>
            <div>
              <label htmlFor="jlens-gate-report" className={labelClass}>
                Replication report (optional; cite the run the decision rests on)
              </label>
              <select
                id="jlens-gate-report"
                value={reportId}
                onChange={(e) => setReportId(e.target.value)}
                className={inputClass}
              >
                <option value="">none cited</option>
                {reports.map((r) => (
                  <option key={r.report_id ?? ''} value={r.report_id ?? ''}>
                    {r.report_id} · {r.created_at ?? 'undated'} · reference {r.reference_commit} ·{' '}
                    {r.complete ? 'complete' : 'incomplete'}
                  </option>
                ))}
              </select>
            </div>
            <button
              type="button"
              onClick={() => void recordGate()}
              disabled={Boolean(gateBlocked)}
              title={gateBlocked ?? undefined}
              className="rounded-control bg-emerald-600 px-3 py-1.5 text-sm font-medium text-white hover:bg-emerald-700 disabled:cursor-not-allowed disabled:bg-slate-300 dark:disabled:bg-slate-700"
            >
              Record decision
            </button>
            {gateBlocked && modelId && (
              <p className="text-[11px] text-amber-700 dark:text-amber-400" data-testid="jlens-gate-blocked">
                {gateBlocked}
              </p>
            )}
            {gateNote && <p className="text-[11px] text-slate-600 dark:text-slate-300" role="status">{gateNote}</p>}
          </fieldset>

          {/* ── overrides of a blocked gate (050 FR-050.13 to .18) ── */}
          {artifactSlug && (
            <div className="space-y-2 rounded-control border border-slate-200 p-2 dark:border-slate-700">
              <div className="flex flex-wrap items-center gap-2">
                <p className="text-[11px] text-slate-600 dark:text-slate-400" data-testid="jlens-gate-state">
                  Gate state: {GATE_STATE_LABEL[gate?.gate?.state ?? 'none'] ?? gate?.gate?.state}
                </p>
                <button
                  type="button"
                  onClick={() => setOverrideOpen(true)}
                  className="ml-auto rounded-control border border-amber-400 px-2 py-1 text-xs text-amber-800 hover:bg-amber-50 dark:border-amber-700 dark:text-amber-300 dark:hover:bg-amber-950"
                >
                  Override a blocked use…
                </button>
              </div>
              <StandingOverrides slug={artifactSlug} refreshKey={overridesVersion} onChanged={() => {
                void reread();
                panelGate.refresh?.();
              }} />
            </div>
          )}
          {overrideOpen && artifactSlug && (
            <OverrideDialog
              slug={artifactSlug}
              gate={gate?.gate ?? null}
              onClose={() => setOverrideOpen(false)}
              onDone={() => {
                setOverridesVersion((v) => v + 1);
                void reread();
                panelGate.refresh?.();
              }}
            />
          )}
        </div>
      )}
    </section>
  );
}
