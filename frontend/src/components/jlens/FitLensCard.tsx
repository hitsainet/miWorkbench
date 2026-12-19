/**
 * Fit a J-lens artifact for the selected model.
 *
 * The panel used to say "fit one to enable it" and then offer no way to do it —
 * the only routes in were the REST endpoint and an MCP tool. A product that
 * names the remedy owes the user the affordance.
 *
 * THE CORPUS IS THE CALLER'S CHOICE, NOT THE SERVER'S (BR-007). The corpus is
 * part of the construction recipe and is recorded in `config.yaml`, so a
 * server-side default corpus would produce artifacts whose provenance says
 * nothing about what they were fitted on. This form therefore has no "use the
 * default corpus" button, and `corpus_name` is required rather than defaulted.
 *
 * THE PROMPT FLOOR IS SHOWN, NEVER SILENTLY SATISFIED. The fitter REFUSES a
 * corpus below `MIN_PROMPTS` (Appendix A.2) rather than warning, because an
 * under-fitted lens is indistinguishable from a fitted one by inspection. The
 * form mirrors that refusal by disabling submit and stating the count — it does
 * not pad, repeat, or sample up to the floor.
 */

import { useEffect, useRef, useState } from 'react';
import { Loader2, Wand2 } from 'lucide-react';
import { jlensApi, type JLensCostEstimate, type JLensFitPlan } from '../../api/jlens';
import type { JLensFitGroups } from '../../types/jlens';
import { useModelsStore } from '../../stores/modelsStore';
import { getTaskStatus } from '../../api/models';
import { AUTO_GPU, GpuRequest, GpuSelect } from '../common/GpuSelect';
import { CancelTaskButton } from './CancelTaskButton';
import { TemplateLensForm } from './TemplateLensForm';
import { returnedWithoutBuilding } from './taskOutcome';
import { EMPTY_SOURCE, FitSource, FitSourcePicker } from './FitSourcePicker';
import { getDatasets } from '../../api/datasets';

type StopRule = 'window_mean' | 'running_mean' | 'fixed_count';

/** Appendix A.2 corpus floor. Mirrors `MIN_PROMPTS` in `ml/jlens_fitter.py`. */
export const MIN_FIT_PROMPTS = 100;

const POLL_MS = 5000;

interface FitLensCardProps {
  modelId: string;
  /** Refresh the registry once a fit commits an artifact. */
  onFitted: () => void;
  /**
   * Layers to pre-fill, set by "Fit the missing N" on the artifact card.
   *
   * TOPPING UP MUST NOT LOSE COVERAGE. A fit naming only the missing layers
   * would replace the artifact with one holding ONLY those — the server now
   * refuses that, and this form must not ask for it in the first place. The
   * prefill is therefore the UNION of what exists and what is missing.
   */
  prefillLayers?: number[] | null;
}

type Phase =
  | { kind: 'idle' }
  | { kind: 'queued'; taskId: string; state: string; groups?: JLensFitGroups['groups'] }
  | { kind: 'done'; taskId: string }
  | { kind: 'failed'; message: string };

export function parsePrompts(raw: string): string[] {
  return raw
    .split('\n')
    .map((line) => line.trim())
    .filter(Boolean);
}

/**
 * Parse an explicit layer list. Blank means "every layer" — expressed as null,
 * never as an empty array: `[]` reaches the server as "fit no layers at all"
 * and produces an artifact with no Jacobians in it.
 */
/**
 * Tokens per fit prompt the estimate assumes. The fit truncates each document to
 * `max_chars` 550, which the backend's own comment sizes at ~128 tokens (the
 * reference recipe's max_seq_len). An ASSUMPTION, shown with the estimate, not a
 * measurement of this corpus.
 */
export const FIT_POSITIONS_ASSUMED = 128;

/** "~3 h 20 min", "~45 s" — order of magnitude, so no false precision. */
export function formatDuration(seconds: number): string {
  if (seconds < 90) return `~${Math.round(seconds)} s`;
  const minutes = Math.round(seconds / 60);
  if (minutes < 90) return `~${minutes} min`;
  const hours = Math.floor(minutes / 60);
  return `~${hours} h ${minutes % 60} min`;
}

export function formatBytes(bytes: number): string {
  if (bytes >= 1024 ** 3) return `${(bytes / 1024 ** 3).toFixed(1)} GiB`;
  return `${Math.max(1, Math.round(bytes / 1024 ** 2))} MiB`;
}

const GIB = 1024 ** 3;
const gib = (v?: number | null) => (typeof v === 'number' ? `${(v / GIB).toFixed(1)} GiB` : '—');

/** The capacity plan in one sentence (053 FR-3): what the fit needs and where it can run. */
export function planLine(plan: JLensFitPlan): string {
  const needs = `card ${gib(plan.card_peak_bytes ?? plan.one_pass_card_peak_bytes)}, host ${gib(plan.host_peak_bytes ?? plan.one_pass_host_peak_bytes)}`;
  switch (plan.mode) {
    case 'one_pass':
      return `Plan: one pass (${needs}) on ${plan.cards_that_fit.length} card(s) that fit.`;
    case 'groups':
      return `Plan: ${plan.groups.length} layer groups of up to ${plan.group_layers} (${needs} each), ${plan.parallel_groups} at a time — the fit runs every group and merges them itself (groups: ${plan.groups.map((g) => (g.length > 1 ? `${g[0]}–${g[g.length - 1]}` : `${g[0]}`)).join(', ')}).`;
    case 'does_not_fit':
      return `Plan: does not fit — no detected card and host memory hold it (one pass needs card ${gib(plan.one_pass_card_peak_bytes)}, host ${gib(plan.one_pass_host_peak_bytes)}). The fit is refused.`;
    default:
      return `Plan: unknown — ${plan.reason || 'no card detected'}; the worker's placement decides.`;
  }
}

export function parseLayers(raw: string): number[] | null {
  const trimmed = raw.trim();
  if (!trimmed) return null;
  const parts = trimmed
    .split(/[,\s]+/)
    .filter(Boolean)
    .map((p) => Number.parseInt(p, 10));
  if (parts.some((n) => Number.isNaN(n) || n < 0)) return null;
  return parts.length ? parts : null;
}

/** The sampling parameters of a dataset or version fit, as typed (blank: the server's default or the mark's). */
export interface FitSampling {
  n_prompts: string;
  sample_seed: string;
  min_chars: string;
  max_chars: string;
}

export const EMPTY_SAMPLING: FitSampling = { n_prompts: '', sample_seed: '', min_chars: '', max_chars: '' };

const SAMPLING_FIELDS: [keyof FitSampling, string, string][] = [
  ['n_prompts', 'Records', 'default'],
  ['sample_seed', 'Sample seed', 'default'],
  ['min_chars', 'Min chars', 'default'],
  ['max_chars', 'Max chars', 'default'],
];

const SAMPLING_BOUNDS: Record<keyof FitSampling, [number, number]> = {
  n_prompts: [100, 20000],
  sample_seed: [Number.MIN_SAFE_INTEGER, Number.MAX_SAFE_INTEGER],
  min_chars: [0, 8000],
  max_chars: [50, 8000],
};

/**
 * The fields to send, blank ones omitted (the server's default, or the version mark's); null when one is not a
 * whole number within the bounds `fit_jlens_artifact` and the route enforce.
 */
export function parseSampling(s: FitSampling): Partial<Record<keyof FitSampling, number>> | null {
  const out: Partial<Record<keyof FitSampling, number>> = {};
  for (const key of Object.keys(EMPTY_SAMPLING) as (keyof FitSampling)[]) {
    const raw = s[key].trim();
    if (raw === '') continue;
    const n = Number(raw);
    const [lo, hi] = SAMPLING_BOUNDS[key];
    if (!Number.isInteger(n) || n < lo || n > hi) return null;
    out[key] = n;
  }
  return out;
}

export function FitLensCard({
  modelId,
  onFitted,
  prefillLayers,
}: FitLensCardProps) {
  const [open, setOpen] = useState(false);
  // ENH-016 B5: publish into a new derived lens slot (`<model>@fit-<date>`) instead of replacing the default.
  const [asVariant, setAsVariant] = useState(false);
  const [corpus, setCorpus] = useState('');
  // 052 FR-052.15: prompts, a registered dataset, or a miDataworks version.
  const [source, setSource] = useState<FitSource>(EMPTY_SOURCE);
  // UI/MCP parity (train 2): the sampling parameters fit_jlens_artifact takes for a dataset or version source.
  const [sampling, setSampling] = useState<FitSampling>(EMPTY_SAMPLING);
  const [corpusName, setCorpusName] = useState('');
  const [layersRaw, setLayersRaw] = useState('');
  // ENH-016 053: keep this fit as a layer-group part (merged later) instead of publishing it.
  const [partLabel, setPartLabel] = useState('');
  // ENH-016 053: measure the fit (time, card and host peaks) and publish nothing; and, for a part, the one-pass layer
  // count that pins the backward's chunk widths so merged parts equal a one-pass fit.
  const [measureOnly, setMeasureOnly] = useState(false);
  const [chunkRaw, setChunkRaw] = useState('');
  const [freezeQk, setFreezeQk] = useState(true);
  // 053 FR-7 / D65 (operator 2026-12-13): the target block defaults to `final`; `penultimate` stays selectable.
  const [targetLayer, setTargetLayer] = useState<'final' | 'penultimate'>('final');
  // 053 FR-4: `fixed_count` fits the whole corpus (or the cap) as the reference does; `running_mean` may stop early.
  const [stopRule, setStopRule] = useState<StopRule>('window_mean');
  // How a dataset becomes prompts: consecutive max-chars chunks (the standard recipe) or one prompt per row.
  const [construction, setConstruction] = useState<'chunks' | 'records'>('chunks');
  const [probePrompt, setProbePrompt] = useState('');
  const [probeExpected, setProbeExpected] = useState('');
  const [phase, setPhase] = useState<Phase>({ kind: 'idle' });
  const timer = useRef<ReturnType<typeof setTimeout> | null>(null);

  // Open and fill when the artifact card asks for a top-up. Keyed on the list's
  // content, not its identity: a parent re-render must not reopen a form the
  // user just closed.
  const prefillKey = (prefillLayers ?? []).join(',');
  useEffect(() => {
    if (!prefillKey) return;
    setLayersRaw(prefillKey.split(',').join(', '));
    setOpen(true);
  }, [prefillKey]);

  // Stop polling when the card unmounts or the model changes; otherwise the
  // loop outlives the component and calls onFitted for a model no longer shown.
  useEffect(
    () => () => {
      if (timer.current) clearTimeout(timer.current);
    },
    []
  );

  const [gpu, setGpu] = useState<GpuRequest>(AUTO_GPU);

  const prompts = parsePrompts(corpus);
  const layers = parseLayers(layersRaw);
  const layersInvalid = layersRaw.trim() !== '' && layers === null;
  const partLabelInvalid = partLabel.trim() !== '' && !/^[a-z0-9][a-z0-9._-]{0,63}$/.test(partLabel.trim());
  const chunkNInputs = chunkRaw.trim() === '' ? null : Number.parseInt(chunkRaw, 10);
  const chunkInvalid = chunkNInputs !== null && (Number.isNaN(chunkNInputs) || chunkNInputs < 1 || chunkNInputs > 4096);
  // measure_only is refused with a part label by the server; the form never sends both.
  const measureOnlyClash = measureOnly && partLabel.trim() !== '';
  const running = phase.kind === 'queued';
  const samplingFields = source.kind === 'prompts' ? {} : parseSampling(sampling);
  const samplingInvalid = samplingFields === null;

  // ── the cost, BEFORE the run (BR-028, 028 task 4.2) ──────────────────────
  // A fit on a large model is hours (one measured gemma-4-12B fit took ~7). The
  // estimate is asked of the server, never computed here, so the UI and the MCP
  // tool can never quote different numbers. No dimensions on the model row means
  // NO estimate and a sentence saying so — never a default d_model.
  const model = useModelsStore((s) => s.models.find((m) => m.id === modelId));
  const dModel = model?.architecture_config?.hidden_size;
  const nAllLayers = model?.architecture_config?.num_hidden_layers;
  const fitLayerCount = layers ? layers.length : nAllLayers;
  // 050 FR-050.30 (debt D-050-6): the depth and the backward bound's shape. Layers are 0-based block indices, so the
  // depth to the deepest fitted layer is its index + 1; every layer when none are typed. A dimension the model row
  // does not record is OMITTED (the server then says it used the flat cap), never invented.
  const layersToTarget = layers && layers.length > 0 ? Math.max(...layers) + 1 : nAllLayers;
  const intermediate = model?.architecture_config?.intermediate_size;
  const heads = model?.architecture_config?.num_attention_heads;
  const nVocab = model?.architecture_config?.vocab_size;
  const estimateKey =
    open && dModel && fitLayerCount && prompts.length > 0
      ? `${dModel}|${fitLayerCount}|${prompts.length}|${model?.memory_required_bytes ?? 0}|${layersToTarget ?? ''}|${intermediate ?? ''}|${heads ?? ''}|${nVocab ?? ''}|${(layers ?? []).join(',')}|${gpu}|${targetLayer}`
      : null;
  const [estimate, setEstimate] = useState<JLensCostEstimate | null>(null);
  useEffect(() => {
    setEstimate(null);
    if (!estimateKey || !dModel || !fitLayerCount) return;
    let cancelled = false;
    const handle = setTimeout(() => {
      jlensApi
        .costEstimate({
          operation: 'artifact_construction',
          d_model: dModel,
          n_layers: fitLayerCount,
          n_positions: FIT_POSITIONS_ASSUMED,
          n_prompts: prompts.length,
          weights_bytes: model?.memory_required_bytes ?? 0,
          ...(layersToTarget ? { layers_to_target: layersToTarget } : {}),
          ...(intermediate ? { intermediate } : {}),
          ...(heads ? { heads } : {}),
          ...(nVocab ? { n_vocab: nVocab } : {}),
          // 053 FR-3: the capacity plan against the cards and host memory detected now (the fit refuses on it).
          model_id: modelId,
          ...(layers ? { layers } : {}),
          target_layer: targetLayer,
          gpu,
        })
        .then((e) => { if (!cancelled) setEstimate(e); })
        .catch(() => { if (!cancelled) setEstimate(null); });
    }, 300);
    return () => { cancelled = true; clearTimeout(handle); };
    // estimateKey carries every input; the rest are derived from it.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [estimateKey]);

  // The fixture is REFUSED, not warned about, when the intermediate appears in
  // the prompt: recovering a token that is already there proves nothing, so
  // such a fixture would pass against a lens encoding nothing at all. Checked
  // here as well as server-side so the user learns before waiting for a fit.
  const probeSelfEvident =
    probeExpected.trim() !== '' &&
    probePrompt.toLowerCase().includes(probeExpected.trim().toLowerCase());
  const probeComplete =
    probePrompt.trim() !== '' && probeExpected.trim() !== '' && !probeSelfEvident;

  const sourceReady =
    source.kind === 'prompts'
      ? prompts.length >= MIN_FIT_PROMPTS
      : source.kind === 'default'
        ? true
        : source.kind === 'dataset'
          ? source.datasetId !== ''
          : source.versionId !== '';
  const canSubmit =
    !running &&
    !!modelId &&
    sourceReady &&
    // A dataset or version names itself in the recipe (the server derives the name); inline prompts cannot.
    (source.kind !== 'prompts' || corpusName.trim() !== '') &&
    !layersInvalid &&
    !partLabelInvalid &&
    !chunkInvalid &&
    !measureOnlyClash &&
    !samplingInvalid &&
    probeComplete;

  const poll = (taskId: string) => {
    timer.current = setTimeout(async () => {
      try {
        const status = await getTaskStatus(taskId);
        if (status.state === 'SUCCESS') {
          // A CANCELLED FIT IS A SUCCESS TO CELERY. Reading it as one said
          // "Fitted" for a fit the operator had just stopped.
          const stopped = returnedWithoutBuilding(status.result);
          if (stopped) {
            setPhase({ kind: 'failed', message: stopped });
            return;
          }
          setPhase({ kind: 'done', taskId });
          // A measure-only fit writes no lens: there is nothing new to list.
          if (!measureOnly) onFitted();
          return;
        }
        if (status.state === 'FAILURE') {
          setPhase({
            kind: 'failed',
            message: status.error ?? 'The fit failed with no reported reason.',
          });
          return;
        }
        setPhase({ kind: 'queued', taskId, state: status.state });
        poll(taskId);
      } catch (err) {
        setPhase({
          kind: 'failed',
          message: err instanceof Error ? err.message : 'Lost track of the fit.',
        });
      }
    }, POLL_MS);
  };

  /** 053 D-053-A: a grouped fit's PARENT has no Celery task; its row and its groups' rows are read instead. */
  const pollGroups = (taskId: string) => {
    timer.current = setTimeout(async () => {
      try {
        const run = await jlensApi.getFitGroups(taskId);
        if (run.status === 'completed') {
          setPhase({ kind: 'done', taskId });
          onFitted();
          return;
        }
        if (run.status === 'failed' || run.status === 'cancelled') {
          setPhase({
            kind: 'failed',
            message: run.error_message ?? `The grouped fit was ${run.status}.`,
          });
          return;
        }
        setPhase({
          kind: 'queued',
          taskId,
          state: `${run.status} · ${Math.round(run.progress)}% across ${run.groups.length} groups`,
          groups: run.groups,
        });
        pollGroups(taskId);
      } catch (err) {
        setPhase({
          kind: 'failed',
          message: err instanceof Error ? err.message : 'Lost track of the fit.',
        });
      }
    }, POLL_MS);
  };

  const submit = async () => {
    if (!canSubmit) return;
    try {
      const corpusFields =
        source.kind === 'prompts'
          ? { prompts }
          : source.kind === 'dataset'
            ? {
                dataset_id: source.datasetId,
                ...(source.split.trim() ? { split: source.split.trim() } : {}),
                ...(source.column.trim() ? { column: source.column.trim() } : {}),
              }
            : source.kind === 'default'
              ? {}
              : { dataset_version: { version_id: source.versionId, split: 'fit' as const } };
      // The default corpus and a dataset are built by `corpus_construction`; the server's default is chunks.
      const constructionField =
        (source.kind === 'default' || source.kind === 'dataset') && construction === 'records'
          ? { corpus_construction: construction }
          : {};
      const accepted = await jlensApi.fit({
        model_id: modelId,
        ...corpusFields,
        ...constructionField,
        ...(samplingFields ?? {}),
        layers,
        freeze_qk: freezeQk,
        target_layer: targetLayer,
        stop_rule: stopRule,
        ...(corpusName.trim() || source.kind === 'prompts' ? { corpus_name: corpusName.trim() } : {}),
        semantic_probe: {
          prompt: probePrompt,
          expected_intermediate: probeExpected,
          // The check reads out THROUGH the fitted Jacobian, so it must name a
          // layer that was fitted. Blank layers means all of them, in which
          // case the server picks the last.
          layer: layers ? layers[layers.length - 1] : null,
        },
        gpu,
        ...(partLabel.trim() ? { part_label: partLabel.trim() } : {}),
        ...(asVariant && !partLabel.trim() ? { as_variant: true } : {}),
        ...(measureOnly ? { measure_only: true } : {}),
        ...(partLabel.trim() && chunkNInputs ? { chunk_n_inputs: chunkNInputs } : {}),
      });
      if (accepted.grouped) {
        setPhase({
          kind: 'queued',
          taskId: accepted.task_id,
          state: `queued as ${accepted.groups?.length ?? 0} layer groups`,
          groups: (accepted.groups ?? []).map((g) => ({ ...g, status: 'queued', progress: 0 })),
        });
        pollGroups(accepted.task_id);
        return;
      }
      setPhase({ kind: 'queued', taskId: accepted.task_id, state: 'PENDING' });
      poll(accepted.task_id);
    } catch (err) {
      setPhase({
        kind: 'failed',
        message: err instanceof Error ? err.message : 'Could not queue the fit.',
      });
    }
  };

  return (
    <section className="rounded-card border border-slate-200 bg-white p-3 dark:border-slate-700 dark:bg-slate-800">
      <div className="flex flex-wrap items-center gap-2">
        <span className="text-xs font-medium text-slate-600 dark:text-slate-400">
          Fit a J-lens
        </span>
        <button
          type="button"
          onClick={() => setOpen((v) => !v)}
          disabled={!modelId}
          title={modelId ? undefined : 'Select a model first.'}
          className="ml-auto flex items-center gap-1 rounded-control border border-slate-300 px-2 py-1 text-xs text-slate-700 hover:bg-slate-100 disabled:opacity-50 dark:border-slate-600 dark:text-slate-300 dark:hover:bg-slate-700"
        >
          <Wand2 className="h-3 w-3" />
          {open ? 'Close' : 'Fit a lens…'}
        </button>
      </div>

      {open && (
        <div className="mt-3 space-y-3">
          <FitSourcePicker
            modelRepoId={model?.repo_id}
            value={source}
            onChange={setSource}
            listDatasets={async () => (await getDatasets({ limit: 500 })).data}
            disabled={running}
          />
          {source.kind !== 'prompts' && (
            <div className="grid grid-cols-2 gap-2 sm:grid-cols-4" data-testid="jlens-fit-sampling">
              {SAMPLING_FIELDS.map(([key, label, hint]) => (
                <label key={key} className="text-[11px] text-slate-600 dark:text-slate-400">
                  {label}
                  <input
                    aria-label={label}
                    type="number"
                    inputMode="numeric"
                    value={sampling[key]}
                    placeholder={hint}
                    onChange={(e) => setSampling({ ...sampling, [key]: e.target.value })}
                    className="mt-0.5 w-full rounded-control border border-slate-300 bg-white px-2 py-1 text-xs text-slate-900 dark:border-slate-600 dark:bg-slate-900 dark:text-slate-100"
                  />
                </label>
              ))}
              {samplingInvalid && (
                <p role="alert" className="col-span-full text-[11px] text-amber-600 dark:text-amber-400">
                  Sampling values must be whole numbers within their bounds (records 100–20000, min/max chars ≤ 8000).
                </p>
              )}
            </div>
          )}
          {source.kind === 'prompts' && (
          <div>
            <label
              htmlFor="jlens-corpus"
              className="mb-1 block text-xs text-slate-600 dark:text-slate-400"
            >
              Corpus — one prompt per line
            </label>
            <textarea
              id="jlens-corpus"
              rows={6}
              value={corpus}
              onChange={(e) => setCorpus(e.target.value)}
              placeholder={'The capital of France is\nIn 1969, scientists\n…'}
              className="w-full rounded-control border border-slate-300 bg-white px-2 py-1.5 font-mono text-xs text-slate-900 dark:border-slate-600 dark:bg-slate-900 dark:text-slate-100"
            />
            <p
              className={`mt-1 text-[11px] ${
                prompts.length >= MIN_FIT_PROMPTS
                  ? 'text-slate-500 dark:text-slate-500'
                  : 'text-amber-600 dark:text-amber-400'
              }`}
            >
              {prompts.length} / {MIN_FIT_PROMPTS} prompts. Below the floor the
              fit is refused, not warned about — an under-fitted lens is
              indistinguishable from a fitted one by inspection.
            </p>
            {estimate ? (
              <p
                data-testid="jlens-fit-estimate"
                className="mt-1 text-[11px] text-slate-600 dark:text-slate-400"
                title={estimate.basis}
              >
                Estimated cost (order of magnitude): {formatDuration(estimate.order_of_magnitude_seconds)},
                peak {formatBytes(estimate.order_of_magnitude_peak_bytes)} — assuming ~{FIT_POSITIONS_ASSUMED} tokens
                per prompt. {estimate.basis}
              </p>
            ) : null}
            {estimate?.plan ? (
              <p
                data-testid="jlens-fit-plan"
                className={`mt-1 text-[11px] ${estimate.plan.mode === 'does_not_fit' ? 'text-red-600 dark:text-red-400' : 'text-slate-600 dark:text-slate-400'}`}
                title={estimate.plan.reason}
              >
                {planLine(estimate.plan)}
              </p>
            ) : null}
            {estimate ? null : open && prompts.length > 0 && !dModel ? (
              <p className="mt-1 text-[11px] text-amber-600 dark:text-amber-400">
                No cost estimate: this model&apos;s dimensions are not recorded.
              </p>
            ) : null}
          </div>
          )}

          <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
            <div>
              <label
                htmlFor="jlens-corpus-name"
                className="mb-1 block text-xs text-slate-600 dark:text-slate-400"
              >
                Corpus name — recorded in the artifact's recipe
              </label>
              <input
                id="jlens-corpus-name"
                type="text"
                value={corpusName}
                onChange={(e) => setCorpusName(e.target.value)}
                placeholder="e.g. wikitext-factual-200"
                className="w-full rounded-control border border-slate-300 bg-white px-2 py-1.5 text-xs text-slate-900 dark:border-slate-600 dark:bg-slate-900 dark:text-slate-100"
              />
            </div>
            <div>
              <label
                htmlFor="jlens-layers"
                className="mb-1 block text-xs text-slate-600 dark:text-slate-400"
              >
                Layers — blank fits every layer
              </label>
              <input
                id="jlens-layers"
                type="text"
                value={layersRaw}
                onChange={(e) => setLayersRaw(e.target.value)}
                placeholder="e.g. 24, 25"
                className="w-full rounded-control border border-slate-300 bg-white px-2 py-1.5 text-xs text-slate-900 dark:border-slate-600 dark:bg-slate-900 dark:text-slate-100"
              />
              {layersInvalid && (
                <p className="mt-1 text-[11px] text-red-600 dark:text-red-400">
                  Layers must be non-negative integers.
                </p>
              )}
            </div>
            <div>
              <label htmlFor="jlens-target-layer" className="mb-1 block text-xs text-slate-600 dark:text-slate-400">
                Target block — blank layers fit every layer through it
              </label>
              <select
                id="jlens-target-layer"
                data-testid="jlens-fit-target-layer"
                value={targetLayer}
                onChange={(e) => setTargetLayer(e.target.value as 'final' | 'penultimate')}
                className="w-full rounded-control border border-slate-300 bg-white px-2 py-1.5 text-xs text-slate-900 dark:border-slate-600 dark:bg-slate-900 dark:text-slate-100"
              >
                <option value="final">final (default; the reference fitter&apos;s target)</option>
                <option value="penultimate">penultimate (the last block is left out)</option>
              </select>
            </div>
            {(source.kind === 'dataset' || source.kind === 'default') && (
              <div>
                <label
                  htmlFor="jlens-corpus-construction"
                  className="mb-1 block text-xs text-slate-600 dark:text-slate-400"
                >
                  Corpus construction
                </label>
                <select
                  id="jlens-corpus-construction"
                  data-testid="jlens-fit-corpus-construction"
                  value={construction}
                  onChange={(e) => setConstruction(e.target.value as 'chunks' | 'records')}
                  className="w-full rounded-control border border-slate-300 bg-white px-2 py-1.5 text-xs text-slate-900 dark:border-slate-600 dark:bg-slate-900 dark:text-slate-100"
                >
                  <option value="chunks">consecutive chunks of max chars (default; the standard recipe)</option>
                  <option value="records">one prompt per row</option>
                </select>
              </div>
            )}
            <div>
              <label htmlFor="jlens-stop-rule" className="mb-1 block text-xs text-slate-600 dark:text-slate-400">
                Stop rule
              </label>
              <select
                id="jlens-stop-rule"
                data-testid="jlens-fit-stop-rule"
                value={stopRule}
                onChange={(e) => setStopRule(e.target.value as StopRule)}
                className="w-full rounded-control border border-slate-300 bg-white px-2 py-1.5 text-xs text-slate-900 dark:border-slate-600 dark:bg-slate-900 dark:text-slate-100"
              >
                <option value="window_mean">stop when the last 10 changes average under the threshold (default)</option>
                <option value="running_mean">stop when one change of the running mean is under the threshold</option>
                <option value="fixed_count">fit every prompt of the corpus (the reference recipe)</option>
              </select>
            </div>
            <div>
              <label
                htmlFor="jlens-part-label"
                className="mb-1 block text-xs text-slate-600 dark:text-slate-400"
              >
                Keep as part — blank publishes the fit
              </label>
              <input
                id="jlens-part-label"
                type="text"
                value={partLabel}
                onChange={(e) => setPartLabel(e.target.value)}
                placeholder="e.g. layers-0-7"
                title="Fit this layer group and keep it as a part; merge the parts once every group is fitted"
                className="w-full rounded-control border border-slate-300 bg-white px-2 py-1.5 text-xs text-slate-900 dark:border-slate-600 dark:bg-slate-900 dark:text-slate-100"
              />
              {partLabelInvalid && (
                <p className="mt-1 text-[11px] text-red-600 dark:text-red-400">
                  A part label is 1-64 of a-z, 0-9, '.', '_', '-', starting with a letter or digit.
                </p>
              )}
            </div>
            {partLabel.trim() !== '' && (
              <div>
                <label htmlFor="jlens-chunk-n-inputs" className="mb-1 block text-xs text-slate-600 dark:text-slate-400">
                  One-pass layer count — blank for this group&apos;s own
                </label>
                <input
                  id="jlens-chunk-n-inputs"
                  type="number"
                  min={1}
                  value={chunkRaw}
                  onChange={(e) => setChunkRaw(e.target.value)}
                  title="The layer count of the one-pass fit these parts make up: the group then runs the one-pass chunk widths, so the merged parts equal a one-pass fit bit for bit"
                  className="w-full rounded-control border border-slate-300 bg-white px-2 py-1.5 text-xs text-slate-900 dark:border-slate-600 dark:bg-slate-900 dark:text-slate-100"
                />
                {chunkInvalid && (
                  <p className="mt-1 text-[11px] text-red-600 dark:text-red-400">A whole number from 1 to 4096.</p>
                )}
              </div>
            )}
          </div>

          <label className="flex items-center gap-2 text-xs text-slate-600 dark:text-slate-400">
            <input
              type="checkbox"
              checked={measureOnly}
              onChange={(e) => setMeasureOnly(e.target.checked)}
              data-testid="jlens-fit-measure-only"
            />
            Measure only — run the fit as asked and record its time, card peak and host peak beside the plan&apos;s quote;
            publish nothing
          </label>
          {measureOnlyClash && (
            <p className="text-[11px] text-red-600 dark:text-red-400" role="alert">
              A measure-only fit keeps nothing: clear the part label, or untick Measure only.
            </p>
          )}

          <div className="rounded-control border border-slate-200 p-2 dark:border-slate-700">
            <p className="mb-2 text-xs font-medium text-slate-600 dark:text-slate-400">
              Semantic check — required
            </p>
            <p className="mb-2 text-[11px] text-slate-500 dark:text-slate-500">
              The lens must recover a known intermediate the model never says
              out loud. Without this the check cannot run and{' '}
              <strong>nothing is published</strong> — the suite fails closed
              rather than clearing an artifact on a check it skipped.
            </p>
            <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
              <div>
                <label
                  htmlFor="jlens-probe-prompt"
                  className="mb-1 block text-xs text-slate-600 dark:text-slate-400"
                >
                  Probe prompt
                </label>
                <input
                  id="jlens-probe-prompt"
                  type="text"
                  value={probePrompt}
                  onChange={(e) => setProbePrompt(e.target.value)}
                  placeholder="The capital of France is"
                  className="w-full rounded-control border border-slate-300 bg-white px-2 py-1.5 text-xs text-slate-900 dark:border-slate-600 dark:bg-slate-900 dark:text-slate-100"
                />
              </div>
              <div>
                <label
                  htmlFor="jlens-probe-expected"
                  className="mb-1 block text-xs text-slate-600 dark:text-slate-400"
                >
                  Expected intermediate
                </label>
                <input
                  id="jlens-probe-expected"
                  type="text"
                  value={probeExpected}
                  onChange={(e) => setProbeExpected(e.target.value)}
                  placeholder=" Paris"
                  className="w-full rounded-control border border-slate-300 bg-white px-2 py-1.5 text-xs text-slate-900 dark:border-slate-600 dark:bg-slate-900 dark:text-slate-100"
                />
              </div>
            </div>
            {probeSelfEvident && (
              <p className="mt-1 text-[11px] text-red-600 dark:text-red-400">
                That intermediate already appears in the prompt, so recovering
                it proves nothing — a lens encoding nothing at all would pass.
              </p>
            )}
          </div>

          <GpuSelect
            id="jlens-fit-gpu"
            label="GPU — the fit holds it for the whole run"
            value={gpu}
            onChange={setGpu}
            disabled={running}
            labelClassName="mb-1 block text-xs text-slate-600 dark:text-slate-400"
            selectClassName="w-full rounded-control border border-slate-300 bg-white px-2 py-1.5 text-xs text-slate-900 disabled:opacity-50 dark:border-slate-600 dark:bg-slate-900 dark:text-slate-100"
          />

          <label className="flex items-center gap-2 text-xs text-slate-600 dark:text-slate-400">
            <input
              type="checkbox"
              checked={freezeQk}
              onChange={(e) => setFreezeQk(e.target.checked)}
            />
            Freeze Q/K — the recipe variant is recorded per layer, and is
            INAPPLICABLE on a layer that does not attend rather than unused.
          </label>

          <label className="flex items-center gap-2 text-xs text-slate-600 dark:text-slate-400">
            <input
              type="checkbox"
              data-testid="jlens-fit-as-variant"
              checked={asVariant}
              onChange={(e) => setAsVariant(e.target.checked)}
            />
            Keep as a new lens of this model (named fit-&lt;date&gt;); the default lens stays as it is.
          </label>

          <button
            type="button"
            onClick={submit}
            disabled={!canSubmit}
            className="rounded-control bg-emerald-600 px-3 py-1.5 text-sm font-medium text-white transition-colors hover:bg-emerald-700 disabled:cursor-not-allowed disabled:bg-slate-300 dark:disabled:bg-slate-700"
          >
            {running ? (
              <span className="flex items-center gap-1">
                <Loader2 className="h-3 w-3 animate-spin" /> Fitting…
              </span>
            ) : (
              'Fit'
            )}
          </button>

          {phase.kind === 'queued' && (
            <p className="text-[11px] text-slate-500 dark:text-slate-500">
              Queued as{' '}
              <span className="font-mono">{phase.taskId.slice(0, 8)}</span> ·{' '}
              {phase.state}. The fit is GPU-bound and long-running; this page can
              be left.
            </p>
          )}
          {phase.kind === 'queued' && phase.groups && phase.groups.length > 0 && (
            <ul data-testid="jlens-fit-groups" className="text-[11px] text-slate-600 dark:text-slate-400">
              {phase.groups.map((g) => (
                <li key={g.task_id} data-testid="jlens-fit-group">
                  Group {g.index + 1} (layers {g.layers.join(', ')}, part{' '}
                  <span className="font-mono">{g.label}</span>): {g.status} · {Math.round(g.progress)}%
                </li>
              ))}
            </ul>
          )}
          <CancelTaskButton
            taskId={phase.kind === 'queued' ? phase.taskId : null}
            what="fit"
          />
          {phase.kind === 'done' && (
            <p className="text-[11px] text-emerald-700 dark:text-emerald-400">
              Fitted. Validate the artifact above before reading out — presence
              is not validity.
            </p>
          )}
          {phase.kind === 'failed' && (
            <p className="text-[11px] text-red-600 dark:text-red-400" role="alert">
              {phase.message}
            </p>
          )}
        </div>
      )}

      {/* BR-023: multi-token concepts. Forward passes only, so it lives beside the
          fit rather than in it: no corpus floor, no artifact written. */}
      <TemplateLensForm modelId={modelId} />
    </section>
  );
}
