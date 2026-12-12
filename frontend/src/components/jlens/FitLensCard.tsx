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
import { jlensApi, type JLensCostEstimate } from '../../api/jlens';
import { useModelsStore } from '../../stores/modelsStore';
import { getTaskStatus } from '../../api/models';
import { AUTO_GPU, GpuRequest, GpuSelect } from '../common/GpuSelect';
import { CancelTaskButton } from './CancelTaskButton';
import { TemplateLensForm } from './TemplateLensForm';
import { returnedWithoutBuilding } from './taskOutcome';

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
  | { kind: 'queued'; taskId: string; state: string }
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

export function FitLensCard({
  modelId,
  onFitted,
  prefillLayers,
}: FitLensCardProps) {
  const [open, setOpen] = useState(false);
  const [corpus, setCorpus] = useState('');
  const [corpusName, setCorpusName] = useState('');
  const [layersRaw, setLayersRaw] = useState('');
  // ENH-016 053: keep this fit as a layer-group part (merged later) instead of publishing it.
  const [partLabel, setPartLabel] = useState('');
  const [freezeQk, setFreezeQk] = useState(true);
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
  const running = phase.kind === 'queued';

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
      ? `${dModel}|${fitLayerCount}|${prompts.length}|${model?.memory_required_bytes ?? 0}|${layersToTarget ?? ''}|${intermediate ?? ''}|${heads ?? ''}|${nVocab ?? ''}`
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

  const canSubmit =
    !running &&
    !!modelId &&
    prompts.length >= MIN_FIT_PROMPTS &&
    corpusName.trim() !== '' &&
    !layersInvalid &&
    !partLabelInvalid &&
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
          onFitted();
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

  const submit = async () => {
    if (!canSubmit) return;
    try {
      const accepted = await jlensApi.fit({
        model_id: modelId,
        prompts,
        layers,
        freeze_qk: freezeQk,
        corpus_name: corpusName.trim(),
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
      });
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
            ) : open && prompts.length > 0 && !dModel ? (
              <p className="mt-1 text-[11px] text-amber-600 dark:text-amber-400">
                No cost estimate: this model&apos;s dimensions are not recorded.
              </p>
            ) : null}
          </div>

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
          </div>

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
