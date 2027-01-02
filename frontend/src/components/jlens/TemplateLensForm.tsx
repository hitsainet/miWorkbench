/**
 * Build template-lens directions for multi-token phrases (ENH-014 FR-3c.9, A 99; the
 * twin of `build_jlens_template_lens`, BR-023).
 *
 * The readout names only single tokens (BR-011). A template lens averages the
 * final-position residual over contexts where the phrase is the natural
 * continuation, centres it on a baseline and whitens it, so a multi-token concept
 * gets a direction too. Forward passes only: it writes no artifact.
 *
 * THE FORM MIRRORS THE ROUTE'S BOUNDS (`TemplateLensRequest`) so a refusal is seen
 * before a slot on the GPU queue: 1 to 32 phrases, each with 1 to 256 contexts,
 * 8 to 512 baseline contexts, 1 to 8 layers, phrases × layers at most 64.
 */

import { useEffect, useRef, useState } from 'react';
import { Loader2 } from 'lucide-react';
import { jlensApi } from '../../api/jlens';
import { AUTO_GPU, GpuRequest, GpuSelect } from '../common/GpuSelect';
import { CancelTaskButton } from './CancelTaskButton';
import { PriceLine } from './PriceLine';
import type { JLensTemplateLensPoll } from '../../types/jlens';

const POLL_MS = 5000;
const TERMINAL = ['SUCCESS', 'FAILURE', 'REVOKED', 'skipped', 'cancelled', 'failed'];
export const MIN_BASELINE_CONTEXTS = 8;

// Local, not imported from FitLensCard: that card mounts this form, and the import
// back would be a cycle.
const lines = (raw: string) => raw.split('\n').map((l) => l.trim()).filter(Boolean);

function parseLayerList(raw: string): number[] | null {
  const parts = raw.split(/[,\s]+/).filter(Boolean).map((p) => Number.parseInt(p, 10));
  if (!parts.length || parts.some((n) => Number.isNaN(n) || n < 0)) return null;
  return parts;
}

/** `phrase :: context one || context two`, one phrase per line. */
export function parseVocabulary(raw: string): Record<string, string[]> | null {
  const vocabulary: Record<string, string[]> = {};
  for (const line of lines(raw)) {
    const at = line.indexOf('::');
    if (at < 0) return null;
    const phrase = line.slice(0, at).trim();
    const contexts = line
      .slice(at + 2)
      .split('||')
      .map((c) => c.trim())
      .filter(Boolean);
    if (!phrase || contexts.length === 0) return null;
    vocabulary[phrase] = contexts;
  }
  return Object.keys(vocabulary).length ? vocabulary : null;
}

export function TemplateLensForm({ modelId }: { modelId: string }) {
  const [open, setOpen] = useState(false);
  const [vocabRaw, setVocabRaw] = useState('');
  const [baselineRaw, setBaselineRaw] = useState('');
  const [layersRaw, setLayersRaw] = useState('');
  const [ridge, setRidge] = useState('0.1');
  const [filterRaw, setFilterRaw] = useState('');
  const [gpu, setGpu] = useState<GpuRequest>(AUTO_GPU);
  const [taskId, setTaskId] = useState<string | null>(null);
  const [poll, setPoll] = useState<JLensTemplateLensPoll | null>(null);
  const [error, setError] = useState<string | null>(null);
  const timer = useRef<ReturnType<typeof setTimeout> | null>(null);

  useEffect(() => () => {
    if (timer.current) clearTimeout(timer.current);
  }, []);

  const vocabulary = parseVocabulary(vocabRaw);
  const baseline = lines(baselineRaw);
  const layers = parseLayerList(layersRaw);
  const ridgeValue = Number.parseFloat(ridge);
  const filterWords = filterRaw.split(',').map((w) => w.trim()).filter(Boolean);
  const nPhrases = vocabulary ? Object.keys(vocabulary).length : 0;

  const blocked = !modelId
    ? 'Select a model first.'
    : !vocabulary
      ? 'Each line needs a phrase, then " :: ", then its contexts separated by " || ".'
      : nPhrases > 32
        ? 'At most 32 phrases.'
        : Object.values(vocabulary).some((c) => c.length > 256)
          ? 'At most 256 contexts per phrase.'
          : baseline.length < MIN_BASELINE_CONTEXTS || baseline.length > 512
            ? `The baseline needs ${MIN_BASELINE_CONTEXTS} to 512 contexts; it has ${baseline.length}.`
            : !layers || layers.length > 8
              ? 'Name 1 to 8 layers.'
              : nPhrases * layers.length > 64
                ? 'Phrases × layers is above 64: every direction is a d_model vector in the result.'
                : !(ridgeValue > 0 && ridgeValue <= 10)
                  ? 'Ridge must be above 0 and at most 10.'
                  : taskId
                    ? 'A build is already running.'
                    : null;

  const follow = (id: string) => {
    timer.current = setTimeout(async () => {
      try {
        const answer = await jlensApi.templateLensResult(id);
        setPoll(answer);
        if (TERMINAL.includes(answer.status)) {
          setTaskId(null);
          return;
        }
        follow(id);
      } catch (err) {
        setError(err instanceof Error ? err.message : 'Lost track of the build.');
        setTaskId(null);
      }
    }, POLL_MS);
  };

  const submit = async () => {
    if (blocked || !vocabulary || !layers) return;
    setError(null);
    setPoll(null);
    try {
      const accepted = await jlensApi.templateLens({
        model_id: modelId,
        vocabulary,
        baseline_contexts: baseline,
        layers,
        ridge: ridgeValue,
        ...(filterWords.length ? { filter_words: filterWords } : {}),
        gpu,
      });
      setTaskId(accepted.task_id);
      follow(accepted.task_id);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'The build was refused.');
    }
  };

  const failed = poll && poll.status !== 'SUCCESS' && TERMINAL.includes(poll.status);

  return (
    <div className="mt-3 border-t border-slate-200 pt-3 dark:border-slate-700">
      <div className="flex flex-wrap items-center gap-2">
        <span className="text-xs font-medium text-slate-600 dark:text-slate-400">
          Template lens
        </span>
        <span className="text-[10px] text-slate-500 dark:text-slate-500">
          directions for multi-token phrases · rung 0 · forward passes only
        </span>
        <button
          type="button"
          onClick={() => setOpen((v) => !v)}
          disabled={!modelId}
          className="ml-auto rounded-control border border-slate-300 px-2 py-1 text-xs text-slate-700 hover:bg-slate-100 disabled:opacity-50 dark:border-slate-600 dark:text-slate-300 dark:hover:bg-slate-700"
        >
          {open ? 'Close' : 'Build template lens…'}
        </button>
      </div>

      {open && (
        <div className="mt-3 space-y-3">
          <div>
            <label htmlFor="jlens-template-vocab" className="mb-1 block text-xs text-slate-600 dark:text-slate-400">
              Phrases — one per line: phrase :: context || context
            </label>
            <textarea
              id="jlens-template-vocab"
              rows={4}
              value={vocabRaw}
              onChange={(e) => setVocabRaw(e.target.value)}
              placeholder="New York :: I flew into || The Yankees play in"
              className="w-full rounded-control border border-slate-300 bg-white px-2 py-1.5 font-mono text-xs text-slate-900 dark:border-slate-600 dark:bg-slate-900 dark:text-slate-100"
            />
          </div>
          <div>
            <label htmlFor="jlens-template-baseline" className="mb-1 block text-xs text-slate-600 dark:text-slate-400">
              Baseline contexts — one per line ({baseline.length}; at least {MIN_BASELINE_CONTEXTS})
            </label>
            <textarea
              id="jlens-template-baseline"
              rows={4}
              value={baselineRaw}
              onChange={(e) => setBaselineRaw(e.target.value)}
              className="w-full rounded-control border border-slate-300 bg-white px-2 py-1.5 font-mono text-xs text-slate-900 dark:border-slate-600 dark:bg-slate-900 dark:text-slate-100"
            />
          </div>
          <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
            <div>
              <label htmlFor="jlens-template-layers" className="mb-1 block text-xs text-slate-600 dark:text-slate-400">
                Template layers (1 to 8)
              </label>
              <input
                id="jlens-template-layers"
                type="text"
                value={layersRaw}
                onChange={(e) => setLayersRaw(e.target.value)}
                placeholder="e.g. 12, 18"
                className="w-full rounded-control border border-slate-300 bg-white px-2 py-1.5 text-xs text-slate-900 dark:border-slate-600 dark:bg-slate-900 dark:text-slate-100"
              />
            </div>
            <div>
              <label htmlFor="jlens-template-ridge" className="mb-1 block text-xs text-slate-600 dark:text-slate-400">
                Ridge
              </label>
              <input
                id="jlens-template-ridge"
                type="number"
                step="0.05"
                value={ridge}
                onChange={(e) => setRidge(e.target.value)}
                className="w-full rounded-control border border-slate-300 bg-white px-2 py-1.5 text-xs text-slate-900 dark:border-slate-600 dark:bg-slate-900 dark:text-slate-100"
              />
            </div>
            <div>
              <label htmlFor="jlens-template-filter" className="mb-1 block text-xs text-slate-600 dark:text-slate-400">
                Filter words (optional, comma separated)
              </label>
              <input
                id="jlens-template-filter"
                type="text"
                value={filterRaw}
                onChange={(e) => setFilterRaw(e.target.value)}
                className="w-full rounded-control border border-slate-300 bg-white px-2 py-1.5 text-xs text-slate-900 dark:border-slate-600 dark:bg-slate-900 dark:text-slate-100"
              />
            </div>
          </div>
          <GpuSelect
            id="jlens-template-gpu"
            label="GPU"
            value={gpu}
            onChange={setGpu}
            disabled={Boolean(taskId)}
            allowSplit
            labelClassName="mb-1 block text-xs text-slate-600 dark:text-slate-400"
            selectClassName="w-full rounded-control border border-slate-300 bg-white px-2 py-1.5 text-xs text-slate-900 disabled:opacity-50 dark:border-slate-600 dark:bg-slate-900 dark:text-slate-100"
          />
          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              onClick={() => void submit()}
              disabled={Boolean(blocked)}
              title={blocked ?? undefined}
              className="rounded-control bg-emerald-600 px-3 py-1.5 text-sm font-medium text-white hover:bg-emerald-700 disabled:cursor-not-allowed disabled:bg-slate-300 dark:disabled:bg-slate-700"
            >
              {taskId ? (
                <span className="flex items-center gap-1">
                  <Loader2 className="h-3 w-3 animate-spin" /> Building…
                </span>
              ) : (
                'Build template lens'
              )}
            </button>
            <CancelTaskButton taskId={taskId} what="template-lens build" />
          </div>
          <PriceLine
            operation="template_lens_build"
            request={
              blocked || !vocabulary || !layers
                ? null
                : { model_id: modelId, vocabulary, baseline_contexts: baseline, layers }
            }
          />
          {blocked && !taskId && (
            <p className="text-[11px] text-amber-700 dark:text-amber-400">{blocked}</p>
          )}
          {error && (
            <p className="text-[11px] text-red-600 dark:text-red-400" role="alert">{error}</p>
          )}
          {failed && (
            <p className="text-[11px] text-red-600 dark:text-red-400" role="alert">
              {poll.status}: {poll.error ?? poll.detail ?? poll.reason ?? 'no reason reported'}
            </p>
          )}
          {poll?.status === 'SUCCESS' && (
            <div className="space-y-1 text-[11px] text-slate-600 dark:text-slate-300" data-testid="jlens-template-result">
              {(poll.templates ?? []).map((t) => (
                <p key={t.phrase} className="font-mono">
                  {t.phrase} · {t.n_contexts} context{t.n_contexts === 1 ? '' : 's'} ·{' '}
                  {t.direction_available
                    ? Object.entries(t.layers)
                        .map(([l, v]) => `L${l} ${v.separation_in_baseline_std.toFixed(2)}σ`)
                        .join(', ')
                    : 'no direction'}
                </p>
              ))}
              {(poll.limitations ?? []).map((l) => (
                <p key={l} className="text-slate-500 dark:text-slate-400">{l}</p>
              ))}
            </div>
          )}
        </div>
      )}
    </div>
  );
}
