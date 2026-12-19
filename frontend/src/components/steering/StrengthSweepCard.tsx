/**
 * StrengthSweepCard — run one selected feature at several strengths (ENH-014 PW3c FR-3c.14, sweep row B 106).
 *
 * Calls `steeringStore.runStrengthSweep`, which posts `POST /steering/async/sweep` (the route the MCP tool
 * `steer_sweep` uses) and waits for the result through SteeringTaskWatcher. The sweep uses the FIRST prompt and the
 * selected SAE; a feature selected from another layer's SAE (a multi-layer circuit) is not offered, since the route
 * takes one SAE for the whole sweep.
 */

import { useMemo, useState } from 'react';
import { SlidersHorizontal } from 'lucide-react';
import { useSteeringStore } from '../../stores/steeringStore';
import { COMPONENTS } from '../../config/brand';
import { ControlArmsList, RelativePushLine } from './SteeringReadout';

/** The route's bounds (`SteeringStrengthSweepRequest.strength_values`: 2 to 10). */
const MIN_VALUES = 2;
const MAX_VALUES = 10;

/** Strengths from free text: numbers split on commas or whitespace; null when any entry is not a number. */
export function parseStrengths(text: string): number[] | null {
  const parts = text.split(/[\s,]+/).filter((p) => p.trim() !== '');
  const values = parts.map((p) => Number(p));
  return values.every((v) => Number.isFinite(v)) ? values : null;
}

const round = (v: number) => Number(v.toPrecision(3));

/** A starting range around the feature's own strength: off, half, as set, double. */
function defaultStrengths(strength: number): string {
  const s = strength || 1;
  return [0, round(s / 2), round(s), round(s * 2)].join(', ');
}

export function StrengthSweepCard() {
  const {
    selectedSAE,
    selectedFeatures,
    prompts,
    isSweeping,
    sweepResults,
    isGenerating,
    isCombinedGenerating,
    runStrengthSweep,
    clearSweepResults,
  } = useSteeringStore();

  const sweepable = useMemo(
    () => selectedFeatures.filter((f) => !f.sae_id || f.sae_id === selectedSAE?.id),
    [selectedFeatures, selectedSAE?.id],
  );
  const [instanceId, setInstanceId] = useState('');
  // The operator's text, kept per feature: a feature not yet edited starts from its own strength.
  const [edited, setEdited] = useState<{ instanceId: string; text: string } | null>(null);
  const [localError, setLocalError] = useState<string | null>(null);

  const chosen = sweepable.find((f) => f.instance_id === instanceId) ?? sweepable[0];
  const strengthsText =
    chosen && edited?.instanceId === chosen.instance_id ? edited.text : chosen ? defaultStrengths(chosen.strength) : '';

  if (!selectedSAE || sweepable.length === 0) return null;

  const strengths = parseStrengths(strengthsText);
  // A restored or partial result (persisted state, an older shape) must not take the panel down.
  const sweepRows = sweepResults?.results ?? [];
  const prompt = (prompts[0] || '').trim();
  const busy = isSweeping || isGenerating || isCombinedGenerating;

  const handleSweep = async () => {
    setLocalError(null);
    if (!chosen) return;
    if (!strengths || strengths.length < MIN_VALUES || strengths.length > MAX_VALUES) {
      setLocalError(`Give ${MIN_VALUES} to ${MAX_VALUES} numeric strengths`);
      return;
    }
    try {
      await runStrengthSweep(chosen.feature_idx, chosen.layer, strengths);
    } catch (error) {
      setLocalError(error instanceof Error ? error.message : 'Strength sweep failed');
    }
  };

  return (
    <div className={`${COMPONENTS.card.base} p-4`}>
      <div className="flex items-center gap-2 mb-1">
        <SlidersHorizontal className="w-5 h-5 text-emerald-400" />
        <h3 className="text-lg font-medium text-slate-900 dark:text-slate-100">Strength sweep</h3>
      </div>
      <p className="text-xs text-slate-500 mb-3">
        Generates the first prompt once unsteered and once per strength, for one feature.
      </p>
      <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
        <div>
          <label htmlFor="sweep-feature" className="block text-xs text-slate-600 dark:text-slate-400 mb-1">
            Feature to sweep
          </label>
          <select
            id="sweep-feature"
            value={chosen?.instance_id ?? ''}
            onChange={(e) => setInstanceId(e.target.value)}
            className="w-full px-3 py-2 bg-white dark:bg-slate-900 border border-slate-300 dark:border-slate-700 rounded-control text-sm text-slate-900 dark:text-slate-100"
          >
            {sweepable.map((f) => (
              <option key={f.instance_id} value={f.instance_id}>
                #{f.feature_idx} · L{f.layer}{f.label ? ` · ${f.label}` : ''}
              </option>
            ))}
          </select>
        </div>
        <div>
          <label htmlFor="sweep-strengths" className="block text-xs text-slate-600 dark:text-slate-400 mb-1">
            Strengths ({MIN_VALUES} to {MAX_VALUES}, comma-separated)
          </label>
          <input
            id="sweep-strengths"
            type="text"
            value={strengthsText}
            onChange={(e) => chosen && setEdited({ instanceId: chosen.instance_id, text: e.target.value })}
            className="w-full px-3 py-2 bg-white dark:bg-slate-900 border border-slate-300 dark:border-slate-700 rounded-control text-sm font-mono text-slate-900 dark:text-slate-100"
          />
        </div>
      </div>
      {localError && <p className="mt-2 text-sm text-red-400">{localError}</p>}
      <div className="mt-3 flex items-center justify-end gap-2">
        {!prompt && <span className="text-xs text-slate-500">Enter a prompt first</span>}
        <button
          onClick={() => void handleSweep()}
          disabled={busy || !prompt}
          className={`px-4 py-2 text-sm ${COMPONENTS.button.secondary}`}
        >
          {isSweeping ? 'Sweeping…' : 'Run strength sweep'}
        </button>
      </div>

      {sweepResults && !isSweeping && (
        <div className="mt-4 pt-4 border-t border-slate-300 dark:border-slate-700" data-testid="sweep-results">
          <div className="flex items-center justify-between mb-3">
            <h4 className="text-sm font-medium text-slate-700 dark:text-slate-300">
              Feature #{sweepResults.feature_idx} · L{sweepResults.layer} at {sweepRows.length} strengths
            </h4>
            <button
              onClick={() => clearSweepResults()}
              className="px-2 py-1 text-xs text-slate-600 dark:text-slate-400 hover:text-slate-800 dark:hover:text-slate-200 hover:bg-slate-100 dark:hover:bg-slate-700/50 rounded-control"
            >
              Clear
            </button>
          </div>
          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            <div>
              <h5 className="text-sm font-medium text-slate-600 dark:text-slate-400 mb-2">Baseline (No Steering)</h5>
              <div className="p-3 bg-slate-100 dark:bg-slate-800/50 rounded-control border border-slate-300 dark:border-slate-700 text-slate-800 dark:text-slate-200 text-sm whitespace-pre-wrap wrap-break-word">
                {sweepResults.unsteered?.text ?? '—'}
              </div>
            </div>
            {sweepRows.map((r) => (
              <div key={r.strength}>
                <h5 className="text-sm font-medium text-emerald-400 mb-2">Strength {r.strength}</h5>
                <div className="p-3 bg-emerald-500/10 rounded-control border border-emerald-500/30 text-slate-800 dark:text-slate-200 text-sm whitespace-pre-wrap wrap-break-word">
                  {r.text}
                </div>
                {r.metrics && (
                  <div className="mt-1 text-xs text-slate-500">
                    {r.metrics.token_count} tokens • {r.metrics.generation_time_ms}ms
                    {r.metrics.perplexity != null && ` • perplexity ${r.metrics.perplexity.toFixed(2)}`}
                    {r.metrics.reply_perplexity_unsteered != null &&
                      ` • reply perplexity (unsteered) ${r.metrics.reply_perplexity_unsteered.toFixed(2)}`}
                  </div>
                )}
                <RelativePushLine reports={r.relative_push} />
                <ControlArmsList arms={r.arms} />
              </div>
            ))}
          </div>
          <div className="mt-3 text-xs text-slate-500">
            Generated in {sweepResults.total_time_ms}ms{sweepResults.created_at && ` • ${new Date(sweepResults.created_at).toLocaleString()}`}
          </div>
        </div>
      )}
    </div>
  );
}
