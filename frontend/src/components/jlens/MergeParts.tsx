/**
 * Merge layer-group fit parts into one J-lens artifact (ENH-016 053; the twin of `merge_jlens_parts`).
 *
 * A model whose full-layer fit does not fit one card is fitted as several layer groups, each kept as a
 * PART (the fit form's "Keep as part"). This lists the model's parts and merges the chosen ones on the
 * CPU. The server refuses parts that differ in recipe or overlap in layers and names the field; that
 * message is shown as it is. The merged lens is STAGED, not served: "Re-validate staged" publishes it,
 * and its gate starts at none.
 */

import { useCallback, useEffect, useState } from 'react';
import { jlensApi } from '../../api/jlens';
import type { JLensFitPart } from '../../types/jlens';

interface MergePartsProps {
  modelId: string;
  /** The model's shape, for the cost estimate shown before a part is continued. */
  dims?: { d_model: number; n_layers: number; n_vocab: number } | null;
  /** Called after a merge, so the caller can re-read what is staged. */
  onMerged?: () => void;
}

/** Prompts a "Continue fitting" step adds (the plan's steps of 200). */
export const CONTINUE_STEP = 200;

export function MergeParts({ modelId, onMerged, dims }: MergePartsProps) {
  // Closed until asked for, so the strip makes no request for a model fitted in one pass.
  const [open, setOpen] = useState(false);
  const [loaded, setLoaded] = useState(false);
  const [parts, setParts] = useState<JLensFitPart[]>([]);
  const [chosen, setChosen] = useState<Set<string>>(new Set());
  const [replaceStaged, setReplaceStaged] = useState(false);
  // ENH-016 B5: stage the merge for a new derived lens slot (`<model>@merge-<date>`).
  const [asVariant, setAsVariant] = useState(false);
  // Off by default: a continuation across a fitter code change is refused unless the operator ticks this.
  const [ackFitterChange, setAckFitterChange] = useState(false);
  const [merging, setMerging] = useState(false);
  const [note, setNote] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  // ENH-016 B4: "Continue fitting" prices the step first, then queues it on a second click.
  const [pricing, setPricing] = useState<{ label: string; basis: string; seconds: number } | null>(null);

  const load = useCallback(async () => {
    if (!modelId) return;
    setError(null);
    try {
      const listed = await jlensApi.listFitParts(modelId);
      setParts(listed.parts);
      setChosen(new Set(listed.parts.map((p) => p.label)));
    } catch (err) {
      setParts([]);
      setError(err instanceof Error ? err.message : 'Could not list the parts.');
    } finally {
      setLoaded(true);
    }
  }, [modelId]);

  useEffect(() => {
    if (open) void load();
  }, [open, load]);

  if (!open) {
    return (
      <button
        type="button"
        onClick={() => setOpen(true)}
        title="Merge layer-group fit parts (fits kept with a part label) into one lens"
        className="mt-2 rounded-control border border-slate-300 px-2 py-1 text-xs text-slate-700 hover:bg-slate-100 dark:border-slate-600 dark:text-slate-300 dark:hover:bg-slate-700"
      >
        Layer-group parts…
      </button>
    );
  }

  const toggle = (label: string) =>
    setChosen((prev) => {
      const next = new Set(prev);
      if (next.has(label)) next.delete(label);
      else next.add(label);
      return next;
    });

  const price = async (p: JLensFitPart) => {
    setError(null);
    setNote(null);
    try {
      const est = await jlensApi.costEstimate({
        operation: 'artifact_construction',
        d_model: dims?.d_model ?? 0,
        n_layers: p.layers.length,
        n_positions: 128,
        n_prompts: CONTINUE_STEP,
        n_vocab: dims?.n_vocab,
        layers_to_target: p.layers.length ? Math.max(...p.layers) + 1 : undefined,
      });
      setAckFitterChange(false);
      setPricing({ label: p.label, basis: est.basis, seconds: est.order_of_magnitude_seconds });
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Could not estimate the cost.');
    }
  };

  const continueFit = async (label: string) => {
    setError(null);
    try {
      // THE PART'S OWN CONSTRUCTION: the server's default is `chunks`, so a part drawn as records must say so.
      const construction = parts.find((p) => p.label === label)?.corpus_construction;
      const accepted = await jlensApi.fit({
        model_id: modelId,
        resume_from_part: label,
        ...(ackFitterChange ? { acknowledge_fitter_change: true } : {}),
        ...(construction === 'records' ? { corpus_construction: 'records' as const } : {}),
        n_prompts: CONTINUE_STEP,
        max_prompts: CONTINUE_STEP,
      });
      setPricing(null);
      const fromLens = parts.find((p) => p.label === label)?.published_lens_id;
      setNote(
        `Continuing part ${label} with up to ${CONTINUE_STEP} new prompts (task ${accepted.task_id}).` +
          (fromLens
            ? ` The served lens ${fromLens} is unchanged: when it finishes, tick only ${label}, merge it "As a new lens", then Re-validate staged to publish it.`
            : '')
      );
    } catch (err) {
      setError(err instanceof Error ? err.message : 'The continuation was refused.');
    }
  };

  const merge = async () => {
    setMerging(true);
    setError(null);
    setNote(null);
    try {
      const labels = parts.map((p) => p.label).filter((l) => chosen.has(l));
      const answer = await jlensApi.mergeFitParts(modelId, labels, replaceStaged, asVariant);
      setNote(
        `Merged ${answer.parts.length} part${answer.parts.length === 1 ? '' : 's'} (${answer.layers.length} layers) into the staged lens ` +
          `${answer.lens_sha256.slice(0, 12)}…. Gate: none. Publish it with Re-validate staged` +
          (answer.lens_id && answer.lens_id.includes('@') ? ` (lens slot ${answer.lens_id})` : '') +
          `, then record its gate.`
      );
      onMerged?.();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'The merge was refused.');
    } finally {
      setMerging(false);
    }
  };

  return (
    <div className="mt-2 rounded-control border border-slate-200 p-2 dark:border-slate-700" data-testid="jlens-merge-parts">
      <p className="mb-1 text-xs font-medium text-slate-600 dark:text-slate-400">
        Layer-group parts ({parts.length})
      </p>
      {loaded && parts.length === 0 && !error && (
        <p className="text-[11px] text-slate-500">
          No parts are kept for this model. Fit each layer group with a part label first; a fit that publishes keeps its state here as pub-&lt;lens id&gt;.
        </p>
      )}
      <ul className="space-y-0.5">
        {parts.map((p) => (
          <li key={p.label} className="flex items-center gap-2 font-mono text-[10px] text-slate-600 dark:text-slate-400">
            <input
              type="checkbox"
              aria-label={`Include part ${p.label}`}
              checked={chosen.has(p.label)}
              onChange={() => toggle(p.label)}
            />
            <span className="w-24 shrink-0">{p.label}</span>
            <span>layers {p.layers.join(', ')}</span>
            <span className="text-slate-500">· {p.corpus ?? 'corpus unrecorded'} · {p.n_prompts ?? '?'} prompts</span>
            <span className="text-slate-500" title={p.lens_sha256}>· {p.lens_sha256.slice(0, 12)}…</span>
            {p.published_lens_id && (
              <span
                className="text-sky-700 dark:text-sky-400"
                data-testid={`jlens-part-published-${p.label}`}
                title="Kept by the fit that published this lens, so the lens can be fitted further. Continue it, then merge this one part as a new lens and re-validate it to publish."
              >
                · state of published lens {p.published_lens_id}
              </span>
            )}
            {p.spans_fitter_versions && (
              <span
                className="text-amber-600 dark:text-amber-400"
                data-testid={`jlens-part-spans-fitter-${p.label}`}
                title={(p.fitter_code_chain ?? [])
                  .map((e) => `${(e.fitter_code ?? 'unrecorded').slice(0, 12)}…: ${e.prompts} prompts`)
                  .join('\n')}
              >
                · spans {p.fitter_code_chain?.length ?? 2} fitter versions
              </span>
            )}
            {p.resumable && (
              <>
                <span className="text-slate-500">
                  · {p.prompts_total ?? '?'} so far · delta {p.last_delta == null ? '–' : p.last_delta.toExponential(2)}
                </span>
                {p.last_delta_kind === 'legacy_max_over_layers' && (
                  <span
                    className="text-amber-600 dark:text-amber-400"
                    data-testid={`jlens-part-legacy-delta-${p.label}`}
                    title="Fitted before 2026-12-16: this delta is the old max over layers, not the corrected mean over source layers. No corrected figure exists for this part until it is fitted further."
                  >
                    (legacy max-over-layers; no corrected figure)
                  </span>
                )}
                <button
                  type="button"
                  onClick={() => void price(p)}
                  title={`Fit this part further with ${CONTINUE_STEP} new prompts from its saved state; priced first`}
                  className="rounded-control border border-slate-300 px-1 text-[10px] hover:bg-slate-100 dark:border-slate-600 dark:hover:bg-slate-700"
                >
                  Continue fitting
                </button>
              </>
            )}
          </li>
        ))}
      </ul>
      <div className="mt-2 flex flex-wrap items-center gap-2">
        <label className="flex items-center gap-1 text-[11px] text-slate-600 dark:text-slate-400">
          <input type="checkbox" checked={replaceStaged} onChange={(e) => setReplaceStaged(e.target.checked)} />
          Replace a fit already staged
        </label>
        <label className="flex items-center gap-1 text-[11px] text-slate-600 dark:text-slate-400">
          <input
            type="checkbox"
            data-testid="jlens-merge-as-variant"
            checked={asVariant}
            onChange={(e) => setAsVariant(e.target.checked)}
          />
          As a new lens (merge-&lt;date&gt;)
        </label>
        <button
          type="button"
          onClick={() => void merge()}
          disabled={merging || chosen.size === 0 || (chosen.size === 1 && !asVariant)}
          title={chosen.size === 1 ? 'Stage the one chosen part as a new lens (needs "As a new lens"); the part stays resumable' : 'Merge the chosen parts on the CPU into one staged lens'}
          className="rounded-control border border-slate-300 px-2 py-1 text-xs text-slate-700 hover:bg-slate-100 disabled:opacity-50 dark:border-slate-600 dark:text-slate-300 dark:hover:bg-slate-700"
        >
          {merging ? 'Merging…' : 'Merge parts'}
        </button>
      </div>
      {pricing && (
        <div className="mt-1 text-[11px] text-slate-600 dark:text-slate-400" data-testid="jlens-continue-estimate">
          Continue {pricing.label}: about {Math.round(pricing.seconds / 60)} min ({pricing.basis}).{' '}
          <label
            className="mr-1 inline-flex items-center gap-1"
            title="Admit a part fitted by other fitter source code. Every other recipe field is still checked; the part records both fitter digests and the prompts each produced."
          >
            <input
              type="checkbox"
              data-testid="jlens-continue-ack-fitter"
              checked={ackFitterChange}
              onChange={(e) => setAckFitterChange(e.target.checked)}
            />
            Continue across a fitter code change (recorded)
          </label>
          <button
            type="button"
            onClick={() => void continueFit(pricing.label)}
            className="rounded-control border border-slate-300 px-1 text-[10px] hover:bg-slate-100 dark:border-slate-600 dark:hover:bg-slate-700"
          >
            Queue continuation
          </button>
        </div>
      )}
      {error && (
        <p className="mt-1 text-xs text-red-600 dark:text-red-400" role="alert">
          {error}
        </p>
      )}
      {note && (
        <p className="mt-1 text-xs text-emerald-700 dark:text-emerald-400" role="status">
          {note}
        </p>
      )}
    </div>
  );
}
