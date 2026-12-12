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
  /** Called after a merge, so the caller can re-read what is staged. */
  onMerged?: () => void;
}

export function MergeParts({ modelId, onMerged }: MergePartsProps) {
  // Closed until asked for, so the strip makes no request for a model fitted in one pass.
  const [open, setOpen] = useState(false);
  const [loaded, setLoaded] = useState(false);
  const [parts, setParts] = useState<JLensFitPart[]>([]);
  const [chosen, setChosen] = useState<Set<string>>(new Set());
  const [replaceStaged, setReplaceStaged] = useState(false);
  const [merging, setMerging] = useState(false);
  const [note, setNote] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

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

  const merge = async () => {
    setMerging(true);
    setError(null);
    setNote(null);
    try {
      const labels = parts.map((p) => p.label).filter((l) => chosen.has(l));
      const answer = await jlensApi.mergeFitParts(modelId, labels, replaceStaged);
      setNote(
        `Merged ${answer.parts.length} parts (${answer.layers.length} layers) into the staged lens ` +
          `${answer.lens_sha256.slice(0, 12)}…. Gate: none. Publish it with Re-validate staged, then record its gate.`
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
          No parts are kept for this model. Fit each layer group with a part label first.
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
          </li>
        ))}
      </ul>
      <div className="mt-2 flex flex-wrap items-center gap-2">
        <label className="flex items-center gap-1 text-[11px] text-slate-600 dark:text-slate-400">
          <input type="checkbox" checked={replaceStaged} onChange={(e) => setReplaceStaged(e.target.checked)} />
          Replace a fit already staged
        </label>
        <button
          type="button"
          onClick={() => void merge()}
          disabled={merging || chosen.size < 2}
          title="Merge the chosen parts on the CPU into one staged lens"
          className="rounded-control border border-slate-300 px-2 py-1 text-xs text-slate-700 hover:bg-slate-100 disabled:opacity-50 dark:border-slate-600 dark:text-slate-300 dark:hover:bg-slate-700"
        >
          {merging ? 'Merging…' : 'Merge parts'}
        </button>
      </div>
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
