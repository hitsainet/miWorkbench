/**
 * Compare two lenses of the selected model, layer by layer (Part C gap 5, the twin of `compare_jlens_lenses`):
 * cosine of the flattened J matrices, ||J_a - J_b|| / ||J_b||, and the top-k singular-subspace overlap.
 * CPU only: it reads two lens files and loads no model. Descriptive, not a verdict.
 */

import { useEffect, useRef, useState } from 'react';
import { Loader2 } from 'lucide-react';
import { jlensApi } from '../../api/jlens';
import type { JLensLensComparisonResult } from '../../types/jlens';

const POLL_MS = 3000;

const fmt = (v: number | null | undefined) => (typeof v === 'number' ? v.toFixed(4) : '—');

export function LensCompareCard({ modelId, lensIds }: { modelId: string; lensIds: string[] }) {
  const [open, setOpen] = useState(false);
  const [lensA, setLensA] = useState('');
  const [lensB, setLensB] = useState('');
  const [topK, setTopK] = useState(16);
  const [taskId, setTaskId] = useState<string | null>(null);
  const [answer, setAnswer] = useState<JLensLensComparisonResult | null>(null);
  const [error, setError] = useState<string | null>(null);
  const timer = useRef<ReturnType<typeof setTimeout> | null>(null);
  const key = lensIds.join('|');

  useEffect(() => () => {
    if (timer.current) clearTimeout(timer.current);
  }, []);

  useEffect(() => {
    setLensA(lensIds[0] ?? '');
    setLensB(lensIds[1] ?? '');
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key, modelId]);

  const follow = (id: string) => {
    timer.current = setTimeout(async () => {
      try {
        const polled = await jlensApi.lensComparison(id);
        setAnswer(polled);
        if (polled.status === 'SUCCESS' || polled.status === 'FAILURE') {
          setTaskId(null);
          if (polled.error) setError(polled.error);
          return;
        }
        follow(id);
      } catch (err) {
        setTaskId(null);
        setError(err instanceof Error ? err.message : 'Could not read the comparison.');
      }
    }, POLL_MS);
  };

  const blocked = !modelId
    ? 'Select a model first.'
    : lensIds.length < 2
      ? 'This model has one lens; acquire or fit another to compare.'
      : !lensA || !lensB || lensA === lensB
        ? 'Pick two different lenses.'
        : !(topK >= 1 && topK <= 256)
          ? 'k must be 1 to 256.'
          : taskId
            ? 'A comparison is running.'
            : null;

  const start = async () => {
    setError(null);
    setAnswer(null);
    try {
      const accepted = await jlensApi.compareLenses({ model_id: modelId, lens_a: lensA, lens_b: lensB, top_k: topK });
      setTaskId(accepted.task_id);
      follow(accepted.task_id);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Could not start the comparison.');
    }
  };

  const result = answer?.result;
  return (
    <div className="rounded-card border border-slate-700 bg-slate-900/50 p-4" data-testid="jlens-lens-compare">
      <h3 className="mb-2 text-sm font-semibold text-slate-200">Compare two lenses</h3>
      {!open ? (
        <button type="button" onClick={() => setOpen(true)}
                className="rounded-control bg-slate-700 px-3 py-1 text-xs text-white">
          Open lens comparison
        </button>
      ) : (
        <>
      <p className="mb-3 text-xs text-slate-400">
        Per layer both lenses cover: cosine, relative Frobenius norm of the difference (lens B the reference) and
        top-k subspace overlap. CPU only.
      </p>
      <div className="mb-2 grid grid-cols-2 gap-2 text-xs">
        <label className="flex flex-col gap-1 text-slate-300">
          Lens A
          <select aria-label="Lens A" value={lensA} onChange={(e) => setLensA(e.target.value)}
                  className="rounded-control bg-slate-800 p-1">
            {lensIds.map((id) => <option key={id} value={id}>{id}</option>)}
          </select>
        </label>
        <label className="flex flex-col gap-1 text-slate-300">
          Lens B (reference)
          <select aria-label="Lens B" value={lensB} onChange={(e) => setLensB(e.target.value)}
                  className="rounded-control bg-slate-800 p-1">
            {lensIds.map((id) => <option key={id} value={id}>{id}</option>)}
          </select>
        </label>
        <label className="flex flex-col gap-1 text-slate-300">
          Subspace k
          <input aria-label="Subspace k" type="number" value={topK} min={1} max={256}
                 onChange={(e) => setTopK(Number(e.target.value))} className="rounded-control bg-slate-800 p-1" />
        </label>
      </div>
      <button type="button" onClick={start} disabled={Boolean(blocked)}
              className="rounded-control bg-emerald-700 px-3 py-1 text-xs text-white disabled:opacity-50">
        {taskId ? <Loader2 className="inline h-3 w-3 animate-spin" /> : null} Compare lenses
      </button>
      {blocked && !taskId && <p className="mt-1 text-xs text-slate-500">{blocked}</p>}
      {taskId && answer?.progress_detail && (
        <p className="mt-1 text-xs text-slate-400">{JSON.stringify(answer.progress_detail)}</p>
      )}
      {error && <p className="mt-2 text-xs text-red-400" role="alert">{error}</p>}
      {result && (
        <div className="mt-3 text-xs text-slate-300" data-testid="jlens-lens-compare-result">
          <p className="mb-1">
            Mean cosine {fmt(result.mean.cosine)} · relative Frobenius {fmt(result.mean.relative_frobenius)} ·
            subspace overlap {fmt(result.mean.subspace_overlap)} (k={result.top_k})
          </p>
          {(result.only_in_a.length > 0 || result.only_in_b.length > 0) && (
            <p className="mb-1 text-slate-400">
              Only in A: {result.only_in_a.join(', ') || 'none'} · only in B: {result.only_in_b.join(', ') || 'none'}
            </p>
          )}
          <table className="w-full text-left">
            <thead>
              <tr className="text-slate-400">
                <th>Layer</th><th>Cosine</th><th>Rel. Frobenius</th><th>Norm ratio</th><th>Subspace overlap</th>
              </tr>
            </thead>
            <tbody>
              {result.layers.map((row) => (
                <tr key={row.layer}>
                  <td>{row.layer}</td>
                  <td>{fmt(row.cosine)}</td>
                  <td>{fmt(row.relative_frobenius)}</td>
                  <td>{fmt(row.norm_ratio)}</td>
                  <td>{fmt(row.subspace_overlap)}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <p className="mt-1 text-slate-500">{result.note}</p>
        </div>
      )}
        </>
      )}
    </div>
  );
}
