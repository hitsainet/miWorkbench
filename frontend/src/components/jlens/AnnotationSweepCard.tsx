/**
 * Sweep J-space annotations over one SAE (ENH-014 FR-3c.9, A 84; the twin of
 * `start_jlens_annotation_sweep`).
 *
 * MOUNTED IN THE J-LENS PANEL, not the extraction card, because the sweep reads the
 * SELECTED MODEL's unembedding: an SAE is offered here only when it records this model,
 * so the panel's model choice is the sweep's model. It fills the label-disagreement queue
 * (`GET /jlens/annotations`), which is J-space data, and its row shows in Running Work
 * above. CPU only: no forward pass and no graphics card.
 *
 * BOUNDED: at most 4,096 features from `offset` per sweep; a whole dictionary is several.
 * An annotation is rung 0.
 */

import { useEffect, useRef, useState } from 'react';
import { Loader2 } from 'lucide-react';
import { jlensApi } from '../../api/jlens';
import { getTaskStatus } from '../../api/models';
import { getSAEs } from '../../api/saes';
import { CancelTaskButton } from './CancelTaskButton';
import { JudgeAnnotations } from './JudgeAnnotations';
import { returnedWithoutBuilding } from './taskOutcome';
import { SAEStatus, type SAE } from '../../types/sae';

const POLL_MS = 5000;

export function AnnotationSweepCard({ modelId, lensId = '' }: { modelId: string; lensId?: string }) {
  const [open, setOpen] = useState(false);
  const [saes, setSaes] = useState<SAE[] | null>(null);
  const [saeId, setSaeId] = useState('');
  const [surface, setSurface] = useState<'decoder' | 'encoder'>('decoder');
  const [offset, setOffset] = useState(0);
  const [maxFeatures, setMaxFeatures] = useState(1024);
  const [topK, setTopK] = useState(8);
  const [taskId, setTaskId] = useState<string | null>(null);
  const [note, setNote] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const timer = useRef<ReturnType<typeof setTimeout> | null>(null);

  useEffect(() => () => {
    if (timer.current) clearTimeout(timer.current);
  }, []);

  useEffect(() => {
    setSaes(null);
    setSaeId('');
    if (!open || !modelId) return;
    let stale = false;
    getSAEs({ limit: 100, status: SAEStatus.READY })
      .then((page) => {
        if (stale) return;
        const mine = page.data.filter((s) => s.model_id === modelId && s.layer !== null);
        setSaes(mine);
        if (mine.length) setSaeId(mine[0].id);
      })
      .catch((err) => {
        if (!stale) setError(err instanceof Error ? err.message : 'Could not list the SAEs.');
      });
    return () => {
      stale = true;
    };
  }, [open, modelId]);

  const blocked = !modelId
    ? 'Select a model first.'
    : !saeId
      ? 'No ready SAE records this model and a layer.'
      : !(offset >= 0)
        ? 'The offset must be 0 or more.'
        : !(maxFeatures >= 1 && maxFeatures <= 4096)
          ? 'A sweep annotates 1 to 4,096 features; a whole dictionary is several sweeps.'
          : !(topK >= 1 && topK <= 64)
            ? 'Tokens per feature must be 1 to 64.'
            : taskId
              ? 'A sweep is already running.'
              : null;

  const follow = (id: string) => {
    timer.current = setTimeout(async () => {
      try {
        const status = await getTaskStatus(id);
        if (status.state === 'SUCCESS' || status.state === 'FAILURE' || status.state === 'REVOKED') {
          setTaskId(null);
          const stopped = status.state === 'SUCCESS' ? returnedWithoutBuilding(status.result) : null;
          if (status.state === 'SUCCESS' && !stopped) setNote('Sweep finished; the disagreement queue holds its annotations.');
          else setError(stopped ?? status.error ?? 'The sweep failed with no reported reason.');
          return;
        }
        follow(id);
      } catch (err) {
        setTaskId(null);
        setError(err instanceof Error ? err.message : 'Lost track of the sweep.');
      }
    }, POLL_MS);
  };

  const submit = async () => {
    if (blocked) return;
    setNote(null);
    setError(null);
    try {
      const accepted = await jlensApi.startAnnotationSweep({
        sae_id: saeId,
        surface,
        offset,
        max_features: maxFeatures,
        top_k: topK,
        ...(lensId ? { artifact_id: lensId } : {}),
      });
      setTaskId(accepted.task_id);
      // 055: the sweep names the J-lens it reads through; without a band report every class reads unknown.
      const through = accepted.lens_id ? ` through ${accepted.lens_id}` : '';
      const bands = accepted.has_bands === false ? ' This lens has no band report, so every workspace class will read unknown.' : '';
      setNote(`Sweeping${through} — queued as ${accepted.task_id.slice(0, 8)}…${bands}`);
      follow(accepted.task_id);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'The sweep was refused.');
    }
  };

  const fieldClass =
    'w-full rounded-control border border-slate-300 bg-white px-2 py-1.5 text-xs text-slate-900 dark:border-slate-600 dark:bg-slate-900 dark:text-slate-100';
  const labelClass = 'mb-1 block text-xs text-slate-600 dark:text-slate-400';

  return (
    <section
      className="rounded-card border border-slate-200 bg-white p-3 dark:border-slate-700 dark:bg-slate-800"
      data-testid="jlens-annotation-sweep"
    >
      <div className="flex flex-wrap items-center gap-2">
        <span className="text-xs font-medium text-slate-600 dark:text-slate-400">Annotation sweep</span>
        <span className="text-[10px] text-slate-500 dark:text-slate-500">
          rung 0 · an SAE&apos;s features through {lensId ? <code>{lensId}</code> : <>this model&apos;s default J-lens</>} · CPU only
        </span>
        <button
          type="button"
          onClick={() => setOpen((v) => !v)}
          disabled={!modelId}
          className="ml-auto rounded-control border border-slate-300 px-2 py-1 text-xs text-slate-700 hover:bg-slate-100 disabled:opacity-50 dark:border-slate-600 dark:text-slate-300 dark:hover:bg-slate-700"
        >
          {open ? 'Close' : 'Sweep annotations…'}
        </button>
      </div>
      {open && (
        <div className="mt-3 space-y-2">
          <div className="grid grid-cols-1 gap-2 sm:grid-cols-5">
            <div className="sm:col-span-2">
              <label htmlFor="jlens-sweep-sae" className={labelClass}>SAE</label>
              <select
                id="jlens-sweep-sae"
                value={saeId}
                onChange={(e) => setSaeId(e.target.value)}
                className={fieldClass}
              >
                {saes === null && <option value="">Loading…</option>}
                {saes?.length === 0 && <option value="">No ready SAE for this model</option>}
                {saes?.map((s) => (
                  <option key={s.id} value={s.id}>
                    {s.name} · L{s.layer}
                    {s.n_features ? ` · ${s.n_features.toLocaleString()} features` : ''}
                  </option>
                ))}
              </select>
            </div>
            <div>
              <label htmlFor="jlens-sweep-surface" className={labelClass}>Surface</label>
              <select
                id="jlens-sweep-surface"
                value={surface}
                onChange={(e) => setSurface(e.target.value as 'decoder' | 'encoder')}
                className={fieldClass}
              >
                <option value="decoder">Decoder (what it writes)</option>
                <option value="encoder">Encoder (what it reads)</option>
              </select>
            </div>
            <div>
              <label htmlFor="jlens-sweep-offset" className={labelClass}>From feature</label>
              <input
                id="jlens-sweep-offset"
                type="number"
                min={0}
                value={offset}
                onChange={(e) => setOffset(Number.parseInt(e.target.value, 10))}
                className={fieldClass}
              />
            </div>
            <div>
              <label htmlFor="jlens-sweep-max" className={labelClass}>Features (max 4,096)</label>
              <input
                id="jlens-sweep-max"
                type="number"
                min={1}
                max={4096}
                value={maxFeatures}
                onChange={(e) => setMaxFeatures(Number.parseInt(e.target.value, 10))}
                className={fieldClass}
              />
            </div>
          </div>
          <div className="w-40">
            <label htmlFor="jlens-sweep-topk" className={labelClass}>Tokens per feature</label>
            <input
              id="jlens-sweep-topk"
              type="number"
              min={1}
              max={64}
              value={topK}
              onChange={(e) => setTopK(Number.parseInt(e.target.value, 10))}
              className={fieldClass}
            />
          </div>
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
                  <Loader2 className="h-3 w-3 animate-spin" /> Sweeping…
                </span>
              ) : (
                'Sweep annotations'
              )}
            </button>
            <CancelTaskButton taskId={taskId} what="sweep" />
          </div>
          {blocked && !taskId && saes !== null && (
            <p className="text-[11px] text-amber-700 dark:text-amber-400">{blocked}</p>
          )}
          {note && <p className="text-[11px] text-slate-600 dark:text-slate-300" role="status">{note}</p>}
          {error && (
            <p className="text-[11px] text-red-600 dark:text-red-400" role="alert">{error}</p>
          )}
          <JudgeAnnotations saeId={saeId} />
        </div>
      )}
    </section>
  );
}
