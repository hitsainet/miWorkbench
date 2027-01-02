/**
 * J-Lens WSP export (056 task 5.1): the UI twin of `build_jlens_wsp_bundle`, `capture_jlens_wsp_heldout`,
 * `fit_jlens_wsp_baseline` and `list_jlens_wsp_bundles`.
 *
 * Cuts the lens's layers (a `jlens_layers` bundle) or a saved watchlist version (`jlens_watchlist`) into miForge's
 * weight-space programming bundle, then captures its held-out sets so miForge's candidates can be scored. Both are GPU
 * jobs that load the lens's model on a card; the bundle list shows each bundle's state. A watchlist bundle names the
 * version's calibration rows (its thresholds are re-cut on them in miForge's units); a lens-layers bundle offers its
 * refit baseline (a fresh fit of its layers, written beside the bundle) once ready.
 */

import { useCallback, useEffect, useState } from 'react';
import { jlensApi, type JLensWspBundleSummary } from '../../api/jlens';
import { AUTO_GPU, GpuRequest, GpuSelect } from '../common/GpuSelect';

type WspApi = Pick<typeof jlensApi, 'buildWspBundle' | 'captureWspHeldout' | 'fitWspBaseline' | 'listWspBundles'>;

interface WspExportCardProps {
  slug: string;
  api?: WspApi;
}

export function parseLayers(text: string): number[] {
  return Array.from(new Set(text.split(/[\s,]+/).filter(Boolean).map((t) => Number(t))))
    .filter((n) => Number.isInteger(n) && n >= 0)
    .sort((a, b) => a - b);
}

/** Held-out set names from the field (comma or space separated); empty means the server's default. */
export function parseHeldoutSets(text: string): string[] {
  return Array.from(new Set(text.split(/[\s,]+/).filter(Boolean)));
}

/** A calibration source from the field: a JSON source object as given, else a miDataworks version id. */
export function parseCalibrationSource(text: string): Record<string, unknown> | null {
  const t = text.trim();
  if (!t) return null;
  if (t.startsWith('{')) return JSON.parse(t) as Record<string, unknown>;
  return { kind: 'midataworks', version_id: t };
}

export function WspExportCard({ slug, api = jlensApi }: WspExportCardProps) {
  const [open, setOpen] = useState(false);
  const [layersText, setLayersText] = useState('');
  const [watchlist, setWatchlist] = useState('');
  const [calibration, setCalibration] = useState('');
  const [heldout, setHeldout] = useState('');
  const [gpu, setGpu] = useState<GpuRequest>(AUTO_GPU);
  const [bundles, setBundles] = useState<JLensWspBundleSummary[]>([]);
  const [note, setNote] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const refresh = useCallback(async () => {
    try {
      setBundles((await api.listWspBundles(slug)).bundles);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    }
  }, [api, slug]);

  useEffect(() => {
    if (open) void refresh();
  }, [open, refresh]);

  const layers = parseLayers(layersText);

  const build = async () => {
    setError(null);
    setNote(null);
    try {
      const source = watchlist.trim() ? parseCalibrationSource(calibration) : null;
      const heldoutSets = parseHeldoutSets(heldout);
      const queued = await api.buildWspBundle(
        slug, layers, gpu, watchlist.trim() || null, source, heldoutSets.length ? heldoutSets : null,
      );
      setNote(`Building ${queued.bundle_kind} bundle ${queued.bundle_id} (task ${queued.task_id}).`);
      await refresh();
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    }
  };

  const capture = async (bundleId: string) => {
    setError(null);
    setNote(null);
    try {
      const queued = await api.captureWspHeldout(bundleId, gpu);
      setNote(`Capturing the held-out sets of ${queued.bundle_id} (task ${queued.task_id}).`);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    }
  };

  const fitBaseline = async (bundleId: string) => {
    setError(null);
    setNote(null);
    try {
      const queued = await api.fitWspBaseline(bundleId, gpu);
      setNote(`Fitting the refit baseline of ${queued.bundle_id} on ${queued.n_prompts} prompts (task ${queued.task_id}).`);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    }
  };

  return (
    <div className="space-y-1 text-xs" data-testid="jlens-wsp-export">
      <button
        type="button"
        className="rounded-control border border-slate-300 px-2 py-0.5 dark:border-slate-600"
        data-testid="jlens-wsp-export-open"
        onClick={() => setOpen((v) => !v)}
      >
        Export for miForge WSP
      </button>
      {open && (
        <div className="space-y-1">
          <div className="flex flex-wrap items-center gap-1.5">
            <input
              aria-label="Layers to bundle"
              data-testid="jlens-wsp-export-layers"
              className="w-40 rounded-control border px-1 py-0.5"
              placeholder="layers, e.g. 12, 13"
              value={layersText}
              onChange={(e) => setLayersText(e.target.value)}
            />
            <input
              aria-label="Watchlist version (optional)"
              data-testid="jlens-wsp-export-watchlist"
              className="w-40 rounded-control border px-1 py-0.5"
              placeholder="watchlist version (optional)"
              value={watchlist}
              onChange={(e) => setWatchlist(e.target.value)}
            />
            {watchlist.trim() && (
              <input
                aria-label="Calibration rows (miDataworks version id, or a source as JSON)"
                data-testid="jlens-wsp-export-calibration"
                className="w-56 rounded-control border px-1 py-0.5"
                placeholder="calibration rows: miDataworks version id or JSON source"
                value={calibration}
                onChange={(e) => setCalibration(e.target.value)}
              />
            )}
            <input
              aria-label="Held-out sets (optional; default multihop, multilingual, poetry_heldout)"
              data-testid="jlens-wsp-export-heldout"
              className="w-56 rounded-control border px-1 py-0.5"
              placeholder="held-out sets (default: multihop, multilingual, poetry_heldout)"
              value={heldout}
              onChange={(e) => setHeldout(e.target.value)}
            />
            <GpuSelect id="jlens-wsp-export-gpu" value={gpu} onChange={setGpu} allowSplit />
            <button
              type="button"
              data-testid="jlens-wsp-export-build"
              disabled={!slug || layers.length === 0 || (!!watchlist.trim() && !calibration.trim())}
              className="rounded-control bg-slate-700 px-2 py-0.5 text-white disabled:opacity-40"
              onClick={() => void build()}
            >
              Build bundle
            </button>
          </div>
          <ul data-testid="jlens-wsp-export-bundles" className="space-y-0.5 font-mono text-[10px]">
            {bundles.map((b) => (
              <li key={b.bundle_id} className="flex items-center gap-2">
                <span>{b.bundle_id}</span>
                <span>{b.bundle_kind}</span>
                <span>{b.status}</span>
                <span>layers {(b.layers ?? []).join(',') || '—'}</span>
                {b.heldout_sets && <span>holds out {b.heldout_sets.join(',')}</span>}
                <span>held-out {b.heldout_capture ?? 'not captured'}</span>
                {b.status === 'ready' && b.heldout_capture !== 'ready' && (
                  <button
                    type="button"
                    data-testid={`jlens-wsp-capture-${b.bundle_id}`}
                    className="rounded-control border px-1"
                    onClick={() => void capture(b.bundle_id)}
                  >
                    Capture held-out
                  </button>
                )}
                {b.bundle_kind === 'jlens_layers' && <span>refit {b.refit_baseline ?? 'not fitted'}</span>}
                {b.bundle_kind === 'jlens_layers' && b.status === 'ready' && b.refit_baseline !== 'ready' && (
                  <button
                    type="button"
                    data-testid={`jlens-wsp-refit-${b.bundle_id}`}
                    className="rounded-control border px-1"
                    onClick={() => void fitBaseline(b.bundle_id)}
                  >
                    Fit refit baseline
                  </button>
                )}
              </li>
            ))}
          </ul>
          {note && <p role="status">{note}</p>}
          {error && (
            <p role="alert" className="text-red-600">
              {error}
            </p>
          )}
        </div>
      )}
    </div>
  );
}
