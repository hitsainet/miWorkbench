/**
 * Measured J-lens fits (ENH-016 053 FR-1): the UI twin of `list_jlens_fit_measurements`.
 *
 * Every fit that finishes, and every measure-only fit, records its wall time, seconds per prompt, card peak and host
 * peak. Each row shows those MEASURED figures beside what the capacity plan QUOTED, so the cost model can be checked
 * against the hardware it ran on. Nothing measured reads "—", never zero.
 */

import { useCallback, useEffect, useState } from 'react';
import { jlensApi, type JLensFitMeasurement } from '../../api/jlens';

type MeasurementsApi = Pick<typeof jlensApi, 'listFitMeasurements'>;

interface FitMeasurementsProps {
  modelId: string;
  api?: MeasurementsApi;
}

const GIB = 1024 ** 3;

export function fmtBytes(v?: number | null): string {
  return typeof v === 'number' ? `${(v / GIB).toFixed(2)} GiB` : '—';
}

export function fmtSeconds(v?: number | null): string {
  if (typeof v !== 'number') return '—';
  if (v < 120) return `${v.toFixed(1)} s`;
  if (v < 7200) return `${(v / 60).toFixed(1)} min`;
  return `${(v / 3600).toFixed(2)} h`;
}

function layerSpan(layers: number[]): string {
  if (!layers.length) return '—';
  return layers.length === 1 ? `${layers[0]}` : `${layers[0]}–${layers[layers.length - 1]} (${layers.length})`;
}

export function FitMeasurements({ modelId, api = jlensApi }: FitMeasurementsProps) {
  const [rows, setRows] = useState<JLensFitMeasurement[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [open, setOpen] = useState(false);

  const load = useCallback(async () => {
    if (!modelId) return;
    setError(null);
    try {
      setRows((await api.listFitMeasurements({ model_id: modelId, limit: 50 })).measurements);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Could not read the fit measurements.');
    }
  }, [modelId, api]);

  useEffect(() => {
    setRows(null);
    if (open) void load();
  }, [open, load]);

  return (
    <section
      className="rounded-card border border-slate-200 bg-white p-3 dark:border-slate-700 dark:bg-slate-800"
      data-testid="jlens-fit-measurements"
    >
      <div className="flex flex-wrap items-center gap-2">
        <span className="text-xs font-medium text-slate-600 dark:text-slate-400">Fit measurements</span>
        <span className="text-[10px] text-slate-500">measured time and peaks beside the plan&apos;s quote</span>
        <button
          type="button"
          onClick={() => setOpen((v) => !v)}
          disabled={!modelId}
          data-testid="jlens-fit-measurements-open"
          className="ml-auto rounded-control border border-slate-300 px-2 py-1 text-xs text-slate-700 hover:bg-slate-100 disabled:opacity-50 dark:border-slate-600 dark:text-slate-300 dark:hover:bg-slate-700"
        >
          {open ? 'Close' : 'Show…'}
        </button>
      </div>
      {open && (
        <div className="mt-2">
          {error && <p className="text-[11px] text-red-600 dark:text-red-400" role="alert">{error}</p>}
          {rows && rows.length === 0 && (
            <p className="text-[11px] text-slate-500" data-testid="jlens-fit-measurements-none">
              No fit of this model has been measured yet. A fit with &quot;Measure only&quot; records one without
              publishing anything.
            </p>
          )}
          {rows && rows.length > 0 && (
            <table className="w-full text-[11px] text-slate-700 dark:text-slate-300">
              <thead>
                <tr className="text-slate-500">
                  <th className="pr-2 text-left font-normal">kind</th>
                  <th className="pr-2 text-left font-normal">layers</th>
                  <th className="pr-2 text-right font-normal">prompts</th>
                  <th className="pr-2 text-right font-normal">time (quoted)</th>
                  <th className="pr-2 text-right font-normal">card peak (quoted)</th>
                  <th className="pr-2 text-right font-normal">host peak (quoted)</th>
                  <th className="text-left font-normal">card</th>
                </tr>
              </thead>
              <tbody>
                {rows.map((r) => (
                  <tr key={r.id} data-testid={`jlens-fit-measurement-${r.id}`}>
                    <td className="pr-2">{r.kind === 'measure_only' ? 'measure only' : 'fit'}</td>
                    <td className="pr-2 font-mono">{layerSpan(r.layers)}</td>
                    <td className="pr-2 text-right">{r.n_prompts}</td>
                    <td className="pr-2 text-right">
                      {fmtSeconds(r.seconds_total)} ({fmtSeconds(r.quoted?.seconds)})
                    </td>
                    <td className="pr-2 text-right">
                      {fmtBytes(r.card_peak_reserved_bytes ?? r.card_peak_allocated_bytes)} ({fmtBytes(r.quoted?.card_peak_bytes)})
                    </td>
                    <td className="pr-2 text-right">
                      {fmtBytes(r.host_peak_rss_bytes)} ({fmtBytes(r.quoted?.host_peak_bytes)})
                    </td>
                    <td className="truncate" title={r.gpu_uuid ?? undefined}>{r.gpu_name ?? '—'}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
        </div>
      )}
    </section>
  );
}
