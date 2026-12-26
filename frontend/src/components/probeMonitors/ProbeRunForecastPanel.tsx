/**
 * "Forecast" before Submit on the probe run form (ENH-014 PW3c FR-3c.13, sweep B 70). It sends the run's own body to
 * `POST /runs/forecast` (CPU only: no GPU, no row, no task) and shows whether the run fits in host memory, how long
 * it should take (the approval card's `TimeForecast`, the same words an agent-filed request shows) and the refusal
 * Submit would get for the rule choice. A forecast that could not be made says so and never reads as fitting.
 */
import { useState } from 'react';

import { probeMonitorsApi, type ProbeRunForecast, type SubmitProbeRunBody } from '../../api/probeMonitors';
import { TimeForecast } from '../approvals/ApprovalCard';

const gib = (value: number | null | undefined) => (value == null ? '?' : `${value.toFixed(1)} GiB`);

function memoryLine(f: ProbeRunForecast): string {
  if (!f.checked) return `Memory: not checked — ${f.reason ?? 'the forecast could not be made'}`;
  const figures = `needs ${gib(f.needed_gib)} of ${gib(f.usable_gib)} usable`;
  return f.fits ? `Memory: fits (${figures})` : `Memory: does NOT fit (${figures})`;
}

export function ProbeRunForecastPanel({ disabled, body }: { disabled: boolean; body: () => SubmitProbeRunBody }) {
  const [busy, setBusy] = useState(false);
  const [forecast, setForecast] = useState<ProbeRunForecast | null>(null);
  const [error, setError] = useState<string | null>(null);
  const refusal = forecast?.rule_recommendation?.refusal ?? null;

  return (
    <div className="space-y-1 rounded-control border border-slate-700 p-2" data-testid="probe-run-forecast">
      <button
        type="button"
        disabled={disabled || busy}
        className="rounded-control border border-sky-700 px-2 py-1 text-xs text-sky-200 disabled:cursor-not-allowed disabled:border-slate-700 disabled:text-slate-500"
        onClick={async () => {
          setBusy(true);
          setError(null);
          setForecast(null);
          try {
            setForecast(await probeMonitorsApi.forecastRun(body()));
          } catch (e) {
            setError(e instanceof Error ? e.message : String(e));
          } finally {
            setBusy(false);
          }
        }}
      >
        {busy ? 'Forecasting…' : 'Forecast'}
      </button>
      <span className="ml-2 text-[11px] text-slate-500">Memory, time and the rule check, on the CPU; nothing is queued.</span>
      {forecast ? (
        <div className="space-y-0.5" data-testid="probe-run-forecast-result">
          <p className={`text-xs ${forecast.checked && forecast.fits ? 'text-slate-200' : 'text-amber-300'}`} data-testid="probe-run-forecast-memory">
            {memoryLine(forecast)}
          </p>
          {forecast.time_forecast ? (
            <TimeForecast forecast={forecast.time_forecast} />
          ) : (
            <p className="text-xs text-slate-400">Time forecast: none came back.</p>
          )}
          {refusal ? (
            <p className="text-xs text-amber-300">Submit would be refused: {refusal.message ?? refusal.code}</p>
          ) : null}
        </div>
      ) : null}
      {error ? <p role="alert" className="text-xs text-red-400">{error}</p> : null}
    </div>
  );
}
