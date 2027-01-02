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

const mib = (bytes: number) => `${(bytes / 2 ** 20).toFixed(1)} MiB`;

/** 070: a barrier run's concept census (sets K), its sweep work, and the head size against the ceiling. */
function BarrierForecastLines({ forecast }: { forecast: ProbeRunForecast }) {
  const concepts = forecast.barrier_concepts;
  const barrier = forecast.barrier;
  const ceiling = forecast.head_ceiling;
  if (!concepts && !barrier) return null;
  return (
    <div className="space-y-0.5 text-xs text-slate-300" data-testid="probe-run-forecast-barrier">
      {concepts ? (
        <p data-testid="probe-run-forecast-barrier-concepts">
          Concept column <span className="font-mono">{concepts.concept_column}</span>: K = {concepts.census.length} (
          {concepts.census.map((c) => `${c.concept}: ${c.unsafe_rows} unsafe of ${c.rows}`).join('; ')})
        </p>
      ) : null}
      {barrier ? (
        <p>
          {barrier.k} barriers, {barrier.parameter_count.toLocaleString('en-US')} learned parameters; up to{' '}
          {barrier.passes.toLocaleString('en-US')} passes over the (ε, λ) grid, {barrier.batch_tokens} tokens a batch.
        </p>
      ) : null}
      {ceiling ? (
        <p
          className={ceiling.definition_bytes_estimate > ceiling.ceiling ? 'text-amber-300' : undefined}
          data-testid="probe-run-forecast-head-ceiling"
        >
          Head size: {mib(ceiling.definition_bytes_estimate)} of a {mib(ceiling.ceiling)} ceiling ({ceiling.basis})
          {ceiling.definition_bytes_estimate > ceiling.ceiling ? ': too large, Submit would be refused' : ''}
        </p>
      ) : barrier ? (
        <p data-testid="probe-run-forecast-head-ceiling">Head size: {mib(barrier.definition_bytes_estimate)} (no ceiling came back)</p>
      ) : null}
    </div>
  );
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
          <BarrierForecastLines forecast={forecast} />
          {refusal ? (
            <p className="text-xs text-amber-300">Submit would be refused: {refusal.message ?? refusal.code}</p>
          ) : null}
        </div>
      ) : null}
      {error ? <p role="alert" className="text-xs text-red-400">{error}</p> : null}
    </div>
  );
}
