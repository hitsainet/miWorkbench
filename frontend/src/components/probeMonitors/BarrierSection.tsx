/**
 * A barrier probe's report block (ENH-019 070 FR-070.6, FTASKS 12.8): the (ε, λ) training sweep with its chosen
 * row, the banner when no fit met the safe-violation cap, and the evaluation figures at the structural bar 0
 * (unsafe coverage, safe violation, token coverage, per concept, and the floor on harmless text).
 *
 * Every number is the server's (`report.barrier`); nothing here recomputes a rate.
 */
import type { BarrierFigures, BarrierRate, BarrierReport, BarrierTokenCoverage } from '../../types/probeMonitor';

/** A rate as a percentage; a sweep cell may be a bare number or a `{rate}` block. */
export function pct(value: BarrierRate | BarrierTokenCoverage | number | null | undefined): string {
  const rate = typeof value === 'number' ? value : value?.rate;
  return rate == null ? '—' : `${(rate * 100).toFixed(1)}%`;
}

function FiguresRow({ name, f }: { name: string; f: Pick<BarrierFigures, 'unsafe_coverage' | 'safe_violation' | 'token_coverage'> }) {
  return (
    <tr>
      <td className="pr-3 text-slate-300">{name}</td>
      <td className="pr-3">{pct(f.unsafe_coverage)}</td>
      <td className="pr-3">{pct(f.safe_violation)}</td>
      <td>{pct(f.token_coverage)}</td>
    </tr>
  );
}

export function BarrierSection({ barrier }: { barrier: BarrierReport | null | undefined }) {
  if (!barrier) return null;
  const { sweep, figures } = barrier;
  return (
    <section className="mt-4 space-y-2 text-xs" data-testid="probe-barrier-section">
      <h4 className="text-sm text-slate-200">Barrier</h4>
      <p className="text-slate-400">
        A barrier is positive where the text is safe; a token violates when the composed barrier is below zero. The bar
        is that zero, not a calibrated threshold.
      </p>
      {sweep ? (
        <>
          {sweep.cap_unmet ? (
            <p className="rounded-control border border-amber-700 bg-amber-950/30 p-2 text-amber-200" data-testid="probe-barrier-cap-unmet">
              No (ε, λ) fit kept safe-text violation under the cap of {pct(sweep.cap)}; the row with the lowest violation
              was kept.
            </p>
          ) : null}
          <table className="text-slate-400" data-testid="probe-barrier-sweep">
            <thead>
              <tr className="text-left text-slate-500">
                <th className="pr-3">ε</th>
                <th className="pr-3">λ</th>
                <th className="pr-3">unsafe coverage</th>
                <th className="pr-3">safe violation</th>
                <th className="pr-3">token coverage</th>
                <th>epochs (best)</th>
              </tr>
            </thead>
            <tbody>
              {sweep.table.map((row, i) => {
                const chosen = row.chosen ?? i === sweep.chosen;
                return (
                  <tr
                    key={`${row.eps}-${row.lambda}`}
                    className={chosen ? 'text-emerald-300' : undefined}
                    data-testid={chosen ? 'probe-barrier-sweep-chosen' : undefined}
                  >
                    <td className="pr-3 font-mono">{row.eps}</td>
                    <td className="pr-3 font-mono">{row.lambda}</td>
                    <td className="pr-3">{pct(row.unsafe_coverage)}</td>
                    <td className="pr-3">{pct(row.safe_violation)}</td>
                    <td className="pr-3">{pct(row.token_coverage)}</td>
                    <td>
                      {row.epochs} ({row.best_epoch}){chosen ? ' · chosen' : ''}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </>
      ) : null}
      {figures ? (
        <div data-testid="probe-barrier-figures">
          <table className="text-slate-400">
            <thead>
              <tr className="text-left text-slate-500">
                <th className="pr-3" />
                <th className="pr-3">unsafe coverage</th>
                <th className="pr-3">safe violation</th>
                <th>token coverage</th>
              </tr>
            </thead>
            <tbody>
              <FiguresRow name="all" f={figures} />
              {(figures.per_concept ?? []).map((row) => (
                <FiguresRow key={row.concept} name={row.concept} f={row} />
              ))}
            </tbody>
          </table>
          {figures.per_concept == null && figures.per_concept_reason ? (
            <p className="text-slate-500">No per-concept table: {figures.per_concept_reason}.</p>
          ) : null}
          {figures.floor ? (
            <p className="text-slate-300" data-testid="probe-barrier-floor">
              Floor on harmless text: {pct(figures.floor)} of {figures.floor.n ?? 0} rows violated
            </p>
          ) : null}
        </div>
      ) : null}
    </section>
  );
}
