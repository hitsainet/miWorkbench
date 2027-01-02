/**
 * A watchlist calibration's figures (054 FR-4): per concept the target and realised false-positive rates and the
 * held-out AUROC; check 4 once per real-traffic split (never pooled), or "not measured"; the set's warnings.
 */
import type { JLensWatchlistCalibration } from '../../types/jlens';
import { HelpLink } from '../help/HelpLink';

const SPLITS: Array<[string, string]> = [
  ['real_usage_session', 'Real traffic (sessions)'],
  ['real_usage_synthetic', 'Real-usage synthetic'],
];

const pct = (v: number | null | undefined) => (v === null || v === undefined ? '—' : `${(v * 100).toFixed(1)}%`);
const num = (v: number | null | undefined) => (v === null || v === undefined ? '—' : v.toFixed(3));

export function CalibrationResult({ calibration }: { calibration: JLensWatchlistCalibration }) {
  if (calibration.status !== 'completed') {
    return (
      <p className="text-[11px] text-slate-600 dark:text-slate-400" data-testid="calibration-status">
        Calibration {calibration.status}
        {calibration.error ? `: ${calibration.error}` : ''}
      </p>
    );
  }
  return (
    <div className="space-y-2 text-[11px]" data-testid="calibration-result">
      <div className="flex items-center gap-1 text-slate-600 dark:text-slate-400">
        Scope {calibration.scope}, {calibration.window_aggregation} over positions, target FPR {pct(calibration.target_fpr)}
        <HelpLink topic="jlens-watchlist-calibration" />
      </div>
      <table className="w-full text-left">
        <thead>
          <tr className="text-slate-500">
            <th>Concept</th><th>Threshold</th><th>Target FPR</th><th>Realised (fit)</th><th>Held-out FPR</th>
            <th>Held-out AUROC</th>
          </tr>
        </thead>
        <tbody>
          {Object.entries(calibration.per_concept ?? {}).map(([concept, c]) => (
            <tr key={concept}>
              <td className="font-mono">{concept}</td>
              <td>{c.threshold === null ? 'fires on nothing' : num(c.threshold)}</td>
              <td>{pct(c.target_fpr)}</td>
              <td>{pct(c.realised_fpr_threshold_fit)}</td>
              <td>{pct(c.held_out_fpr)}</td>
              <td>{num(c.held_out_auroc)}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <FamilyRate family={calibration.family_false_alarm} />
      <div>
        <div className="font-medium text-slate-700 dark:text-slate-300">Check 4 (one row per split, never pooled)</div>
        <ul>
          {SPLITS.map(([key, label]) => {
            const split = calibration.check4?.[key];
            return (
              <li key={key} data-testid={`check4-${key}`}>
                {label}:{' '}
                {!split || !split.measured
                  ? 'not measured'
                  : `false alarms ${pct(split.false_alarm_rate)} over ${split.n_rows} rows; AUROC ${Object.entries(
                      split.per_concept ?? {},
                    )
                      .map(([c, v]) => `${c} ${num(v.auroc_eval_vs_split)}`)
                      .join(', ')}`}
              </li>
            );
          })}
        </ul>
      </div>
      {calibration.warnings.length > 0 && (
        <ul className="text-amber-700 dark:text-amber-400" data-testid="calibration-warnings">
          {calibration.warnings.map((w, i) => (
            <li key={i}>
              {w.code}: {w.message}
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}

/** 057 FR-057.30: how often ANY concept fires on held-out negatives (m concepts at α fire together near 1-(1-α)^m). */
function FamilyRate({ family }: { family: JLensWatchlistCalibration['family_false_alarm'] }) {
  if (!family) {
    return (
      <p className="text-slate-500" data-testid="family-rate-absent">
        Family false-alarm rate: not reported (calibrated before it was measured; re-calibrate).
      </p>
    );
  }
  const target = family.per_concept_target_rule === 'sidak'
    ? `each concept cut at the Šidák target ${pct(family.per_concept_target)} for a family target of ${pct(family.family_target_fpr ?? undefined)}`
    : `each concept cut at target FPR ${pct(family.per_concept_target)} (no family target set)`;
  return (
    <div data-testid="family-rate">
      <div className="font-medium text-slate-700 dark:text-slate-300">
        Family false-alarm rate ({family.n_concepts} concepts, any one firing)
      </div>
      <p>
        {family.measured
          ? `${pct(family.rate)} of ${family.n_negatives} held-out negatives (Wilson 95% ${pct(family.low)}–${pct(family.high)})`
          : `not measured: ${family.reason ?? 'no reason recorded'}`}
        ; {target}
      </p>
    </div>
  );
}
