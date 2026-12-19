/** 054 FR-4. MUTATION CONTROL: render a number for an unmeasured split -> "not measured" fails. */
import { describe, expect, it } from 'vitest';
import { render, screen } from '@testing-library/react';
import { CalibrationResult } from './CalibrationResult';
import type { JLensWatchlistCalibration } from '../../types/jlens';

const cal: JLensWatchlistCalibration = {
  id: 'c1', watchlist_id: 'w', from_version_id: 'v1', status: 'completed', task_id: 't', target_fpr: 0.05,
  scope: 'per_concept', window_aggregation: 'max', split_counts: null,
  per_concept: { ' bomb': { threshold: 1.5, target_fpr: 0.05, realised_fpr_threshold_fit: 0.04, held_out_fpr: 0.06,
    held_out_auroc: 0.91, n_held_out: 40 } },
  check4: {
    real_usage_session: { split: 'real_usage_session', measured: false, reason: 'split_absent' },
    real_usage_synthetic: { split: 'real_usage_synthetic', measured: true, n_rows: 20, false_alarm_rate: 0.1,
      per_concept: { ' bomb': { auroc_eval_vs_split: 0.8 } } },
  },
  warnings: [{ code: 'judge_is_subject', message: 'the judge is the subject model' }],
  result_version_id: 'v2',
} as JLensWatchlistCalibration;

describe('CalibrationResult', () => {
  it('shows per-split check 4, "not measured" for an absent split, and the warnings', () => {
    render(<CalibrationResult calibration={cal} />);
    expect(screen.getByTestId('check4-real_usage_session')).toHaveTextContent('not measured');
    expect(screen.getByTestId('check4-real_usage_synthetic')).toHaveTextContent('false alarms 10.0% over 20 rows');
    expect(screen.getByTestId('calibration-warnings')).toHaveTextContent('judge_is_subject');
    expect(screen.getByText('1.500')).toBeInTheDocument();
  });

  it('a calibration that is not complete shows its status, not figures', () => {
    render(<CalibrationResult calibration={{ ...cal, status: 'failed', error: 'boom' } as JLensWatchlistCalibration} />);
    expect(screen.getByText(/Calibration failed/)).toBeInTheDocument();
    expect(screen.queryByTestId('check4-real_usage_session')).toBeNull();
  });
});

/** 057 FR-057.30. CONTROL: drop `<FamilyRate .../>` -> these fail. */
describe('CalibrationResult family false-alarm rate (057 FR-057.30)', () => {
  it('shows the family rate, its Wilson interval and the Šidák per-concept target', () => {
    render(<CalibrationResult calibration={{ ...cal, family_false_alarm: {
      measured: true, rate: 0.18, low: 0.1, high: 0.3, fired: 9, n_negatives: 50, n_concepts: 20,
      interval_method: 'wilson', family_target_fpr: 0.05, per_concept_target: 0.00256,
      per_concept_target_rule: 'sidak' } } as JLensWatchlistCalibration} />);
    const block = screen.getByTestId('family-rate');
    expect(block).toHaveTextContent('20 concepts');
    expect(block).toHaveTextContent('18.0% of 50 held-out negatives (Wilson 95% 10.0%–30.0%)');
    expect(block).toHaveTextContent('Šidák target 0.3% for a family target of 5.0%');
  });

  it('without a family target the per-concept target is target_fpr; an old calibration says not reported', () => {
    const { unmount } = render(<CalibrationResult calibration={{ ...cal, family_false_alarm: {
      measured: false, reason: 'no_held_out_negatives', n_concepts: 1, family_target_fpr: null,
      per_concept_target: 0.05, per_concept_target_rule: 'target_fpr' } } as JLensWatchlistCalibration} />);
    expect(screen.getByTestId('family-rate')).toHaveTextContent('not measured: no_held_out_negatives');
    expect(screen.getByTestId('family-rate')).toHaveTextContent('no family target set');
    unmount();
    render(<CalibrationResult calibration={{ ...cal, family_false_alarm: null }} />);
    expect(screen.getByTestId('family-rate-absent')).toHaveTextContent('not reported');
  });
});
