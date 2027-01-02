import { describe, expect, it } from 'vitest';
import * as strengthModule from './steeringStrength';
import { computeBaselineStrength, lawFromConstants, type StrengthLaw } from './steeringStrength';
import type { ClusterConstantsAnswer } from '../types/steering';

/** The answer the route gives for the defaults (fitted on one SAE, experiment c4a273f1). */
const measured = (overrides: Record<string, number> = {}, defaultBudget = 2.0): ClusterConstantsAnswer => {
  const base: Record<string, number> = { a: 2.9, b: 2.6, m: 1.0, M: 3.0, cohesion_gate: 0.5, gamma: 0, ...overrides };
  const constants: ClusterConstantsAnswer['constants'] = {};
  for (const [k, v] of Object.entries(base)) {
    constants[k] = {
      value: v,
      source: k in overrides
        ? { kind: 'operator_decision', ref: 'settings.steering_cluster_constants_json' }
        : { kind: 'to_be_measured', ref: 'cluster-law-refit' },
    };
  }
  return { constants, default_budget: defaultBudget, formula_id: 'freq-budget/sim-alloc@1' };
};

const LAW: StrengthLaw = lawFromConstants(measured());

describe('computeBaselineStrength', () => {
  it('matches the measured optima across the tested frequency range', () => {
    // From experiment c4a273f1 (rounded to 0.1)
    expect(computeBaselineStrength(0.037, LAW)).toEqual({ value: 2.8, source: 'auto' });
    expect(computeBaselineStrength(0.214, LAW)).toEqual({ value: 2.3, source: 'auto' });
    expect(computeBaselineStrength(0.368, LAW)).toEqual({ value: 1.9, source: 'auto' });
    expect(computeBaselineStrength(0.484, LAW)).toEqual({ value: 1.6, source: 'auto' });
  });

  it("falls back to the route's default budget, not 10, when frequency is unavailable (057 FR-057.24)", () => {
    expect(computeBaselineStrength(null, LAW)).toEqual({ value: 2.0, source: 'default' });
    expect(computeBaselineStrength(undefined, LAW)).toEqual({ value: 2.0, source: 'default' });
    expect(computeBaselineStrength(NaN, LAW)).toEqual({ value: 2.0, source: 'default' });
  });

  it('clamps to the [m, M] band at the extremes', () => {
    expect(computeBaselineStrength(0, LAW)).toEqual({ value: 2.9, source: 'auto' });
    expect(computeBaselineStrength(1, LAW)).toEqual({ value: 1.0, source: 'auto' });
    expect(computeBaselineStrength(0.9, LAW)!.value).toBeGreaterThanOrEqual(1.0);
  });

  it('rounds to one decimal place', () => {
    const { value } = computeBaselineStrength(0.123456, LAW)!;
    expect(Number.isInteger(Math.round(value * 10))).toBe(true);
    expect(value).toBe(Math.round(value * 10) / 10);
  });

  it('answers nothing until the law is loaded', () => {
    expect(computeBaselineStrength(0.2, null)).toBeNull();
  });
});

describe('a per-SAE override moves the baseline (057 N8)', () => {
  it('uses the overridden slope, intercept and default budget', () => {
    const law = lawFromConstants(measured({ a: 3.5, b: 1.0, m: 2.0, M: 4.0 }, 3.0));
    expect(computeBaselineStrength(0.5, law)).toEqual({ value: 3.0, source: 'auto' });
    expect(computeBaselineStrength(0.2, law)).toEqual({ value: 3.3, source: 'auto' });
    expect(computeBaselineStrength(null, law)).toEqual({ value: 3.0, source: 'default' });
  });

  it('the mid-range distinguishes slopes (MIS-E2E-127): 2.6 and 2.4 differ at 0.5', () => {
    expect(computeBaselineStrength(0.5, LAW)!.value).toBe(1.6);
    expect(computeBaselineStrength(0.5, lawFromConstants(measured({ b: 2.4 })))!.value).toBe(1.7);
  });

  it('holds no copy of the constants', () => {
    const names = Object.keys(strengthModule);
    for (const gone of ['DEFAULT_STRENGTH', 'BASELINE_INTERCEPT', 'BASELINE_SLOPE', 'BASELINE_MIN', 'BASELINE_MAX']) {
      expect(names).not.toContain(gone);
    }
  });
});
