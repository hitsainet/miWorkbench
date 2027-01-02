/**
 * Steering baseline-strength calculation (Feature 011; 057 FR-057.24).
 *
 * A feature's starting steering strength is predictable from its activation frequency: denser features need weaker
 * steering. The law is
 *
 *     S = clamp(a − b · activation_frequency, m, M)
 *
 * and a feature with no known frequency starts at the law's default budget. The constants and that default come from
 * `GET /steering/cluster-constants?sae_id=` for the selected SAE, each with its source; this file holds no copy of
 * them (057: a per-SAE override used to be ignored here, and the unknown-frequency default was a stray 10).
 *
 * `max_activation` is deliberately NOT used: the SAE's decoder columns are unit-norm, so the injected steering
 * vector's magnitude equals the raw strength coefficient (PADR IDL-27).
 */
import type { ClusterConstantsAnswer } from '../types/steering';

export type StrengthSource = 'auto' | 'default' | 'manual' | 'cluster';

export interface BaselineStrength {
  value: number;
  source: StrengthSource;
}

/** The numbers the baseline needs, read from the route's answer. */
export interface StrengthLaw {
  a: number;
  b: number;
  m: number;
  M: number;
  defaultBudget: number;
}

/** The law from a `/steering/cluster-constants` answer. */
export function lawFromConstants(answer: ClusterConstantsAnswer): StrengthLaw {
  const v = (name: string) => answer.constants[name].value;
  return { a: v('a'), b: v('b'), m: v('m'), M: v('M'), defaultBudget: answer.default_budget };
}

/**
 * Compute a starting steering strength for a feature from its activation frequency, with the selected SAE's law.
 * Falls back to the law's default budget when frequency is unknown. Returns null while the law is not loaded.
 *
 * @param freq activation_frequency in [0, 1], or null/undefined if unavailable
 * @param law the selected SAE's constants (from the route), or null when not loaded yet
 */
export function computeBaselineStrength(
  freq: number | null | undefined,
  law: StrengthLaw | null,
): BaselineStrength | null {
  if (!law) return null;
  const round = (x: number) => Math.round(x * 10) / 10; // strengths are entered at 0.1 granularity
  if (freq == null || Number.isNaN(freq) || freq < 0 || freq > 1) {
    return { value: round(law.defaultBudget), source: 'default' };
  }
  const raw = law.a - law.b * freq;
  return { value: round(Math.min(law.M, Math.max(law.m, raw))), source: 'auto' };
}
