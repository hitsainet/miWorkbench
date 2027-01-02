/**
 * Probe architectures on the run form (069 FR-069.16, FTID §5). PURE: no React, no fetch.
 *
 * The list comes from `GET /probe-monitors/architectures` (the backend registry,
 * `ml/probe_architectures.py`); nothing here restates which types exist or what they allow. What
 * this module decides is only how the form PRESENTS that answer:
 *   * registered types are offered; a registered type the chosen basis cannot use is shown disabled
 *     WITH the reason (an SAE variant cannot train an `mlp`: its `allowed_bases` lacks `sae_features`);
 *   * reserved types are listed under "Not available yet", disabled, with the registry's reason;
 *   * a rule the type does not allow (`attention` for `mlp`) is dropped from the payload and its
 *     checkbox disabled, so a persisted rule list from a linear run cannot submit a refusal.
 *
 * The live parameter count mirrors `probe_architectures.parameter_count` (mean/std excluded).
 */
import type { ProbeArchitectureEntry } from '../../types/probeMonitor';

export const LINEAR = 'linear';
export const MLP = 'mlp';

/** `MlpParams`' defaults in `ml/probe_architectures.py`. */
export const MLP_DEFAULTS = {
  hidden_widths: [256, 256] as number[],
  activation: 'relu',
  norm: 'none',
  dropout: 0.1,
} as const;
export const MLP_ACTIVATIONS = ['relu', 'gelu', 'gelu_tanh', 'silu'] as const;
export const MAX_HIDDEN_LAYERS = 8;
export const MAX_HIDDEN_WIDTH = 8192;

export interface ArchitectureOption {
  type: string;
  disabled: boolean;
  reason: string | null;
}

export interface ArchitectureGroups {
  available: ArchitectureOption[];
  notYet: ArchitectureOption[];
}

/** Split the registry answer into the offered group and the "Not available yet" group. */
export function groupArchitectures(
  entries: ProbeArchitectureEntry[],
  opts: { saeVariant: boolean },
): ArchitectureGroups {
  const available: ArchitectureOption[] = [];
  const notYet: ArchitectureOption[] = [];
  for (const entry of entries) {
    if (!entry.available) {
      notYet.push({ type: entry.type, disabled: true, reason: entry.reason ?? 'not available yet' });
      continue;
    }
    if (opts.saeVariant && !(entry.allowed_bases ?? []).includes('sae_features')) {
      available.push({
        type: entry.type,
        disabled: true,
        reason: `not available with the SAE variant: a ${entry.type} probe reads the residual stream only`,
      });
      continue;
    }
    available.push({ type: entry.type, disabled: false, reason: null });
  }
  return { available, notYet };
}

/** Is `type` selectable under these options? Unknown types are not. */
export function isSelectable(groups: ArchitectureGroups, type: string): boolean {
  return groups.available.some((o) => o.type === type && !o.disabled);
}

/** The rules this type allows; `null` entry (list not loaded) allows everything. */
export function ruleAllowed(entry: ProbeArchitectureEntry | undefined, rule: string): boolean {
  if (!entry || !entry.allowed_rules) return true;
  return entry.allowed_rules.includes(rule);
}

/** The persisted rule list with the type's disallowed rules removed. */
export function filterRules(entry: ProbeArchitectureEntry | undefined, rules: string[]): string[] {
  return rules.filter((rule) => ruleAllowed(entry, rule));
}

export interface MlpFormParams {
  hidden_widths: number[];
  activation: string;
  norm: string;
  dropout: number;
}

/** Parse the widths editor's rows; `null` when any row is not an integer in range. */
export function parseWidths(rows: string[]): number[] | null {
  if (rows.length < 1 || rows.length > MAX_HIDDEN_LAYERS) return null;
  const widths = rows.map((row) => Number(row.trim()));
  if (widths.some((w) => !Number.isInteger(w) || w < 1 || w > MAX_HIDDEN_WIDTH)) return null;
  return widths;
}

/** Learned parameters of a head over `dModel` (mirrors the backend; mean/std are measured, not learned). */
export function parameterCount(type: string, dModel: number, params?: MlpFormParams): number | null {
  if (!Number.isInteger(dModel) || dModel < 1) return null;
  if (type === LINEAR) return dModel + 1;
  if (type !== MLP || !params) return null;
  const widths = [dModel, ...params.hidden_widths, 1];
  const layernorm = params.norm === 'layernorm';
  let total = 0;
  for (let i = 0; i < widths.length - 1; i += 1) {
    total += widths[i] * widths[i + 1] + widths[i + 1];
    if (layernorm && i < widths.length - 2) total += 2 * widths[i + 1];
  }
  return total;
}

/** The `config.architecture` block a submit sends. */
export function architecturePayload(type: string, params?: MlpFormParams): { type: string; params: Record<string, unknown> } {
  if (type === MLP && params) {
    return {
      type,
      params: {
        hidden_widths: params.hidden_widths,
        activation: params.activation,
        norm: params.norm,
        dropout: params.dropout,
      },
    };
  }
  return { type, params: {} };
}

// ── ENH-019 070: barrier_mlp (`BarrierParams` in ml/probe_architectures.py) ──

export const BARRIER = 'barrier_mlp';

/** `BarrierParams`' defaults; `per_barrier` is the paper's Appendix C shape (`_paper_barrier`). */
export const BARRIER_DEFAULTS = {
  k: 4,
  training_mode: 'joint',
  per_barrier: { hidden_widths: [2048, 1024, 512, 256] as number[], activation: 'gelu', norm: 'layernorm', dropout: 0.1 },
  kappa: 100.0,
  delta: 0.0,
  eps_grid: [0.05, 0.1, 0.5] as number[],
  lambda_grid: [1.0, 5.0] as number[],
  safe_violation_cap: 0.05,
} as const;

/** ReLU is not C¹, so the steering step's gradient is undefined at the kink: such a barrier only monitors. */
export const MONITOR_ONLY_ACTIVATIONS = new Set(['relu']);

export interface BarrierFormParams {
  /** `null`: no concept column (K from `k`). A named column sets K from its values on the server. */
  concept_column: string | null;
  k: number;
  training_mode: 'joint' | 'independent';
  per_barrier: MlpFormParams;
  eps_grid: number[];
  lambda_grid: number[];
  safe_violation_cap: number;
}

/** Parse a comma-separated grid; `null` when empty or any entry fails `ok`. */
export function parseGrid(text: string, ok: (v: number) => boolean): number[] | null {
  const parts = text.split(',').map((part) => part.trim()).filter(Boolean);
  if (!parts.length) return null;
  const values = parts.map(Number);
  return values.every((v) => Number.isFinite(v) && ok(v)) ? values : null;
}

/** Learned parameters of a barrier head: K barriers of one MLP shape (mirrors `BarrierHead`). */
export function barrierParameterCount(dModel: number, k: number, perBarrier: MlpFormParams): number | null {
  const one = parameterCount(MLP, dModel, perBarrier);
  return one === null || !Number.isInteger(k) || k < 1 ? null : one * k;
}

/** The `config.architecture.params` a barrier submit sends. κ and δ are fixed: never sent, the defaults hold. */
export function barrierPayload(p: BarrierFormParams): { type: string; params: Record<string, unknown> } {
  const params: Record<string, unknown> = {
    training_mode: p.training_mode,
    per_barrier: {
      hidden_widths: p.per_barrier.hidden_widths,
      activation: p.per_barrier.activation,
      norm: p.per_barrier.norm,
      dropout: p.per_barrier.dropout,
    },
    eps_grid: p.eps_grid,
    lambda_grid: p.lambda_grid,
    safe_violation_cap: p.safe_violation_cap,
  };
  // A named column sets K on the server (FR-070.2); sending k beside it could disagree with the column.
  if (p.concept_column) params.concept_column = p.concept_column;
  else params.k = p.k;
  return { type: BARRIER, params };
}
