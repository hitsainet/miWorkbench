/**
 * A running J-Lens fit's convergence reading (`services/fit_convergence.py`), and the words for it.
 *
 * The worker writes it to its task-queue row's `progress_detail` each prompt and puts the same dict in its
 * Celery state, which `/task-queue/active` merges into `entity_info`. The live copy wins; the row's stands in
 * when there is none, so a reload or another tab still shows delta vs threshold and the projected prompt count.
 */

export interface FitConvergenceDetail {
  kind?: 'jlens_fit' | string;
  prompts_seen?: number | null;
  total_prompts?: number | null;
  last_delta?: number | null;
  convergence_delta?: number | null;
  delta_ratio?: number | null;
  stop_rule?: string | null;
  stop_window?: number | null;
  converged?: boolean | null;
  split_half_delta?: number | null;
  prompts_skipped?: number | null;
  /** AN ESTIMATE: the delta taken to fall as c/n; null before 100 prompts. */
  projected_converged_at_prompt?: number | null;
}

function isFit(value: unknown): value is FitConvergenceDetail {
  return !!value && typeof value === 'object' && (value as { kind?: unknown }).kind === 'jlens_fit';
}

/** The live reading (entity_info) if it is a fit's, else the row's own; null when neither is. */
export function fitDetail(row: {
  progress_detail?: unknown;
  entity_info?: { progress_detail?: unknown } | null;
}): FitConvergenceDetail | null {
  const live = row.entity_info?.progress_detail;
  if (isFit(live)) return live;
  return isFit(row.progress_detail) ? row.progress_detail : null;
}

/** "delta 2.67e-3 / 2.0e-3 (1.33×) · converges ~200 (est.)", or null when the fit has no delta yet. */
export function describeFitConvergence(detail: FitConvergenceDetail | null): string | null {
  if (!detail || typeof detail.last_delta !== 'number') return null;
  const parts: string[] = [];
  const threshold = detail.convergence_delta;
  parts.push(
    typeof threshold === 'number'
      ? `delta ${detail.last_delta.toExponential(2)} / ${threshold.toExponential(1)}` +
          (typeof detail.delta_ratio === 'number' ? ` (${detail.delta_ratio.toFixed(2)}×)` : '')
      : `delta ${detail.last_delta.toExponential(2)}`,
  );
  if (detail.converged) parts.push('converged');
  else if (typeof detail.projected_converged_at_prompt === 'number') {
    parts.push(`converges ~${detail.projected_converged_at_prompt.toLocaleString()} (est.)`);
  }
  return parts.join(' · ');
}
