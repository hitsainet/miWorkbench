/**
 * The Probes tab's filters (operator request 2026-12-29). PURE. The tab holds the WHOLE probe list
 * (`GET /probe-monitors/probes` is not paged), so it filters what it loaded; `list_probe_monitors` takes the same
 * filters server-side (`architecture`, `variant`, `rule`, `layer`, `min_rung`, `selected_only`).
 */
import type { ProbeMonitorSummary } from '../../types/probeMonitor';
import { ALL, matchesArchitecture } from './architectureFilterValues';

export interface ProbeListFilter {
  architecture: string;
  /** '' any, else `dense` (residual stream) or `sae` (SAE features). */
  variant: string;
  /** '' any, else a rule name. */
  rule: string;
  /** '' any, else a layer index as text. */
  layer: string;
  /** '' any, else the lowest rung shown, as text. */
  minRung: string;
  selectedOnly: boolean;
}

export const DEFAULT_PROBE_FILTER: ProbeListFilter = {
  architecture: ALL,
  variant: '',
  rule: '',
  layer: '',
  minRung: '',
  selectedOnly: false,
};

export function filterProbes(
  probes: ProbeMonitorSummary[],
  filter: ProbeListFilter,
  filters: string[] | null,
): ProbeMonitorSummary[] {
  return probes.filter(
    (probe) =>
      matchesArchitecture(probe.architecture, filter.architecture, filters) &&
      (!filter.variant || probe.variant === filter.variant) &&
      (!filter.rule || probe.rule === filter.rule) &&
      (filter.layer === '' || probe.layer === Number(filter.layer)) &&
      (filter.minRung === '' || probe.rung >= Number(filter.minRung)) &&
      (!filter.selectedOnly || probe.selected),
  );
}

/** The distinct values a field takes in the loaded list, sorted: the options of its control (no invented values). */
export function distinct<T extends string | number>(values: T[]): T[] {
  return Array.from(new Set(values)).sort((a, b) => (a < b ? -1 : a > b ? 1 : 0));
}
