/**
 * The architecture filter every probe list carries (operator request 2026-12-29). PURE: no React, no fetch.
 *
 * The values are the server's: `GET /probe-monitors/architectures` answers `filters` (all, linear, nonlinear, then
 * each registered non-linear type), read from the live registry. "Non-linear" is every value after the three
 * groups, so a type registered later is offered, and counted as non-linear, with no edit here. Before the answer
 * arrives (or from a backend without `filters`) only the three groups are offered.
 *
 * The same names filter server-side: `architecture` on `GET /probe-monitors/runs`, `/runs-page`, `/probes` and
 * `/behaviours/{key}`, and on the MCP tools `list_probe_training_runs`, `list_probe_monitors` and `get_behaviour`.
 */
export const ALL = 'all';
export const LINEAR_FILTER = 'linear';
export const NONLINEAR = 'nonlinear';
export const FILTER_GROUPS = [ALL, LINEAR_FILTER, NONLINEAR] as const;

export interface FilterOption {
  value: string;
  label: string;
}

const GROUP_LABELS: Record<string, string> = { all: 'All', linear: 'Linear', nonlinear: 'Non-linear' };

/** A registered type's words: `barrier_mlp` → "Barrier MLP". Short tokens (≤ 3 letters) are acronyms. */
export function typeLabel(type: string): string {
  return type
    .split('_')
    .filter(Boolean)
    .map((word) => (word.length <= 3 ? word.toUpperCase() : word[0].toUpperCase() + word.slice(1)))
    .join(' ');
}

/** The server's filter values, or the three groups while they are not known. */
export function filterValues(filters: string[] | null | undefined): string[] {
  return filters && filters.length ? filters : [...FILTER_GROUPS];
}

/** The registered non-linear types among the filter values. */
export function nonlinearTypes(filters: string[] | null | undefined): string[] {
  return filterValues(filters).filter((value) => !(FILTER_GROUPS as readonly string[]).includes(value));
}

export function filterOptions(filters: string[] | null | undefined): FilterOption[] {
  return filterValues(filters).map((value) => ({ value, label: GROUP_LABELS[value] ?? typeLabel(value) }));
}

/**
 * Does a row of head `architecture` pass `filter`? A row without the field is linear (every row before 069 is).
 * `nonlinear` admits the registered non-linear types; while those are not known, any head other than linear.
 */
export function matchesArchitecture(
  architecture: string | null | undefined,
  filter: string,
  filters: string[] | null | undefined,
): boolean {
  const head = architecture || LINEAR_FILTER;
  if (!filter || filter === ALL) return true;
  if (filter === NONLINEAR) {
    const known = nonlinearTypes(filters);
    return known.length ? known.includes(head) : head !== LINEAR_FILTER;
  }
  return head === filter;
}
