/**
 * The Probes tab's filter bar (operator request 2026-12-29): architecture (All, Linear, Non-linear, each registered
 * non-linear type), basis, rule, layer, lowest rung and "selected only". Each option list is the values the loaded
 * probes take (no invented values); `list_probe_monitors` takes the same filters.
 */
import type { ProbeMonitorSummary } from '../../types/probeMonitor';
import { ArchitectureFilter } from './ArchitectureFilter';
import { DEFAULT_PROBE_FILTER, distinct, type ProbeListFilter } from './probeListFilter';

const SELECT =
  'rounded-control border border-slate-700 bg-slate-900 px-1 py-0.5 text-xs text-slate-200';
const BASIS_LABELS: Record<string, string> = { dense: 'Residual stream', sae: 'SAE features' };

interface Props {
  probes: ProbeMonitorSummary[];
  value: ProbeListFilter;
  onChange: (value: ProbeListFilter) => void;
  filters: string[] | null;
}

export function ProbeListFilters({ probes, value, onChange, filters }: Props) {
  const set = (patch: Partial<ProbeListFilter>) => onChange({ ...value, ...patch });
  const variants = distinct(probes.map((p) => p.variant));
  const rules = distinct(probes.map((p) => p.rule));
  const layers = distinct(probes.map((p) => p.layer));
  const rungs = distinct(probes.map((p) => p.rung));
  const active = JSON.stringify(value) !== JSON.stringify(DEFAULT_PROBE_FILTER);
  return (
    <div className="mb-3 flex flex-wrap items-center gap-3" data-testid="probe-filters">
      <ArchitectureFilter
        value={value.architecture}
        onChange={(architecture) => set({ architecture })}
        filters={filters}
        testId="probe-filter-architecture"
      />
      <label className="text-xs text-slate-400">
        Basis{' '}
        <select aria-label="Basis" value={value.variant} onChange={(e) => set({ variant: e.target.value })}
          data-testid="probe-filter-variant" className={SELECT}>
          <option value="">Any</option>
          {variants.map((v) => <option key={v} value={v}>{BASIS_LABELS[v] ?? v}</option>)}
        </select>
      </label>
      <label className="text-xs text-slate-400">
        Rule{' '}
        <select aria-label="Rule" value={value.rule} onChange={(e) => set({ rule: e.target.value })}
          data-testid="probe-filter-rule" className={SELECT}>
          <option value="">Any</option>
          {rules.map((r) => <option key={r} value={r}>{r}</option>)}
        </select>
      </label>
      <label className="text-xs text-slate-400">
        Layer{' '}
        <select aria-label="Layer" value={value.layer} onChange={(e) => set({ layer: e.target.value })}
          data-testid="probe-filter-layer" className={SELECT}>
          <option value="">Any</option>
          {layers.map((l) => <option key={l} value={String(l)}>{l}</option>)}
        </select>
      </label>
      <label className="text-xs text-slate-400">
        Rung{' '}
        <select aria-label="Lowest rung" value={value.minRung} onChange={(e) => set({ minRung: e.target.value })}
          data-testid="probe-filter-rung" className={SELECT}>
          <option value="">Any</option>
          {rungs.map((r) => <option key={r} value={String(r)}>{r} or above</option>)}
        </select>
      </label>
      <label className="flex items-center gap-1 text-xs text-slate-400">
        <input type="checkbox" checked={value.selectedOnly} onChange={(e) => set({ selectedOnly: e.target.checked })}
          data-testid="probe-filter-selected" />
        Selected only
      </label>
      {active ? (
        <button type="button" className="text-xs text-slate-400 underline" onClick={() => onChange(DEFAULT_PROBE_FILTER)}>
          Clear filters
        </button>
      ) : null}
    </div>
  );
}
