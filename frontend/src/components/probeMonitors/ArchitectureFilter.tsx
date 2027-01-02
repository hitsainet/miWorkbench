/**
 * The "Architecture" control on every list mixing probe heads (operator request 2026-12-29): All (the default),
 * Linear, Non-linear, then each registered non-linear type. The values are the server's (`architectureFilterValues.ts`).
 */
import { useEffect, useState } from 'react';

import { probeMonitorsApi } from '../../api/probeMonitors';
import { filterOptions } from './architectureFilterValues';

/** The server's filter values (`GET /probe-monitors/architectures` → `filters`); null until they arrive. */
export function useArchitectureFilters(): string[] | null {
  const [filters, setFilters] = useState<string[] | null>(null);
  useEffect(() => {
    let live = true;
    Promise.resolve()
      .then(() => probeMonitorsApi.listArchitectures())
      .then((answer) => {
        if (live) setFilters(answer?.filters ?? null);
      })
      // The three groups stay offered: a list without the registry's types still filters linear vs non-linear.
      .catch(() => undefined);
    return () => {
      live = false;
    };
  }, []);
  return filters;
}

interface Props {
  value: string;
  onChange: (value: string) => void;
  filters: string[] | null;
  testId: string;
  label?: string;
}

export function ArchitectureFilter({ value, onChange, filters, testId, label = 'Architecture' }: Props) {
  return (
    <label className="text-xs text-slate-400">
      {label}{' '}
      <select
        aria-label={label}
        value={value}
        onChange={(e) => onChange(e.target.value)}
        data-testid={testId}
        className="rounded-control border border-slate-700 bg-slate-900 px-1 py-0.5 text-xs text-slate-200"
      >
        {filterOptions(filters).map((option) => (
          <option key={option.value} value={option.value}>
            {option.label}
          </option>
        ))}
      </select>
    </label>
  );
}
