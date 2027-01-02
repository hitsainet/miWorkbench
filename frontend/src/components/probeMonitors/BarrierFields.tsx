/**
 * The barrier panel of the ONE probe run form (ENH-019 070 FR-070.2, FR-070.13; FTASKS 12.7), rendered by
 * `ArchitectureFields` when the type is `barrier_mlp`.
 *
 * A barrier probe is K small networks B_k over the residual stream. Each is POSITIVE where the text is safe; the K
 * are composed into one barrier, and a token VIOLATES when the composed barrier is below zero. The bar is that
 * structural zero, never a calibrated number.
 *
 * What the operator sets: the concept column (a named column sets K, one barrier per value; its values and their
 * unsafe rows come back on Forecast), the training mode, each barrier's widths and activation, the (ε, λ) grids
 * and the cap on safe-text violation. κ and δ are fixed (shown, never sent). ReLU is offered but marked "monitor
 * only": it is not C¹, so the steering step cannot use it.
 */
import type { ProbeDataset } from '../../types/probeMonitor';
import {
  BARRIER_DEFAULTS,
  MAX_HIDDEN_LAYERS,
  MLP_ACTIVATIONS,
  MONITOR_ONLY_ACTIVATIONS,
  parseGrid,
  parseWidths,
  type BarrierFormParams,
} from './architectureOptions';

export interface BarrierFieldState {
  conceptColumn: string;
  k: string;
  mode: 'joint' | 'independent';
  widthRows: string[];
  activation: string;
  norm: string;
  dropout: string;
  epsGrid: string;
  lambdaGrid: string;
  cap: string;
}

export const BARRIER_FIELD_DEFAULTS: BarrierFieldState = {
  conceptColumn: '',
  k: String(BARRIER_DEFAULTS.k),
  mode: 'joint',
  widthRows: BARRIER_DEFAULTS.per_barrier.hidden_widths.map(String),
  activation: BARRIER_DEFAULTS.per_barrier.activation,
  norm: BARRIER_DEFAULTS.per_barrier.norm,
  dropout: String(BARRIER_DEFAULTS.per_barrier.dropout),
  epsGrid: BARRIER_DEFAULTS.eps_grid.join(', '),
  lambdaGrid: BARRIER_DEFAULTS.lambda_grid.join(', '),
  cap: String(BARRIER_DEFAULTS.safe_violation_cap),
};

const field = 'rounded-control border border-slate-600 bg-slate-900 px-2 py-1 text-sm text-slate-100';
const labelClass = 'mb-1 block text-xs uppercase tracking-wide text-slate-400';

interface BarrierFieldsProps {
  value: BarrierFieldState;
  onChange: (next: BarrierFieldState) => void;
  /** The training view: its stored column snapshots are the concept columns a barrier can name. */
  trainView?: ProbeDataset | null;
}

export function BarrierFields({ value, onChange, trainView }: BarrierFieldsProps) {
  const set = (patch: Partial<BarrierFieldState>) => onChange({ ...value, ...patch });
  const snapshots = trainView?.column_snapshots ?? {};
  const columns = Array.from(new Set([...(trainView?.group_columns ?? []), ...Object.keys(snapshots)])).sort();
  const monitorOnly = MONITOR_ONLY_ACTIVATIONS.has(value.activation);

  return (
    <div className="mt-2 space-y-2 rounded-control border border-slate-700 p-2" data-testid="probe-barrier-panel">
      <p className="text-[11px] text-slate-400">
        Each barrier is positive where the text is safe; a token violates when the composed barrier is below zero.
      </p>
      <div className="flex flex-wrap gap-3">
        <label className="text-xs text-slate-400">
          Concept column{' '}
          <select
            className={field}
            value={value.conceptColumn}
            onChange={(event) => set({ conceptColumn: event.target.value })}
            aria-label="concept column"
            data-testid="probe-barrier-concept-column"
          >
            <option value="">none (K barriers, one shared concept)</option>
            {columns.map((column) => (
              <option key={column} value={column}>
                {column}
                {snapshots[column] ? ` (${snapshots[column].n_values} values, ${snapshots[column].n_rows} rows)` : ''}
              </option>
            ))}
          </select>
        </label>
        {value.conceptColumn ? (
          <span className="self-end text-[11px] text-slate-500">K is the column&apos;s value count; Forecast lists each value&apos;s unsafe rows.</span>
        ) : (
          <label className="text-xs text-slate-400">
            K{' '}
            <input
              className={`${field} w-16`}
              type="number"
              min={1}
              value={value.k}
              onChange={(event) => set({ k: event.target.value })}
              aria-label="barrier count"
            />
          </label>
        )}
        <label className="text-xs text-slate-400">
          Mode{' '}
          <select
            className={field}
            value={value.mode}
            onChange={(event) => set({ mode: event.target.value as BarrierFieldState['mode'] })}
            aria-label="training mode"
          >
            <option value="joint">joint</option>
            <option value="independent">independent (one concept per barrier)</option>
          </select>
        </label>
      </div>
      {value.mode === 'independent' && !value.conceptColumn ? (
        <p className="text-[11px] text-amber-300" data-testid="probe-barrier-mode-needs-column">
          Independent training needs a concept column: each barrier learns one concept.
        </p>
      ) : null}

      <div>
        <span className={labelClass}>Widths per barrier</span>
        <div className="flex flex-wrap items-center gap-1">
          {value.widthRows.map((row, index) => (
            <input
              key={index}
              className={`${field} w-20`}
              type="number"
              min={1}
              value={row}
              onChange={(event) =>
                set({ widthRows: value.widthRows.map((r, i) => (i === index ? event.target.value : r)) })
              }
              aria-label={`barrier width ${index + 1}`}
            />
          ))}
          {value.widthRows.length > 1 ? (
            <button
              type="button"
              className="px-1 text-xs text-slate-400"
              onClick={() => set({ widthRows: value.widthRows.slice(0, -1) })}
            >
              remove layer
            </button>
          ) : null}
          {value.widthRows.length < MAX_HIDDEN_LAYERS ? (
            <button
              type="button"
              className="rounded-control border border-slate-600 px-2 py-0.5 text-xs text-slate-300"
              onClick={() => set({ widthRows: [...value.widthRows, value.widthRows[value.widthRows.length - 1] ?? '256'] })}
            >
              add layer
            </button>
          ) : null}
        </div>
      </div>

      <div className="flex flex-wrap gap-3">
        <label className="text-xs text-slate-400">
          Activation{' '}
          <select
            className={field}
            value={value.activation}
            onChange={(event) => set({ activation: event.target.value })}
            aria-label="barrier activation"
          >
            {MLP_ACTIVATIONS.map((name) => (
              <option key={name} value={name}>
                {MONITOR_ONLY_ACTIVATIONS.has(name) ? `${name} (monitor only: not C¹, cannot steer)` : name}
              </option>
            ))}
          </select>
        </label>
        <label className="text-xs text-slate-400">
          Normalisation{' '}
          <select className={field} value={value.norm} onChange={(event) => set({ norm: event.target.value })} aria-label="barrier normalisation">
            <option value="none">none</option>
            <option value="layernorm">layer normalisation</option>
          </select>
        </label>
        <label className="text-xs text-slate-400">
          Dropout{' '}
          <input
            className={`${field} w-20`}
            type="number"
            step="0.05"
            min={0}
            max={0.85}
            value={value.dropout}
            onChange={(event) => set({ dropout: event.target.value })}
            aria-label="barrier dropout"
          />
        </label>
      </div>
      {monitorOnly ? (
        <p className="text-[11px] text-amber-300" data-testid="probe-barrier-monitor-only">
          Monitor only: ReLU is not C¹ (continuously differentiable), so this barrier cannot steer.
        </p>
      ) : null}

      <div className="flex flex-wrap gap-3">
        <span className="text-xs text-slate-400" data-testid="probe-barrier-kappa">
          κ (kappa) <span className="font-mono text-slate-300">{BARRIER_DEFAULTS.kappa}</span> fixed
        </span>
        <span className="text-xs text-slate-400" data-testid="probe-barrier-delta">
          δ (delta) <span className="font-mono text-slate-300">{BARRIER_DEFAULTS.delta}</span> fixed
        </span>
      </div>
      <div className="flex flex-wrap gap-3">
        <label className="text-xs text-slate-400">
          ε grid (margin){' '}
          <input className={`${field} w-32`} value={value.epsGrid} onChange={(event) => set({ epsGrid: event.target.value })} aria-label="epsilon grid" />
        </label>
        <label className="text-xs text-slate-400">
          λ grid (unsafe weight){' '}
          <input className={`${field} w-32`} value={value.lambdaGrid} onChange={(event) => set({ lambdaGrid: event.target.value })} aria-label="lambda grid" />
        </label>
        <label className="text-xs text-slate-400">
          Safe-violation cap{' '}
          <input
            className={`${field} w-20`}
            type="number"
            step="0.01"
            min={0}
            max={1}
            value={value.cap}
            onChange={(event) => set({ cap: event.target.value })}
            aria-label="safe violation cap"
          />
        </label>
      </div>
    </div>
  );
}

/** The panel's state as `BarrierFormParams`; `null` when any field would be refused. */
export function barrierFormParams(state: BarrierFieldState): BarrierFormParams | null {
  const widths = parseWidths(state.widthRows);
  const dropout = Number(state.dropout);
  const k = Number(state.k);
  const cap = Number(state.cap);
  const eps = parseGrid(state.epsGrid, (v) => v >= 0);
  const lambdas = parseGrid(state.lambdaGrid, (v) => v > 0);
  if (!widths || !eps || !lambdas) return null;
  if (!(dropout >= 0 && dropout < 0.9) || !(cap >= 0 && cap <= 1)) return null;
  if (!state.conceptColumn && !(Number.isInteger(k) && k >= 1)) return null;
  if (state.mode === 'independent' && !state.conceptColumn) return null;
  return {
    concept_column: state.conceptColumn || null,
    k,
    training_mode: state.mode,
    per_barrier: { hidden_widths: widths, activation: state.activation, norm: state.norm, dropout },
    eps_grid: eps,
    lambda_grid: lambdas,
    safe_violation_cap: cap,
  };
}
