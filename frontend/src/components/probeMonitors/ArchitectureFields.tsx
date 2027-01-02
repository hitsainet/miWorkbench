/**
 * The Architecture selector on the probe run form, and the architecture block a probe's report shows
 * (069 FR-069.16, FTID §5). One probe tab, one form: `linear` is the default and sends exactly what a
 * linear run always sent plus `config.architecture = {type: "linear", params: {}}`.
 *
 * What is offered comes from the backend registry (`GET /probe-monitors/architectures`); the grouping
 * and the disabling rules are in `architectureOptions.ts` (pure, tested there).
 */
import type { ProbeArchitectureEntry, ProbeCapabilities, ProbeDataset } from '../../types/probeMonitor';
import { BarrierFields, barrierFormParams, type BarrierFieldState } from './BarrierFields';
import {
  BARRIER,
  barrierParameterCount,
  MAX_HIDDEN_LAYERS,
  MLP,
  MLP_ACTIVATIONS,
  groupArchitectures,
  parameterCount,
  parseWidths,
} from './architectureOptions';

export interface MlpFieldState {
  widthRows: string[];
  activation: string;
  norm: string;
  dropout: string;
}

interface ArchitectureFieldsProps {
  entries: ProbeArchitectureEntry[];
  type: string;
  onType: (type: string) => void;
  saeVariant: boolean;
  mlp: MlpFieldState;
  onMlp: (next: MlpFieldState) => void;
  /** The chosen model's width, for the live parameter count; `null` when unknown. */
  dModel: number | null;
  /** 070: the barrier panel's state (shown when the type is `barrier_mlp`) and the training view it reads. */
  barrier?: BarrierFieldState;
  onBarrier?: (next: BarrierFieldState) => void;
  trainView?: ProbeDataset | null;
}

const field = 'rounded-control border border-slate-600 bg-slate-900 px-2 py-1 text-sm text-slate-100';
const labelClass = 'mb-1 block text-xs uppercase tracking-wide text-slate-400';

export function ArchitectureFields({
  entries,
  type,
  onType,
  saeVariant,
  mlp,
  onMlp,
  dModel,
  barrier,
  onBarrier,
  trainView,
}: ArchitectureFieldsProps) {
  const barrierParams = type === BARRIER && barrier ? barrierFormParams(barrier) : null;
  const groups = groupArchitectures(entries, { saeVariant });
  const chosen = groups.available.find((o) => o.type === type);
  const widths = parseWidths(mlp.widthRows);
  const count =
    dModel === null
      ? null
      : type === MLP
        ? widths
          ? parameterCount(MLP, dModel, {
              hidden_widths: widths,
              activation: mlp.activation,
              norm: mlp.norm,
              dropout: Number(mlp.dropout),
            })
          : null
        : type === BARRIER
          ? barrierParams && !barrierParams.concept_column
            ? barrierParameterCount(dModel, barrierParams.k, barrierParams.per_barrier)
            : null
          : parameterCount(type, dModel);

  const setRow = (index: number, value: string) =>
    onMlp({ ...mlp, widthRows: mlp.widthRows.map((row, i) => (i === index ? value : row)) });

  return (
    <fieldset data-testid="probe-architecture-fields">
      <legend className={labelClass}>Architecture</legend>
      <select
        className={`${field} w-56`}
        value={type}
        onChange={(event) => onType(event.target.value)}
        aria-label="architecture"
        data-testid="probe-architecture-select"
      >
        <optgroup label="Available">
          {groups.available.map((option) => (
            <option key={option.type} value={option.type} disabled={option.disabled} title={option.reason ?? undefined}>
              {option.type}
              {option.disabled ? ' (not available)' : ''}
            </option>
          ))}
        </optgroup>
        {groups.notYet.length ? (
          <optgroup label="Not available yet">
            {groups.notYet.map((option) => (
              <option key={option.type} value={option.type} disabled={option.disabled} title={option.reason ?? undefined}>
                {option.type}
              </option>
            ))}
          </optgroup>
        ) : null}
      </select>
      {[...groups.available.filter((o) => o.disabled), ...groups.notYet].length ? (
        <ul className="mt-1 space-y-0.5 text-[11px] text-slate-500" data-testid="probe-architecture-reasons">
          {[...groups.available.filter((o) => o.disabled), ...groups.notYet].map((option) => (
            <li key={option.type} data-testid={`probe-architecture-reason-${option.type}`}>
              <span className="font-mono">{option.type}</span>: {option.reason}
            </li>
          ))}
        </ul>
      ) : null}
      {chosen?.disabled ? (
        <p className="mt-1 text-[11px] text-amber-300" data-testid="probe-architecture-blocked">
          {chosen.reason}
        </p>
      ) : null}

      {type === MLP ? (
        <div className="mt-2 space-y-2 rounded-control border border-slate-700 p-2" data-testid="probe-mlp-panel">
          <div>
            <span className={labelClass}>Hidden widths</span>
            <div className="flex flex-wrap items-center gap-1">
              {mlp.widthRows.map((row, index) => (
                <span key={index} className="flex items-center gap-0.5">
                  <input
                    className={`${field} w-20`}
                    type="number"
                    min={1}
                    value={row}
                    onChange={(event) => setRow(index, event.target.value)}
                    aria-label={`hidden width ${index + 1}`}
                  />
                  {mlp.widthRows.length > 1 ? (
                    <button
                      type="button"
                      className="px-1 text-xs text-slate-400 hover:text-slate-200"
                      aria-label={`remove hidden width ${index + 1}`}
                      onClick={() => onMlp({ ...mlp, widthRows: mlp.widthRows.filter((_, i) => i !== index) })}
                    >
                      ×
                    </button>
                  ) : null}
                </span>
              ))}
              {mlp.widthRows.length < MAX_HIDDEN_LAYERS ? (
                <button
                  type="button"
                  className="rounded-control border border-slate-600 px-2 py-0.5 text-xs text-slate-300"
                  onClick={() => onMlp({ ...mlp, widthRows: [...mlp.widthRows, mlp.widthRows[mlp.widthRows.length - 1] ?? '256'] })}
                  data-testid="probe-mlp-add-width"
                >
                  add layer
                </button>
              ) : null}
            </div>
            {widths === null ? (
              <p className="mt-1 text-[11px] text-amber-300" data-testid="probe-mlp-widths-invalid">
                Each width must be a whole number from 1 to 8192, with 1 to {MAX_HIDDEN_LAYERS} layers.
              </p>
            ) : null}
          </div>
          <div className="flex flex-wrap gap-3">
            <label className="text-xs text-slate-400">
              Activation{' '}
              <select
                className={field}
                value={mlp.activation}
                onChange={(event) => onMlp({ ...mlp, activation: event.target.value })}
                aria-label="activation"
              >
                {MLP_ACTIVATIONS.map((name) => (
                  <option key={name} value={name}>
                    {name}
                  </option>
                ))}
              </select>
            </label>
            <label className="text-xs text-slate-400">
              Normalisation{' '}
              <select
                className={field}
                value={mlp.norm}
                onChange={(event) => onMlp({ ...mlp, norm: event.target.value })}
                aria-label="normalisation"
              >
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
                value={mlp.dropout}
                onChange={(event) => onMlp({ ...mlp, dropout: event.target.value })}
                aria-label="dropout"
              />
            </label>
          </div>
        </div>
      ) : null}
      {type === BARRIER && barrier && onBarrier ? (
        <BarrierFields value={barrier} onChange={onBarrier} trainView={trainView} />
      ) : null}
      <p className="mt-1 text-[11px] text-slate-400" data-testid="probe-architecture-param-count">
        {count === null
          ? type === BARRIER && barrierParams?.concept_column
            ? 'Parameter count: K comes from the concept column; Forecast gives the head size.'
            : 'Parameter count: choose a model with a known width.'
          : `Learned parameters per probe: ${count.toLocaleString('en-US')}`}
      </p>
    </fieldset>
  );
}

const CAPABILITY_WORDS: Record<keyof ProbeCapabilities, string> = {
  streamable: 'streamable',
  differentiable: 'differentiable',
  steerable: 'steerable',
};

/** The capability chips: one per capability the head HAS (the registry derives them). */
export function CapabilityChips({ capabilities }: { capabilities?: ProbeCapabilities | null }) {
  if (!capabilities) return null;
  const held = (Object.keys(CAPABILITY_WORDS) as (keyof ProbeCapabilities)[]).filter((k) => capabilities[k]);
  return (
    <>
      {held.map((key) => (
        <span
          key={key}
          className="rounded-full bg-slate-800 px-2 py-0.5 text-[10px] text-slate-300"
          data-testid={`probe-capability-${key}`}
        >
          {CAPABILITY_WORDS[key]}
        </span>
      ))}
    </>
  );
}

const TRAINING_MODE_WORDS: Record<string, string> = {
  joint: 'joint (an unsafe token is caught when any one barrier falls below zero)',
  independent: "independent (each barrier is trained on its own concept's unsafe tokens)",
};

/**
 * 070: a `barrier_mlp` head's rows, read from what the run STORED (`BarrierParams.model_dump()`, written by
 * `_persist_probe` from the trainer's resolved params): `k` and `concepts` as `barrier_concepts.resolve_concepts`
 * resolved them from the concept column, the shared `per_barrier` shape, κ and δ, and the sweep's chosen (ε, λ).
 * A key the row does not carry renders "not recorded", never a default.
 */
function BarrierParamRows({ params }: { params: Record<string, unknown> }) {
  const per = (params.per_barrier ?? {}) as Record<string, unknown>;
  const widths = Array.isArray(per.hidden_widths) ? (per.hidden_widths as number[]).join(' → ') : null;
  const concepts = Array.isArray(params.concepts) ? (params.concepts as unknown[]).map(String) : null;
  const value = (v: unknown) => (typeof v === 'number' || typeof v === 'string' ? String(v) : 'not recorded');
  const row = (label: string, shown: string, testId: string, title?: string) => (
    <>
      <dt className="text-slate-500" title={title}>
        {label}
      </dt>
      <dd className="font-mono text-slate-300" data-testid={testId}>
        {shown}
      </dd>
    </>
  );
  const chosen =
    typeof params.eps_margin === 'number' && typeof params.lambda_unsafe === 'number'
      ? `ε ${params.eps_margin} · λ ${params.lambda_unsafe}`
      : null;
  return (
    <>
      {row('Barriers (K)', value(params.k), 'probe-architecture-barrier-k',
        'How many barriers the head composes: one per concept when the run named a concept column.')}
      {row('Training mode', typeof params.training_mode === 'string'
        ? TRAINING_MODE_WORDS[params.training_mode] ?? params.training_mode : 'not recorded',
        'probe-architecture-barrier-mode')}
      {row('Concept column', typeof params.concept_column === 'string' ? params.concept_column : 'none (unlabeled barriers)',
        'probe-architecture-barrier-concept-column')}
      {row('Concepts', concepts && concepts.length ? concepts.join(', ') : 'not recorded',
        'probe-architecture-barrier-concepts', 'The concept each barrier learned, in barrier order.')}
      {row('Per-barrier widths', widths ?? 'not recorded', 'probe-architecture-barrier-widths',
        'Every barrier has this shape: the hidden layer widths, then one output.')}
      {typeof per.activation === 'string' ? row('Per-barrier activation', per.activation, 'probe-architecture-barrier-activation') : null}
      {typeof per.norm === 'string' ? row('Per-barrier normalisation', per.norm, 'probe-architecture-barrier-norm') : null}
      {row('κ (kappa)', value(params.kappa), 'probe-architecture-barrier-kappa',
        'How sharply the barriers are combined: the composed barrier is a soft minimum, closer to the lowest barrier as κ grows.')}
      {row('δ (delta)', value(params.delta), 'probe-architecture-barrier-delta',
        'The margin each barrier is measured against before they are combined (b − δ).')}
      {chosen ? row('Chosen fit', chosen, 'probe-architecture-barrier-fit', "The (ε, λ) the training sweep selected.") : null}
      {typeof params.merge_rule_default === 'string'
        ? row('Default merge rule', params.merge_rule_default, 'probe-architecture-barrier-merge')
        : null}
    </>
  );
}

/** The report's architecture block: type, declared params, parameter count, capabilities. */
export function ProbeArchitectureBlock({
  architecture,
  params,
  parameterCount: count,
  capabilities,
}: {
  architecture?: string | null;
  params?: Record<string, unknown> | null;
  parameterCount?: number | null;
  capabilities?: ProbeCapabilities | null;
}) {
  const type = architecture ?? 'linear';
  const shown = params ?? {};
  const widths = Array.isArray(shown.hidden_widths) ? (shown.hidden_widths as number[]).join(' → ') : null;
  return (
    <dl className="mt-3 grid grid-cols-2 gap-x-4 gap-y-1 text-xs" data-testid="probe-architecture-block">
      <dt className="text-slate-500">Architecture</dt>
      <dd className="font-mono text-slate-300" data-testid="probe-architecture-type">
        {type}
      </dd>
      {widths ? (
        <>
          <dt className="text-slate-500">Hidden widths</dt>
          <dd className="font-mono text-slate-300">{widths}</dd>
        </>
      ) : null}
      {typeof shown.activation === 'string' ? (
        <>
          <dt className="text-slate-500">Activation</dt>
          <dd className="font-mono text-slate-300">{shown.activation}</dd>
        </>
      ) : null}
      {typeof shown.norm === 'string' ? (
        <>
          <dt className="text-slate-500">Normalisation</dt>
          <dd className="font-mono text-slate-300">{shown.norm}</dd>
        </>
      ) : null}
      {type === BARRIER ? <BarrierParamRows params={shown} /> : null}
      <dt className="text-slate-500">Learned parameters</dt>
      <dd className="text-slate-300">{typeof count === 'number' ? count.toLocaleString('en-US') : 'not recorded'}</dd>
      <dt className="text-slate-500">Capabilities</dt>
      <dd className="flex flex-wrap gap-1">
        {capabilities ? <CapabilityChips capabilities={capabilities} /> : <span className="text-slate-500">not recorded</span>}
      </dd>
    </dl>
  );
}
