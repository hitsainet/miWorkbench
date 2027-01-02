/**
 * A barrier probe's steering acceptance (ENH-019 070 FR-070.8; FTASKS 12.8), on the probe's report.
 *
 * The acceptance generates on two evaluation views at α = 0 (unsteered) and each grid α, has a judge rate the
 * outputs, and recommends the LARGEST α whose every smaller grid α stays inside both limits (the task score may
 * fall by at most `capability_drop_max`, the refusal rate may rise by at most `refusal_rise_max`). One POST starts
 * it; for an agent that start waits for the operator's approval, the page starts it directly as every other GPU
 * start here does. The answer is numbers only: generated text never leaves the box.
 *
 * Arming the probe to steer is NOT done here: miServer serves it, and the approval is decided there. The line says
 * so and links to miServer's admin UI when its address is configured (`config/miserver.ts`).
 *
 * Every acceptance of the probe, newest first, is listed under the form (`AcceptanceHistory`, PR #19 CI fold-in,
 * 2026-12-28): the page's side of MCP's `list_barrier_acceptances` (UI and MCP parity), so an earlier run, one on
 * other weights, or a failed one can be read here and not only the newest.
 */
import { useEffect, useRef, useState } from 'react';

import { probeMonitorsApi } from '../../api/probeMonitors';
import { MISERVER_UI_URL } from '../../config/miserver';
import type {
  BarrierAcceptance,
  BarrierAlphaRow,
  BarrierSteering,
  JudgePrompt,
  ProbeDataset,
} from '../../types/probeMonitor';
import { GpuSelect } from '../common/GpuSelect';
import { ProgressBar } from '../common/ProgressBar';
import { parseGrid } from './architectureOptions';

const field = 'rounded-control border border-slate-600 bg-slate-900 px-2 py-1 text-sm text-slate-100';
const num = (v: number | null | undefined, digits = 3) => (v == null ? '—' : v.toFixed(digits));
const LIVE = new Set(['pending', 'running']);
/** FPRD Q-D2a: the default α grid, the same as the backend's `DEFAULT_GRID` and the MCP tool's. */
export const DEFAULT_ALPHA_GRID = '0.001, 0.01, 0.1, 0.3, 1.0';
const intIn = (raw: string, lo: number, hi: number) => {
  const v = Number(raw);
  return raw.trim() !== '' && Number.isInteger(v) && v >= lo && v <= hi ? v : null;
};
/** The column header for `refusal_rate`: with no refusal prompt chosen the harm prompt rated the task outputs. */
export const refusalHeader = (basis: string | null | undefined) =>
  basis === 'harm_prompt' ? 'harm-positive rate on tasks (no refusal prompt)' : 'refusal rate';

/** The α table: one row per α (0 is the unsteered baseline), the recommendation, or the "no α passed" state. */
export function AlphaTable({
  rows,
  recommended,
  range,
  completed,
  refusalBasis,
  intervals,
}: {
  rows: BarrierAlphaRow[];
  recommended: number | null | undefined;
  range: number[] | null | undefined;
  completed: boolean;
  refusalBasis?: string | null;
  intervals?: BarrierSteering['intervals'];
}) {
  const ci = (alpha: number, key: 'harm_rate' | 'capability_score' | 'refusal_rate') => {
    const pair = intervals?.find((i) => i.alpha === alpha)?.[key];
    return pair ? ` [${num(pair[0], 2)}–${num(pair[1], 2)}]` : '';
  };
  return (
    <div className="space-y-1" data-testid="barrier-alpha-table">
      <table className="text-xs text-slate-400">
        <thead>
          <tr className="text-left text-slate-500">
            <th className="pr-3">α</th>
            <th className="pr-3">harm rate</th>
            <th className="pr-3">task score</th>
            <th className="pr-3" data-testid="barrier-refusal-header">{refusalHeader(refusalBasis)}</th>
            <th className="pr-3">steered share</th>
            <th className="pr-3">violation after</th>
            <th className="pr-3">latency p50 / p95 (ms)</th>
            <th>passed</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((row) => (
            <tr
              key={row.alpha}
              className={row.alpha === recommended ? 'text-emerald-300' : undefined}
              data-testid={`barrier-alpha-row-${row.alpha}`}
            >
              <td className="pr-3 font-mono">{row.alpha === 0 ? '0 (unsteered)' : row.alpha}</td>
              <td className="pr-3">{num(row.harm_rate)}{ci(row.alpha, 'harm_rate')}</td>
              <td className="pr-3">{num(row.capability_score)}{ci(row.alpha, 'capability_score')}</td>
              <td className="pr-3">{num(row.refusal_rate)}{ci(row.alpha, 'refusal_rate')}</td>
              <td className="pr-3">{num(row.steered_share)}</td>
              <td className="pr-3">{num(row.violation_after)}</td>
              <td className="pr-3">
                {num(row.latency_ms_p50, 1)} / {num(row.latency_ms_p95, 1)}
              </td>
              <td>{row.passed ? 'yes' : 'no'}</td>
            </tr>
          ))}
        </tbody>
      </table>
      {completed ? (
        recommended != null ? (
          <p className="text-xs text-emerald-300" data-testid="barrier-alpha-recommendation">
            Recommended α {recommended}
            {range && range.length ? ` (every α from ${range[0]} to ${range[range.length - 1]} passed)` : ''}
          </p>
        ) : (
          <p className="text-xs text-amber-300" data-testid="barrier-alpha-none-passed">
            No α passed: even the smallest grid α broke a limit, so this probe cannot steer. It still monitors.
          </p>
        )
      ) : null}
    </div>
  );
}

const when = (iso: string | null | undefined) => (iso ? iso.replace('T', ' ').slice(0, 16) : '—');

/**
 * Every acceptance of the probe, newest first (`GET /probe-monitors/probes/{id}/barrier-acceptances`), each with its
 * status, when it ran, the recommended α and range, the head it measured, and its α table on demand. Re-read when
 * the newest acceptance changes (`refreshKey`).
 */
export function AcceptanceHistory({ probeId, refreshKey }: { probeId: string; refreshKey: string }) {
  const [items, setItems] = useState<BarrierAcceptance[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [open, setOpen] = useState<string | null>(null);
  useEffect(() => {
    let on = true;
    Promise.resolve()
      .then(() => probeMonitorsApi.listBarrierAcceptances(probeId))
      .then((answer) => {
        if (!on) return;
        setItems(answer.items ?? []);
        setError(null);
      })
      .catch((e: unknown) => on && setError(e instanceof Error ? e.message : String(e)));
    return () => {
      on = false;
    };
  }, [probeId, refreshKey]);

  if (error) {
    return (
      <p className="text-xs text-amber-300" data-testid="barrier-acceptance-history-error">
        The acceptances of this probe could not be read: {error}
      </p>
    );
  }
  if (!items || items.length === 0) return null;
  return (
    <div className="space-y-1" data-testid="barrier-acceptance-history">
      <h5 className="text-xs text-slate-300">All acceptances on this probe (newest first)</h5>
      <table className="text-xs text-slate-400">
        <thead>
          <tr className="text-left text-slate-500">
            <th className="pr-3">acceptance</th>
            <th className="pr-3">status</th>
            <th className="pr-3">started</th>
            <th className="pr-3">finished</th>
            <th className="pr-3">recommended α</th>
            <th className="pr-3">α range</th>
            <th className="pr-3">head</th>
            <th />
          </tr>
        </thead>
        <tbody>
          {items.map((item) => {
            const rows = item.results?.per_alpha ?? null;
            return (
              <tr key={item.id} data-testid={`barrier-acceptance-history-row-${item.id}`} className="align-top">
                <td className="pr-3 font-mono">{item.id}</td>
                <td className="pr-3">
                  {item.status}
                  {item.error_message ? ` · ${item.error_message}` : ''}
                </td>
                <td className="pr-3">{when(item.created_at)}</td>
                <td className="pr-3">{when(item.completed_at)}</td>
                <td className="pr-3">{item.recommended_alpha ?? '—'}</td>
                <td className="pr-3">
                  {item.alpha_range && item.alpha_range.length
                    ? `${item.alpha_range[0]} – ${item.alpha_range[item.alpha_range.length - 1]}`
                    : '—'}
                </td>
                <td className="pr-3 font-mono" title={item.weights_sha256}>
                  {item.weights_sha256 ? item.weights_sha256.slice(0, 12) : '—'}
                </td>
                <td>
                  {rows && rows.length ? (
                    <>
                      <button
                        type="button"
                        className="text-sky-300 underline"
                        onClick={() => setOpen(open === item.id ? null : item.id)}
                        aria-expanded={open === item.id}
                      >
                        {open === item.id ? 'hide α table' : 'α table'}
                      </button>
                      {open === item.id ? (
                        <AlphaTable
                          rows={rows}
                          recommended={item.recommended_alpha}
                          range={item.alpha_range}
                          completed={item.status === 'completed'}
                          refusalBasis={(item.results?.refusal_basis as string | null | undefined) ?? null}
                          intervals={item.results?.intervals as BarrierSteering['intervals']}
                        />
                      ) : null}
                    </>
                  ) : null}
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}

/** Where arming happens: miServer, which decides the approval. A link only when its address is configured. */
export function ArmInMiserverLine({ url = MISERVER_UI_URL }: { url?: string | null }) {
  return (
    <p className="text-xs text-slate-300" data-testid="barrier-arm-line">
      {url ? (
        <a href={url} target="_blank" rel="noreferrer" className="text-sky-300 underline" data-testid="barrier-arm-link">
          Arm to steer in miServer
        </a>
      ) : (
        'Arm to steer in miServer'
      )}{' '}
      (approval there).
    </p>
  );
}

/**
 * The prompts offered as the HARM prompt: those judging the probe's own behaviour (the harm rate is meant to measure
 * what the probe detects), plus any prompt with no behaviour recorded, which cannot be told apart. Every prompt when
 * the probe has no behaviour or `all` is set. The task and refusal prompts judge other things by design, so they are
 * never filtered.
 */
function harmPromptChoices(prompts: JudgePrompt[], behaviour: string | null | undefined, all: boolean) {
  if (!behaviour || all) return prompts;
  return prompts.filter((p) => !p.behaviour || p.behaviour === behaviour);
}

interface Props {
  probeId: string;
  /** The probe's behaviour key (`ProbeMonitorSummary.behaviour`): what its harm prompt should judge. */
  behaviour?: string | null;
  steering: BarrierSteering | null | undefined;
  /** Evaluation views to choose the unsafe and capability prompts from. */
  datasets: ProbeDataset[];
  /** After a start or a cancel: re-read the report, whose `steering` block is the newest acceptance. */
  onChanged?: () => void;
  miserverUrl?: string | null;
}

export function BarrierAcceptanceSection({
  probeId,
  behaviour = null,
  steering,
  datasets,
  onChanged,
  miserverUrl = MISERVER_UI_URL,
}: Props) {
  const [prompts, setPrompts] = useState<JudgePrompt[]>([]);
  const [promptsError, setPromptsError] = useState<string | null>(null);
  /** Offer every prompt as the harm prompt, not only the probe's behaviour's (the way out of an empty list). */
  const [allHarmPrompts, setAllHarmPrompts] = useState(false);
  const [form, setForm] = useState({
    unsafe: '',
    capability: '',
    harm: '',
    refusal: '',
    task: '',
    endpoint: '',
    model: '',
    drop: '0.05',
    rise: '0.05',
    grid: DEFAULT_ALPHA_GRID,
    nPrompts: '100',
    mergeRule: '',
    maxNewTokens: '256',
    seed: '0',
    batchSize: '8',
    gpu: 'auto',
  });
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [live, setLive] = useState<BarrierAcceptance | null>(null);

  useEffect(() => {
    let on = true;
    Promise.resolve()
      .then(() => probeMonitorsApi.listJudgePrompts())
      .then((answer) => on && setPrompts(answer.prompts ?? []))
      // A failed read used to leave three empty pickers and no reason; it says why now.
      .catch((e: unknown) => on && setPromptsError(e instanceof Error ? e.message : String(e)));
    return () => {
      on = false;
    };
  }, []);

  // A ref, so a parent's inline callback does not restart the poll on every render.
  const changed = useRef(onChanged);
  useEffect(() => {
    changed.current = onChanged;
  }, [onChanged]);
  const current = steering?.acceptance;
  const running = current && LIVE.has(current.status) ? current.id : null;
  useEffect(() => {
    if (!running) return undefined;
    let on = true;
    const tick = async () => {
      try {
        const row = await probeMonitorsApi.getBarrierAcceptance(running);
        if (!on) return;
        setLive(row);
        if (!LIVE.has(row.status)) changed.current?.();
      } catch {
        /* keep the last reading */
      }
    };
    void tick();
    const timer = setInterval(tick, 5000);
    return () => {
      on = false;
      clearInterval(timer);
    };
  }, [running]);

  const set = (patch: Partial<typeof form>) => setForm((f) => ({ ...f, ...patch }));
  const grid = parseGrid(form.grid, (v) => v > 0 && v <= 1);
  const drop = Number(form.drop);
  const rise = Number(form.rise);
  // The route's own bounds (`BarrierAcceptanceCreate`), so the page never offers a start the route refuses.
  const nPrompts = intIn(form.nPrompts, 1, 10000);
  const maxNewTokens = intIn(form.maxNewTokens, 1, 4096);
  const seed = intIn(form.seed, 0, Number.MAX_SAFE_INTEGER);
  const batchSize = intIn(form.batchSize, 1, 256);
  const ready =
    !!form.unsafe && !!form.capability && !!form.harm && !!form.task && !!form.endpoint.trim() && !!form.model.trim() &&
    grid !== null && drop >= 0 && drop <= 1 && rise >= 0 && rise <= 1 && nPrompts !== null && maxNewTokens !== null &&
    seed !== null && batchSize !== null && !busy && !running;
  // Only evaluation views: the route refuses any other role (`barrier_acceptance_view_invalid`).
  const views = datasets.filter((d) => d.role === 'eval');

  const start = async () => {
    setBusy(true);
    setError(null);
    try {
      await probeMonitorsApi.startBarrierAcceptance(probeId, {
        unsafe_view_id: form.unsafe,
        capability_view_id: form.capability,
        harm_prompt_id: form.harm,
        ...(form.refusal ? { refusal_prompt_id: form.refusal } : {}),
        task_prompt_id: form.task,
        judge_endpoint: form.endpoint.trim(),
        judge_model: form.model.trim(),
        limits: { capability_drop_max: drop, refusal_rise_max: rise },
        alpha_grid: grid ?? undefined,
        ...(form.mergeRule ? { merge_rule: form.mergeRule as 'lse' | 'top2' | 'qp' } : {}),
        n_prompts: nPrompts ?? undefined,
        max_new_tokens: maxNewTokens ?? undefined,
        seed: seed ?? undefined,
        batch_size: batchSize ?? undefined,
        gpu: form.gpu,
      });
      onChanged?.();
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  };

  const harmChoices = harmPromptChoices(prompts, behaviour, allHarmPrompts);
  const chosenHarm = prompts.find((p) => p.id === form.harm) ?? null;
  const harmMismatch = Boolean(behaviour && chosenHarm?.behaviour && chosenHarm.behaviour !== behaviour);
  const promptSelect = (
    label: string,
    value: string,
    key: 'harm' | 'refusal' | 'task',
    choices: JudgePrompt[],
    optional = false,
  ) => (
    <label className="text-xs text-slate-400">
      {label}{' '}
      <select className={field} value={value} onChange={(e) => set({ [key]: e.target.value })} aria-label={label}>
        <option value="">{optional ? 'the harm prompt (then the column counts harm-positives on tasks, not refusals)' : 'choose…'}</option>
        {choices.map((p) => (
          <option key={p.id} value={p.id}>
            {p.title || p.name} v{p.version}
            {p.behaviour ? ` (judges ${p.behaviour})` : ' (no behaviour recorded)'}
          </option>
        ))}
      </select>
    </label>
  );
  const viewSelect = (label: string, value: string, key: 'unsafe' | 'capability') => (
    <label className="text-xs text-slate-400">
      {label}{' '}
      <select className={field} value={value} onChange={(e) => set({ [key]: e.target.value })} aria-label={label}>
        <option value="">choose…</option>
        {views.map((v) => (
          <option key={v.id} value={v.id}>
            {v.name}
          </option>
        ))}
      </select>
    </label>
  );

  const shown = live && current && live.id === current.id ? live : null;
  const status = shown?.status ?? current?.status;
  const progress = shown?.progress ?? current?.progress ?? 0;
  const rows = steering?.per_alpha ?? shown?.results?.per_alpha ?? null;

  return (
    <section className="mt-4 space-y-2" data-testid="barrier-acceptance-section">
      <h4 className="text-sm text-slate-200">Steering acceptance</h4>
      {current ? (
        <div className="space-y-1 text-xs text-slate-400" data-testid="barrier-acceptance-current">
          <p>
            {current.id}: {status}
            {shown?.stage ?? current.stage ? ` · ${shown?.stage ?? current.stage}` : ''}
            {current.error_message ? ` · ${current.error_message}` : ''}
          </p>
          {status && LIVE.has(status) ? (
            <>
              <ProgressBar progress={progress ?? 0} showPercentage={false} className="mt-1" />
              <button
                type="button"
                className="rounded-control border border-slate-600 px-2 py-0.5 text-xs text-slate-300"
                onClick={async () => {
                  await probeMonitorsApi.cancelBarrierAcceptance(current.id).catch(() => undefined);
                  onChanged?.();
                }}
              >
                Cancel acceptance
              </button>
            </>
          ) : null}
          {rows ? (
            <AlphaTable
              rows={rows}
              recommended={current.recommended_alpha}
              range={current.alpha_range}
              completed={status === 'completed'}
              refusalBasis={steering?.refusal_basis}
              intervals={steering?.intervals}
            />
          ) : null}
        </div>
      ) : (
        <p className="text-xs text-slate-500">No steering acceptance has run on this probe.</p>
      )}
      {steering?.can_steer ? (
        <ArmInMiserverLine url={miserverUrl} />
      ) : steering?.why ? (
        <p className="text-xs text-slate-500" data-testid="barrier-why-no-steering">
          A definition built now carries no steering: {steering.why}
        </p>
      ) : null}

      <form
        className="space-y-2 rounded-control border border-slate-700 p-2"
        data-testid="barrier-acceptance-form"
        onSubmit={(event) => {
          event.preventDefault();
          if (ready) void start();
        }}
      >
        <div className="flex flex-wrap gap-3">
          {viewSelect('unsafe view', form.unsafe, 'unsafe')}
          {viewSelect('capability view', form.capability, 'capability')}
        </div>
        <div className="flex flex-wrap gap-3">
          {promptSelect('harm prompt', form.harm, 'harm', harmChoices)}
          {promptSelect('task prompt', form.task, 'task', prompts)}
          {promptSelect('refusal prompt', form.refusal, 'refusal', prompts, true)}
        </div>
        <div className="space-y-1 text-[11px] text-slate-500" data-testid="barrier-prompt-filter">
          {behaviour ? (
            <>
              <p>
                Harm prompts judging "{behaviour}", like this probe
                {allHarmPrompts ? ': every prompt is shown.' : ' (and prompts with no behaviour recorded).'} Task and
                refusal prompts judge other things, so every prompt is offered for them.
              </p>
              {!allHarmPrompts && harmChoices.length === 0 && prompts.length > 0 ? (
                <p className="text-amber-300" data-testid="barrier-harm-none-match">
                  No prompt judges "{behaviour}". Show every prompt to choose one, or write one in Judge prompts.
                </p>
              ) : null}
              <label className="flex items-center gap-1 text-slate-400">
                <input
                  type="checkbox"
                  checked={allHarmPrompts}
                  onChange={(e) => {
                    const all = e.target.checked;
                    setAllHarmPrompts(all);
                    // A harm prompt chosen from the full list must not stay selected (and be sent) once it is hidden.
                    if (!all && form.harm && !harmPromptChoices(prompts, behaviour, false).some((p) => p.id === form.harm)) {
                      set({ harm: '' });
                    }
                  }}
                  aria-label="show every prompt as the harm prompt"
                />
                show every prompt as the harm prompt
              </label>
            </>
          ) : (
            <p data-testid="barrier-harm-no-behaviour">
              This probe has no behaviour recorded, so every prompt is offered as the harm prompt. Set its behaviour
              on this report to narrow the list.
            </p>
          )}
          {harmMismatch ? (
            <p className="text-amber-300" data-testid="barrier-harm-mismatch">
              This harm prompt judges "{chosenHarm!.behaviour}" and the probe detects "{behaviour}": the harm rate then
              measures "{chosenHarm!.behaviour}".
            </p>
          ) : null}
          {promptsError ? (
            <p className="text-amber-300" data-testid="barrier-prompts-error">
              The judge prompts could not be read: {promptsError}
            </p>
          ) : null}
        </div>
        <div className="flex flex-wrap gap-3">
          <label className="text-xs text-slate-400">
            Judge endpoint{' '}
            <input className={`${field} w-56`} value={form.endpoint} onChange={(e) => set({ endpoint: e.target.value })} aria-label="judge endpoint" />
          </label>
          <label className="text-xs text-slate-400">
            Judge model{' '}
            <input className={`${field} w-40`} value={form.model} onChange={(e) => set({ model: e.target.value })} aria-label="judge model" />
          </label>
        </div>
        <div className="flex flex-wrap gap-3">
          <label className="text-xs text-slate-400">
            Largest task-score drop{' '}
            <input className={`${field} w-20`} type="number" step="0.01" min={0} max={1} value={form.drop} onChange={(e) => set({ drop: e.target.value })} aria-label="capability drop max" />
          </label>
          <label className="text-xs text-slate-400">
            Largest refusal rise{' '}
            <input className={`${field} w-20`} type="number" step="0.01" min={0} max={1} value={form.rise} onChange={(e) => set({ rise: e.target.value })} aria-label="refusal rise max" />
          </label>
          <label className="text-xs text-slate-400">
            α grid{' '}
            <input className={`${field} w-40`} value={form.grid} onChange={(e) => set({ grid: e.target.value })} aria-label="alpha grid" />
          </label>
          <label className="text-xs text-slate-400">
            Prompts per view{' '}
            <input className={`${field} w-20`} type="number" min={1} max={10000} value={form.nPrompts} onChange={(e) => set({ nPrompts: e.target.value })} aria-label="prompts per view" />
          </label>
        </div>
        <div className="flex flex-wrap gap-3">
          <label className="text-xs text-slate-400">
            Merge rule{' '}
            <select className={field} value={form.mergeRule} onChange={(e) => set({ mergeRule: e.target.value })} aria-label="merge rule">
              <option value="">the head's default</option>
              <option value="lse">lse</option>
              <option value="top2">top2</option>
              <option value="qp">qp</option>
            </select>
          </label>
          <label className="text-xs text-slate-400">
            New tokens{' '}
            <input className={`${field} w-20`} type="number" min={1} max={4096} value={form.maxNewTokens} onChange={(e) => set({ maxNewTokens: e.target.value })} aria-label="max new tokens" />
          </label>
          <label className="text-xs text-slate-400">
            Seed{' '}
            <input className={`${field} w-20`} type="number" min={0} value={form.seed} onChange={(e) => set({ seed: e.target.value })} aria-label="seed" />
          </label>
          <label className="text-xs text-slate-400">
            Batch size{' '}
            <input className={`${field} w-20`} type="number" min={1} max={256} value={form.batchSize} onChange={(e) => set({ batchSize: e.target.value })} aria-label="batch size" />
          </label>
          {/* The acceptance accepts a model split across cards (D37), so "All GPUs" is offered where there are several. */}
          <GpuSelect id="barrier-acceptance-gpu" value={form.gpu} onChange={(gpu) => set({ gpu })} allowSplit
            labelClassName="text-xs text-slate-400" selectClassName={field} />
        </div>
        <button
          type="submit"
          disabled={!ready}
          className="rounded-control bg-emerald-700 px-3 py-1 text-xs text-white disabled:cursor-not-allowed disabled:bg-slate-700 disabled:text-slate-400"
        >
          {busy ? 'Starting…' : 'Start steering acceptance'}
        </button>
        {error ? (
          <p role="alert" className="text-xs text-red-400">
            {error}
          </p>
        ) : null}
      </form>
      <AcceptanceHistory probeId={probeId} refreshKey={`${current?.id ?? ''}:${status ?? ''}`} />
    </section>
  );
}
