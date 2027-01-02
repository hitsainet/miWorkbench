/**
 * 054 FR-2 / FTASKS 6.x: the swap demonstration. Saves a recipe (pairs, band layers, alpha, bases, control seed), lists
 * saved demos and their runs. A run needs a recorded control seed and an open gate for interventions; each dispatch
 * shows the intervened and control top-1 rates with their Wilson intervals, n_trials, and whether they separated.
 */
import { useCallback, useEffect, useState } from 'react';
import { jlensApi } from '../../api/jlens';
import type { JLensRate, JLensSwapDemo } from '../../types/jlens';
import { HelpLink } from '../help/HelpLink';
import { blocks, useGate } from './gateState';
import { parseRows, rowSource, VersionSourceInputs } from './WatchlistCard';

const pct = (r?: JLensRate) =>
  r ? `${(r.rate * 100).toFixed(0)}% [${(r.ci95_low * 100).toFixed(0)}–${(r.ci95_high * 100).toFixed(0)}] (${r.hits}/${r.n})` : '—';

/** Why a demo cannot run now, or null. */
export function runBlockedReason(demo: JLensSwapDemo, gateBlocks: boolean): string | null {
  if (demo.control_seed === null || demo.control_seed === undefined) return 'No control seed recorded: the displacement-matched control cannot be reproduced.';
  if (gateBlocks) return 'The gate blocks interventions on this lens.';
  return null;
}

export function SwapDemoCard({ modelId, artifactId }: { modelId: string; artifactId: string | null }) {
  const view = useGate();
  const gateBlocks = blocks(view, 'intervention');
  const [demos, setDemos] = useState<JLensSwapDemo[]>([]);
  const [name, setName] = useState('');
  const [pairs, setPairs] = useState('');
  const [versionId, setVersionId] = useState('');
  const [split, setSplit] = useState('');
  const [layers, setLayers] = useState('');
  const [alpha, setAlpha] = useState('1');
  const [seed, setSeed] = useState('');
  const [message, setMessage] = useState<string | null>(null);
  // G-C: an answer that is not ONE token is refused unless the operator accepts the weaker evidence.
  const [ackMulti, setAckMulti] = useState(false);

  const load = useCallback(async () => {
    try {
      const res = await jlensApi.listSwapDemos(modelId || undefined);
      setDemos(res?.demos ?? []);
    } catch {
      setDemos([]);
    }
  }, [modelId]);
  useEffect(() => {
    void load();
  }, [load]);

  const source = rowSource(versionId, split, parseRows(pairs));
  const seedNum = Number.parseInt(seed, 10);
  const canSave = !!artifactId && !!name.trim() && source !== null && Number.isFinite(seedNum);

  const save = async () => {
    if (!canSave || !artifactId || !source) return;
    setMessage(null);
    try {
      const saved = await jlensApi.saveSwapDemo({
        name: name.trim(),
        model_id: modelId,
        artifact_id: artifactId,
        pair_source: source,
        layers: layers.trim() ? layers.split(',').map((s) => Number.parseInt(s.trim(), 10)).filter(Number.isFinite) : undefined,
        alpha: Number.parseFloat(alpha) || 1,
        control_seed: seedNum,
        ...(ackMulti ? { acknowledge_multi_token: true } : {}),
      });
      const split = saved?.multi_token_answers ?? [];
      setMessage(
        split.length
          ? `Saved, with multi-token answers (first piece scored only): ${split.map((s) => `'${s.answer}' = ${s.n_tokens}`).join(', ')}.`
          : saved?.token_check === 'unavailable'
            ? "Saved. The answers were not checked: the model's vocabulary could not be read."
            : 'Saved.'
      );
      void load();
    } catch (err) {
      setMessage(err instanceof Error ? err.message : 'The demo was refused.');
    }
  };

  const run = async (demo: JLensSwapDemo) => {
    setMessage(null);
    try {
      const res = await jlensApi.runSwapDemo(demo.id, 'auto', ackMulti);
      setMessage(`Run ${res.run_id}: ${res.interventions} interventions started.`);
      void load();
    } catch (err) {
      setMessage(err instanceof Error ? err.message : 'The run was refused.');
    }
  };

  return (
    <section className="rounded-card border border-slate-200 bg-white p-3 dark:border-slate-700 dark:bg-slate-900" data-testid="swap-demo-card">
      <h3 className="mb-2 flex items-center gap-1 text-sm font-medium">
        Swap demonstration <HelpLink topic="jlens-swap-demo" />
      </h3>
      <div className="grid grid-cols-2 gap-2 text-[11px]">
        <input aria-label="Demo name" placeholder="name" value={name} onChange={(e) => setName(e.target.value)} className="rounded-control border px-1" />
        <input aria-label="Control seed" placeholder="control seed (required)" value={seed} onChange={(e) => setSeed(e.target.value)} className="rounded-control border px-1" />
        <input aria-label="Band layers" placeholder="band layers, e.g. 20,21,22" value={layers} onChange={(e) => setLayers(e.target.value)} className="rounded-control border px-1" />
        <input aria-label="Alpha" value={alpha} onChange={(e) => setAlpha(e.target.value)} className="rounded-control border px-1" />
      </div>
      <textarea aria-label="Pairs" rows={3} placeholder='one JSON row per line: {"pair_id","pair_role":"a"|"b","concept","answer","prompt"}'
        value={pairs} onChange={(e) => setPairs(e.target.value)} className="mt-2 w-full rounded-control border font-mono text-[11px]" />
      <VersionSourceInputs what="Pairs" versionId={versionId} split={split} onVersion={setVersionId} onSplit={setSplit} />
      <label className="mt-1 flex items-center gap-1 text-[11px]">
        <input type="checkbox" checked={ackMulti} onChange={(e) => setAckMulti(e.target.checked)}
          data-testid="swap-demo-ack-multi-token" />
        Accept answers that are more than one token (only the first piece is scored: weaker evidence)
      </label>
      <button type="button" onClick={() => void save()} disabled={!canSave}
        className="mt-1 rounded-control bg-emerald-600 px-2 py-1 text-xs text-white disabled:bg-slate-300">
        Save demo
      </button>
      {!artifactId && <p className="text-[11px] text-slate-500">Fit or pick a lens first.</p>}
      {message && <p className="mt-1 text-[11px]">{message}</p>}
      <ul className="mt-2 space-y-2 text-[11px]">
        {demos.map((d) => {
          const reason = runBlockedReason(d, gateBlocks);
          return (
            <li key={d.id} data-testid={`swap-demo-${d.id}`} className="rounded-control border border-slate-200 p-2 dark:border-slate-700">
              <div className="flex items-center gap-2">
                <span className="font-medium">{d.name}</span>
                <span>{d.lens_slug}</span>
                <span>α {d.alpha}</span>
                <button type="button" onClick={() => void run(d)} disabled={reason !== null} title={reason ?? undefined}
                  className="ml-auto rounded-control border px-2 disabled:opacity-50">
                  Run
                </button>
              </div>
              {reason && <p className="text-amber-700">{reason}</p>}
              {d.runs.map((r) => (
                <table key={r.id} className="mt-1 w-full">
                  <thead>
                    <tr><th>group</th><th>basis</th><th>direction</th><th>intervened</th><th>control</th><th>n</th><th>separated</th></tr>
                  </thead>
                  <tbody>
                    {r.dispatches.map((x) => (
                      <tr key={x.task_id}>
                        <td>{x.group}</td><td>{x.basis}</td><td>{x.direction}</td>
                        <td>{pct(x.result?.intervened_top1)}</td>
                        <td>{pct(x.result?.control_top1)}</td>
                        <td>{x.result?.n_trials ?? x.n_trials}</td>
                        <td>{x.result?.state === 'RESULT_EXPIRED' ? 'expired'
                          : x.result?.separated_from_control === undefined ? (x.result?.state ?? 'pending')
                          : x.result.separated_from_control ? 'yes' : 'no'}</td>
                      </tr>
                    ))}
                  </tbody>
                  {r.dispatches.some((x) => x.result?.state === 'RESULT_EXPIRED') && (
                    <caption data-testid={`swap-run-expired-${r.id}`} className="caption-bottom text-left text-amber-700">
                      {r.dispatches.find((x) => x.result?.state === 'RESULT_EXPIRED')?.result?.message
                        ?? 'This run finished before its figures were kept; they cannot be shown. Run the demo again.'}
                    </caption>
                  )}
                </table>
              ))}
            </li>
          );
        })}
      </ul>
    </section>
  );
}
