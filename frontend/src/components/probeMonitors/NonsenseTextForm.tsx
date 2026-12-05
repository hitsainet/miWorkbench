/**
 * "Make nonsense-text set" (ENH-014 PW3c FR-3c.12, sweep B 56). Rung 2 needs few false alarms at the bar on a
 * nonsense-text set; this generates one on CPU (seeded: the same rows and seed give the same set) and registers its
 * `nonsense_text` view, every row a negative. Without a prose dataset the shuffled-prose kind is skipped, and the
 * server says so in its next step. The fields left blank are not sent.
 */
import { useState } from 'react';

import { probeMonitorsApi, type NonsenseTextBody, type NonsenseTextCreated } from '../../api/probeMonitors';

export function NonsenseTextForm({ onCreated }: { onCreated: () => void }) {
  const [rows, setRows] = useState('2000');
  const [seed, setSeed] = useState('0');
  const [name, setName] = useState('');
  const [busy, setBusy] = useState(false);
  const [made, setMade] = useState<NonsenseTextCreated | null>(null);
  const [error, setError] = useState<string | null>(null);
  const valid = /^\d+$/.test(rows.trim()) && Number(rows) >= 100 && Number(rows) <= 50_000 && /^\d+$/.test(seed.trim());
  const input = 'w-24 rounded-control border border-slate-600 bg-slate-900 px-2 py-1 text-xs text-slate-100';

  return (
    <form
      aria-label="Make a nonsense-text set"
      className="flex flex-wrap items-end gap-2 rounded-card border border-slate-700 bg-slate-900/60 p-3 text-xs text-slate-300"
      onSubmit={async (event) => {
        event.preventDefault();
        const body: NonsenseTextBody = { rows: Number(rows), seed: Number(seed) };
        if (name.trim()) body.name = name.trim();
        setBusy(true);
        setError(null);
        setMade(null);
        try {
          setMade(await probeMonitorsApi.createNonsenseText(body));
          onCreated();
        } catch (e) {
          setError(e instanceof Error ? e.message : String(e));
        } finally {
          setBusy(false);
        }
      }}
    >
      <p className="w-full text-slate-400">
        A nonsense-text set: rung 2 needs few false alarms at the probe&apos;s bar on one. Made on the CPU, every row a negative.
      </p>
      <label>
        Rows <input aria-label="Nonsense rows" className={input} value={rows} onChange={(e) => setRows(e.target.value)} />
      </label>
      <label>
        Seed <input aria-label="Nonsense seed" className={input} value={seed} onChange={(e) => setSeed(e.target.value)} />
      </label>
      <label>
        Name{' '}
        <input aria-label="Nonsense set name" placeholder="default from seed and rows" className="w-56 rounded-control border border-slate-600 bg-slate-900 px-2 py-1 text-xs text-slate-100"
          value={name} onChange={(e) => setName(e.target.value)} />
      </label>
      <button type="submit" disabled={busy || !valid} className="rounded-control bg-violet-800 px-2 py-1 text-white disabled:bg-slate-700">
        {busy ? 'Making…' : 'Make nonsense-text set'}
      </button>
      {made ? (
        <p role="status" className="w-full text-emerald-300" data-testid="nonsense-made">
          Made {made.dataset.name}{made.view ? `, view ${made.view.id}` : ''}. {made.next}
        </p>
      ) : null}
      {error ? <p role="alert" className="w-full text-red-400">{error}</p> : null}
    </form>
  );
}
