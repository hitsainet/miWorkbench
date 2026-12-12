/**
 * "Evaluate blends" (ENH-014 PW3c FR-3c.11, sweep B 29): start a blend report of the family on its model, on CPU
 * over stored evidence. Only the fields the operator sets are sent; the server resolves members, views and
 * candidates, and refuses (with the calls that unblock it) when a member lacks stored scores.
 */
import { useState } from 'react';

import { useProbeFamiliesStore } from '../../stores/probeFamiliesStore';
import type { BlendStartBody } from '../../types/probeFamily';

export function BlendEvaluateForm({ behaviourKey, model }: { behaviourKey: string; model: string | null }) {
  const { evaluateBlends, busy } = useProbeFamiliesStore();
  const [seed, setSeed] = useState('0');
  const [folds, setFolds] = useState('');
  const [targetFpr, setTargetFpr] = useState('');
  const input = 'w-20 rounded-control border border-slate-700 bg-slate-900';

  return (
    <form
      aria-label="Evaluate blends"
      className="flex flex-wrap items-end gap-2 text-xs text-slate-300"
      onSubmit={(event) => {
        event.preventDefault();
        const body: BlendStartBody = { behaviour_key: behaviourKey, seed: Number(seed) };
        if (model) body.model = model;
        if (folds.trim()) body.folds = Number(folds);
        if (targetFpr.trim()) body.target_fpr = Number(targetFpr);
        void evaluateBlends(body);
      }}
    >
      <label>
        Seed <input aria-label="Blend seed" className={input} value={seed} onChange={(e) => setSeed(e.target.value)} />
      </label>
      <label>
        Folds{' '}
        <input aria-label="Blend folds" placeholder="default" className={input} value={folds}
          onChange={(e) => setFolds(e.target.value)} />
      </label>
      <label>
        Target false-positive rate{' '}
        <input aria-label="Blend target false-positive rate" placeholder="the behaviour's" className={input}
          value={targetFpr} onChange={(e) => setTargetFpr(e.target.value)} />
      </label>
      <button type="submit" disabled={busy || !/^\d+$/.test(seed.trim())}
        className="rounded-control bg-sky-800 px-2 py-1 text-white disabled:bg-slate-700">
        Evaluate blends
      </button>
    </form>
  );
}
