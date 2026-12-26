/**
 * Attention mode (ENH-014 FR-3c.7, A 88; the twin of `jlens_attention_readout`, BR-015).
 *
 * What each head of one layer reads with (Q/K/V) and writes (O), as tokens. WEIGHTS ONLY:
 * the server reads each projection from the checkpoint, runs no forward pass and takes no
 * graphics card, so this is a synchronous call with no task to poll or cancel. A singular
 * vector has no sign, so both ends are shown. Opened from the "Attention" tab beside the
 * lens modes; it needs a model, not a readout.
 */

import { useState } from 'react';
import { Loader2 } from 'lucide-react';
import { jlensApi } from '../../api/jlens';
import { READOUT_NOT_CAUSAL } from '../../config/jspaceClaims';
import { displayToken } from './utils';
import type { JLensAttentionReadout } from '../../types/jlens';

function intList(raw: string): number[] | null | undefined {
  if (raw.trim() === '') return undefined;
  const parts = raw.split(/[,\s]+/).filter(Boolean).map((p) => Number.parseInt(p, 10));
  return parts.some((n) => Number.isNaN(n) || n < 0) ? null : parts;
}

interface AttentionReadoutCardProps {
  modelId: string;
  /** The model's layer count when known, to bound the layer field. */
  nLayers?: number | null;
}

export function AttentionReadoutCard({ modelId, nLayers }: AttentionReadoutCardProps) {
  const [layer, setLayer] = useState('0');
  const [headsRaw, setHeadsRaw] = useState('');
  const [matricesRaw, setMatricesRaw] = useState('');
  const [components, setComponents] = useState(1);
  const [topK, setTopK] = useState(8);
  const [busy, setBusy] = useState(false);
  const [answer, setAnswer] = useState<JLensAttentionReadout | null>(null);
  const [error, setError] = useState<string | null>(null);

  const layerValue = Number.parseInt(layer, 10);
  const heads = intList(headsRaw);
  const matrices = matricesRaw.split(/[,\s]+/).map((m) => m.trim()).filter(Boolean);
  const blocked = !modelId
    ? 'Select a model first.'
    : Number.isNaN(layerValue) || layerValue < 0 || (nLayers ? layerValue >= nLayers : false)
      ? `The layer must be 0 to ${nLayers ? nLayers - 1 : 'the last layer'}.`
      : heads === null
        ? 'Heads must be non-negative integers.'
        : heads && heads.length > 64
          ? 'At most 64 heads.'
          : matrices.length > 8
            ? 'At most 8 projections.'
            : !(components >= 1 && components <= 3)
              ? 'Components must be 1 to 3.'
              : !(topK >= 1 && topK <= 64)
                ? 'Tokens per end must be 1 to 64.'
                : null;

  const read = async () => {
    if (blocked) return;
    setBusy(true);
    setError(null);
    setAnswer(null);
    try {
      setAnswer(
        await jlensApi.attentionReadout({
          model_id: modelId,
          layer: layerValue,
          ...(heads ? { heads } : {}),
          ...(matrices.length ? { matrices } : {}),
          components,
          top_k: topK,
        })
      );
    } catch (err) {
      setError(err instanceof Error ? err.message : 'The attention readout was refused.');
    } finally {
      setBusy(false);
    }
  };

  return (
    <section
      className="rounded-card border border-slate-200 bg-white p-3 dark:border-slate-700 dark:bg-slate-800"
      data-testid="jlens-attention"
    >
      <div className="mb-2 flex flex-wrap items-center gap-2">
        <span className="text-xs font-medium text-slate-600 dark:text-slate-400">Attention heads</span>
        <span className="text-[10px] text-slate-500 dark:text-slate-500">
          rung 0 · weights only, no forward pass and no graphics card
        </span>
      </div>
      <div className="flex flex-wrap items-end gap-2">
        {[
          { id: 'jlens-attn-layer', label: 'Layer', value: layer, set: setLayer, width: 'w-16' },
          { id: 'jlens-attn-heads', label: 'Heads (blank: all)', value: headsRaw, set: setHeadsRaw, width: 'w-28' },
          { id: 'jlens-attn-matrices', label: 'Projections (blank: all)', value: matricesRaw, set: setMatricesRaw, width: 'w-36' },
        ].map((f) => (
          <label key={f.id} htmlFor={f.id} className="flex flex-col gap-1 text-[11px] text-slate-600 dark:text-slate-400">
            {f.label}
            <input
              id={f.id}
              type="text"
              value={f.value}
              onChange={(e) => f.set(e.target.value)}
              className={`${f.width} rounded-control border border-slate-300 bg-white px-2 py-1 text-xs text-slate-900 dark:border-slate-600 dark:bg-slate-900 dark:text-slate-100`}
            />
          </label>
        ))}
        <label htmlFor="jlens-attn-components" className="flex flex-col gap-1 text-[11px] text-slate-600 dark:text-slate-400">
          Components (1 to 3)
          <input
            id="jlens-attn-components"
            type="number"
            min={1}
            max={3}
            value={components}
            onChange={(e) => setComponents(Number.parseInt(e.target.value, 10))}
            className="w-16 rounded-control border border-slate-300 bg-white px-2 py-1 text-xs text-slate-900 dark:border-slate-600 dark:bg-slate-900 dark:text-slate-100"
          />
        </label>
        <label htmlFor="jlens-attn-topk" className="flex flex-col gap-1 text-[11px] text-slate-600 dark:text-slate-400">
          Tokens per end
          <input
            id="jlens-attn-topk"
            type="number"
            min={1}
            max={64}
            value={topK}
            onChange={(e) => setTopK(Number.parseInt(e.target.value, 10))}
            className="w-16 rounded-control border border-slate-300 bg-white px-2 py-1 text-xs text-slate-900 dark:border-slate-600 dark:bg-slate-900 dark:text-slate-100"
          />
        </label>
        <button
          type="button"
          onClick={() => void read()}
          disabled={busy || Boolean(blocked)}
          title={blocked ?? undefined}
          className="rounded-control bg-emerald-600 px-3 py-1.5 text-xs font-medium text-white hover:bg-emerald-700 disabled:cursor-not-allowed disabled:bg-slate-300 dark:disabled:bg-slate-700"
        >
          {busy ? (
            <span className="flex items-center gap-1">
              <Loader2 className="h-3 w-3 animate-spin" /> Reading…
            </span>
          ) : (
            'Read attention'
          )}
        </button>
      </div>
      {blocked && modelId && <p className="mt-1 text-[11px] text-amber-700 dark:text-amber-400">{blocked}</p>}
      {error && (
        <p className="mt-1 text-[11px] text-red-600 dark:text-red-400" role="alert">{error}</p>
      )}
      {answer && (
        <div className="mt-2 space-y-2" data-testid="jlens-attention-result">
          {Object.entries(answer.matrices).map(([name, m]) => (
            <div key={name}>
              <p className="text-[11px] font-medium text-slate-700 dark:text-slate-300">
                {name} · {m.side} · {m.n_heads} heads
              </p>
              <ul className="space-y-0.5">
                {m.heads.map((h) => (
                  <li key={`${h.head}:${h.component}`} className="font-mono text-[10px] text-slate-600 dark:text-slate-400">
                    head {h.head} c{h.component} ({(h.energy_fraction * 100).toFixed(1)}%):{' '}
                    {h.toward_tokens.map(displayToken).join(' ')} ⟷ {h.away_tokens.map(displayToken).join(' ')}
                  </li>
                ))}
              </ul>
            </div>
          ))}
          <p className="text-[10px] text-slate-500 dark:text-slate-500">
            Rung {answer.evidence_rung} · {answer.lens_type}. {READOUT_NOT_CAUSAL}
          </p>
        </div>
      )}
    </section>
  );
}
