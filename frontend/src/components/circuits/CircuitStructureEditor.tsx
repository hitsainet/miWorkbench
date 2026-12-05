/**
 * Edit a circuit's structure (ENH-014 FR-3c.1, sweep A 24 / A 25 / A 26): member strengths, edge removal,
 * granularity, the per-layer SAE (the field that makes an export servable; a null-SAE circuit is repaired
 * here) and the dial envelope (intensity inside [lo, hi]).
 *
 * The PATCH carries EXACTLY the field groups the operator changed, plus `expected_version` so a validation
 * write that landed meanwhile answers 409 instead of being clobbered. It never carries `faithfulness`
 * (measured, not edited: FR-3b.13). A whole group is sent when any part of it changed, because the route
 * replaces the list: `members` with every member (only strengths edited), `edges` without the removed ones,
 * `saes` with unchanged entries as they were and each re-picked layer as `{layer, mistudio_sae_id}` (the
 * old entry's shape fields described the old SAE, so they are not carried onto a new one).
 */

import { useEffect, useMemo, useState } from 'react';
import { Check, SlidersHorizontal, X as XIcon } from 'lucide-react';
import { circuitsApi } from '../../api/circuits';
import { APIError } from '../../api/client';
import { useSAEsStore } from '../../stores/saesStore';
import { SAEStatus } from '../../types/sae';
import type { Circuit, CircuitSAERef, CircuitUpdateBody } from '../../types/circuits';

const INPUT =
  'rounded-control bg-white dark:bg-slate-800 border border-slate-300 dark:border-slate-600 px-2 py-1 text-xs text-slate-900 dark:text-slate-100';
const LABEL = 'block text-[11px] text-slate-600 dark:text-slate-400 mb-0.5';

const saeIdOf = (ref: CircuitSAERef | undefined): string =>
  (ref?.mistudio_sae_id ?? ref?.sae_id ?? '') || '';

const edgeEnd = (n: { layer: number; feature_idx?: number; cluster_profile_id?: string }) =>
  `L${n.layer}:${n.feature_idx != null ? `f${n.feature_idx}` : (n.cluster_profile_id ?? '?')}`;

interface Budget { intensity: number; lo: number; hi: number }

function budgetOf(circuit: Circuit): Budget {
  const b = (circuit.budget ?? {}) as { intensity?: number; intensity_range?: number[] };
  const range = Array.isArray(b.intensity_range) && b.intensity_range.length === 2 ? b.intensity_range : [0, 2];
  return { intensity: typeof b.intensity === 'number' ? b.intensity : 1, lo: range[0], hi: range[1] };
}

function circuitLayers(circuit: Circuit): number[] {
  const layers = new Set<number>();
  for (const s of circuit.saes) if (typeof s.layer === 'number') layers.add(s.layer);
  for (const m of circuit.members) layers.add(m.layer);
  return [...layers].sort((a, b) => a - b);
}

export function CircuitStructureEditor({ circuit, onSaved }: {
  circuit: Circuit;
  onSaved: (updated: Circuit) => void;
}) {
  const [open, setOpen] = useState(false);
  const [strengths, setStrengths] = useState<string[]>([]);
  const [removed, setRemoved] = useState<Set<number>>(new Set());
  const [granularity, setGranularity] = useState<Circuit['granularity']>(circuit.granularity);
  const [saeDraft, setSaeDraft] = useState<Record<number, string>>({});
  const [intensity, setIntensity] = useState('');
  const [lo, setLo] = useState('');
  const [hi, setHi] = useState('');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);

  const saes = useSAEsStore((s) => s.saes);
  const fetchSAEs = useSAEsStore((s) => s.fetchSAEs);
  useEffect(() => {
    if (open && saes.length === 0) void fetchSAEs();
  }, [open, saes.length, fetchSAEs]);
  const readySaes = useMemo(() => saes.filter((s) => s.status === SAEStatus.READY), [saes]);

  const layers = circuitLayers(circuit);
  const original = budgetOf(circuit);

  const start = () => {
    setStrengths(circuit.members.map((m) => (m.feature ? String(m.feature.strength) : '')));
    setRemoved(new Set());
    setGranularity(circuit.granularity);
    setSaeDraft(Object.fromEntries(layers.map((L) => [L, saeIdOf(circuit.saes.find((s) => s.layer === L))])));
    setIntensity(String(original.intensity));
    setLo(String(original.lo));
    setHi(String(original.hi));
    setError(null);
    setNotice(null);
    setOpen(true);
  };

  /** The PATCH body: only the changed groups, or an error string. */
  const buildBody = (): CircuitUpdateBody | string => {
    const body: CircuitUpdateBody = {};

    let membersChanged = false;
    for (let i = 0; i < circuit.members.length; i++) {
      const m = circuit.members[i];
      if (m.member_kind !== 'feature_ref' || !m.feature) continue;
      const v = Number(strengths[i]);
      if (strengths[i] === '' || !Number.isFinite(v) || v < -300 || v > 300) {
        return `Strength of L${m.layer} #${m.feature.feature_idx} must be a number in [-300, 300].`;
      }
      if (v !== m.feature.strength) membersChanged = true;
    }
    if (membersChanged) {
      body.members = circuit.members.map((m, i) => (m.member_kind === 'feature_ref' && m.feature
        ? { ...m, feature: { ...m.feature, strength: Number(strengths[i]) } }
        : m));
    }

    if (removed.size > 0) body.edges = circuit.edges.filter((_, i) => !removed.has(i));

    if (granularity !== circuit.granularity) body.granularity = granularity;

    const changedLayers = layers.filter((L) => (saeDraft[L] ?? '') !== saeIdOf(circuit.saes.find((s) => s.layer === L)));
    if (changedLayers.length > 0) {
      const missing = layers.filter((L) => !saeDraft[L]);
      if (missing.length > 0) {
        return `Pick an SAE for every layer: ${missing.map((L) => `L${L}`).join(', ')} has none, so it cannot be served.`;
      }
      body.saes = layers.map((L) => {
        const ref = circuit.saes.find((s) => s.layer === L);
        return ref && !changedLayers.includes(L) ? ref : { layer: L, mistudio_sae_id: saeDraft[L] };
      });
    }

    const b = { intensity: Number(intensity), lo: Number(lo), hi: Number(hi) };
    if (b.intensity !== original.intensity || b.lo !== original.lo || b.hi !== original.hi) {
      if (![b.intensity, b.lo, b.hi].every(Number.isFinite) || [intensity, lo, hi].some((x) => x.trim() === '')) {
        return 'The dial envelope needs three numbers.';
      }
      if (b.lo < 0 || b.lo > b.hi) return 'The dial range must be ordered: 0 ≤ lowest ≤ highest.';
      if (b.intensity < 0 || b.intensity > 2) return 'The dial (intensity) must be in [0, 2].';
      body.budget = { ...(circuit.budget ?? {}), intensity: b.intensity, intensity_range: [b.lo, b.hi] };
    }
    return body;
  };

  const save = () => {
    setError(null);
    setNotice(null);
    const built = buildBody();
    if (typeof built === 'string') { setError(built); return; }
    if (Object.keys(built).length === 0) { setNotice('Nothing changed.'); return; }
    setBusy(true);
    circuitsApi.update(circuit.id, { ...built, expected_version: circuit.version })
      .then((updated) => { setOpen(false); onSaved(updated); })
      .catch((e) => setError(e instanceof APIError && e.status === 409
        ? 'This circuit changed since you opened it (a validation pass may have run). Reload and re-apply your edit.'
        : String(e.detail ?? e.message ?? e)))
      .finally(() => setBusy(false));
  };

  if (!open) {
    return (
      <button
        onClick={start}
        className="flex items-center gap-1.5 rounded-control bg-slate-100 dark:bg-slate-700 hover:bg-slate-200 dark:hover:bg-slate-600 px-2.5 py-1 text-[11px] text-slate-900 dark:text-slate-100"
        title="Edit member strengths, edges, granularity, the SAE per layer and the dial envelope"
      >
        <SlidersHorizontal className="w-3 h-3" /> Edit structure
      </button>
    );
  }

  const cliff = circuit.calibration?.cliff;
  const hiNum = Number(hi);

  return (
    <div className="rounded-control border border-slate-300 dark:border-slate-700 p-3 space-y-3" data-testid="circuit-structure-editor">
      <h4 className="text-xs font-medium text-slate-700 dark:text-slate-300">Edit structure</h4>

      <div>
        <h5 className="text-[11px] font-medium text-slate-600 dark:text-slate-400 mb-1">Member strengths</h5>
        <p className="text-[11px] text-slate-500 mb-1">
          Strength is what steers: about 0.15 × the feature&apos;s real max activation per member.
        </p>
        <div className="space-y-1">
          {circuit.members.map((m, i) => (m.member_kind === 'feature_ref' && m.feature ? (
            <label key={i} className="flex items-center gap-2 text-xs text-slate-700 dark:text-slate-300">
              <span className="font-mono w-24 shrink-0">L{m.layer} #{m.feature.feature_idx}</span>
              <span className="flex-1 truncate">{m.feature.label ?? ''}</span>
              <input
                type="number"
                step="any"
                className={`${INPUT} w-24`}
                aria-label={`Strength of L${m.layer} #${m.feature.feature_idx}`}
                value={strengths[i] ?? ''}
                onChange={(e) => setStrengths((s) => s.map((x, j) => (j === i ? e.target.value : x)))}
              />
            </label>
          ) : (
            <p key={i} className="text-[11px] text-slate-500">
              L{m.layer} cluster {m.cluster_name ?? m.cluster_profile_id}: strengths live on its cluster profile.
            </p>
          )))}
        </div>
      </div>

      {circuit.edges.length > 0 && (
        <div>
          <h5 className="text-[11px] font-medium text-slate-600 dark:text-slate-400 mb-1">Edges</h5>
          <div className="space-y-0.5">
            {circuit.edges.map((e, i) => {
              const name = `${edgeEnd(e.up)} → ${edgeEnd(e.down)}`;
              return (
                <label key={i} className="flex items-center gap-2 text-xs text-slate-700 dark:text-slate-300">
                  <input
                    type="checkbox"
                    aria-label={`Remove edge ${name}`}
                    checked={removed.has(i)}
                    onChange={(ev) => setRemoved((r) => {
                      const next = new Set(r);
                      if (ev.target.checked) next.add(i); else next.delete(i);
                      return next;
                    })}
                  />
                  <span className={`font-mono ${removed.has(i) ? 'line-through text-slate-500' : ''}`}>{name}</span>
                  <span className="text-slate-500">{e.type} · rung {e.rung}</span>
                </label>
              );
            })}
          </div>
          {removed.size > 0 && (
            <p className="text-[11px] text-amber-300 mt-1">
              Removing an edge drops its evidence (rung, effect size, manifest link) from this circuit.
            </p>
          )}
        </div>
      )}

      <div className="flex flex-wrap gap-3">
        <div>
          <label htmlFor={`granularity-${circuit.id}`} className={LABEL}>Granularity</label>
          <select
            id={`granularity-${circuit.id}`}
            className={INPUT}
            value={granularity}
            onChange={(e) => setGranularity(e.target.value as Circuit['granularity'])}
          >
            <option value="feature">feature</option>
            <option value="cluster">cluster</option>
          </select>
        </div>
      </div>

      <div>
        <h5 className="text-[11px] font-medium text-slate-600 dark:text-slate-400 mb-1">SAE per layer</h5>
        <p className="text-[11px] text-slate-500 mb-1">
          The export names these SAEs; a layer with no SAE cannot be served by miServer.
        </p>
        <div className="space-y-1">
          {layers.map((L) => {
            const current = saeIdOf(circuit.saes.find((s) => s.layer === L));
            const options = readySaes.filter((s) => s.layer == null || s.layer === L);
            return (
              <div key={L} className="flex items-center gap-2">
                <label htmlFor={`sae-${circuit.id}-${L}`} className="font-mono text-xs text-slate-600 dark:text-slate-400 w-10">
                  L{L}
                </label>
                <select
                  id={`sae-${circuit.id}-${L}`}
                  aria-label={`SAE for layer ${L}`}
                  className={`${INPUT} flex-1`}
                  value={saeDraft[L] ?? ''}
                  onChange={(e) => setSaeDraft((d) => ({ ...d, [L]: e.target.value }))}
                >
                  <option value="">{current ? 'Select an SAE…' : 'No SAE (cannot be served)'}</option>
                  {current && !options.some((s) => s.id === current) && (
                    <option value={current}>{current} (current)</option>
                  )}
                  {options.map((s) => (
                    <option key={s.id} value={s.id}>{s.name}{s.layer != null ? ` (L${s.layer})` : ''}</option>
                  ))}
                </select>
              </div>
            );
          })}
        </div>
      </div>

      <div>
        <h5 className="text-[11px] font-medium text-slate-600 dark:text-slate-400 mb-1">Dial envelope</h5>
        <div className="flex flex-wrap gap-3">
          <div>
            <label htmlFor={`intensity-${circuit.id}`} className={LABEL}>Dial (intensity)</label>
            <input id={`intensity-${circuit.id}`} type="number" step="any" min={0} max={2}
              className={`${INPUT} w-24`} value={intensity} onChange={(e) => setIntensity(e.target.value)} />
          </div>
          <div>
            <label htmlFor={`range-lo-${circuit.id}`} className={LABEL}>Lowest dial</label>
            <input id={`range-lo-${circuit.id}`} type="number" step="any" min={0}
              className={`${INPUT} w-24`} value={lo} onChange={(e) => setLo(e.target.value)} />
          </div>
          <div>
            <label htmlFor={`range-hi-${circuit.id}`} className={LABEL}>Highest dial</label>
            <input id={`range-hi-${circuit.id}`} type="number" step="any" min={0}
              className={`${INPUT} w-24`} value={hi} onChange={(e) => setHi(e.target.value)} />
          </div>
        </div>
        <p className="text-[11px] text-slate-500 mt-1">
          miServer clamps the served dial to this range; the dial is moved inside it if it falls outside.
        </p>
        {cliff != null && Number.isFinite(hiNum) && hiNum > cliff && (
          <p className="text-[11px] text-amber-300 mt-1">
            The highest dial is above the calibrated cliff ({cliff.toFixed(2)}): the served dial could reach
            output that is no longer correct.
          </p>
        )}
      </div>

      {error && <p className="text-[11px] text-red-300">{error}</p>}
      {notice && <p className="text-[11px] text-slate-500">{notice}</p>}

      <div className="flex gap-2">
        <button onClick={save} disabled={busy}
          className="flex items-center gap-1 rounded-control bg-emerald-600 px-2 py-1 text-xs text-white disabled:opacity-50">
          <Check className="w-3 h-3" /> {busy ? 'Saving…' : 'Save structure'}
        </button>
        <button onClick={() => setOpen(false)} disabled={busy}
          className="flex items-center gap-1 rounded-control bg-slate-100 dark:bg-slate-700 px-2 py-1 text-xs text-slate-800 dark:text-slate-200">
          <XIcon className="w-3 h-3" /> Discard
        </button>
      </div>
    </div>
  );
}

export default CircuitStructureEditor;
