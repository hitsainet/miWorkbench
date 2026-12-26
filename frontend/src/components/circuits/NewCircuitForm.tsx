/**
 * "New circuit": hand-assemble a circuit (ENH-014 FR-3c.1, sweep A 17), posting `POST /circuits` with the
 * body the MCP tool `create_circuit` sends: name, narrative, granularity, one SAE per layer, feature members
 * with their strengths, and optional edges.
 *
 * A hand-assembled circuit has no producing discovery run, so it can never run faithfulness (the route draws
 * its prompts from that run's capture). The form says so and points at Build circuit on the Discovery tab.
 * Contract rules (20 members per layer, every member's layer has an SAE, edges join members) are enforced by
 * the server, which names the violation; the form shows that message as it is.
 */

import { useEffect, useMemo, useState } from 'react';
import { Plus, X as XIcon } from 'lucide-react';
import { circuitsApi } from '../../api/circuits';
import { useSAEsStore } from '../../stores/saesStore';
import { SAEStatus } from '../../types/sae';
import { COMPONENTS } from '../../config/brand';
import type { CircuitCreateBody, CircuitSteeringScope } from '../../types/circuits';

const INPUT =
  'rounded-control bg-white dark:bg-slate-800 border border-slate-300 dark:border-slate-600 px-2 py-1 text-xs text-slate-900 dark:text-slate-100';
const LABEL = 'block text-[11px] text-slate-600 dark:text-slate-400 mb-0.5';
const SMALL_BUTTON =
  'flex items-center gap-1 rounded-control bg-slate-100 dark:bg-slate-700 hover:bg-slate-200 dark:hover:bg-slate-600 px-2 py-1 text-[11px] text-slate-800 dark:text-slate-200';

interface SaeRow { layer: string; sae_id: string }
interface MemberRow { layer: string; feature_idx: string; strength: string; label: string }
interface EdgeRowDraft { up_layer: string; up_feature: string; down_layer: string; down_feature: string }

const isInt = (s: string) => /^\d+$/.test(s.trim());

export function NewCircuitForm({ onCreated }: { onCreated: () => void }) {
  const [open, setOpen] = useState(false);
  const [name, setName] = useState('');
  const [narrative, setNarrative] = useState('');
  const [granularity, setGranularity] = useState<'feature' | 'cluster'>('feature');
  // 057 FR-057.16: positions steered, as create_circuit's steering_scope.
  const [scope, setScope] = useState<CircuitSteeringScope>('all');
  const [saeRows, setSaeRows] = useState<SaeRow[]>([{ layer: '', sae_id: '' }]);
  const [memberRows, setMemberRows] = useState<MemberRow[]>([{ layer: '', feature_idx: '', strength: '', label: '' }]);
  const [edgeRows, setEdgeRows] = useState<EdgeRowDraft[]>([]);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const saes = useSAEsStore((s) => s.saes);
  const fetchSAEs = useSAEsStore((s) => s.fetchSAEs);
  useEffect(() => {
    if (open && saes.length === 0) void fetchSAEs();
  }, [open, saes.length, fetchSAEs]);
  const readySaes = useMemo(() => saes.filter((s) => s.status === SAEStatus.READY), [saes]);

  const reset = () => {
    setName(''); setNarrative(''); setGranularity('feature'); setScope('all');
    setSaeRows([{ layer: '', sae_id: '' }]);
    setMemberRows([{ layer: '', feature_idx: '', strength: '', label: '' }]);
    setEdgeRows([]);
    setError(null);
  };

  const buildBody = (): CircuitCreateBody | string => {
    if (!name.trim()) return 'Name the circuit.';
    const saeRefs = saeRows.filter((r) => r.layer !== '' || r.sae_id !== '');
    if (saeRefs.length === 0) return 'Add at least one layer with its SAE.';
    for (const r of saeRefs) {
      if (!isInt(r.layer) || !r.sae_id) return 'Every SAE row needs a layer and an SAE.';
    }
    const members = memberRows.filter((r) => r.layer !== '' || r.feature_idx !== '' || r.strength !== '');
    if (members.length === 0) return 'Add at least one member.';
    for (const r of members) {
      if (!isInt(r.layer) || !isInt(r.feature_idx)) return 'Every member needs a layer and a feature index (whole numbers).';
      const v = Number(r.strength);
      if (r.strength.trim() === '' || !Number.isFinite(v) || v < -300 || v > 300) {
        return `Member L${r.layer} #${r.feature_idx} needs a strength in [-300, 300].`;
      }
    }
    for (const r of edgeRows) {
      if (![r.up_layer, r.up_feature, r.down_layer, r.down_feature].every(isInt)) {
        return 'Every edge needs both ends as layer and feature index (whole numbers).';
      }
    }
    const chosen = saeRefs.map((r) => readySaes.find((s) => s.id === r.sae_id));
    const modelIds = new Set(chosen.map((s) => s?.model_id ?? null));
    const modelId = modelIds.size === 1 ? [...modelIds][0] : null;

    const body: CircuitCreateBody = {
      name: name.trim(),
      granularity,
      steering_scope: scope,
      saes: saeRefs.map((r) => ({ layer: Number(r.layer), sae_id: r.sae_id })),
      members: members.map((r) => ({
        layer: Number(r.layer),
        member_kind: 'feature_ref' as const,
        feature: {
          feature_idx: Number(r.feature_idx),
          strength: Number(r.strength),
          ...(r.label.trim() ? { label: r.label.trim() } : {}),
        },
      })),
      edges: edgeRows.map((r) => ({
        up: { layer: Number(r.up_layer), feature_idx: Number(r.up_feature) },
        down: { layer: Number(r.down_layer), feature_idx: Number(r.down_feature) },
      })),
    };
    if (narrative.trim()) body.narrative = narrative.trim();
    if (modelId) body.model_id = modelId;
    return body;
  };

  const submit = () => {
    setError(null);
    const built = buildBody();
    if (typeof built === 'string') { setError(built); return; }
    setBusy(true);
    circuitsApi.create(built)
      .then(() => { reset(); setOpen(false); onCreated(); })
      .catch((e) => setError(String(e.detail ?? e.message ?? e)))
      .finally(() => setBusy(false));
  };

  if (!open) {
    return (
      <button
        onClick={() => setOpen(true)}
        className="flex items-center gap-1.5 rounded-control bg-slate-100 dark:bg-slate-700 hover:bg-slate-200 dark:hover:bg-slate-600 px-3 py-1.5 text-xs text-slate-800 dark:text-slate-200 shrink-0"
        title="Hand-assemble a circuit from SAE features"
      >
        <Plus className="w-3.5 h-3.5" /> New circuit
      </button>
    );
  }

  const setSae = (i: number, patch: Partial<SaeRow>) =>
    setSaeRows((rs) => rs.map((r, j) => (j === i ? { ...r, ...patch } : r)));
  const setMember = (i: number, patch: Partial<MemberRow>) =>
    setMemberRows((rs) => rs.map((r, j) => (j === i ? { ...r, ...patch } : r)));
  const setEdge = (i: number, patch: Partial<EdgeRowDraft>) =>
    setEdgeRows((rs) => rs.map((r, j) => (j === i ? { ...r, ...patch } : r)));

  return (
    <div className={`${COMPONENTS.card.base} p-4 space-y-3`} data-testid="new-circuit-form">
      <div className="flex items-center justify-between">
        <h3 className="text-sm font-medium text-slate-800 dark:text-slate-200">New circuit</h3>
        <button onClick={() => { reset(); setOpen(false); }} className={SMALL_BUTTON}>
          <XIcon className="w-3 h-3" /> Close
        </button>
      </div>
      <p className="text-[11px] text-slate-500">
        A hand-assembled circuit has no discovery run, so it cannot run faithfulness. If these edges came
        from a discovery run, use Build circuit on the Discovery tab instead: it keeps their evidence.
      </p>

      <div className="flex flex-wrap gap-3">
        <div className="flex-1 min-w-[200px]">
          <label htmlFor="new-circuit-name" className={LABEL}>Name</label>
          <input id="new-circuit-name" className={`${INPUT} w-full`} value={name}
            onChange={(e) => setName(e.target.value)} maxLength={120} />
        </div>
        <div>
          <label htmlFor="new-circuit-granularity" className={LABEL}>Granularity</label>
          <select id="new-circuit-granularity" className={INPUT} value={granularity}
            onChange={(e) => setGranularity(e.target.value as 'feature' | 'cluster')}>
            <option value="feature">feature</option>
            <option value="cluster">cluster</option>
          </select>
        </div>
        <div>
          <label htmlFor="new-circuit-scope" className={LABEL}>Steering scope</label>
          <select id="new-circuit-scope" className={INPUT} value={scope}
            onChange={(e) => setScope(e.target.value as CircuitSteeringScope)}>
            <option value="all">All positions</option>
            <option value="generated">Generated only</option>
          </select>
        </div>
      </div>
      <div>
        <label htmlFor="new-circuit-narrative" className={LABEL}>Narrative (optional)</label>
        <textarea id="new-circuit-narrative" className={`${INPUT} w-full`} rows={2} value={narrative}
          onChange={(e) => setNarrative(e.target.value)} />
      </div>

      <div>
        <h4 className="text-[11px] font-medium text-slate-600 dark:text-slate-400 mb-1">SAE per layer</h4>
        <div className="space-y-1">
          {saeRows.map((r, i) => (
            <div key={i} className="flex items-center gap-2">
              <input aria-label={`SAE row ${i + 1} layer`} className={`${INPUT} w-20`} inputMode="numeric"
                placeholder="layer" value={r.layer} onChange={(e) => setSae(i, { layer: e.target.value })} />
              <select aria-label={`SAE row ${i + 1} SAE`} className={`${INPUT} flex-1`} value={r.sae_id}
                onChange={(e) => {
                  const sae = readySaes.find((s) => s.id === e.target.value);
                  setSae(i, { sae_id: e.target.value, ...(sae?.layer != null ? { layer: String(sae.layer) } : {}) });
                }}>
                <option value="">Select an SAE…</option>
                {readySaes.map((s) => (
                  <option key={s.id} value={s.id}>{s.name}{s.layer != null ? ` (L${s.layer})` : ''}</option>
                ))}
              </select>
              <button onClick={() => setSaeRows((rs) => rs.filter((_, j) => j !== i))}
                aria-label={`Remove SAE row ${i + 1}`} disabled={saeRows.length <= 1} className={SMALL_BUTTON}>Remove</button>
            </div>
          ))}
        </div>
        <button onClick={() => setSaeRows((rs) => [...rs, { layer: '', sae_id: '' }])} className={`${SMALL_BUTTON} mt-1`}>
          <Plus className="w-3 h-3" /> Add layer
        </button>
      </div>

      <div>
        <h4 className="text-[11px] font-medium text-slate-600 dark:text-slate-400 mb-1">Members</h4>
        <p className="text-[11px] text-slate-500 mb-1">
          Strength is what steers: about 0.15 × the feature&apos;s real max activation per member, up to 20 per layer.
        </p>
        <div className="space-y-1">
          {memberRows.map((r, i) => (
            <div key={i} className="flex items-center gap-2 flex-wrap">
              <input aria-label={`Member ${i + 1} layer`} className={`${INPUT} w-20`} inputMode="numeric"
                placeholder="layer" value={r.layer} onChange={(e) => setMember(i, { layer: e.target.value })} />
              <input aria-label={`Member ${i + 1} feature index`} className={`${INPUT} w-24`} inputMode="numeric"
                placeholder="feature" value={r.feature_idx} onChange={(e) => setMember(i, { feature_idx: e.target.value })} />
              <input aria-label={`Member ${i + 1} strength`} className={`${INPUT} w-24`} type="number" step="any"
                placeholder="strength" value={r.strength} onChange={(e) => setMember(i, { strength: e.target.value })} />
              <input aria-label={`Member ${i + 1} label`} className={`${INPUT} flex-1 min-w-[120px]`}
                placeholder="label (optional)" value={r.label} onChange={(e) => setMember(i, { label: e.target.value })} />
              <button onClick={() => setMemberRows((rs) => rs.filter((_, j) => j !== i))}
                aria-label={`Remove member ${i + 1}`} disabled={memberRows.length <= 1} className={SMALL_BUTTON}>Remove</button>
            </div>
          ))}
        </div>
        <button onClick={() => setMemberRows((rs) => [...rs, { layer: '', feature_idx: '', strength: '', label: '' }])}
          className={`${SMALL_BUTTON} mt-1`}>
          <Plus className="w-3 h-3" /> Add member
        </button>
      </div>

      <div>
        <h4 className="text-[11px] font-medium text-slate-600 dark:text-slate-400 mb-1">Edges (optional)</h4>
        <p className="text-[11px] text-slate-500 mb-1">
          Evidence only: an edge carries no strength and does not steer. A hand-entered edge starts at rung 0.
        </p>
        <div className="space-y-1">
          {edgeRows.map((r, i) => (
            <div key={i} className="flex items-center gap-2 flex-wrap">
              <input aria-label={`Edge ${i + 1} upstream layer`} className={`${INPUT} w-20`} inputMode="numeric"
                placeholder="up layer" value={r.up_layer} onChange={(e) => setEdge(i, { up_layer: e.target.value })} />
              <input aria-label={`Edge ${i + 1} upstream feature`} className={`${INPUT} w-24`} inputMode="numeric"
                placeholder="up feature" value={r.up_feature} onChange={(e) => setEdge(i, { up_feature: e.target.value })} />
              <span className="text-xs text-slate-500">→</span>
              <input aria-label={`Edge ${i + 1} downstream layer`} className={`${INPUT} w-20`} inputMode="numeric"
                placeholder="down layer" value={r.down_layer} onChange={(e) => setEdge(i, { down_layer: e.target.value })} />
              <input aria-label={`Edge ${i + 1} downstream feature`} className={`${INPUT} w-24`} inputMode="numeric"
                placeholder="down feature" value={r.down_feature} onChange={(e) => setEdge(i, { down_feature: e.target.value })} />
              <button onClick={() => setEdgeRows((rs) => rs.filter((_, j) => j !== i))}
                aria-label={`Remove edge ${i + 1}`} className={SMALL_BUTTON}>Remove</button>
            </div>
          ))}
        </div>
        <button onClick={() => setEdgeRows((rs) => [...rs, { up_layer: '', up_feature: '', down_layer: '', down_feature: '' }])}
          className={`${SMALL_BUTTON} mt-1`}>
          <Plus className="w-3 h-3" /> Add edge
        </button>
      </div>

      {error && <p className="text-[11px] text-red-300">{error}</p>}

      <button onClick={submit} disabled={busy}
        className="flex items-center gap-1.5 rounded-control bg-violet-600 hover:bg-violet-500 px-3 py-1.5 text-xs text-white disabled:opacity-50">
        <Plus className="w-3.5 h-3.5" /> {busy ? 'Creating…' : 'Create circuit'}
      </button>
    </div>
  );
}

export default NewCircuitForm;
