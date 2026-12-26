/**
 * J-lens against SAE steering comparison (ENH-016 055 FR-4; the twin of `run_jlens_steering_comparison`,
 * `get_jlens_steering_comparison`, `list_jlens_steering_comparisons` and `propose_jlens_steering_concepts`).
 *
 * Per concept, one table with ONE ROW PER ARM (the J-lens direction, the SAE decoder row, the unembedding row), and the
 * norm-matched control BESIDE each figure: top-1 rate with its Wilson interval, control, CE increase and the control's,
 * and the first strength at which the arm separates. A missing arm reads "no comparison: <arm> missing"; nothing here
 * names a winner the record does not state.
 */

import { useCallback, useEffect, useState } from 'react';
import { Loader2 } from 'lucide-react';
import { jlensApi } from '../../api/jlens';
import { getDatasets } from '../../api/datasets';
import { getReadySAEs } from '../../api/saes';
import { AUTO_GPU, GpuRequest, GpuSelect } from '../common/GpuSelect';
import { HelpLink } from '../help/HelpLink';
import type {
  JLensComparisonArmName,
  JLensComparisonConcept,
  JLensProposalsRanking,
  JLensRate,
  JLensSteeringComparison,
  JLensSteeringProposal,
} from '../../types/jlens';

const POLL_MS = 6000;
const ARMS: { key: JLensComparisonArmName; label: string }[] = [
  { key: 'jlens', label: 'J-lens direction' },
  { key: 'sae', label: 'SAE decoder row' },
  { key: 'unembedding', label: 'Unembedding row (logit lens)' },
];

type ComparisonApi = Pick<typeof jlensApi, 'startSteeringComparison' | 'getSteeringComparison' |
  'listSteeringComparisons' | 'proposeSteeringConcepts'>;

interface Props {
  modelId: string;
  /** The model's lens (artifact slug or lens id); '' when it has none, and the J-lens arm is then missing. */
  lensId: string;
  api?: ComparisonApi;
  listSaes?: () => Promise<{ id: string; name: string; layer?: number | null; model_id?: string | null }[]>;
  listDatasets?: () => Promise<{ id: string; name: string }[]>;
}

const defaultListSaes = async () => (await getReadySAEs()).data;
const defaultListDatasets = async () => (await getDatasets({ limit: 500 })).data;
const pct = (r?: JLensRate) => (r ? `${(r.rate * 100).toFixed(0)}% [${(r.ci95_low * 100).toFixed(0)}–${(r.ci95_high * 100).toFixed(0)}]` : '—');
const num = (v?: number | null) => (typeof v === 'number' ? v.toFixed(3) : '—');
const lines = (raw: string) => raw.split('\n').map((l) => l.trim()).filter(Boolean);

export function parseConcepts(raw: string): { token: string; feature_index: number }[] | null {
  const out: { token: string; feature_index: number }[] = [];
  for (const line of raw.split('\n').filter((l) => l.trim())) {
    const at = line.lastIndexOf('::');
    if (at < 0) return null;
    // A leading space is part of a token (' Paris' is not 'Paris'); only the space before '::' is dropped.
    const token = line.slice(0, at).replace(/\s+$/, '').replace(/^"(.*)"$/, '$1');
    const index = Number.parseInt(line.slice(at + 2).trim(), 10);
    if (!token || Number.isNaN(index) || index < 0) return null;
    out.push({ token, feature_index: index });
  }
  return out.length ? out : null;
}

export function ConceptTable({ concept }: { concept: JLensComparisonConcept }) {
  return (
    <div className="mt-2" data-testid={`jlens-comparison-concept-${concept.token}`}>
      <p className="text-xs font-medium text-slate-700 dark:text-slate-200">
        “{concept.token}” · feature {concept.feature_index}
      </p>
      {concept.comparison === null && (
        <p className="text-[11px] text-amber-700 dark:text-amber-400" data-testid="jlens-comparison-none">
          no comparison: {(concept.reason ?? '').replace(/^arm_missing:/, '')} missing
        </p>
      )}
      <table className="mt-1 w-full text-[11px] text-slate-600 dark:text-slate-300">
        <thead>
          <tr className="text-left text-slate-500">
            <th>Arm</th><th>Strength</th><th>Top-1 (95% CI)</th><th>Control top-1</th><th>CE increase</th>
            <th>Control CE</th><th>Separated</th>
          </tr>
        </thead>
        <tbody>
          {ARMS.map(({ key, label }) => {
            const arm = concept.arms[key];
            if (!arm || arm.status !== 'ran') {
              return (
                <tr key={key} data-testid={`jlens-comparison-arm-${key}`}>
                  <td>{label}</td>
                  <td colSpan={6} className="text-amber-700 dark:text-amber-400">missing: {arm?.reason ?? 'not run'}</td>
                </tr>
              );
            }
            const first = arm.first_separating;
            return arm.per_strength.map((row, i) => (
              <tr key={`${key}-${row.strength}`} data-testid={`jlens-comparison-arm-${key}`}>
                <td>{i === 0 ? label : ''}</td>
                <td>{row.strength}×</td>
                <td>{pct(row.effect.top1)}</td>
                <td>{pct(row.control.top1)}</td>
                <td>{num(row.ce_increase)}</td>
                <td>{num(row.control_ce_increase)}</td>
                <td>{row.separated_from_control ? (first?.strength === row.strength ? 'yes (first)' : 'yes') : 'no'}</td>
              </tr>
            ));
          })}
        </tbody>
      </table>
    </div>
  );
}

const EVIDENCE_KEYS = ['concentration', 'lens_agreement', 'label_agreement', 'single_token', 'workspace_class'] as const;

function evidenceValue(v: unknown): string {
  if (v === null || v === undefined) return 'absent';
  if (typeof v === 'number') return v.toFixed(3);
  return String(v);
}

/** 055 ranking: one row per proposal with its rank, score and every evidence component's value. */
export function ProposalTable({ proposals, ranking }: { proposals: JLensSteeringProposal[]; ranking: JLensProposalsRanking | null }) {
  return (
    <div className="mt-2 overflow-x-auto" data-testid="jlens-proposal-table">
      {ranking && (
        <p className="text-[11px] text-slate-500 dark:text-slate-400" data-testid="jlens-proposal-ranking">
          Ranked by {ranking.method}{ranking.uses_bands ? ' (bands used: workspace first)' : ' (no bands: readout evidence only)'};
          ties by {ranking.tie_break}.
        </p>
      )}
      <table className="w-full text-[11px] text-slate-700 dark:text-slate-300">
        <thead>
          <tr className="text-left">
            <th>Rank</th><th>Token</th><th>Feature</th><th>Score</th>
            {EVIDENCE_KEYS.map((k) => <th key={k}>{k.replace('_', ' ')}</th>)}
          </tr>
        </thead>
        <tbody>
          {proposals.map((p) => (
            <tr key={p.feature_index} data-testid={`jlens-proposal-${p.feature_index}`}>
              <td>{p.rank}</td>
              <td>{p.token}</td>
              <td>{p.feature_index}</td>
              <td>{p.score.toFixed(3)}</td>
              {EVIDENCE_KEYS.map((k) => <td key={k}>{evidenceValue(p.evidence?.[k]?.value)}</td>)}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export function SteeringComparisonView({ modelId, lensId, api = jlensApi, listSaes = defaultListSaes,
  listDatasets = defaultListDatasets }: Props) {
  const [saes, setSaes] = useState<{ id: string; name: string; layer?: number | null; model_id?: string | null }[]>([]);
  const [datasets, setDatasets] = useState<{ id: string; name: string }[]>([]);
  const [saeId, setSaeId] = useState('');
  const [neutral, setNeutral] = useState('');
  const [promptsRaw, setPromptsRaw] = useState('');
  const [conceptsRaw, setConceptsRaw] = useState('');
  const [gridRaw, setGridRaw] = useState('0.5, 1, 2, 4');
  const [seed, setSeed] = useState(0);
  // UI/MCP parity (train 2): the neutral-text draw run_jlens_steering_comparison takes; blank = the route's default.
  const [nNeutralRaw, setNNeutralRaw] = useState('');
  const [neutralSeedRaw, setNeutralSeedRaw] = useState('');
  const [neutralColumn, setNeutralColumn] = useState('');
  const [gpu, setGpu] = useState<GpuRequest>(AUTO_GPU);
  const [items, setItems] = useState<JLensSteeringComparison[]>([]);
  const [selected, setSelected] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  // 055 ranking: the ranked proposals with their score, rank and evidence, shown so the operator can choose.
  const [proposals, setProposals] = useState<JLensSteeringProposal[]>([]);
  const [ranking, setRanking] = useState<JLensProposalsRanking | null>(null);
  const [minScoreRaw, setMinScoreRaw] = useState('');

  useEffect(() => {
    listSaes().then((all) => setSaes(all.filter((s) => !s.model_id || s.model_id === modelId))).catch(() => setSaes([]));
    listDatasets().then(setDatasets).catch(() => setDatasets([]));
    // The two readers are stable defaults or test stubs.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [modelId]);

  const refresh = useCallback(() => {
    if (!modelId) return;
    api.listSteeringComparisons(modelId).then((a) => {
      setItems(a.items);
      setSelected((s) => s ?? a.items[0]?.id ?? null);
    }).catch(() => setItems([]));
  }, [api, modelId]);
  useEffect(refresh, [refresh]);

  const running = items.some((c) => c.status === 'queued' || c.status === 'running');
  useEffect(() => {
    if (!running) return undefined;
    const t = setTimeout(refresh, POLL_MS);
    return () => clearTimeout(t);
  }, [running, refresh, items]);

  const prompts = lines(promptsRaw);
  const concepts = parseConcepts(conceptsRaw);
  const grid = gridRaw.split(/[,\s]+/).filter(Boolean).map(Number);
  const blocked = !modelId ? 'Select a model first.'
    : !saeId ? 'Choose the SAE.'
      : prompts.length < 4 ? 'Four or more prompts (below four no outcome separates).'
        : !concepts ? 'Each concept line is: token :: feature index.'
          : !grid.length || grid.some((g) => !(g > 0)) ? 'The grid needs positive strengths.'
            : !neutral ? 'Choose the neutral texts.' : null;

  const propose = async () => {
    if (!saeId) return;
    try {
      const parsed = minScoreRaw.trim() ? Number.parseFloat(minScoreRaw) : Number.NaN;
      const minScore = Number.isFinite(parsed) ? Math.min(1, Math.max(0, parsed)) : undefined;
      const answer = await api.proposeSteeringConcepts(saeId, lensId || undefined, minScore);
      setProposals(answer.items);
      setRanking(answer.ranking ?? null);
      const usable = answer.items.filter((p) => p.single_token !== false);
      setConceptsRaw(usable.map((p) => `${p.token} :: ${p.feature_index}`).join('\n'));
      // 055: the server says WHY nothing was proposed (e.g. every stored row came from the logit lens).
      if (!usable.length) {
        setError(answer.reason
          ? `No proposals (${answer.reason.kind}): ${answer.reason.message}`
          : 'No single-token proposals: run an annotation sweep of the decoder surface with the lens first.');
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : 'No proposals.');
    }
  };

  const start = async () => {
    if (blocked || !concepts) return;
    setBusy(true);
    setError(null);
    try {
      const accepted = await api.startSteeringComparison({
        model_id: modelId, sae_id: saeId, prompts, neutral_dataset_id: neutral, concepts, grid,
        control_seed: seed, gpu, ...(lensId ? { artifact_id: lensId } : {}),
        ...(nNeutralRaw.trim() ? { n_neutral: Number.parseInt(nNeutralRaw, 10) } : {}),
        ...(neutralSeedRaw.trim() ? { neutral_seed: Number.parseInt(neutralSeedRaw, 10) } : {}),
        ...(neutralColumn.trim() ? { neutral_column: neutralColumn.trim() } : {}),
      });
      setSelected(accepted.id);
      refresh();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'The comparison was refused.');
    } finally {
      setBusy(false);
    }
  };

  const current = items.find((c) => c.id === selected);
  const field = 'rounded-control border border-slate-300 bg-white px-1 py-0.5 text-xs dark:border-slate-600 dark:bg-slate-900 dark:text-slate-100';
  return (
    <div className="rounded-card border border-slate-200 p-3 dark:border-slate-700" data-testid="jlens-steering-comparison">
      <div className="mb-2 flex items-center gap-2">
        <h3 className="text-sm font-semibold text-slate-800 dark:text-slate-100">J-lens against SAE steering</h3>
        <HelpLink topic="jlens-steering-comparison" />
      </div>
      {!lensId && (
        <p className="text-[11px] text-amber-700 dark:text-amber-400">This model has no lens: the J-lens arm will be missing and no comparison stated.</p>
      )}
      <div className="grid grid-cols-1 gap-2 text-[11px] text-slate-600 dark:text-slate-400 md:grid-cols-2">
        <label className="flex flex-col">SAE (its layer is the layer every arm uses)
          <select aria-label="SAE" value={saeId} onChange={(e) => setSaeId(e.target.value)} className={field}>
            <option value="">—</option>
            {saes.map((s) => <option key={s.id} value={s.id}>{s.name}{s.layer !== undefined ? ` · L${s.layer}` : ''}</option>)}
          </select>
        </label>
        <label className="flex flex-col">Neutral texts (fluency cost)
          <select aria-label="Neutral texts" value={neutral} onChange={(e) => setNeutral(e.target.value)} className={field}>
            <option value="">—</option>
            {datasets.map((d) => <option key={d.id} value={d.id}>{d.name}</option>)}
          </select>
        </label>
        <label className="flex flex-col">Prompts, one per line
          <textarea aria-label="Prompts" rows={3} value={promptsRaw} onChange={(e) => setPromptsRaw(e.target.value)} className={field} />
        </label>
        <label className="flex flex-col">Concepts, one per line: token :: feature index
          <textarea aria-label="Concepts" rows={3} value={conceptsRaw} onChange={(e) => setConceptsRaw(e.target.value)} className={field} />
          <button type="button" onClick={() => void propose()} disabled={!saeId} className="mt-1 self-start text-[11px] underline disabled:opacity-50">
            Propose from the SAE's annotations
          </button>
          <input aria-label="Minimum proposal score" type="number" min={0} max={1} step={0.05} placeholder="min score (0-1)"
            value={minScoreRaw} onChange={(e) => setMinScoreRaw(e.target.value)} className={`${field} mt-1 w-32`} />
        </label>
        <label className="flex flex-col">Strengths (× mean residual norm)
          <input aria-label="Strengths" value={gridRaw} onChange={(e) => setGridRaw(e.target.value)} className={field} />
        </label>
        <label className="flex flex-col">Control seed
          <input aria-label="Control seed" type="number" min={0} value={seed} onChange={(e) => setSeed(Number.parseInt(e.target.value, 10) || 0)} className={field} />
        </label>
        <label className="flex flex-col">Neutral texts to read
          <input aria-label="Neutral count" type="number" min={1} max={4096} placeholder="64" value={nNeutralRaw}
            onChange={(e) => setNNeutralRaw(e.target.value)} className={field} />
        </label>
        <label className="flex flex-col">Neutral draw seed
          <input aria-label="Neutral seed" type="number" min={0} placeholder="0" value={neutralSeedRaw}
            onChange={(e) => setNeutralSeedRaw(e.target.value)} className={field} />
        </label>
        <label className="flex flex-col">Neutral text column
          <input aria-label="Neutral column" placeholder="text" value={neutralColumn}
            onChange={(e) => setNeutralColumn(e.target.value)} className={field} />
        </label>
        <GpuSelect id="jlens-comparison-gpu" value={gpu} onChange={setGpu} allowSplit labelClassName="block" selectClassName={field} />
      </div>
      {proposals.length > 0 && (
        <ProposalTable proposals={proposals} ranking={ranking} />
      )}
      <button type="button" onClick={() => void start()} disabled={Boolean(blocked) || busy} title={blocked ?? undefined}
        className="mt-2 rounded-control bg-emerald-600 px-3 py-1.5 text-xs font-medium text-white hover:bg-emerald-700 disabled:cursor-not-allowed disabled:bg-slate-300 dark:disabled:bg-slate-700">
        {busy ? <span className="flex items-center gap-1"><Loader2 className="h-3 w-3 animate-spin" /> Queuing…</span> : 'Run the comparison'}
      </button>
      {blocked && <p className="text-[11px] text-amber-700 dark:text-amber-400">{blocked}</p>}
      {error && <p className="mt-1 text-[11px] text-red-600 dark:text-red-400" role="alert">{error}</p>}
      {items.length > 0 && (
        <label className="mt-3 flex items-center gap-2 text-[11px] text-slate-600 dark:text-slate-400">Run
          <select aria-label="Comparison run" value={selected ?? ''} onChange={(e) => setSelected(e.target.value)} className={field}>
            {items.map((c) => <option key={c.id} value={c.id}>{c.id} · {c.status} · L{c.layer}</option>)}
          </select>
        </label>
      )}
      {current && current.status === 'failed' && (
        <p className="mt-1 text-[11px] text-red-600 dark:text-red-400" role="alert">failed: {current.error ?? 'no reason reported'}</p>
      )}
      {current && (current.status === 'queued' || current.status === 'running') && (
        <p className="mt-1 text-[11px] text-slate-500">{current.status}…</p>
      )}
      {current?.results?.concepts.map((c) => <ConceptTable key={`${c.token}:${c.feature_index}`} concept={c} />)}
    </div>
  );
}
