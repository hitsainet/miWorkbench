/**
 * The fit-corpus character band of this model (ENH-016 055 FR-1; the twin of `measure_jlens_corpus_band` and
 * `list_jlens_corpus_bands`).
 *
 * A fit samples documents by characters, and a band that suits one tokenizer does not suit another. This measures
 * characters per token for a reference model (whose band is known: by default the fit's own) and for this model on the
 * same texts, and scales the band by their ratio. Both tokenizers' revisions are stored with it; miDataworks reads the
 * stored band when it builds this model's fit corpus. CPU only, no approval.
 */

import { useEffect, useState } from 'react';
import { Loader2 } from 'lucide-react';
import { jlensApi } from '../../api/jlens';
import { getDatasets } from '../../api/datasets';
import { HelpLink } from '../help/HelpLink';
import type { JLensCorpusBand } from '../../types/jlens';

type BandApi = Pick<typeof jlensApi, 'measureCorpusBand' | 'listCorpusBands'>;

interface CorpusBandCardProps {
  modelId: string;
  /** This model's Hugging Face repository id: the stored bands are read by it. */
  repoId: string;
  /** Ready models, for the reference choice. */
  models: { id: string; name: string }[];
  api?: BandApi;
  listDatasets?: () => Promise<{ id: string; name: string }[]>;
}

const defaultListDatasets = async () => (await getDatasets({ limit: 500 })).data;
const short = (rev: string) => rev.slice(0, 8);

export function CorpusBandCard({ modelId, repoId, models, api = jlensApi, listDatasets = defaultListDatasets }:
CorpusBandCardProps) {
  const [bands, setBands] = useState<JLensCorpusBand[] | null>(null);
  const [datasets, setDatasets] = useState<{ id: string; name: string }[]>([]);
  const [reference, setReference] = useState('');
  const [dataset, setDataset] = useState('');
  const [nTexts, setNTexts] = useState(500);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    listDatasets().then(setDatasets).catch(() => setDatasets([]));
    // listDatasets is a stable default or a test stub.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  useEffect(() => {
    if (!repoId) return;
    api.listCorpusBands(repoId).then((a) => setBands(a.items)).catch(() => setBands([]));
  }, [api, repoId]);

  const blocked = !modelId ? 'Select a model first.'
    : !reference ? 'Choose the reference model, whose band is known.'
      : reference === modelId ? 'The reference must be another model.'
        : !dataset ? 'Choose the dataset whose texts both tokenizers read.'
          : !(nTexts >= 1 && nTexts <= 20000) ? 'Texts: 1 to 20000.' : null;

  const measure = async () => {
    if (blocked) return;
    setBusy(true);
    setError(null);
    try {
      const row = await api.measureCorpusBand({ reference_model_id: reference, target_model_id: modelId,
        dataset_id: dataset, n_texts: nTexts });
      setBands((prev) => [row, ...(prev ?? [])]);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'The band was not measured.');
    } finally {
      setBusy(false);
    }
  };

  const latest = bands?.[0];
  return (
    <div className="rounded-card border border-slate-200 p-3 dark:border-slate-700" data-testid="jlens-corpus-band-card">
      <div className="mb-2 flex items-center gap-2">
        <h3 className="text-sm font-semibold text-slate-800 dark:text-slate-100">Fit-corpus character band</h3>
        <HelpLink topic="jlens-corpus-band" />
      </div>
      {latest ? (
        <p className="text-xs text-slate-700 dark:text-slate-200" data-testid="jlens-corpus-band-latest">
          {latest.target_band[0]}–{latest.target_band[1]} characters (from {latest.reference_model}'s{' '}
          {latest.reference_band[0]}–{latest.reference_band[1]}; {latest.ratio_target.toFixed(2)} vs{' '}
          {latest.ratio_reference.toFixed(2)} characters per token over {latest.n_texts} texts; revisions{' '}
          {short(latest.target_revision)} / {short(latest.reference_revision)})
        </p>
      ) : (
        <p className="text-xs text-slate-500 dark:text-slate-400">{bands === null ? 'Reading…' : 'No band measured for this model.'}</p>
      )}
      <div className="mt-2 flex flex-wrap items-end gap-2 text-[11px] text-slate-600 dark:text-slate-400">
        <label className="flex flex-col">
          Reference model
          <select aria-label="Reference model" value={reference} onChange={(e) => setReference(e.target.value)}
            className="rounded-control border border-slate-300 bg-white px-1 py-0.5 text-xs dark:border-slate-600 dark:bg-slate-900 dark:text-slate-100">
            <option value="">—</option>
            {models.filter((m) => m.id !== modelId).map((m) => <option key={m.id} value={m.id}>{m.name}</option>)}
          </select>
        </label>
        <label className="flex flex-col">
          Texts from
          <select aria-label="Dataset" value={dataset} onChange={(e) => setDataset(e.target.value)}
            className="rounded-control border border-slate-300 bg-white px-1 py-0.5 text-xs dark:border-slate-600 dark:bg-slate-900 dark:text-slate-100">
            <option value="">—</option>
            {datasets.map((d) => <option key={d.id} value={d.id}>{d.name}</option>)}
          </select>
        </label>
        <label className="flex flex-col">
          Texts
          <input aria-label="Texts" type="number" min={1} max={20000} value={nTexts}
            onChange={(e) => setNTexts(Number.parseInt(e.target.value, 10))}
            className="w-20 rounded-control border border-slate-300 bg-white px-1 py-0.5 text-xs dark:border-slate-600 dark:bg-slate-900 dark:text-slate-100" />
        </label>
        <button type="button" onClick={() => void measure()} disabled={Boolean(blocked) || busy} title={blocked ?? undefined}
          className="rounded-control border border-slate-300 px-2 py-1 text-xs text-slate-700 hover:bg-slate-100 disabled:opacity-50 dark:border-slate-600 dark:text-slate-300 dark:hover:bg-slate-700">
          {busy ? <span className="flex items-center gap-1"><Loader2 className="h-3 w-3 animate-spin" /> Measuring…</span> : 'Measure the band'}
        </button>
      </div>
      {error && <p className="mt-1 text-[11px] text-red-600 dark:text-red-400" role="alert">{error}</p>}
    </div>
  );
}
