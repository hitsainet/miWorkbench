/**
 * Where a fit's corpus comes from (052 FR-052.15): inline prompts, a registered dataset, or a miDataworks version.
 * The UI twin of `fit_jlens_artifact`'s `prompts` / `dataset_id` (+ `split`, `column`) / `dataset_version_id`.
 *
 * STANDALONE FIRST: the version option is listed from `GET /jlens/midataworks/sets?set_kind=fit_corpus`. When that
 * answers 503 (miDataworks is not connected) or 502 (it did not answer), the option stays visible, DISABLED, with the
 * reason in words; nothing else on the card changes. A version's detail line shows what the fit will read: its rows,
 * band, seed, publish commit (short, copyable) and the caveats a publish carries. The server makes every refusal
 * (unpublished, sensitive, not downloaded, too small); this picker shows them, it does not pre-judge them.
 */

import { useEffect, useState } from 'react';
import { APIError } from '../../api/client';
import { jlensApi } from '../../api/jlens';
import type { MidataworksJLensSet } from '../../types/jlens';
import { HelpLink } from '../help/HelpLink';

export type FitSourceKind = 'prompts' | 'default' | 'dataset' | 'version';

export interface FitSource {
  kind: FitSourceKind;
  datasetId: string;
  split: string;
  column: string;
  versionId: string;
}

export const EMPTY_SOURCE: FitSource = { kind: 'prompts', datasetId: '', split: '', column: '', versionId: '' };

type SetsApi = Pick<typeof jlensApi, 'listMidataworksSets' | 'getMidataworksSet'>;

interface Props {
  /** The model's repository id: miDataworks keys its sets by it. */
  modelRepoId: string | undefined;
  value: FitSource;
  onChange: (next: FitSource) => void;
  listDatasets: () => Promise<{ id: string; name: string }[]>;
  api?: SetsApi;
  disabled?: boolean;
}

type Shelf =
  | { kind: 'loading' }
  | { kind: 'ready'; items: MidataworksJLensSet[] }
  | { kind: 'unavailable'; reason: string };

/** Why the version option is unavailable, in words, from the refusal the backend sent. */
export function unavailableReason(err: unknown): string {
  if (err instanceof APIError && err.status === 503) return 'miDataworks is not connected';
  if (err instanceof APIError && err.status === 502) return 'miDataworks did not answer';
  return err instanceof Error ? err.message : 'miDataworks could not be read';
}

function markOf(detail: MidataworksJLensSet | null): Record<string, unknown> | null {
  const splits = (detail?.splits as { name?: string; rows?: number; mark?: Record<string, unknown> }[]) ?? [];
  return splits.find((s) => s.name === 'fit')?.mark ?? null;
}

export function FitSourcePicker({ modelRepoId, value, onChange, listDatasets, api = jlensApi, disabled }: Props) {
  const [shelf, setShelf] = useState<Shelf>({ kind: 'loading' });
  const [datasets, setDatasets] = useState<{ id: string; name: string }[]>([]);
  const [detail, setDetail] = useState<MidataworksJLensSet | null>(null);
  const [detailError, setDetailError] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;
    setShelf({ kind: 'loading' });
    // Inside a promise, so any failure (a throw included) is the disabled-option state, never a broken card.
    Promise.resolve()
      .then(() => api.listMidataworksSets({ model_id: modelRepoId, set_kind: 'fit_corpus' }))
      .then((answer) => { if (!cancelled) setShelf({ kind: 'ready', items: answer.items ?? [] }); })
      .catch((err) => { if (!cancelled) setShelf({ kind: 'unavailable', reason: unavailableReason(err) }); });
    Promise.resolve().then(listDatasets).then((d) => { if (!cancelled) setDatasets(d); }).catch(() => { if (!cancelled) setDatasets([]); });
    return () => { cancelled = true; };
    // listDatasets and api are stable defaults or test stubs.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [modelRepoId]);

  useEffect(() => {
    setDetail(null);
    setDetailError(null);
    if (value.kind !== 'version' || !value.versionId) return;
    let cancelled = false;
    api
      .getMidataworksSet(value.versionId)
      .then((d) => { if (!cancelled) setDetail(d); })
      .catch((err) => { if (!cancelled) setDetailError(unavailableReason(err)); });
    return () => { cancelled = true; };
  }, [value.kind, value.versionId, api]);

  const versionUnavailable = shelf.kind === 'unavailable' ? shelf.reason : null;
  const set = (patch: Partial<FitSource>) => onChange({ ...value, ...patch });
  const inputClass =
    'w-full rounded-control border border-slate-300 bg-white px-2 py-1.5 text-xs text-slate-900 dark:border-slate-600 dark:bg-slate-900 dark:text-slate-100';
  const mark = markOf(detail);
  const commit = (detail?.published as { commit?: string | null } | null)?.commit ?? null;
  const caveats = (detail?.caveats as { code?: string; message?: string }[] | undefined) ?? [];
  const fitRows = ((detail?.splits as { name?: string; rows?: number }[]) ?? []).find((s) => s.name === 'fit')?.rows;

  return (
    <fieldset className="space-y-2" disabled={disabled} data-testid="jlens-fit-source">
      <legend className="mb-1 flex items-center gap-1 text-xs text-slate-600 dark:text-slate-400">
        Corpus source <HelpLink topic="jlens-fit-from-midataworks" />
      </legend>
      <div className="flex flex-wrap gap-3 text-[11px] text-slate-700 dark:text-slate-300">
        <label className="flex items-center gap-1">
          <input type="radio" name="jlens-fit-source" checked={value.kind === 'prompts'}
                 onChange={() => set({ kind: 'prompts' })} /> Prompts (inline)
        </label>
        <label className="flex items-center gap-1" title="WikiText-103, drawn by the worker and named in the recipe">
          <input type="radio" name="jlens-fit-source" checked={value.kind === 'default'}
                 data-testid="jlens-fit-source-default"
                 onChange={() => set({ kind: 'default' })} /> Default corpus (WikiText-103)
        </label>
        <label className="flex items-center gap-1">
          <input type="radio" name="jlens-fit-source" checked={value.kind === 'dataset'}
                 onChange={() => set({ kind: 'dataset' })} /> Dataset
        </label>
        <label className="flex items-center gap-1" title={versionUnavailable ?? undefined}>
          <input type="radio" name="jlens-fit-source" checked={value.kind === 'version'}
                 disabled={Boolean(versionUnavailable)} data-testid="jlens-fit-source-version"
                 onChange={() => set({ kind: 'version' })} /> miDataworks version
          {versionUnavailable && (
            <span className="text-amber-700 dark:text-amber-400" data-testid="jlens-fit-version-unavailable">
              ({versionUnavailable})
            </span>
          )}
        </label>
      </div>

      {value.kind === 'dataset' && (
        <div className="grid grid-cols-1 gap-2 sm:grid-cols-3">
          <select aria-label="Dataset" className={inputClass} value={value.datasetId}
                  onChange={(e) => set({ datasetId: e.target.value })}>
            <option value="">choose a dataset</option>
            {datasets.map((d) => <option key={d.id} value={d.id}>{d.name}</option>)}
          </select>
          <input aria-label="Split" className={inputClass} placeholder="split (if several)" value={value.split}
                 onChange={(e) => set({ split: e.target.value })} />
          <input aria-label="Column" className={inputClass} placeholder="column (if no `text`)" value={value.column}
                 onChange={(e) => set({ column: e.target.value })} />
        </div>
      )}

      {value.kind === 'version' && shelf.kind === 'ready' && (
        <div className="space-y-1">
          <select aria-label="miDataworks version" className={inputClass} value={value.versionId}
                  onChange={(e) => set({ versionId: e.target.value })}>
            <option value="">choose a fit_corpus version</option>
            {shelf.items.map((v) => (
              <option key={v.version_id} value={v.version_id}>
                {v.version_id} · v{String(v.number ?? '?')} · {String(v.state ?? '')}
                {v.sensitivity ? ` · ${String(v.sensitivity)}` : ''}
              </option>
            ))}
          </select>
          {shelf.items.length === 0 && (
            <p className="text-[11px] text-slate-500">No fit_corpus version for this model in miDataworks.</p>
          )}
          {detail && (
            <p className="text-[11px] text-slate-600 dark:text-slate-400" data-testid="jlens-fit-version-detail">
              {fitRows ?? '?'} rows · band {String(mark?.min_chars ?? '?')}–{String(mark?.max_chars ?? '?')} characters
              · n {String(mark?.n ?? '?')} · seed {String(mark?.seed ?? '?')} · commit{' '}
              <code className="select-all font-mono">{commit ? commit.slice(0, 12) : 'unpublished'}</code>
              {caveats.length > 0 && <> · caveats: {caveats.map((c) => c.code ?? c.message).join(', ')}</>}
            </p>
          )}
          {detailError && <p className="text-[11px] text-red-600 dark:text-red-400" role="alert">{detailError}</p>}
        </div>
      )}
    </fieldset>
  );
}
