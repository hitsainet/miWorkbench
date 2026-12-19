/**
 * Author a runtime watchlist (BR-025).
 *
 * THE SCORING DEFINITION IS REQUIRED, and the server refuses a watchlist
 * without one. That is not paperwork: a threshold applied to a differently
 * computed score is a DIFFERENT DETECTOR, and the consumer at the other end
 * has no way to notice it is running one. The form mirrors the refusal rather
 * than letting a user discover it after export.
 *
 * The artifact reference is required for the same reason — a watchlist scored
 * through one lens and evaluated through another is not the detector it says
 * it is.
 */

import { useCallback, useEffect, useState } from 'react';
import { ListChecks, Loader2 } from 'lucide-react';
import { jlensApi } from '../../api/jlens';
import type { JLensWatchlist } from '../../types/jlens';
import { HelpLink } from '../help/HelpLink';
import { CalibrationResult } from './CalibrationResult';

interface WatchlistCardProps {
  /** Slug of the artifact this watchlist scores through. */
  artifactId: string | null;
}

interface Concept {
  token: string;
  threshold: number;
}

export function parseConcepts(raw: string): Concept[] {
  return raw
    .split('\n')
    .map((line) => line.trim())
    .filter(Boolean)
    .map((line) => {
      const [token, threshold] = line.split(/[,\t]/);
      return {
        token: (token ?? '').trim(),
        // A missing threshold is NOT defaulted to zero: zero fires on
        // everything, which is a detector that always says yes.
        threshold: Number.parseFloat((threshold ?? '').trim()),
      };
    })
    .filter((c) => c.token !== '' && Number.isFinite(c.threshold));
}

export function WatchlistCard({ artifactId }: WatchlistCardProps) {
  const [open, setOpen] = useState(false);
  const [name, setName] = useState('');
  const [scoring, setScoring] = useState('');
  const [conceptsRaw, setConceptsRaw] = useState('');
  const [busy, setBusy] = useState(false);
  const [saved, setSaved] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  // 054 FR-3: Save persists version 1 (bound to the lens's current digest); "validate only" keeps the old echo.
  const [validateOnly, setValidateOnly] = useState(false);
  const [refreshKey, setRefreshKey] = useState(0);

  const concepts = parseConcepts(conceptsRaw);
  const canSave =
    !busy &&
    !!artifactId &&
    name.trim() !== '' &&
    scoring.trim() !== '' &&
    concepts.length > 0;

  const save = async () => {
    if (!canSave || !artifactId) return;
    setBusy(true);
    setError(null);
    setSaved(null);
    try {
      const res = await jlensApi.createWatchlist({
        name: name.trim(),
        artifact_ref: artifactId,
        scoring_definition: scoring.trim(),
        concepts,
        validate_only: validateOnly,
      });
      setSaved(
        res.watchlist
          ? `${res.name} — saved as version ${res.watchlist.latest?.number ?? 1} (${res.concept_count} concepts)`
          : `${res.name} — ${res.concept_count} concepts, validated (not saved)`,
      );
      setRefreshKey((k) => k + 1);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'The watchlist was refused.');
    } finally {
      setBusy(false);
    }
  };

  return (
    <section className="rounded-card border border-slate-200 bg-white p-3 dark:border-slate-700 dark:bg-slate-800">
      <div className="flex flex-wrap items-center gap-2">
        <span className="text-xs font-medium text-slate-600 dark:text-slate-400">
          Watchlist
        </span>
        <button
          type="button"
          onClick={() => setOpen((v) => !v)}
          disabled={!artifactId}
          title={
            artifactId
              ? undefined
              : 'A watchlist scores THROUGH an artifact; fit one first.'
          }
          className="ml-auto flex items-center gap-1 rounded-control border border-slate-300 px-2 py-1 text-xs text-slate-700 hover:bg-slate-100 disabled:opacity-50 dark:border-slate-600 dark:text-slate-300 dark:hover:bg-slate-700"
        >
          <ListChecks className="h-3 w-3" />
          {open ? 'Close' : 'Author…'}
        </button>
      </div>

      {open && (
        <div className="mt-3 space-y-3">
          <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
            <label className="flex flex-col gap-1">
              <span className="text-xs text-slate-600 dark:text-slate-400">Name</span>
              <input
                value={name}
                onChange={(e) => setName(e.target.value)}
                placeholder="evaluation-awareness"
                className="rounded-control border border-slate-300 bg-white px-2 py-1.5 text-xs dark:border-slate-600 dark:bg-slate-900 dark:text-slate-100"
              />
            </label>
            <label className="flex flex-col gap-1">
              <span className="text-xs text-slate-600 dark:text-slate-400">
                Scoring definition — required
              </span>
              <input
                value={scoring}
                onChange={(e) => setScoring(e.target.value)}
                placeholder="max softmax prob over layers 10-15"
                className="rounded-control border border-slate-300 bg-white px-2 py-1.5 text-xs dark:border-slate-600 dark:bg-slate-900 dark:text-slate-100"
              />
            </label>
          </div>

          <label className="flex flex-col gap-1">
            <span className="text-xs text-slate-600 dark:text-slate-400">
              Concepts — one per line, <code>token, threshold</code>
            </span>
            <textarea
              rows={4}
              value={conceptsRaw}
              onChange={(e) => setConceptsRaw(e.target.value)}
              placeholder={' evaluation, 0.4\n test, 0.35'}
              className="rounded-control border border-slate-300 bg-white px-2 py-1.5 font-mono text-xs dark:border-slate-600 dark:bg-slate-900 dark:text-slate-100"
            />
            <span className="text-[10px] text-slate-500 dark:text-slate-500">
              {concepts.length} parsed. A line with no threshold is dropped, not
              defaulted — a zero threshold fires on everything.
            </span>
          </label>

          <p className="text-[10px] text-slate-500 dark:text-slate-500">
            The scoring definition travels with the list because a threshold
            applied to a differently computed score is a different detector, and
            the consumer cannot tell.
          </p>

          <label className="flex items-center gap-1 text-[11px] text-slate-600 dark:text-slate-400">
            <input type="checkbox" checked={validateOnly} onChange={(e) => setValidateOnly(e.target.checked)} />
            Validate only (do not save)
          </label>

          <button
            type="button"
            onClick={save}
            disabled={!canSave}
            className="rounded-control bg-emerald-600 px-3 py-1.5 text-sm font-medium text-white hover:bg-emerald-700 disabled:cursor-not-allowed disabled:bg-slate-300 dark:disabled:bg-slate-700"
          >
            {busy ? (
              <span className="flex items-center gap-1">
                <Loader2 className="h-3 w-3 animate-spin" /> Saving…
              </span>
            ) : validateOnly ? (
              'Validate'
            ) : (
              'Save'
            )}
          </button>

          {saved && (
            <p className="text-[11px] text-emerald-700 dark:text-emerald-400">
              {saved}
            </p>
          )}
          {error && (
            <p className="text-[11px] text-red-600 dark:text-red-400" role="alert">
              {error}
            </p>
          )}
        </div>
      )}
      <SavedWatchlists refreshKey={refreshKey} />
    </section>
  );
}

/** Rows of a calibration set: one JSON object per line (row_id, text, split_role, label, concept?, source_kind?). */
export function parseRows(raw: string): Array<Record<string, unknown>> {
  return raw
    .split('\n')
    .map((l) => l.trim())
    .filter(Boolean)
    .map((l) => {
      try {
        return JSON.parse(l) as Record<string, unknown>;
      } catch {
        return null;
      }
    })
    .filter((r): r is Record<string, unknown> => r !== null);
}

/**
 * 054: a row source for the API: a miDataworks version (its marked split, read from the download at the publish
 * commit) when a version id is given, else the inline rows. Null when neither is usable.
 */
export function rowSource(
  versionId: string,
  split: string,
  rows: Array<Record<string, unknown>>,
): Record<string, unknown> | null {
  const v = versionId.trim();
  if (v) return split.trim() ? { kind: 'midataworks', version_id: v, split: split.trim() } : { kind: 'midataworks', version_id: v };
  return rows.length > 0 ? { kind: 'inline', rows } : null;
}

/** The two inputs naming a miDataworks version and its marked split. */
export function VersionSourceInputs({ versionId, split, onVersion, onSplit, what }: {
  versionId: string; split: string; onVersion: (v: string) => void; onSplit: (v: string) => void; what: string;
}) {
  return (
    <div className="mt-1 flex gap-2 text-[11px]">
      <input aria-label={`${what} miDataworks version`} placeholder="or a miDataworks version id" value={versionId}
        onChange={(e) => onVersion(e.target.value)} className="flex-1 rounded-control border px-1" />
      <input aria-label={`${what} split`} placeholder="split (when several are marked)" value={split}
        onChange={(e) => onSplit(e.target.value)} className="w-40 rounded-control border px-1" />
    </div>
  );
}

/**
 * 054 FR-3/FR-4: the saved watchlists, each version with its stale line; the export is disabled with its reason
 * when the latest version is stale; a calibration form whose start needs a stated FPR target.
 */
export function SavedWatchlists({ refreshKey = 0 }: { refreshKey?: number }) {
  const [items, setItems] = useState<JLensWatchlist[]>([]);
  const [selected, setSelected] = useState<JLensWatchlist | null>(null);
  const [rowsRaw, setRowsRaw] = useState('');
  const [versionId, setVersionId] = useState('');
  const [split, setSplit] = useState('');
  const [fpr, setFpr] = useState('');
  const [familyFpr, setFamilyFpr] = useState('');
  const [aggregation, setAggregation] = useState<'mean' | 'max'>('mean');
  const [message, setMessage] = useState<string | null>(null);

  const load = useCallback(async () => {
    try {
      const res = await jlensApi.listWatchlists();
      setItems(res?.watchlists ?? []);
    } catch {
      setItems([]);
    }
  }, []);
  useEffect(() => {
    void load();
  }, [load, refreshKey]);

  const open = async (id: string) => setSelected(await jlensApi.getWatchlist(id));
  /** A new version carrying the latest's definition, bound to the lens's CURRENT digest: how a stale one is renewed. */
  const renew = async (id: string) => {
    setMessage(null);
    try {
      setSelected(await jlensApi.newWatchlistVersion(id, {}));
      void load();
    } catch (err) {
      setMessage(err instanceof Error ? err.message : 'The new version was refused.');
    }
  };
  const target = Number.parseFloat(fpr);
  const source = rowSource(versionId, split, parseRows(rowsRaw));
  // 057 FR-057.30: an optional FAMILY target; each concept is then cut at the Šidák target. Sent only when filled.
  const familyTarget = familyFpr.trim() ? Number.parseFloat(familyFpr) : null;
  const familyOk = familyTarget === null || (Number.isFinite(familyTarget) && familyTarget > 0 && familyTarget < 1);
  const canCalibrate = !!selected && source !== null && Number.isFinite(target) && target > 0 && target < 1 && familyOk;

  const calibrate = async () => {
    if (!selected || !canCalibrate || !source) return;
    setMessage(null);
    try {
      const res = await jlensApi.calibrateWatchlist(selected.id, {
        source,
        target_fpr: target,
        ...(familyTarget !== null ? { family_target_fpr: familyTarget } : {}),
        window_aggregation: aggregation,
      });
      setMessage(`Calibration ${res.calibration_id} ${res.status} (task ${res.task_id})`);
    } catch (err) {
      setMessage(err instanceof Error ? err.message : 'The calibration was refused.');
    }
  };

  if (items.length === 0) {
    return <p className="mt-2 text-[11px] text-slate-500">No saved watchlists.</p>;
  }
  return (
    <div className="mt-3 space-y-2" data-testid="saved-watchlists">
      <div className="flex items-center gap-1 text-xs font-medium text-slate-600 dark:text-slate-400">
        Saved watchlists <HelpLink topic="jlens-watchlists" />
      </div>
      <ul className="space-y-1 text-[11px]">
        {items.map((w) => (
          <li key={w.id} className="flex flex-wrap items-center gap-2">
            <button type="button" className="underline" onClick={() => void open(w.id)}>
              {w.name}
            </button>
            <span>v{w.latest?.number}</span>
            {w.latest?.stale && (
              <span className="text-red-600" data-testid={`stale-${w.id}`}>
                stale: {w.latest.stale_reason === 'lens_missing' ? 'lens no longer present' : 'lens refitted'}
              </span>
            )}
            <button
              type="button"
              disabled={!!w.latest?.stale}
              title={w.latest?.stale ? 'Stale: the lens was refitted; make a new version before exporting' : undefined}
              className="rounded-control border px-1 disabled:opacity-50"
            >
              Export
            </button>
            <button type="button" onClick={() => void renew(w.id)} className="rounded-control border px-1">
              New version on current lens
            </button>
          </li>
        ))}
      </ul>
      {selected && (
        <div className="space-y-2 rounded-control border border-slate-200 p-2 dark:border-slate-700">
          <div className="text-[11px] font-medium">{selected.name}: versions</div>
          <ul className="text-[11px]">
            {(selected.versions ?? []).map((v) => (
              <li key={v.id}>
                v{v.number} · {v.lens_slug} · {v.concepts.map((c) => `${c.token}≥${c.threshold ?? '∅'}`).join(', ')}
                {v.stale ? ' · stale' : ''}
                {v.calibration_id ? ` · calibrated (${v.calibration_id})` : ''}
                {(v.caveats ?? []).map((c) => (
                  <span key={c.concept} className="block text-amber-700 dark:text-amber-400"
                    data-testid={`caveat-${v.id}-${c.concept}`}>
                    {c.message}
                  </span>
                ))}
                {v.threshold_note && (
                  <span className="block text-slate-500" data-testid={`threshold-note-${v.id}`}>{v.threshold_note}</span>
                )}
              </li>
            ))}
          </ul>
          {(selected.calibrations ?? []).map((c) => (
            <CalibrationResult key={c.id} calibration={c} />
          ))}
          <label className="flex flex-col gap-1 text-[11px]">
            Calibration rows (one JSON object per line)
            <textarea aria-label="Calibration rows" rows={3} value={rowsRaw} onChange={(e) => setRowsRaw(e.target.value)}
              className="rounded-control border font-mono" />
          </label>
          <VersionSourceInputs what="Calibration" versionId={versionId} split={split} onVersion={setVersionId} onSplit={setSplit} />
          <div className="flex items-center gap-2 text-[11px]">
            <label>
              Target FPR (required){' '}
              <input aria-label="Target FPR" value={fpr} onChange={(e) => setFpr(e.target.value)}
                className="w-16 rounded-control border" />
            </label>
            <label title="Optional: the false-alarm rate for ANY concept firing; each concept is then cut at the Šidák target 1-(1-family)^(1/m)">
              Family target FPR (optional){' '}
              <input aria-label="Family target FPR" value={familyFpr} onChange={(e) => setFamilyFpr(e.target.value)}
                className="w-16 rounded-control border" />
            </label>
            <select aria-label="Aggregation" value={aggregation}
              onChange={(e) => setAggregation(e.target.value as 'mean' | 'max')}>
              <option value="mean">mean</option>
              <option value="max">max</option>
            </select>
            <button type="button" onClick={() => void calibrate()} disabled={!canCalibrate}
              className="rounded-control bg-emerald-600 px-2 py-1 text-white disabled:bg-slate-300">
              Calibrate
            </button>
          </div>
          {message && <p className="text-[11px]">{message}</p>}
        </div>
      )}
    </div>
  );
}
