/**
 * One dataset's sensitivity, read live, and the operator's mark (ENH-010 044 FR-7, US-7; FTASKS 16.2).
 *
 * A bundle states its data's sensitivity, and miForge sends only a `not_sensitive` bundle to an external editor. A
 * dataset miDataworks says nothing about reads `unknown` (treated as sensitive); the operator can mark it, with a
 * reason. A mark decides only where miDataworks states nothing, and may raise `not_sensitive` to `sensitive`; it never
 * lowers anything. Marks are the operator's own: the route refuses an agent. A bundle seals the value at build, so a
 * mark changes the NEXT bundle.
 */
import { useEffect, useState } from 'react';

import { useWspStore } from '../../stores/wspStore';
import { MIN_REASON_LENGTH } from './AcknowledgeDialog';

const VALUE_CLASS: Record<string, string> = {
  not_sensitive: 'text-emerald-300',
  sensitive: 'text-red-300',
  unknown: 'text-amber-300',
};

export function SensitivityMark({ datasetId, label }: { datasetId: string; label: string }) {
  const { sensitivity, busy, loadSensitivity, markSensitivity } = useWspStore();
  const [open, setOpen] = useState(false);
  const [value, setValue] = useState<'sensitive' | 'not_sensitive'>('not_sensitive');
  const [reason, setReason] = useState('');
  const read = sensitivity[datasetId];

  useEffect(() => {
    void loadSensitivity(datasetId);
  }, [datasetId, loadSensitivity]);

  return (
    <li className="text-sm text-slate-300" data-testid="wsp-sensitivity" data-dataset={datasetId}>
      {label}:{' '}
      <span className={VALUE_CLASS[read?.value ?? 'unknown']} data-testid="wsp-sensitivity-value">
        {read ? read.value.replace('_', ' ') : 'reading…'}
      </span>
      {read?.basis?.length ? (
        <span className="ml-1 text-xs text-slate-500">
          ({read.basis.map((b) => (b.source === 'operator_mark' ? `your mark: ${b.value}` : `${b.source}: ${b.value}`)).join('; ')})
        </span>
      ) : null}
      {!open ? (
        <button
          type="button"
          onClick={() => setOpen(true)}
          className="ml-2 text-xs text-emerald-300 underline"
          data-testid="wsp-sensitivity-open"
        >
          Mark…
        </button>
      ) : (
        <div className="mt-1 rounded-control border border-slate-700 p-2" data-testid="wsp-sensitivity-form">
          <select
            value={value}
            onChange={(e) => setValue(e.target.value as 'sensitive' | 'not_sensitive')}
            className="rounded-control border border-slate-700 bg-slate-950 px-2 py-1 text-xs"
            data-testid="wsp-sensitivity-choice"
          >
            <option value="not_sensitive">not sensitive</option>
            <option value="sensitive">sensitive</option>
          </select>
          <textarea
            value={reason}
            onChange={(e) => setReason(e.target.value)}
            rows={2}
            placeholder="Why — e.g. public benchmark text with no personal data"
            className="mt-1 w-full rounded-control border border-slate-700 bg-slate-950 p-1 text-xs"
            data-testid="wsp-sensitivity-reason"
          />
          <p className="text-[11px] text-slate-500">
            Recorded with the time as your decision. It never lowers what miDataworks states, and applies to the next
            bundle built. At least {MIN_REASON_LENGTH} characters.
          </p>
          <div className="mt-1 flex gap-2">
            <button
              type="button"
              disabled={busy || reason.trim().length < MIN_REASON_LENGTH}
              onClick={async () => {
                if (await markSensitivity(datasetId, value, reason.trim())) {
                  setOpen(false);
                  setReason('');
                }
              }}
              className="rounded-control bg-emerald-600 px-2 py-1 text-xs text-white disabled:opacity-40"
              data-testid="wsp-sensitivity-save"
            >
              Record mark
            </button>
            <button type="button" onClick={() => setOpen(false)} className="text-xs text-slate-400">
              Cancel
            </button>
          </div>
        </div>
      )}
    </li>
  );
}
