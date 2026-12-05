/**
 * "Link view" on a behaviour (ENH-014 PW3c FR-3c.10, sweep B 28): link a registered probe dataset view that is not
 * yet adopted. The views are read when the picker opens. `use` left at "the view's own role" is not sent, as the
 * route defaults it; a blank reason is not sent either.
 */
import { useState } from 'react';

import { behavioursApi, type BehaviourViewLinkBody } from '../../api/behaviours';
import { probeMonitorsApi } from '../../api/probeMonitors';
import type { ProbeDataset } from '../../types/probeMonitor';
import { setLine } from '../common/setLine';
import { activeViews } from './datasetArchive';

const USES = ['train', 'eval', 'calibration', 'blend_fit'] as const;

interface Props {
  behaviourKey: string;
  /** The views already adopted (not offered again). */
  linkedIds: string[];
  /** Called after a successful link, to reload the behaviour. */
  onLinked: () => void;
}

export function LinkViewPicker({ behaviourKey, linkedIds, onLinked }: Props) {
  const [views, setViews] = useState<ProbeDataset[] | null>(null);
  const [viewId, setViewId] = useState('');
  const [use, setUse] = useState('');
  const [reason, setReason] = useState('');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const offered = (views ?? []).filter((v) => !linkedIds.includes(v.id));
  const input = 'rounded-control border border-slate-700 bg-slate-900 text-xs';

  async function open() {
    try {
      setViews(activeViews(await probeMonitorsApi.listDatasets()));
      setError(null);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    }
  }

  async function link() {
    const body: BehaviourViewLinkBody = {};
    if (use) body.use = use as BehaviourViewLinkBody['use'];
    if (reason.trim()) body.reason = reason.trim();
    setBusy(true);
    try {
      await behavioursApi.linkView(behaviourKey, viewId, body);
      setError(null);
      setViewId('');
      setReason('');
      setViews(null);
      onLinked();
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  }

  if (views === null) {
    return (
      <div className="text-xs">
        <button type="button" className="text-sky-400 underline" onClick={() => void open()}>Link a view…</button>
        {error ? <p role="alert" className="text-red-400">{error}</p> : null}
      </div>
    );
  }
  return (
    <div className="flex flex-wrap items-end gap-2 text-xs text-slate-300" aria-label="Link a view">
      <label>
        View{' '}
        <select aria-label="View to link" value={viewId} onChange={(e) => setViewId(e.target.value)} className={input}>
          <option value="">choose a view</option>
          {offered.map((v) => <option key={v.id} value={v.id}>{setLine(v.id, v.name)} ({v.role})</option>)}
        </select>
      </label>
      <label>
        Use{' '}
        <select aria-label="Use of the view" value={use} onChange={(e) => setUse(e.target.value)} className={input}>
          <option value="">the view&apos;s own role</option>
          {USES.map((u) => <option key={u} value={u}>{u.replace('_', ' ')}</option>)}
        </select>
      </label>
      <label>
        Reason <input aria-label="Link reason" value={reason} onChange={(e) => setReason(e.target.value)} className={input} />
      </label>
      <button type="button" disabled={busy || !viewId} className="rounded-control bg-sky-800 px-2 py-1 text-white disabled:bg-slate-700"
        onClick={() => void link()}>
        Link view
      </button>
      <button type="button" className="text-slate-400 underline" onClick={() => setViews(null)}>Close</button>
      {offered.length === 0 ? <p className="w-full text-slate-500">Every active view is already linked.</p> : null}
      {error ? <p role="alert" className="w-full text-red-400">{error}</p> : null}
    </div>
  );
}
