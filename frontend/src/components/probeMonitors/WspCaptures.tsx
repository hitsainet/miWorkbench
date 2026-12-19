/**
 * A probe's held-out captures and their parity (ENH-010 044 FR-1, FR-16; US-1; FTASKS 16.2).
 *
 * The request names what it will cost before it is sent — which sets would run, their rows, and whether the probe's
 * model fits on a card now (`GET /wsp/captures/preflight`). While a capture runs, its own task-queue row shows set
 * k of n and rows x of y (the W5 reading, `ProbeGpuJobProgress`); once done, each set shows `parity: passed` with the
 * two numbers it compared, or why it failed.
 *
 * From this page the capture runs at once (the operator's own call); an agent's request waits for the operator.
 */
import { useEffect, useState } from 'react';

import type { TaskQueueEntry } from '../../types/taskQueue';
import type { WspCapture } from '../../types/wsp';
import { useWspStore } from '../../stores/wspStore';
import { WspJobLine } from './WspJobLine';
import { parityLine } from './wspText';

const STATUS_WORDS: Record<string, string> = {
  pending: 'queued',
  running: 'running',
  ready: 'done',
  parity_failed: 'parity failed',
  failed: 'failed',
};

interface WspCapturesProps {
  probeId: string;
  captures: WspCapture[];
  jobs: TaskQueueEntry[];
  datasetNames: Record<string, string>;
}

export function WspCaptures({ probeId, captures, jobs, datasetNames }: WspCapturesProps) {
  const { preflight, preflightRefusal, busy, loadPreflight, requestCapture } = useWspStore();
  const [confirming, setConfirming] = useState(false);
  const current = captures.filter((c) => !c.superseded_at);
  const live = current.some((c) => c.status === 'pending' || c.status === 'running');

  useEffect(() => {
    void loadPreflight(probeId);
  }, [probeId, live, loadPreflight]);

  const toRun = preflight?.sets.filter((s) => s.would_run) ?? [];
  const blocked = preflight?.refusal ?? null;

  return (
    <div className="mt-3" data-testid="wsp-captures">
      <p className="text-xs uppercase text-slate-400">Held-out captures</p>
      {current.length === 0 ? (
        <p className="mt-1 text-sm text-slate-400" data-testid="wsp-captures-none">
          This probe&apos;s held-out sets are not captured yet.
        </p>
      ) : (
        <ul className="mt-1 space-y-1">
          {current.map((capture) => (
            <li key={capture.id} className="text-sm text-slate-300" data-testid="wsp-capture" data-status={capture.status}>
              <span className="font-mono text-xs text-slate-400">{capture.role}</span>{' '}
              {datasetNames[capture.dataset_id] ?? capture.dataset_id}
              {capture.rows != null ? ` · ${capture.rows.toLocaleString('en-US')} rows` : ''} —{' '}
              <span className={capture.status === 'ready' ? 'text-emerald-300' : capture.status === 'pending' || capture.status === 'running' ? 'text-amber-300' : 'text-red-300'}>
                {STATUS_WORDS[capture.status] ?? capture.status}
              </span>
              {capture.parity ? (
                <span className="block text-xs text-slate-400" data-testid="wsp-capture-parity">
                  {parityLine(capture.parity, capture.role)}
                </span>
              ) : null}
              {capture.error ? <span className="block text-xs text-red-300">{capture.error}</span> : null}
            </li>
          ))}
        </ul>
      )}
      {jobs.map((job) => (
        <WspJobLine key={job.id} task={job} />
      ))}

      {preflightRefusal ? (
        <p className="mt-2 text-xs text-amber-300" data-testid="wsp-preflight-refusal">
          A capture cannot run now: {preflightRefusal.message}
        </p>
      ) : null}
      {preflight && toRun.length > 0 && !live ? (
        confirming ? (
          <div className="mt-2 rounded-control border border-slate-700 p-2 text-sm" data-testid="wsp-capture-confirm">
            <p className="text-slate-300">
              A GPU job: {toRun.length} {toRun.length === 1 ? 'set' : 'sets'},{' '}
              {preflight.rows_to_run.toLocaleString('en-US')} rows, the probe&apos;s model loaded on one card.
            </p>
            <ul className="mt-1 text-xs text-slate-400">
              {toRun.map((s) => (
                <li key={`${s.role}-${s.dataset_id}`}>
                  {s.role} · {datasetNames[s.dataset_id] ?? s.dataset_id} · {s.rows.toLocaleString('en-US')} rows
                </li>
              ))}
            </ul>
            {preflight.gpu?.message ? <p className="mt-1 text-xs text-slate-400">{String(preflight.gpu.message)}</p> : null}
            {blocked ? <p className="mt-1 text-xs text-red-300">{blocked.message}</p> : null}
            <div className="mt-2 flex gap-2">
              <button
                type="button"
                disabled={busy || Boolean(blocked)}
                onClick={async () => {
                  if (await requestCapture(probeId)) setConfirming(false);
                }}
                className="rounded-control bg-emerald-600 px-3 py-1 text-xs font-medium text-white disabled:opacity-40"
                data-testid="wsp-capture-start"
              >
                Capture now
              </button>
              <button
                type="button"
                onClick={() => setConfirming(false)}
                className="rounded-control border border-slate-700 px-3 py-1 text-xs text-slate-300"
              >
                Cancel
              </button>
            </div>
          </div>
        ) : (
          <button
            type="button"
            onClick={() => setConfirming(true)}
            className="mt-2 rounded-control border border-emerald-700 px-3 py-1 text-xs text-emerald-300 hover:bg-emerald-950/40"
            data-testid="wsp-capture-request"
          >
            Request capture…
          </button>
        )
      ) : null}
    </div>
  );
}
