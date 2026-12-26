/**
 * A lens's weight-space programming (WSP) experiments (2026-12-23, UI and MCP parity): the UI twin of
 * `manage_wsp_experiment` (`list` with `lens_slug`, `get`, `evaluate`) and of `import_jlens_wsp_candidate` for an
 * experiment's verdicted candidate.
 *
 * ⚠ WHY THIS EXISTS: a J-Lens repair run in miForge (an experiment on one of this lens's J-Lens WSP bundles, no probe)
 * showed nowhere in the UI; only the MCP tools reached it. Each experiment reads as on a probe's page (the shared
 * `WspExperimentView`: status, miForge's run, the verdict with its reasons, every held-out set's figures, controls,
 * the evaluation's and the import's job state), with two differences: the evaluation is asked here, and the import
 * makes a NEW LENS (`POST /jlens/wsp/candidates/import` with `experiment_id`), never a probe. The parent lens is never
 * changed. The bundles themselves are listed by the export card above.
 */
import { useCallback, useEffect, useState } from 'react';
import { ChevronDown, ChevronRight } from 'lucide-react';

import { jlensApi } from '../../api/jlens';
import { wspApi } from '../../api/wsp';
import { useWspStore } from '../../stores/wspStore';
import type { WspExperiment, WspExperimentRow } from '../../types/wsp';
import { WspExperimentView } from '../probeMonitors/WspExperimentView';
import { EXPERIMENT_STATUS_WORDS } from '../probeMonitors/wspText';

export const JLENS_WSP_POLL_MS = 5000;
const PAGE = 20;
const ACK_VERDICTS = ['not_significant', 'regressed', 'unmeasured', 'improved_unconfirmed', 'out_of_scope'] as const;

type ExperimentApi = Pick<typeof wspApi, 'listLensExperimentRows' | 'getExperiment' | 'evaluateExperiment'>;
type LensImportApi = Pick<typeof jlensApi, 'importWspCandidate'>;

interface Props {
  slug: string;
  api?: ExperimentApi;
  importApi?: LensImportApi;
  initiallyOpen?: boolean;
}

function messageOf(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

function running(x: WspExperiment | null): boolean {
  if (!x) return false;
  const jobs = [x.jobs?.evaluation?.status, x.jobs?.import?.status];
  return Boolean(x.open) || jobs.some((s) => s === 'queued' || s === 'running');
}

function LensImportForm({
  experiment,
  api,
  onDone,
  onCancel,
}: {
  experiment: WspExperiment;
  api: LensImportApi;
  onDone: (text: string) => void;
  onCancel: () => void;
}) {
  const verdict = experiment.standing ?? experiment.verdict?.value ?? null;
  const needsAck = verdict !== 'improved';
  const [prompts, setPrompts] = useState('');
  const [reason, setReason] = useState('');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const bandPrompts = prompts
    .split('\n')
    .map((p) => p.trim())
    .filter(Boolean);
  const ackVerdict = verdict && (ACK_VERDICTS as readonly string[]).includes(verdict) ? verdict : null;

  async function submit(event: React.FormEvent) {
    event.preventDefault();
    setBusy(true);
    setError(null);
    try {
      const body: Record<string, unknown> = { experiment_id: experiment.id, band_prompts: bandPrompts };
      if (needsAck && ackVerdict) body.acknowledgement = { verdict: ackVerdict, reason: reason.trim() };
      const answer = await api.importWspCandidate(body);
      if (answer.status === 'pending_approval') {
        onDone(`The import waits for approval ${String(answer.approval_request_id ?? '')}.`);
      } else {
        onDone(
          `Import queued${answer.task_id ? ` (task ${String(answer.task_id)})` : ''}: new lens ${String(
            answer.derived_slug ?? 'unknown',
          )}, ${String(answer.gate_path ?? 'unknown')} gate.`,
        );
      }
    } catch (e) {
      setError(messageOf(e));
    } finally {
      setBusy(false);
    }
  }

  return (
    <form
      onSubmit={submit}
      className="mt-1 space-y-1 rounded-control border border-slate-700 p-2"
      aria-label="Import the candidate as a new lens"
      data-testid="jlens-wsp-experiment-import-form"
    >
      <p className="text-xs text-slate-300">
        Import candidate {experiment.run?.candidate_id ?? ''} of experiment {experiment.id} as a new lens. The lens it
        was cut from is never changed; the edited layers are validated again and their band rows measured on the
        prompts below (a graphics processing unit (GPU) job).
      </p>
      <label className="block text-xs text-slate-300">
        Band prompts (one per line; use the parent lens&apos;s band report corpus)
        <textarea
          value={prompts}
          onChange={(e) => setPrompts(e.target.value)}
          rows={3}
          className="block w-full rounded-control border border-slate-600 bg-slate-900 px-1 text-xs"
        />
      </label>
      {needsAck ? (
        ackVerdict ? (
          <label className="block text-xs text-amber-300">
            The verdict is {ackVerdict}, not improved: say why you accept it
            <input
              value={reason}
              required
              maxLength={2000}
              onChange={(e) => setReason(e.target.value)}
              className="ml-2 rounded-control border border-slate-600 bg-slate-900 px-1 text-xs"
            />
          </label>
        ) : (
          <p className="text-xs text-red-300">The verdict {verdict ?? 'unknown'} cannot be imported.</p>
        )
      ) : null}
      <div className="flex gap-2">
        <button
          type="submit"
          disabled={busy || bandPrompts.length === 0 || (needsAck && (!ackVerdict || !reason.trim()))}
          className="rounded-control bg-emerald-700 px-2 py-1 text-xs text-white disabled:opacity-50"
          data-testid="jlens-wsp-experiment-import-submit"
        >
          {busy ? 'Importing…' : 'Import as a new lens'}
        </button>
        <button type="button" onClick={onCancel} className="text-xs text-slate-400 underline">
          cancel
        </button>
      </div>
      {error ? (
        <p role="alert" className="text-xs text-red-400">
          {error}
        </p>
      ) : null}
    </form>
  );
}

/** The default reads go through the WSP store, so every client method keeps one caller (probeClientIsReachable). */
const STORE_API: ExperimentApi = {
  listLensExperimentRows: (slug, offset) => useWspStore.getState().loadLensExperimentRows(slug, offset),
  getExperiment: (experimentId) => useWspStore.getState().fetchExperiment(experimentId),
  evaluateExperiment: (experimentId) => wspApi.evaluateExperiment(experimentId),
};

export function JLensWspExperiments({ slug, api = STORE_API, importApi = jlensApi, initiallyOpen = false }: Props) {
  const [open, setOpen] = useState(initiallyOpen);
  const [rows, setRows] = useState<WspExperimentRow[]>([]);
  const [total, setTotal] = useState<number | null>(null);
  const [offset, setOffset] = useState(0);
  const [shown, setShown] = useState<WspExperiment | null>(null);
  const [importing, setImporting] = useState<WspExperiment | null>(null);
  const [pending, setPending] = useState(false);
  const [note, setNote] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [miforge, setMiforge] = useState<{ reachable: boolean; reason: string | null } | null>(null);

  const loadRows = useCallback(async () => {
    try {
      const answer = await api.listLensExperimentRows(slug, offset);
      setRows(answer.rows);
      setTotal(answer.total);
    } catch (e) {
      setError(messageOf(e));
    }
  }, [api, slug, offset]);

  const show = useCallback(
    async (experimentId: string) => {
      try {
        const x = await api.getExperiment(experimentId);
        setShown(x);
        const reach = (x as unknown as { miforge?: { reachable: boolean; reason: string | null } }).miforge;
        setMiforge(reach ?? null);
      } catch (e) {
        setError(messageOf(e));
      }
    },
    [api],
  );

  useEffect(() => {
    if (open) void loadRows();
  }, [open, loadRows]);

  const live = open && running(shown);
  useEffect(() => {
    if (!live || !shown) return undefined;
    const id = shown.id;
    const timer = window.setInterval(() => {
      void show(id);
      void loadRows();
    }, JLENS_WSP_POLL_MS);
    return () => window.clearInterval(timer);
  }, [live, shown, show, loadRows]);

  async function evaluate(x: WspExperiment) {
    if (!window.confirm(`Evaluate the candidate of ${x.id}? Each evaluation spends a use of every held-out set.`)) return;
    setPending(true);
    setError(null);
    try {
      await api.evaluateExperiment(x.id);
      setNote(`Evaluation of ${x.id} asked.`);
      await show(x.id);
      await loadRows();
    } catch (e) {
      setError(messageOf(e));
    } finally {
      setPending(false);
    }
  }

  return (
    <section className="mt-2 rounded-control border border-slate-700 p-2" data-testid="jlens-wsp-experiments">
      <button
        type="button"
        onClick={() => setOpen(!open)}
        aria-expanded={open}
        className="flex items-center gap-1 text-xs font-medium text-slate-600 dark:text-slate-300"
        data-testid="jlens-wsp-experiments-toggle"
      >
        {open ? <ChevronDown className="h-3 w-3" /> : <ChevronRight className="h-3 w-3" />}
        Weight-space programming (WSP) experiments on this lens
      </button>
      {open ? (
        <div className="mt-1 space-y-1">
          {miforge && !miforge.reachable ? (
            <p className="text-xs text-amber-500" data-testid="jlens-wsp-miforge-unreachable">
              miForge is not reachable, so experiments cannot be refreshed or evaluated: {miforge.reason}
            </p>
          ) : null}
          {error ? (
            <p role="alert" className="text-xs text-red-500">
              {error}
            </p>
          ) : null}
          {note ? <p className="text-xs text-emerald-500">{note}</p> : null}
          {total === 0 ? (
            <p className="text-xs text-slate-500">
              No experiment yet. Build a bundle above, then start a repair run in miForge on it; it appears here.
            </p>
          ) : null}
          <ul className="space-y-0.5 font-mono text-[11px]" data-testid="jlens-wsp-experiment-rows">
            {rows.map((r) => (
              <li key={r.id} data-testid="jlens-wsp-experiment-row" data-status={r.status ?? ''}>
                <button
                  type="button"
                  onClick={() => (shown?.id === r.id ? setShown(null) : void show(r.id))}
                  className="text-left text-slate-600 hover:underline dark:text-slate-300"
                >
                  {r.id} · {r.kind ?? '—'} · {(EXPERIMENT_STATUS_WORDS as Record<string, string>)[r.status ?? ''] ?? r.status ?? '—'}
                  {r.miforge_run_id ? ` · run ${r.miforge_run_id}` : ''}
                  {r.candidate_id ? ` · candidate ${r.candidate_id}` : ''}
                  {r.standing ?? r.verdict ? ` · verdict ${r.standing ?? r.verdict}` : ''}
                </button>
              </li>
            ))}
          </ul>
          {total !== null && total > PAGE ? (
            <div className="flex gap-2 text-xs">
              <button type="button" disabled={offset === 0} onClick={() => setOffset(Math.max(0, offset - PAGE))}>
                Newer
              </button>
              <button type="button" disabled={offset + rows.length >= total} onClick={() => setOffset(offset + PAGE)}>
                Older
              </button>
            </div>
          ) : null}
          {shown ? (
            <ul className="mt-1">
              <WspExperimentView
                probeId=""
                experiment={shown}
                jobs={[]}
                onEvaluate={(x) => void evaluate(x)}
                onImport={(x) => setImporting(x)}
                importLabel="Import as a new lens…"
                pending={pending}
              />
            </ul>
          ) : null}
          {importing ? (
            <LensImportForm
              experiment={importing}
              api={importApi}
              onCancel={() => setImporting(null)}
              onDone={(text) => {
                setNote(text);
                setImporting(null);
                void show(importing.id);
              }}
            />
          ) : null}
        </div>
      ) : null}
    </section>
  );
}
