/**
 * "Export verdict" on a behaviour (ENH-014 PW3c FR-3c.10, sweep B 19): the `mistudio.behaviour-verdict/v1`
 * document of one candidate of the blend report open in the family above, sliced from the stored report (nothing
 * is recomputed). The server refuses a stale report, and a candidate whose union is over the target false-positive
 * rate unless a reason is given; its refusal is shown as it came.
 */
import { useState } from 'react';

import { behavioursApi, type BehaviourVerdictExportAnswer, type BehaviourVerdictExportBody } from '../../api/behaviours';
import { useProbeFamiliesStore } from '../../stores/probeFamiliesStore';

export function BehaviourVerdictExport({ behaviourKey }: { behaviourKey: string }) {
  const openReport = useProbeFamiliesStore((state) => state.openReport);
  const report = openReport && openReport.behaviour_key === behaviourKey ? openReport : null;
  const order = report?.report?.ranking.order ?? [];
  const [candidate, setCandidate] = useState('');
  const [overBudget, setOverBudget] = useState('');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [exported, setExported] = useState<BehaviourVerdictExportAnswer | null>(null);

  const chosen = order.includes(candidate) ? candidate : order[0] ?? '';
  const ready = report?.status === 'done' && !!report.report && !!chosen;

  async function exportVerdict() {
    if (!report || !chosen) return;
    const body: BehaviourVerdictExportBody = { model: report.model_id, report_id: report.report_id, candidate: chosen };
    if (overBudget.trim()) body.acknowledge_over_budget = overBudget.trim();
    setBusy(true);
    setError(null);
    setExported(null);
    try {
      setExported(await behavioursApi.exportVerdict(behaviourKey, body));
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  }

  return (
    <section aria-label="Behaviour verdict export" className="space-y-1 text-xs text-slate-300">
      <h4 className="text-sm font-semibold text-slate-200">Behaviour verdict</h4>
      {!ready ? (
        <p className="text-slate-500">Open a done blend report in the probe family above to export one of its candidates.</p>
      ) : (
        <div className="flex flex-wrap items-end gap-2">
          <label>
            Candidate{' '}
            <select aria-label="Verdict candidate" value={chosen} onChange={(e) => setCandidate(e.target.value)}
              className="rounded-control border border-slate-700 bg-slate-900">
              {order.map((name) => <option key={name} value={name}>{name}</option>)}
            </select>
          </label>
          <label>
            Reason, if over the false-positive budget{' '}
            <input aria-label="Over-budget reason" value={overBudget} onChange={(e) => setOverBudget(e.target.value)}
              className="rounded-control border border-slate-700 bg-slate-900" />
          </label>
          <button type="button" disabled={busy} className="rounded-control bg-sky-800 px-2 py-1 text-white"
            onClick={() => void exportVerdict()}>
            Export verdict
          </button>
          <span className="text-slate-500">from report {report.report_id} on {report.model_id}</span>
        </div>
      )}
      {error ? <p role="alert" className="text-red-400">{error}</p> : null}
      {exported ? (
        <div data-testid="verdict-exported">
          <p>
            Exported: {exported.bytes.toLocaleString()} bytes, sha256 <span className="font-mono">{exported.definition_sha256}</span>{' '}
            (of the server&apos;s canonical bytes).
          </p>
          <details>
            <summary>The document</summary>
            <pre className="max-h-64 overflow-auto whitespace-pre-wrap break-all">{JSON.stringify(exported.definition, null, 2)}</pre>
          </details>
        </div>
      ) : null}
    </section>
  );
}
