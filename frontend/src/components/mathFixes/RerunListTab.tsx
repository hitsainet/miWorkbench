/**
 * Settings → Re-run list (057 FR-057.39, FTDD section 7): stored artifacts computed before an ENH-018 fix, grouped by
 * fix, with the label and the MCP tool and arguments that re-run each. Reading the list starts nothing.
 */
import { useEffect, useState } from 'react';
import { fetchMathFixes, fetchRerunList, type MathFixSummary, type RerunFix } from '../../api/mathFixes';
import { HelpLink } from '../help/HelpLink';

export function RerunListTab() {
  const [fixes, setFixes] = useState<MathFixSummary[] | null>(null);
  const [open, setOpen] = useState<RerunFix | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    fetchMathFixes().then((r) => setFixes(r.fixes)).catch((e) => setError(String(e?.message ?? e)));
  }, []);

  const show = (id: string) => {
    fetchRerunList(id).then((r) => setOpen(r.fixes[0] ?? null)).catch((e) => setError(String(e?.message ?? e)));
  };

  if (error) return <p className="text-red-400">{error}</p>;
  if (!fixes) return <p className="text-slate-400">Loading…</p>;
  return (
    <div className="space-y-3" data-testid="rerun-list">
      <p className="text-sm text-slate-400">
        Results computed before a math correction keep their numbers and carry its label. Re-run the ones you rely on.
      </p>
      <HelpLink topic="math-fixes" />
      <table className="w-full text-sm">
        <thead><tr><th className="text-left">Fix</th><th className="text-left">Applies to</th><th>Count</th><th /></tr></thead>
        <tbody>
          {fixes.map((f) => (
            <tr key={f.id} data-testid={`fix-${f.id}`}>
              <td title={f.findings.join(', ')}>{f.id}</td>
              <td>{f.applies_to}</td>
              <td className="text-center">{f.count}{f.unchecked_kinds.length > 0 ? '+' : ''}</td>
              <td>{f.count > 0 && <button type="button" onClick={() => show(f.id)}>Show</button>}</td>
            </tr>
          ))}
        </tbody>
      </table>
      {open && (
        <div data-testid="rerun-items">
          <h4 className="font-semibold">{open.label} ({open.count})</h4>
          <ul>
            {open.items.map((i) => (
              <li key={`${i.kind}:${i.id}`}>
                {i.kind} {i.name ?? i.id}
                {i.rerun
                  ? <code className="ml-2">{i.rerun.tool}({JSON.stringify(i.rerun.args)})</code>
                  : <span className="ml-2 text-slate-400">label only</span>}
              </li>
            ))}
          </ul>
        </div>
      )}
    </div>
  );
}
