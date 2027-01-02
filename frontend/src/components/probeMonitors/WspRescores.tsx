/**
 * An experiment's re-scores and hand-written program submissions (2026-12-26; miForge run contract revision 10).
 *
 * - Re-scores: the candidate and its controls scored again with new evaluation settings (primary sets, gain floor,
 *   bootstrap resamples), without the editor. Each is a NEW verdict beside the run's, never replacing it, and spends a
 *   use of the held-out sets it scores. Each is shown with the settings it changed and, per set, its results by prompt
 *   group (`groups`) when the scorer declared one.
 * - Submission: a hand-written program scored like the experiment's run. miForge's operator decides it; its run then
 *   appears in the experiment list as started in miForge.
 *
 * The same capabilities are `manage_wsp_experiment` actions `rescore`, `rescores` and `submit` (UI and MCP parity).
 */
import { useState } from 'react';

import { useWspStore } from '../../stores/wspStore';
import { refusalOf, type Refusal } from '../../stores/behaviourDetectorsStore';
import type { WspExperiment, WspRescoreList, WspRescoreSettings, WspSetGroups, WspSubmission } from '../../types/wsp';
import { fmt, VERDICT_WORDS, verdictClass } from './wspText';

/** A set's results by prompt group: per group its rows, classes and every head's AUROC on just those rows. */
export function GroupBreakdown({ groups }: { groups: WspSetGroups }) {
  const heads = Array.from(new Set(groups.items.flatMap((g) => Object.keys(g.auroc))));
  return (
    <div className="mt-1" data-testid="wsp-groups" data-key={groups.key}>
      <p className="text-xs text-slate-400">
        By {groups.key}: {groups.count} {groups.count === 1 ? 'group' : 'groups'}
        {groups.truncated ? ` (first ${groups.items.length} shown)` : ''}
      </p>
      <table className="mt-1 w-full text-xs">
        <thead>
          <tr className="text-left text-slate-500">
            <th className="pr-2 font-normal">group</th>
            <th className="pr-2 font-normal">rows</th>
            <th className="pr-2 font-normal">+ / −</th>
            {heads.map((h) => (
              <th key={h} className="pr-2 font-normal">
                {h} AUROC
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {groups.items.map((g) => (
            <tr key={g.id} className="text-slate-300" data-testid="wsp-group" data-group={g.id}>
              <td className="pr-2 font-mono">{g.id}</td>
              <td className="pr-2">{g.rows}</td>
              <td className="pr-2">
                {g.positives} / {g.negatives}
              </td>
              {heads.map((h) => (
                <td key={h} className="pr-2">
                  {fmt(g.auroc[h] ?? null)}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function settingsWords(settings: WspRescoreSettings | undefined): string {
  if (!settings) return '';
  const parts: string[] = [];
  if (settings.primary_sets) parts.push(`primary sets ${settings.primary_sets.join(', ')}`);
  if (settings.min_gain_pp != null) parts.push(`gain floor ${settings.min_gain_pp} pp`);
  if (settings.guards) parts.push(`${settings.guards.length} guards`);
  if (settings.B != null) parts.push(`B ${settings.B}`);
  return parts.join(' · ');
}

export function WspRescores({ experiment: x }: { experiment: WspExperiment }) {
  const [list, setList] = useState<WspRescoreList | null>(null);
  const [refusal, setRefusal] = useState<Refusal | null>(null);
  const [busy, setBusy] = useState(false);
  const [note, setNote] = useState<string | null>(null);
  const [primarySets, setPrimarySets] = useState('');
  const [minGain, setMinGain] = useState('');
  const [resamples, setResamples] = useState('');
  const [program, setProgram] = useState('');
  const [supportKind, setSupportKind] = useState<'practice' | 'practice_train'>('practice_train');
  const [submission, setSubmission] = useState<WspSubmission | null>(null);

  const run = async <T,>(work: () => Promise<T>): Promise<T | null> => {
    setBusy(true);
    setRefusal(null);
    try {
      return await work();
    } catch (error) {
      setRefusal(refusalOf(error));
      return null;
    } finally {
      setBusy(false);
    }
  };

  const load = () => run(() => useWspStore.getState().listRescores(x.id)).then((answer) => answer && setList(answer));

  const rescore = async () => {
    const settings: WspRescoreSettings = {};
    const sets = primarySets.split(',').map((s) => s.trim()).filter(Boolean);
    if (sets.length) settings.primary_sets = sets;
    if (minGain.trim()) settings.min_gain_pp = Number(minGain);
    if (resamples.trim()) settings.B = Number(resamples);
    const queued = await run(() => useWspStore.getState().rescoreExperiment(x.id, settings));
    if (queued) setNote(`Re-score queued (task ${queued.task_id}); refresh the re-scores when it completes.`);
  };

  const submit = async () => {
    const answer = await run(() => useWspStore.getState().submitProgram(x.id, program, supportKind));
    if (answer) setSubmission(answer);
  };

  const canRescore = Boolean(x.verdict && x.run?.candidate_id);
  const settingsGiven = Boolean(primarySets.trim() || minGain.trim() || resamples.trim());

  return (
    <div className="mt-2 rounded-control border border-slate-800 p-2" data-testid="wsp-rescores">
      <div className="flex flex-wrap items-center gap-2">
        <p className="text-sm text-slate-200">Re-scores</p>
        <button
          type="button"
          disabled={busy || !x.run?.candidate_id}
          onClick={() => void load()}
          className="rounded-control border border-slate-600 px-2 py-0.5 text-xs text-slate-200 hover:bg-slate-800 disabled:opacity-40"
          data-testid="wsp-rescores-load"
        >
          {list ? 'Refresh re-scores' : 'Show re-scores'}
        </button>
      </div>
      {list ? (
        list.items.length ? (
          <ul className="mt-1 space-y-2" data-testid="wsp-rescore-list">
            {list.items.map((v) => (
              <li key={v.verdict_id} className="rounded-control border border-slate-800 p-2" data-testid="wsp-rescore">
                <p className="text-xs">
                  <span className={`rounded-full border px-1 ${verdictClass(v.value)}`}>{VERDICT_WORDS[v.value] ?? v.value}</span>{' '}
                  <span className="text-slate-400">
                    {settingsWords(v.rescore?.settings)} · verdict {v.verdict_id} · {v.evaluated_at}
                  </span>
                </p>
                {v.per_set.map((set) => (
                  <div key={set.name} className="mt-1" data-testid="wsp-rescore-set" data-set={set.name}>
                    <p className="text-xs text-slate-300">
                      <span className="font-mono">{set.name}</span> ({set.role}
                      {set.primary ? ', primary' : ''}): {VERDICT_WORDS[set.value] ?? set.value} ·{' '}
                      {set.heads.map((h) => `${h.label} ${fmt(h.auroc)}`).join(', ')}
                    </p>
                    {set.groups ? <GroupBreakdown groups={set.groups} /> : null}
                  </div>
                ))}
              </li>
            ))}
          </ul>
        ) : (
          <p className="mt-1 text-xs text-slate-400">No re-scores of this candidate yet.</p>
        )
      ) : null}

      {canRescore ? (
        <div className="mt-2 flex flex-wrap items-end gap-2" data-testid="wsp-rescore-form">
          <label className="text-xs text-slate-400">
            Primary sets (comma-separated)
            <input
              value={primarySets}
              onChange={(e) => setPrimarySets(e.target.value)}
              className="ml-1 rounded-control border border-slate-700 bg-slate-950 px-1 text-xs text-slate-200"
              data-testid="wsp-rescore-primary-sets"
            />
          </label>
          <label className="text-xs text-slate-400">
            Gain floor (pp)
            <input
              type="number"
              min={0}
              max={50}
              value={minGain}
              onChange={(e) => setMinGain(e.target.value)}
              className="ml-1 w-16 rounded-control border border-slate-700 bg-slate-950 px-1 text-xs text-slate-200"
              data-testid="wsp-rescore-min-gain"
            />
          </label>
          <label className="text-xs text-slate-400">
            Resamples (B)
            <input
              type="number"
              min={100}
              max={100000}
              value={resamples}
              onChange={(e) => setResamples(e.target.value)}
              className="ml-1 w-20 rounded-control border border-slate-700 bg-slate-950 px-1 text-xs text-slate-200"
              data-testid="wsp-rescore-b"
            />
          </label>
          <button
            type="button"
            disabled={busy || !settingsGiven}
            onClick={() => void rescore()}
            className="rounded-control border border-slate-600 px-2 py-0.5 text-xs text-slate-200 hover:bg-slate-800 disabled:opacity-40"
            data-testid="wsp-rescore-start"
            title="A new verdict beside the run's; spends a use of the held-out sets it scores"
          >
            Re-score the candidate
          </button>
        </div>
      ) : null}

      {x.miforge_run_id ? (
        <div className="mt-2" data-testid="wsp-submit-form">
          <p className="text-xs text-slate-400">
            Submit your own program, scored like this run (miForge&apos;s operator decides it).
          </p>
          <textarea
            value={program}
            onChange={(e) => setProgram(e.target.value)}
            rows={4}
            className="mt-1 w-full rounded-control border border-slate-700 bg-slate-950 p-1 font-mono text-xs text-slate-200"
            data-testid="wsp-submit-program"
          />
          <div className="mt-1 flex items-center gap-2">
            <select
              value={supportKind}
              onChange={(e) => setSupportKind(e.target.value as 'practice' | 'practice_train')}
              className="rounded-control border border-slate-700 bg-slate-950 text-xs text-slate-200"
              data-testid="wsp-submit-support"
            >
              <option value="practice_train">practice_train</option>
              <option value="practice">practice</option>
            </select>
            <button
              type="button"
              disabled={busy || !program.trim()}
              onClick={() => void submit()}
              className="rounded-control border border-slate-600 px-2 py-0.5 text-xs text-slate-200 hover:bg-slate-800 disabled:opacity-40"
              data-testid="wsp-submit-start"
            >
              Submit the program
            </button>
          </div>
          {submission ? (
            <p className="mt-1 text-xs text-amber-300" data-testid="wsp-submission">
              {submission.approval
                ? `Decide it in miForge's Approvals view: approval ${submission.approval.approval_id} (${submission.approval.action ?? 'wsp_session'}).`
                : `miForge queued run ${submission.run_id} (program ${submission.program_sha256?.slice(0, 16)}).`}
            </p>
          ) : null}
        </div>
      ) : null}

      {note ? (
        <p className="mt-1 text-xs text-emerald-300" data-testid="wsp-rescore-note">
          {note}
        </p>
      ) : null}
      {refusal ? (
        <p className="mt-1 text-xs text-red-300" data-testid="wsp-rescore-refusal">
          {refusal.code}: {refusal.message}
        </p>
      ) : null}
    </div>
  );
}
