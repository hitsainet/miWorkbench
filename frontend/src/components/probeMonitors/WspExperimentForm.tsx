/**
 * Start a WSP experiment through miForge (ENH-010 044 FR-12; FTASKS 16.3).
 *
 * The operator picks a ready bundle, the kind (repair, construct, inspect), the mode, miForge's editor endpoint and
 * the primary held-out sets, and states the task. miWorkbench checks the bundle and its live sensitivity first, then
 * miForge imports the bundle and files the run for the operator's approval IN MIFORGE (an external editor needs a
 * `not_sensitive` bundle). The experiment then moves on the page as miForge answers.
 */
import { useEffect, useState } from 'react';

import { useWspStore } from '../../stores/wspStore';
import type { WspBundle, WspStartExperimentBody } from '../../types/wsp';

export function WspExperimentForm({ probeId, bundles }: { probeId: string; bundles: WspBundle[] }) {
  const { endpoints, endpointsRefusal, busy, loadEndpoints, startExperiment } = useWspStore();
  const ready = bundles.filter((b) => b.status === 'ready');
  const [picked, setBundleId] = useState('');
  const [kind, setKind] = useState<WspStartExperimentBody['kind']>('repair');
  const [mode, setMode] = useState<WspStartExperimentBody['mode']>('session');
  const [endpointId, setEndpointId] = useState('');
  const [task, setTask] = useState('');
  const [objective, setObjective] = useState('');
  /** The operator's primary sets per bundle; a bundle not touched yet takes its eval sets. */
  const [chosen, setChosen] = useState<Record<string, string[]>>({});

  useEffect(() => {
    void loadEndpoints();
  }, [loadEndpoints]);

  const bundleId = picked || ready[0]?.bundle_id || '';
  const bundle = ready.find((b) => b.bundle_id === bundleId);
  const sets = (bundle?.manifest?.heldout_ref?.sets ?? []).filter((s) => s.role !== 'calibration');
  const primary = chosen[bundleId] ?? sets.filter((s) => s.role === 'eval').map((s) => s.name);
  const setPrimary = (names: string[]) => setChosen({ ...chosen, [bundleId]: names });

  if (!ready.length) {
    return <p className="mt-2 text-xs text-slate-400">An experiment starts from a ready bundle.</p>;
  }
  const canStart = Boolean(bundleId && endpointId && task.trim() && objective.trim() && primary.length) && !busy;

  return (
    <form
      className="mt-2 space-y-2 rounded-control border border-slate-700 p-2 text-sm"
      data-testid="wsp-experiment-form"
      onSubmit={(event) => {
        event.preventDefault();
        if (!canStart) return;
        void startExperiment({
          probe_id: probeId,
          bundle_id: bundleId,
          kind,
          mode,
          task: task.trim(),
          objective: objective.trim(),
          endpoint_id: endpointId,
          primary_sets: primary,
        });
      }}
    >
      <div className="flex flex-wrap gap-2">
        <select value={bundleId} onChange={(e) => setBundleId(e.target.value)} className="rounded-control border border-slate-700 bg-slate-950 px-2 py-1 text-xs" data-testid="wsp-form-bundle">
          {ready.map((b) => (
            <option key={b.bundle_id} value={b.bundle_id}>
              {b.bundle_id} ({b.sensitivity_snapshot?.value ?? 'unknown'})
            </option>
          ))}
        </select>
        <select value={kind} onChange={(e) => setKind(e.target.value as WspStartExperimentBody['kind'])} className="rounded-control border border-slate-700 bg-slate-950 px-2 py-1 text-xs" data-testid="wsp-form-kind">
          <option value="repair">repair</option>
          <option value="construct">construct</option>
          <option value="inspect">inspect</option>
        </select>
        <select value={mode} onChange={(e) => setMode(e.target.value as WspStartExperimentBody['mode'])} className="rounded-control border border-slate-700 bg-slate-950 px-2 py-1 text-xs" data-testid="wsp-form-mode">
          <option value="session">session</option>
          <option value="program">program</option>
        </select>
        <select value={endpointId} onChange={(e) => setEndpointId(e.target.value)} className="rounded-control border border-slate-700 bg-slate-950 px-2 py-1 text-xs" data-testid="wsp-form-endpoint">
          <option value="">editor endpoint…</option>
          {(endpoints ?? []).map((e) => (
            <option key={e.id} value={e.id} disabled={Boolean(e.runs_refused)}>
              {e.id} · {e.model} · {e.locality}
              {e.runs_refused ? ` (refused: ${e.runs_refused.code})` : ''}
            </option>
          ))}
        </select>
      </div>
      {endpointsRefusal ? (
        <p className="text-xs text-amber-300" data-testid="wsp-form-endpoints-refusal">
          miForge&apos;s editor endpoints could not be read: {endpointsRefusal.message}
        </p>
      ) : null}
      <textarea
        value={task}
        onChange={(e) => setTask(e.target.value)}
        rows={2}
        placeholder="The task, e.g. cut false alarms on everyday text without losing recall on the eval set"
        className="w-full rounded-control border border-slate-700 bg-slate-950 p-1 text-xs"
        data-testid="wsp-form-task"
      />
      <textarea
        value={objective}
        onChange={(e) => setObjective(e.target.value)}
        rows={2}
        placeholder="The objective: what this run is for, shown to the miForge operator who approves it"
        className="w-full rounded-control border border-slate-700 bg-slate-950 p-1 text-xs"
        data-testid="wsp-form-objective"
      />
      <fieldset className="text-xs text-slate-300">
        <legend className="text-slate-400">Primary held-out sets</legend>
        {sets.map((s) => (
          <label key={s.name} className="mr-3 inline-flex items-center gap-1">
            <input
              type="checkbox"
              checked={primary.includes(s.name)}
              onChange={(e) => setPrimary(e.target.checked ? [...primary, s.name] : primary.filter((n) => n !== s.name))}
            />
            {s.name} ({s.role})
          </label>
        ))}
      </fieldset>
      <button type="submit" disabled={!canStart} className="rounded-control bg-emerald-600 px-3 py-1 text-xs font-medium text-white disabled:opacity-40" data-testid="wsp-form-start">
        Start in miForge
      </button>
    </form>
  );
}
