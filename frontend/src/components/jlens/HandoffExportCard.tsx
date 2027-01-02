/**
 * J-Lens handoff export (ENH-016 051-B, FR-051.14): the UI twin of `export_jlens_handoff`, `list_jlens_handoffs` and
 * `get_jlens_handoff`.
 *
 * Shows what an export would meet now (the publication: current, of another file, or none), the lens's intervention
 * records as profile candidates (eligible, needing a reason, or not exportable, each with why), and the stored
 * handoffs (stale ones marked, never shown as current). An export is started here (GPU; it may wait for the operator)
 * and followed to its end; each stored handoff downloads as its JSON document. Eligibility is computed by the server.
 */

import { useCallback, useEffect, useRef, useState } from 'react';
import { Loader2 } from 'lucide-react';
import { jlensApi } from '../../api/jlens';
import { getTaskStatus } from '../../api/models';
import { AUTO_GPU, GpuRequest, GpuSelect } from '../common/GpuSelect';
import { CancelTaskButton } from './CancelTaskButton';
import { returnedWithoutBuilding } from './taskOutcome';
import { HelpLink } from '../help/HelpLink';
import { HubPublishForm } from './HubPublishForm';
import { InterventionPromptsView } from './InterventionPromptsView';
import type {
  JLensHandoffSendItem,
  JLensHandoffSendReport,
  JLensHandoffList,
  JLensHandoffProfileCandidate,
  JLensPositionsScope,
  JLensProfileScope,
  JLensWatchlist,
} from '../../types/jlens';

const POLL_MS = 5000;

type HandoffApi = Pick<typeof jlensApi, 'exportHandoff' | 'listHandoffs' | 'getHandoff'> &
  Partial<
    Pick<
      typeof jlensApi,
      | 'listWatchlists'
      | 'sendHandoffToMiServer'
      | 'publishHandoffToHub'
      | 'setMiServerProfileScope'
      | 'renameMiServerProfile'
      | 'getInterventionRecord'
      | 'getInterventionPrompts'
      | 'deleteInterventionPrompts'
      | 'intervene'
    >
  >;

/** miServer v1.51: where a served profile acts. `write` is what a weight edit of the block's write matrices reproduces. */
const SCOPE_LABEL: Record<JLensProfileScope, string> = {
  block_output: 'block output',
  write: 'write matrices (attention and MLP)',
};

interface HandoffExportCardProps {
  modelId: string;
  /** The lens id (artifact slug); '' when this model has none. */
  slug: string;
  api?: HandoffApi;
  taskStatus?: typeof getTaskStatus;
}

type Phase =
  | { kind: 'idle' }
  | { kind: 'running'; taskId: string }
  | { kind: 'failed'; reason: string }
  | { kind: 'finished' };

const PUBLICATION_TEXT: Record<string, string> = {
  jlens_not_published: 'Not published: miServer mounts published bytes only. Publish the lens first.',
  jlens_publication_stale:
    'The latest publication is of another lens file (or recorded no Hub commit). Publish this lens again.',
};

function short(s: string | null | undefined) {
  return s ? `${s.slice(0, 10)}…` : '—';
}

export function HandoffExportCard({ modelId, slug, api = jlensApi, taskStatus = getTaskStatus }: HandoffExportCardProps) {
  const [list, setList] = useState<JLensHandoffList | null>(null);
  const [readError, setReadError] = useState<string | null>(null);
  const [chosen, setChosen] = useState<Record<string, boolean>>({});
  const [reasons, setReasons] = useState<Record<string, string>>({});
  const [scopes, setScopes] = useState<Record<string, JLensPositionsScope>>({});
  // Demo gap G1: the name miServer gives each exported profile (applied by Send to miServer).
  const [names, setNames] = useState<Record<string, string>>({});
  // Demo gap G2: the record whose per-prompt results are shown.
  const [promptsOf, setPromptsOf] = useState<string | null>(null);
  /** Gap G-J: the one record shown whole (its key, and the record or the read's error). */
  const [recordOf, setRecordOf] = useState<{ key: string; record?: Record<string, unknown>; error?: string } | null>(
    null
  );
  const [gpu, setGpu] = useState<GpuRequest>(AUTO_GPU);
  const [phase, setPhase] = useState<Phase>({ kind: 'idle' });
  const [open, setOpen] = useState(false);
  // UI/MCP parity (train 2): export_jlens_handoff takes watchlist_ids; the card offers this lens's saved watchlists.
  const [watchlists, setWatchlists] = useState<JLensWatchlist[]>([]);
  const [pickedWatchlists, setPickedWatchlists] = useState<Record<string, boolean>>({});
  const timer = useRef<ReturnType<typeof setTimeout> | null>(null);
  useEffect(() => () => { if (timer.current) clearTimeout(timer.current); }, []);

  const reread = useCallback(async () => {
    if (!slug) return;
    setReadError(null);
    try {
      setList(await api.listHandoffs(slug));
    } catch (err) {
      setReadError(err instanceof Error ? err.message : 'Could not read the handoffs.');
    }
  }, [slug, api]);

  useEffect(() => {
    setList(null);
    setChosen({});
    setReasons({});
    setScopes({});
    setNames({});
    setPromptsOf(null);
    void reread();
  }, [reread]);

  const readiness = list?.readiness ?? null;
  const store = readiness?.watchlist_store ?? false;
  useEffect(() => {
    setPickedWatchlists({});
    if (!store || !slug || !api.listWatchlists) {
      setWatchlists([]);
      return;
    }
    let cancelled = false;
    api
      .listWatchlists()
      .then((answer) => {
        if (!cancelled) setWatchlists((answer.watchlists ?? []).filter((w) => w.latest?.lens_slug === slug));
      })
      .catch(() => {
        if (!cancelled) setWatchlists([]);
      });
    return () => {
      cancelled = true;
    };
  }, [store, slug, api]);
  const candidates = readiness?.profiles ?? [];
  const picked = candidates.filter((c) => chosen[c.record_key]);
  const missingReason = picked.find((c) => c.needs_acknowledgement && !(reasons[c.record_key] ?? '').trim());
  const running = phase.kind === 'running';
  const blocked = !modelId
    ? 'Select a model first.'
    : !slug
      ? 'No J-lens artifact for this model: a handoff carries a lens. Fit or download one first.'
      : !readiness
        ? 'Reading what an export would meet…'
        : readiness.refusal
          ? (PUBLICATION_TEXT[readiness.refusal] ?? readiness.refusal)
          : missingReason
            ? `Give a reason for the unvalidated record ${missingReason.record_key}, or leave it out.`
            : running
              ? 'An export is already running.'
              : null;

  const follow = (taskId: string) => {
    timer.current = setTimeout(async () => {
      try {
        const st = await taskStatus(taskId);
        if (st.state === 'SUCCESS') {
          const stopped = returnedWithoutBuilding(st.result);
          setPhase(stopped ? { kind: 'failed', reason: stopped } : { kind: 'finished' });
          void reread();
          return;
        }
        if (st.state === 'FAILURE' || st.state === 'REVOKED') {
          setPhase({ kind: 'failed', reason: st.error ?? 'Failed with no reported reason.' });
          return;
        }
        follow(taskId);
      } catch (err) {
        setPhase({ kind: 'failed', reason: err instanceof Error ? err.message : 'Lost track of the task.' });
      }
    }, POLL_MS);
  };

  const start = async () => {
    if (blocked) return;
    const keys = picked.map((c) => c.record_key);
    const carried = watchlists.filter((w) => pickedWatchlists[w.id] && !w.latest?.stale).map((w) => w.id);
    const acknowledge: Record<string, string> = {};
    const positions: Record<string, JLensPositionsScope> = {};
    const profileNames: Record<string, string> = {};
    for (const c of picked) {
      if (c.needs_acknowledgement) acknowledge[c.record_key] = reasons[c.record_key].trim();
      if (scopes[c.record_key] && scopes[c.record_key] !== 'all') positions[c.record_key] = scopes[c.record_key];
      const name = (names[c.record_key] ?? '').trim();
      if (name) profileNames[c.record_key] = name;
    }
    try {
      const accepted = await api.exportHandoff({
        model_id: modelId,
        lens_id: slug,
        ...(carried.length ? { watchlist_ids: carried } : {}),
        profile_record_keys: keys,
        acknowledge_unvalidated: acknowledge,
        positions_scope: positions,
        ...(Object.keys(profileNames).length ? { profile_names: profileNames } : {}),
        gpu,
      });
      setPhase({ kind: 'running', taskId: accepted.task_id });
      follow(accepted.task_id);
    } catch (err) {
      setPhase({ kind: 'failed', reason: err instanceof Error ? err.message : 'The export was refused.' });
    }
  };

  const download = async (handoffId: string) => {
    try {
      const read = await api.getHandoff(handoffId);
      const blob = new Blob([JSON.stringify(read.document, null, 1)], { type: 'application/json' });
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = `${handoffId}.json`;
      a.click();
      URL.revokeObjectURL(url);
    } catch (err) {
      setReadError(err instanceof Error ? err.message : 'Could not read the handoff.');
    }
  };

  const [sendWatchlists, setSendWatchlists] = useState(true);
  const [sendProfiles, setSendProfiles] = useState(true);
  const [sendScope, setSendScope] = useState<'' | JLensProfileScope>('');
  const [sending, setSending] = useState<string | null>(null);
  const [scopeEdit, setScopeEdit] = useState<Record<string, JLensProfileScope>>({});
  const [scopeState, setScopeState] = useState<Record<string, { busy?: boolean; error?: string }>>({});
  const [sent, setSent] = useState<{ handoffId: string; report?: JLensHandoffSendReport; error?: string } | null>(null);

  const sendToMiServer = async (handoffId: string) => {
    if (!api.sendHandoffToMiServer) return;
    setSending(handoffId);
    try {
      const report = await api.sendHandoffToMiServer(handoffId, {
        include_watchlists: sendWatchlists,
        include_profiles: sendProfiles,
        ...(sendProfiles && sendScope ? { profile_scope: sendScope } : {}),
      });
      setSent({ handoffId, report });
    } catch (err) {
      setSent({ handoffId, error: err instanceof Error ? err.message : 'miServer refused the handoff.' });
    } finally {
      setSending(null);
    }
  };

  /** Set an imported profile's scope in miServer (inactive profiles only; miServer refuses an active one). */
  const setProfileScope = async (profileId: string, scope: JLensProfileScope) => {
    if (!api.setMiServerProfileScope) return;
    setScopeState((s) => ({ ...s, [profileId]: { busy: true } }));
    try {
      const answer = await api.setMiServerProfileScope(profileId, scope);
      setSent((prev) =>
        prev?.report
          ? {
              ...prev,
              report: {
                ...prev.report,
                profiles: prev.report.profiles.map((p) =>
                  p.profile_id === profileId ? { ...p, scope: answer.scope } : p
                ),
              },
            }
          : prev
      );
      setScopeState((s) => ({ ...s, [profileId]: {} }));
    } catch (err) {
      setScopeState((s) => ({
        ...s,
        [profileId]: { error: err instanceof Error ? err.message : 'miServer refused the scope.' },
      }));
    }
  };

  const [nameEdit, setNameEdit] = useState<Record<string, string>>({});
  const [nameState, setNameState] = useState<Record<string, { busy?: boolean; error?: string }>>({});

  /** Rename an imported profile in miServer (demo gap G1; any profile, active or not: a name serves nothing). */
  const renameProfile = async (profileId: string, name: string) => {
    if (!api.renameMiServerProfile) return;
    setNameState((s) => ({ ...s, [profileId]: { busy: true } }));
    try {
      const answer = await api.renameMiServerProfile(profileId, name);
      setSent((prev) =>
        prev?.report
          ? {
              ...prev,
              report: {
                ...prev.report,
                profiles: prev.report.profiles.map((p) => (p.profile_id === profileId ? { ...p, name: answer.name } : p)),
              },
            }
          : prev
      );
      setNameState((s) => ({ ...s, [profileId]: {} }));
    } catch (err) {
      setNameState((s) => ({
        ...s,
        [profileId]: { error: err instanceof Error ? err.message : 'miServer refused the name.' },
      }));
    }
  };

  const profileLine = (p: JLensHandoffSendItem) => {
    const id = p.profile_id;
    const current = p.scope ?? null;
    const chosen = id ? scopeEdit[id] ?? current ?? 'block_output' : 'block_output';
    const state = id ? scopeState[id] ?? {} : {};
    return (
      <li key={`profile-${p.index}`} data-testid={`jlens-handoff-sent-profile-${p.index}`}>
        profile-{p.index}: {p.status}
        {id || p.name ? ` (${id ?? p.name})` : ''}
        {p.error ? ` - ${p.error.miserver_code ?? p.error.http_status}: ${p.error.message ?? ''}` : ''}
        {p.status === 'imported' && (
          <span data-testid={`jlens-handoff-sent-profile-${p.index}-scope`}>
            {' '}- scope: {current ? SCOPE_LABEL[current] : 'not reported'}
          </span>
        )}
        {p.status === 'imported' && p.name && (
          <span data-testid={`jlens-handoff-sent-profile-${p.index}-name`}> - name: {p.name}</span>
        )}
        {p.rename?.status === 'refused' && (
          <span className="text-amber-700 dark:text-amber-400">
            {' '}- the chosen name {p.rename.name} was refused: {p.rename.error?.message ?? ''}
          </span>
        )}
        {p.status === 'imported' && id && api.renameMiServerProfile && (
          <span className="ml-2 inline-flex items-center gap-1">
            <input
              type="text"
              aria-label={`Name of ${id}`}
              value={nameEdit[id] ?? ''}
              maxLength={128}
              placeholder="new name"
              onChange={(e) => setNameEdit((s) => ({ ...s, [id]: e.target.value }))}
              data-testid={`jlens-handoff-profile-name-${p.index}`}
              className="rounded-control border border-slate-300 bg-white px-1 text-[11px] dark:border-slate-600 dark:bg-slate-800"
            />
            <button
              type="button"
              disabled={nameState[id]?.busy || !(nameEdit[id] ?? '').trim()}
              onClick={() => void renameProfile(id, (nameEdit[id] ?? '').trim())}
              data-testid={`jlens-handoff-profile-rename-${p.index}`}
              className="rounded-control border border-slate-300 px-1 text-[11px] disabled:opacity-50 dark:border-slate-600"
            >
              {nameState[id]?.busy ? 'Renaming...' : 'Rename'}
            </button>
            {nameState[id]?.error && <span className="text-red-600 dark:text-red-400">{nameState[id]?.error}</span>}
          </span>
        )}
        {p.status === 'imported' && id && api.setMiServerProfileScope && (
          <span className="ml-2 inline-flex items-center gap-1">
            <select
              aria-label={`Scope of ${id}`}
              value={chosen}
              onChange={(e) => setScopeEdit((s) => ({ ...s, [id]: e.target.value as JLensProfileScope }))}
              data-testid={`jlens-handoff-profile-scope-${p.index}`}
              className="rounded-control border border-slate-300 bg-white px-1 text-[11px] dark:border-slate-600 dark:bg-slate-800"
            >
              <option value="block_output">{SCOPE_LABEL.block_output}</option>
              <option value="write">{SCOPE_LABEL.write}</option>
            </select>
            <button
              type="button"
              disabled={state.busy || chosen === current}
              onClick={() => void setProfileScope(id, chosen)}
              data-testid={`jlens-handoff-profile-scope-set-${p.index}`}
              className="rounded-control border border-slate-300 px-1 text-[11px] disabled:opacity-50 dark:border-slate-600"
            >
              {state.busy ? 'Setting...' : 'Set scope'}
            </button>
            {state.error && <span className="text-red-600 dark:text-red-400">{state.error}</span>}
          </span>
        )}
      </li>
    );
  };

  const itemLine = (label: string, item: JLensHandoffSendReport['lens'], id: string | null | undefined) => (
    <li key={label} data-testid={`jlens-handoff-sent-${label}`}>
      {label}: {item.status}
      {id ? ` (${id})` : ''}
      {item.error ? ` - ${item.error.miserver_code ?? item.error.http_status}: ${item.error.message ?? ''}` : ''}
    </li>
  );

  const inputClass =
    'rounded-control border border-slate-300 bg-white px-2 py-1 text-xs text-slate-900 dark:border-slate-600 dark:bg-slate-900 dark:text-slate-100';

  const toggleRecord = async (key: string) => {
    if (recordOf?.key === key) {
      setRecordOf(null);
      return;
    }
    if (!api.getInterventionRecord) return;
    setRecordOf({ key });
    try {
      const read = await api.getInterventionRecord(key);
      setRecordOf((prev) => (prev?.key === key ? { key, record: read.record } : prev));
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err);
      setRecordOf((prev) => (prev?.key === key ? { key, error: message } : prev));
    }
  };

  const candidateRow = (c: JLensHandoffProfileCandidate) => (
    <li key={c.record_key} className="space-y-1" data-testid={`jlens-handoff-candidate-${c.record_key}`}>
      <label className="flex flex-wrap items-center gap-2 text-[11px] text-slate-700 dark:text-slate-300">
        <input
          type="checkbox"
          checked={Boolean(chosen[c.record_key])}
          disabled={!c.exportable || running}
          onChange={(e) => setChosen((prev) => ({ ...prev, [c.record_key]: e.target.checked }))}
          aria-label={`Include ${c.record_key}`}
        />
        <span className="font-mono">{c.primitive}</span>
        <span>
          {c.direction_token}
          {c.target_token && c.primitive === 'coordinate_swap' ? ` ↔ ${c.target_token}` : ''}
        </span>
        <span className="text-slate-500">layers {c.layers.join(', ')}</span>
        <span className="text-slate-500">{c.direction_basis}</span>
        <span className="text-slate-500">rung {c.evidence_rung ?? '—'}</span>
        {c.eligible ? (
          <span className="text-emerald-700 dark:text-emerald-400">validated</span>
        ) : (
          <span className={c.exportable ? 'text-amber-700 dark:text-amber-400' : 'text-red-600 dark:text-red-400'}>
            {c.exportable ? 'needs a reason' : 'not exportable'}: {c.reason}
          </span>
        )}
        <span className="font-mono text-slate-500" data-testid={`jlens-handoff-key-${c.record_key}`}>
          {c.record_key}
        </span>
        {api.getInterventionRecord && (
          <button
            type="button"
            onClick={(e) => {
              e.preventDefault();
              void toggleRecord(c.record_key);
            }}
            data-testid={`jlens-handoff-record-${c.record_key}`}
            className="rounded-control border border-slate-300 px-1 text-[11px] dark:border-slate-600"
          >
            {recordOf?.key === c.record_key ? 'Hide record' : 'Record'}
          </button>
        )}
        {api.getInterventionPrompts && (
          <button
            type="button"
            onClick={(e) => {
              e.preventDefault();
              setPromptsOf((prev) => (prev === c.record_key ? null : c.record_key));
            }}
            data-testid={`jlens-handoff-prompts-${c.record_key}`}
            className="rounded-control border border-slate-300 px-1 text-[11px] dark:border-slate-600"
          >
            {promptsOf === c.record_key ? 'Hide prompts' : 'Prompts'}
          </button>
        )}
      </label>
      {recordOf?.key === c.record_key && (
        <pre
          className="ml-5 max-h-80 overflow-auto rounded-control bg-slate-50 p-2 text-[10px] text-slate-800 dark:bg-slate-900 dark:text-slate-200"
          data-testid={`jlens-handoff-record-body-${c.record_key}`}
        >
          {recordOf.error ? `Could not read the record: ${recordOf.error}` : recordOf.record ? JSON.stringify(recordOf.record, null, 2) : 'Loading…'}
        </pre>
      )}
      {promptsOf === c.record_key && api.getInterventionPrompts && api.deleteInterventionPrompts && api.intervene && (
        <InterventionPromptsView
          recordKey={c.record_key}
          modelId={modelId}
          slug={slug}
          rerun={c.rerun ?? null}
          api={{
            getInterventionPrompts: api.getInterventionPrompts,
            deleteInterventionPrompts: api.deleteInterventionPrompts,
            intervene: api.intervene,
          }}
        />
      )}
      {chosen[c.record_key] && (
        <div className="ml-5 flex flex-wrap items-center gap-2">
          {c.needs_acknowledgement && (
            <input
              type="text"
              value={reasons[c.record_key] ?? ''}
              onChange={(e) => setReasons((prev) => ({ ...prev, [c.record_key]: e.target.value }))}
              placeholder="Why export it unvalidated"
              aria-label={`Reason for ${c.record_key}`}
              className={`${inputClass} min-w-[16rem]`}
            />
          )}
          <input
            type="text"
            value={names[c.record_key] ?? ''}
            maxLength={128}
            onChange={(e) => setNames((prev) => ({ ...prev, [c.record_key]: e.target.value }))}
            placeholder="name in miServer (optional)"
            aria-label={`Name in miServer for ${c.record_key}`}
            data-testid={`jlens-handoff-name-${c.record_key}`}
            className={`${inputClass} min-w-[12rem]`}
          />
          <select
            value={scopes[c.record_key] ?? 'all'}
            onChange={(e) =>
              setScopes((prev) => ({ ...prev, [c.record_key]: e.target.value as JLensPositionsScope }))
            }
            aria-label={`Serving positions for ${c.record_key}`}
            className={inputClass}
          >
            <option value="all">serve at all positions</option>
            <option value="prompt">prompt positions only</option>
            <option value="generated">generated positions only</option>
          </select>
        </div>
      )}
    </li>
  );

  return (
    <section
      className="rounded-card border border-slate-200 bg-white p-3 dark:border-slate-700 dark:bg-slate-800"
      data-testid="jlens-handoff"
    >
      <div className="flex flex-wrap items-center gap-2">
        <span className="text-xs font-medium text-slate-600 dark:text-slate-400">Handoff to miServer</span>
        <span className="text-[10px] text-slate-500">the lens, its watchlists and intervention profiles in one document</span>
        <HelpLink topic="jlens-handoff" />
        <button
          type="button"
          onClick={() => setOpen((v) => !v)}
          disabled={!modelId || !slug}
          data-testid="jlens-handoff-open"
          className="ml-auto rounded-control border border-slate-300 px-2 py-1 text-xs text-slate-700 hover:bg-slate-100 disabled:opacity-50 dark:border-slate-600 dark:text-slate-300 dark:hover:bg-slate-700"
        >
          {open || running ? 'Close' : 'Export…'}
        </button>
      </div>

      <div className="mt-2 space-y-2">
        {readError && <p className="text-[11px] text-red-600 dark:text-red-400" role="alert">{readError}</p>}
        {readiness && (
          <p
            className={`text-[11px] ${readiness.refusal ? 'text-amber-700 dark:text-amber-400' : 'text-slate-600 dark:text-slate-300'}`}
            data-testid="jlens-handoff-publication"
          >
            {readiness.refusal
              ? PUBLICATION_TEXT[readiness.refusal] ?? readiness.refusal
              : `Published as ${String(readiness.publication?.repo ?? '')} at ${short(String(readiness.publication?.revision ?? ''))}; shipped ${short(String(readiness.publication?.shipped_lens_sha256 ?? ''))}`}
          </p>
        )}
        {store && watchlists.length > 0 && (
          <fieldset className="space-y-1" data-testid="jlens-handoff-watchlists">
            <legend className="text-[11px] text-slate-600 dark:text-slate-300">Watchlists to carry (complete scoring blocks)</legend>
            {watchlists.map((w) => (
              <label key={w.id} className="flex items-center gap-2 text-[11px]">
                <input
                  type="checkbox"
                  aria-label={`Carry watchlist ${w.name}`}
                  checked={!!pickedWatchlists[w.id]}
                  disabled={!!w.latest?.stale || running}
                  onChange={(e) => setPickedWatchlists({ ...pickedWatchlists, [w.id]: e.target.checked })}
                />
                <span>
                  {w.name} (v{w.latest?.number ?? '?'})
                  {w.latest?.stale ? ` — stale (${w.latest.stale_reason}): add a version on the current lens first` : ''}
                </span>
              </label>
            ))}
          </fieldset>
        )}
        {readiness && !readiness.watchlist_store && (
          <p className="text-[11px] text-slate-500" data-testid="jlens-handoff-no-watchlists">
            Saved watchlists are not on this build; a handoff carries the lens and its profiles.
          </p>
        )}

        {list && (
          <div data-testid="jlens-handoff-list">
            {list.handoffs.length === 0 ? (
              <p className="text-[11px] text-slate-500" data-testid="jlens-handoff-none">No handoff exported for this lens yet.</p>
            ) : (
              <ul className="space-y-1">
                {list.handoffs.map((h) => (
                  <li
                    key={h.handoff_id ?? ''}
                    className="flex flex-wrap items-center gap-2 text-[11px] text-slate-700 dark:text-slate-300"
                    data-testid={`jlens-handoff-row-${h.handoff_id}`}
                  >
                    <span className="font-mono">{h.handoff_id}</span>
                    <span className="text-slate-500">{h.created_at}</span>
                    <span>gate {h.lens_gate}</span>
                    <span>{h.profiles} profiles, {h.watchlists} watchlists</span>
                    {h.stale && (
                      <span className="text-amber-700 dark:text-amber-400" data-testid={`jlens-handoff-stale-${h.handoff_id}`}>
                        stale ({h.stale_reasons.join(', ')}): export again
                      </span>
                    )}
                    {!h.valid && <span className="text-red-600 dark:text-red-400">breaks the contract</span>}
                    {!h.stale && h.handoff_id && api.publishHandoffToHub && (
                      <HubPublishForm
                        handoffId={h.handoff_id}
                        hasWatchlists={h.watchlists > 0}
                        publish={api.publishHandoffToHub}
                      />
                    )}
                    <button
                      type="button"
                      onClick={() => h.handoff_id && void download(h.handoff_id)}
                      className="rounded-control border border-slate-300 px-2 py-0.5 text-slate-700 hover:bg-slate-100 dark:border-slate-600 dark:text-slate-300 dark:hover:bg-slate-700"
                    >
                      Download
                    </button>
                    {api.sendHandoffToMiServer && !h.stale && h.valid && (
                      <button
                        type="button"
                        disabled={sending !== null}
                        onClick={() => h.handoff_id && void sendToMiServer(h.handoff_id)}
                        data-testid={`jlens-handoff-send-${h.handoff_id}`}
                        className="rounded-control border border-slate-300 px-2 py-0.5 text-slate-700 hover:bg-slate-100 disabled:opacity-50 dark:border-slate-600 dark:text-slate-300 dark:hover:bg-slate-700"
                      >
                        {sending === h.handoff_id ? 'Sending...' : 'Send to miServer'}
                      </button>
                    )}
                  </li>
                ))}
              </ul>
            )}
            {api.sendHandoffToMiServer && list.handoffs.length > 0 && (
              <div className="mt-1 flex flex-wrap items-center gap-3 text-[11px] text-slate-700 dark:text-slate-300">
                <span>Send to miServer with:</span>
                <label className="flex items-center gap-1">
                  <input
                    type="checkbox"
                    checked={sendWatchlists}
                    onChange={(e) => setSendWatchlists(e.target.checked)}
                    data-testid="jlens-handoff-send-watchlists"
                  />
                  its watchlists
                </label>
                <label className="flex items-center gap-1">
                  <input
                    type="checkbox"
                    checked={sendProfiles}
                    onChange={(e) => setSendProfiles(e.target.checked)}
                    data-testid="jlens-handoff-send-profiles"
                  />
                  its profiles
                </label>
                <label className="flex items-center gap-1" title="Where miServer serves each profile. Write matrices: what a weight edit of the block's attention and MLP writes reproduces exactly (projective ablation and coordinate swap only).">
                  profile scope
                  <select
                    value={sendScope}
                    disabled={!sendProfiles}
                    onChange={(e) => setSendScope(e.target.value as '' | JLensProfileScope)}
                    data-testid="jlens-handoff-send-scope"
                    className="rounded-control border border-slate-300 bg-white px-1 text-[11px] dark:border-slate-600 dark:bg-slate-800"
                  >
                    <option value="">miServer default</option>
                    <option value="block_output">{SCOPE_LABEL.block_output}</option>
                    <option value="write">{SCOPE_LABEL.write}</option>
                  </select>
                </label>
              </div>
            )}
            {sent && (
              <div className="mt-1 text-[11px] text-slate-700 dark:text-slate-300" data-testid="jlens-handoff-sent">
                {sent.error ? (
                  <p className="text-red-600 dark:text-red-400">{sent.handoffId}: {sent.error}</p>
                ) : sent.report ? (
                  <>
                    <p>
                      {sent.handoffId} sent to miServer: {sent.report.imported} imported, {sent.report.refused} refused.
                      {sent.report.lens.import_status === 'importing' ? ' miServer is still downloading the lens.' : ''}
                    </p>
                    <ul className="ml-3 list-disc">
                      {itemLine('lens', sent.report.lens, sent.report.lens.lens_id)}
                      {sent.report.watchlists.map((w) => itemLine(`watchlist-${w.index}`, w, w.watchlist_id ?? w.name))}
                      {sent.report.profiles.map((p) => profileLine(p))}
                    </ul>
                  </>
                ) : null}
              </div>
            )}
          </div>
        )}

        {(open || running) && (
          <>
            {candidates.length === 0 ? (
              <p className="text-[11px] text-slate-500" data-testid="jlens-handoff-no-profiles">
                No intervention record describes this lens file; the handoff will carry the lens alone.
              </p>
            ) : (
              <ul className="space-y-1" data-testid="jlens-handoff-candidates">{candidates.map(candidateRow)}</ul>
            )}
            <GpuSelect
              id="jlens-handoff-gpu"
              label="GPU"
              value={gpu}
              onChange={setGpu}
              disabled={running}
              labelClassName="mb-1 block text-xs text-slate-600 dark:text-slate-400"
              selectClassName={`w-full ${inputClass} disabled:opacity-50`}
            />
            <div className="flex flex-wrap items-center gap-2">
              <button
                type="button"
                onClick={() => void start()}
                disabled={Boolean(blocked)}
                title={blocked ?? undefined}
                data-testid="jlens-handoff-export"
                className="rounded-control bg-emerald-600 px-3 py-1.5 text-sm font-medium text-white hover:bg-emerald-700 disabled:cursor-not-allowed disabled:bg-slate-300 dark:disabled:bg-slate-700"
              >
                {running ? (
                  <span className="flex items-center gap-1">
                    <Loader2 className="h-3 w-3 animate-spin" /> Exporting…
                  </span>
                ) : (
                  'Export handoff'
                )}
              </button>
              <CancelTaskButton taskId={running ? phase.taskId : null} what="handoff export" />
            </div>
            {blocked && !running && (
              <p className="text-[11px] text-slate-500" data-testid="jlens-handoff-blocked">{blocked}</p>
            )}
          </>
        )}
        {phase.kind === 'running' && (
          <p className="text-[11px] text-slate-600 dark:text-slate-300" role="status" data-testid="jlens-handoff-running">
            Exporting — queued as {phase.taskId.slice(0, 8)}… (loads the model on a graphics card)
          </p>
        )}
        {phase.kind === 'finished' && (
          <p className="text-[11px] text-emerald-700 dark:text-emerald-400" role="status" data-testid="jlens-handoff-finished">
            Exported. Send it to miServer above (Send to miServer), or download it.
          </p>
        )}
        {phase.kind === 'failed' && (
          <p className="text-[11px] text-red-600 dark:text-red-400" role="alert" data-testid="jlens-handoff-failed">
            {phase.reason}
          </p>
        )}
      </div>
    </section>
  );
}
