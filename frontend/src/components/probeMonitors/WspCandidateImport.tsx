/**
 * "Import candidate" on a probe's weight-space section (ENH-014 PW3a FR-3a.21, sweep B 141): a verdicted miForge
 * candidate imported from its three documents (the run document, `patch.json` and `edit.npz`) as a NEW probe, never
 * selected, that earns its rung at import. `POST /wsp/candidates/import`; the server runs every check of 044 FR-8
 * first and refuses `{code, message}`, shown here.
 *
 * By id (`wspc_…`) is the MCP tool's form: it resolves the documents through miForge's API from the MCP pod, and
 * miWorkbench serves no route that resolves an id for the page. The page takes the files miForge's Candidates view
 * downloads.
 */
import { useState } from 'react';

import { useWspStore } from '../../stores/wspStore';
import type { WspCandidateImportBody, WspImportAcknowledgement } from '../../types/wsp';
import { architectureWords, renderedVerdict } from './wspText';

/** `mixed` is sent as the run's own `mixed:<first guard>`, read from its verdict (A2, D33). */
const VERDICTS: WspImportAcknowledgement['verdict'][] = ['not_significant', 'regressed', 'unmeasured', 'improved_unconfirmed', 'mixed', 'out_of_scope'];

async function readJson(file: File): Promise<Record<string, unknown>> {
  const parsed = JSON.parse(await file.text());
  if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) throw new Error(`${file.name} is not a JSON object`);
  return parsed as Record<string, unknown>;
}

async function readBase64(file: File): Promise<string> {
  const bytes = new Uint8Array(await file.arrayBuffer());
  let binary = '';
  for (let i = 0; i < bytes.length; i += 0x8000) binary += String.fromCharCode(...bytes.subarray(i, i + 0x8000));
  return btoa(binary);
}

export function WspCandidateImport({ probeId, architecture = null }: { probeId: string; architecture?: string | null }) {
  const importCandidate = useWspStore((st) => st.importCandidate);
  const [runFile, setRunFile] = useState<File | null>(null);
  const [patchFile, setPatchFile] = useState<File | null>(null);
  const [npzFile, setNpzFile] = useState<File | null>(null);
  const [verdict, setVerdict] = useState<WspImportAcknowledgement['verdict'] | ''>('');
  const [reason, setReason] = useState('');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [queued, setQueued] = useState<string | null>(null);

  async function submit(event: React.FormEvent) {
    event.preventDefault();
    if (!runFile || !patchFile || !npzFile) return;
    setBusy(true);
    setError(null);
    setQueued(null);
    try {
      const body: WspCandidateImportBody = {
        run_document: await readJson(runFile),
        patch_manifest: await readJson(patchFile),
        edit_npz_b64: await readBase64(npzFile),
      };
      if (verdict) {
        const stated = (body.run_document as { verdict?: { value: string; mixed_guards?: string[] } }).verdict;
        const named = verdict === 'mixed' && stated ? (renderedVerdict(stated) as WspImportAcknowledgement['verdict']) : verdict;
        body.acknowledgement = { verdict: named, reason: reason.trim() };
      }
      // A refusal lands in the store's `refusal`, which the section shows with its code; the list reloads on success.
      const answer = await importCandidate(probeId, body);
      if (answer) setQueued(`Import of miForge run ${answer.miforge_run_id} queued (task ${answer.task_id}).`);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e)); // a file that is not JSON, read here
    } finally {
      setBusy(false);
    }
  }

  const input = 'block text-xs text-slate-300';
  return (
    <form onSubmit={submit} aria-label="Import candidate" className="mt-4 space-y-2" data-testid="wsp-candidate-import">
      <p className="text-xs uppercase text-slate-400">Import candidate</p>
      <p className="text-xs text-slate-500">
        A verdicted miForge candidate, from its three files. It becomes a new probe; this probe is not changed.{' '}
        <span data-testid="wsp-candidate-architecture" data-architecture={architecture ?? 'linear'}>
          The new probe keeps this probe&apos;s architecture ({architectureWords(architecture)}) and its parameters.
        </span>
      </p>
      <label className={input}>Run document (JSON)
        <input type="file" accept=".json,application/json" onChange={(e) => setRunFile(e.target.files?.[0] ?? null)} />
      </label>
      <label className={input}>Patch manifest (patch.json)
        <input type="file" accept=".json,application/json" onChange={(e) => setPatchFile(e.target.files?.[0] ?? null)} />
      </label>
      <label className={input}>Edit arrays (edit.npz)
        <input type="file" accept=".npz" onChange={(e) => setNpzFile(e.target.files?.[0] ?? null)} />
      </label>
      <label className={input}>Accept a verdict other than improved (optional)
        <select value={verdict} onChange={(e) => setVerdict(e.target.value as WspImportAcknowledgement['verdict'] | '')}
          className="ml-2 rounded-control border border-slate-700 bg-slate-900 px-1 text-xs">
          <option value="">none: the verdict must be improved</option>
          {VERDICTS.map((v) => <option key={v} value={v}>{v}</option>)}
        </select>
      </label>
      {verdict ? (
        <label className={input}>Why you accept it
          <input value={reason} required maxLength={2000} onChange={(e) => setReason(e.target.value)}
            className="ml-2 rounded-control border border-slate-700 bg-slate-900 px-1 text-xs" />
        </label>
      ) : null}
      <button type="submit" disabled={busy || !runFile || !patchFile || !npzFile}
        className="rounded-control bg-emerald-700 px-2 py-1 text-xs text-white disabled:opacity-50">
        {busy ? 'Importing…' : 'Import candidate'}
      </button>
      {queued ? <p className="text-xs text-emerald-400">{queued}</p> : null}
      {error ? <p role="alert" className="text-xs text-red-400">{error}</p> : null}
    </form>
  );
}
