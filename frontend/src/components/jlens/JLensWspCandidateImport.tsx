/**
 * "Import J-Lens candidate" (056 FR-3, the UI twin of the MCP tool `import_jlens_wsp_candidate`): a verdicted miForge
 * candidate that edited a J-Lens's layers, imported from its three documents as a NEW derived lens. The parent lens is
 * never changed. `POST /jlens/wsp/candidates/import`; the operator approves it, then the server re-validates the edited
 * layers and measures the band report on the prompts given here.
 */
import { useState } from 'react';

import { jlensApi } from '../../api/jlens';

const VERDICTS = ['not_significant', 'regressed', 'unmeasured', 'improved_unconfirmed', 'out_of_scope'] as const;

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

export function JLensWspCandidateImport() {
  const [runFile, setRunFile] = useState<File | null>(null);
  const [patchFile, setPatchFile] = useState<File | null>(null);
  const [npzFile, setNpzFile] = useState<File | null>(null);
  const [prompts, setPrompts] = useState('');
  const [verdict, setVerdict] = useState('');
  const [reason, setReason] = useState('');
  const [busy, setBusy] = useState(false);
  const [message, setMessage] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const bandPrompts = prompts.split('\n').map((p) => p.trim()).filter(Boolean);

  async function submit(event: React.FormEvent) {
    event.preventDefault();
    if (!runFile || !patchFile || bandPrompts.length === 0) return;
    setBusy(true);
    setError(null);
    setMessage(null);
    try {
      const runDocument = await readJson(runFile);
      const body: Record<string, unknown> = {
        run_document: runDocument,
        patch_manifest: await readJson(patchFile),
        band_prompts: bandPrompts,
      };
      // Under 1 MiB the arrays travel inline; without a file (a dense layer is far larger) the server fetches
      // edit.npz from miForge by the run's candidate id and checks it against the manifest's arrays_sha256.
      if (npzFile) body.edit_npz_b64 = await readBase64(npzFile);
      else body.candidate_id = runDocument.candidate_id;
      if (verdict) body.acknowledgement = { verdict, reason: reason.trim() };
      const answer = await jlensApi.importWspCandidate(body);
      setMessage(`Import queued${answer.task_id ? ` (task ${String(answer.task_id)})` : ''}.`);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  }

  const input = 'block text-xs text-slate-600 dark:text-slate-300';
  return (
    <form onSubmit={submit} aria-label="Import J-Lens candidate" className="space-y-1" data-testid="jlens-wsp-candidate-import">
      <p className="text-xs font-medium text-slate-600 dark:text-slate-300">Import a WSP lens candidate</p>
      <label className={input}>Run document (JSON)
        <input type="file" accept=".json,application/json" onChange={(e) => setRunFile(e.target.files?.[0] ?? null)} />
      </label>
      <label className={input}>Patch manifest (patch.json)
        <input type="file" accept=".json,application/json" onChange={(e) => setPatchFile(e.target.files?.[0] ?? null)} />
      </label>
      <label className={input}>Edit arrays (edit.npz; optional: leave empty to fetch it from miForge, as a dense layer must)
        <input type="file" accept=".npz" onChange={(e) => setNpzFile(e.target.files?.[0] ?? null)} />
      </label>
      <label className={input}>Band prompts (one per line)
        <textarea value={prompts} onChange={(e) => setPrompts(e.target.value)} rows={3}
          className="block w-full rounded-control border border-slate-300 px-1 text-xs dark:border-slate-600 dark:bg-slate-900" />
      </label>
      <label className={input}>Accept a verdict other than improved (optional)
        <select value={verdict} onChange={(e) => setVerdict(e.target.value)}
          className="ml-2 rounded-control border border-slate-300 px-1 text-xs dark:border-slate-600 dark:bg-slate-900">
          <option value="">none: the verdict must be improved</option>
          {VERDICTS.map((v) => <option key={v} value={v}>{v}</option>)}
        </select>
      </label>
      {verdict ? (
        <label className={input}>Why you accept it
          <input value={reason} required maxLength={2000} onChange={(e) => setReason(e.target.value)}
            className="ml-2 rounded-control border border-slate-300 px-1 text-xs dark:border-slate-600 dark:bg-slate-900" />
        </label>
      ) : null}
      <button type="submit" disabled={busy || !runFile || !patchFile || bandPrompts.length === 0}
        className="rounded-control bg-emerald-700 px-2 py-1 text-xs text-white disabled:opacity-50">
        {busy ? 'Importing…' : 'Import candidate'}
      </button>
      {message ? <p className="text-xs text-emerald-600">{message}</p> : null}
      {error ? <p role="alert" className="text-xs text-red-500">{error}</p> : null}
    </form>
  );
}
