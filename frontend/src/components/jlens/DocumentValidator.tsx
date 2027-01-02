/**
 * Validate an uploaded J-space document before importing it (ENH-014 FR-3c.6, A 91; the
 * twin of `validate_jlens_document`).
 *
 * The route reads one of the four portable kinds (`mistudio.jlens-artifact/v1`, a
 * workspace annotation, a readout record, a watchlist; a `mistudio.jlens-artifact/v2` goes to
 * its own route, `/jlens/documents/validate-v2`) by its versioned `kind` and STORES
 * NOTHING. An unknown kind, including a newer version of a known one, is refused rather
 * than read as the older version with fields missing, so the check says whether this
 * build can read the file before anything relies on it.
 *
 * Not JSON, or not a JSON object, is refused here without a request: the route takes a
 * JSON object and nothing else.
 */

import { useState } from 'react';
import { FileCheck2 } from 'lucide-react';
import { jlensApi } from '../../api/jlens';

function readText(file: File): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result ?? ''));
    reader.onerror = () => reject(reader.error ?? new Error('The file could not be read.'));
    reader.readAsText(file);
  });
}

/** A 422's `detail` arrives as text from `fetchAPI` (a list of field errors is joined there). */
function refusalText(err: unknown): string {
  return err instanceof Error ? `Not readable by this build: ${err.message}` : 'The document was refused.';
}

export function DocumentValidator() {
  const [file, setFile] = useState<File | null>(null);
  const [busy, setBusy] = useState(false);
  const [verdict, setVerdict] = useState<{ ok: boolean; text: string } | null>(null);

  const validate = async () => {
    if (!file) return;
    setVerdict(null);
    let document: unknown;
    try {
      document = JSON.parse(await readText(file));
    } catch {
      setVerdict({ ok: false, text: `${file.name} is not JSON.` });
      return;
    }
    if (!document || typeof document !== 'object' || Array.isArray(document)) {
      setVerdict({ ok: false, text: `${file.name} is not a JSON object.` });
      return;
    }
    setBusy(true);
    try {
      const answer = await jlensApi.validateDocument(document as Record<string, unknown>);
      setVerdict({ ok: true, text: `Readable by this build as ${answer.kind}. Nothing was stored.` });
    } catch (err) {
      setVerdict({ ok: false, text: refusalText(err) });
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="rounded-control border border-slate-200 p-2 dark:border-slate-700">
      <p className="mb-1 text-xs font-medium text-slate-600 dark:text-slate-400">
        Check a J-space document before importing it
      </p>
      <div className="flex flex-wrap items-center gap-2">
        <label htmlFor="jlens-document-file" className="text-[11px] text-slate-600 dark:text-slate-400">
          Document file (.json)
        </label>
        <input
          id="jlens-document-file"
          type="file"
          accept="application/json,.json"
          onChange={(e) => {
            setFile(e.target.files?.[0] ?? null);
            setVerdict(null);
          }}
          className="text-[11px] text-slate-600 dark:text-slate-300"
        />
        <button
          type="button"
          onClick={() => void validate()}
          disabled={!file || busy}
          className="flex items-center gap-1 rounded-control border border-slate-300 px-2 py-1 text-xs text-slate-700 hover:bg-slate-100 disabled:opacity-50 dark:border-slate-600 dark:text-slate-300 dark:hover:bg-slate-700"
        >
          <FileCheck2 className="h-3 w-3" />
          {busy ? 'Validating…' : 'Validate document'}
        </button>
      </div>
      {verdict && (
        <p
          className={`mt-1 text-[11px] ${
            verdict.ok ? 'text-emerald-700 dark:text-emerald-400' : 'text-red-600 dark:text-red-400'
          }`}
          role={verdict.ok ? 'status' : 'alert'}
          data-testid="jlens-document-verdict"
        >
          {verdict.text}
        </p>
      )}
    </div>
  );
}
