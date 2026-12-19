/**
 * A lens as a portable document (Part C gap 4, the twin of `get_jlens_artifact_document`). An acquired lens whose
 * recipe was not recorded answers jlens-artifact/v2, naming the unrecorded fields, instead of being refused.
 */

import { useEffect, useState } from 'react';
import { jlensApi } from '../../api/jlens';

export function LensDocumentCard({ lensIds }: { lensIds: string[] }) {
  const [open, setOpen] = useState(false);
  const [slug, setSlug] = useState('');
  const [doc, setDoc] = useState<Record<string, unknown> | null>(null);
  const [error, setError] = useState<string | null>(null);
  const key = lensIds.join('|');

  useEffect(() => {
    setSlug(lensIds[0] ?? '');
    setDoc(null);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key]);

  const show = async () => {
    setError(null);
    setDoc(null);
    try {
      setDoc(await jlensApi.artifactDocument(slug));
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Could not read the document.');
    }
  };

  const recipe = (doc?.recipe ?? null) as { unrecorded?: string[] } | null;
  return (
    <div className="rounded-card border border-slate-700 bg-slate-900/50 p-4" data-testid="jlens-lens-document">
      <h3 className="mb-2 text-sm font-semibold text-slate-200">Lens document</h3>
      {!open ? (
        <button type="button" onClick={() => setOpen(true)}
                className="rounded-control bg-slate-700 px-3 py-1 text-xs text-white">
          Open lens document
        </button>
      ) : (
        <>
      <div className="flex items-end gap-2 text-xs">
        <label className="flex flex-col gap-1 text-slate-300">
          Lens
          <select aria-label="Document lens" value={slug} onChange={(e) => setSlug(e.target.value)}
                  className="rounded-control bg-slate-800 p-1">
            {lensIds.map((id) => <option key={id} value={id}>{id}</option>)}
          </select>
        </label>
        <button type="button" onClick={show} disabled={!slug}
                className="rounded-control bg-slate-700 px-3 py-1 text-white disabled:opacity-50">
          Show document
        </button>
      </div>
      {error && <p className="mt-2 text-xs text-red-400" role="alert">{error}</p>}
      {doc && (
        <div className="mt-2 text-xs text-slate-300" data-testid="jlens-lens-document-body">
          <p>Kind: {String(doc.kind ?? 'unknown')}</p>
          {recipe?.unrecorded && recipe.unrecorded.length > 0 && (
            <p className="text-amber-400">Not recorded by the publisher: {recipe.unrecorded.join(', ')}</p>
          )}
          <pre className="mt-1 max-h-64 overflow-auto rounded-control bg-slate-950 p-2">{JSON.stringify(doc, null, 2)}</pre>
        </div>
      )}
        </>
      )}
    </div>
  );
}
