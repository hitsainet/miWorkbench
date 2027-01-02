/**
 * ImportSAEFromFile — register an SAE whose weights are already on the server's disk (ENH-014 PW3a FR-3a.4, sweep
 * B 88). `POST /saes/import/file` through `saesStore.importFromFile`, which had no caller.
 *
 * The path is resolved on the SERVER and must lie inside its data directories (`sae_manager_service`
 * `contained_in_any`); a path outside them, or one that does not exist, is refused there and shown here.
 */
import { useState } from 'react';
import { FileUp } from 'lucide-react';
import { useSAEsStore } from '../../stores/saesStore';
import { SAEFormat, SAEImportFromFileRequest } from '../../types/sae';
import { COMPONENTS } from '../../config/brand';

const FORMATS: { value: SAEFormat; label: string }[] = [
  { value: SAEFormat.COMMUNITY_STANDARD, label: 'Community standard (SAELens layout)' },
  { value: SAEFormat.GEMMA_SCOPE, label: 'Gemma Scope' },
  { value: SAEFormat.MISTUDIO, label: 'miWorkbench training output' },  // p9: keep, frozen bare value (DR-53)
  { value: SAEFormat.CUSTOM, label: 'Custom' },
];

interface Props {
  onImported?: () => void;
}

export function ImportSAEFromFile({ onImported }: Props) {
  const importFromFile = useSAEsStore((s) => s.importFromFile);
  const [open, setOpen] = useState(false);
  const [filePath, setFilePath] = useState('');
  const [name, setName] = useState('');
  const [description, setDescription] = useState('');
  const [format, setFormat] = useState<SAEFormat>(SAEFormat.COMMUNITY_STANDARD);
  const [modelName, setModelName] = useState('');
  const [layer, setLayer] = useState('');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [done, setDone] = useState<string | null>(null);

  const submit = async (e: React.FormEvent) => {
    e.preventDefault();
    setError(null);
    setDone(null);
    const request: SAEImportFromFileRequest = { file_path: filePath.trim(), format };
    if (name.trim()) request.name = name.trim();
    if (description.trim()) request.description = description.trim();
    if (modelName.trim()) request.model_name = modelName.trim();
    if (layer.trim() !== '') request.layer = Number(layer);
    setBusy(true);
    try {
      const sae = await importFromFile(request);
      setDone(`Imported ${sae?.name ?? request.name ?? request.file_path}.`);
      onImported?.();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Import failed');
    } finally {
      setBusy(false);
    }
  };

  const field = 'w-full px-3 py-2 text-sm rounded-control bg-white dark:bg-slate-800 border border-slate-300 dark:border-slate-700';

  return (
    <div className={`${COMPONENTS.card.base} p-4`}>
      <button
        type="button"
        onClick={() => setOpen((v) => !v)}
        aria-expanded={open}
        className="flex items-center gap-2 text-sm font-medium text-slate-800 dark:text-slate-200"
      >
        <FileUp className="w-4 h-4" />
        Import from file
      </button>
      {open && (
        <form onSubmit={submit} className="mt-3 grid gap-3 sm:grid-cols-2">
          <div className="sm:col-span-2">
            <label htmlFor="sae-import-path" className="block text-xs mb-1 text-slate-600 dark:text-slate-400">
              Server path (inside the data directory)
            </label>
            <input id="sae-import-path" required value={filePath} onChange={(e) => setFilePath(e.target.value)} className={field} />
          </div>
          <div>
            <label htmlFor="sae-import-name" className="block text-xs mb-1 text-slate-600 dark:text-slate-400">Name</label>
            <input id="sae-import-name" placeholder="Optional: built from the SAE's fields" maxLength={255} value={name} onChange={(e) => setName(e.target.value)} className={field} />
          </div>
          <div>
            <label htmlFor="sae-import-format" className="block text-xs mb-1 text-slate-600 dark:text-slate-400">Format</label>
            <select id="sae-import-format" value={format} onChange={(e) => setFormat(e.target.value as SAEFormat)} className={field}>
              {FORMATS.map((f) => <option key={f.value} value={f.value}>{f.label}</option>)}
            </select>
          </div>
          <div>
            <label htmlFor="sae-import-model" className="block text-xs mb-1 text-slate-600 dark:text-slate-400">Model name (optional)</label>
            <input id="sae-import-model" value={modelName} onChange={(e) => setModelName(e.target.value)} className={field} />
          </div>
          <div>
            <label htmlFor="sae-import-layer" className="block text-xs mb-1 text-slate-600 dark:text-slate-400">Layer (optional)</label>
            <input id="sae-import-layer" type="number" min={0} value={layer} onChange={(e) => setLayer(e.target.value)} className={field} />
          </div>
          <div className="sm:col-span-2">
            <label htmlFor="sae-import-description" className="block text-xs mb-1 text-slate-600 dark:text-slate-400">Description (optional)</label>
            <input id="sae-import-description" maxLength={2000} value={description} onChange={(e) => setDescription(e.target.value)} className={field} />
          </div>
          <div className="sm:col-span-2 flex items-center gap-3">
            <button type="submit" disabled={busy} className={`text-sm px-4 py-2 ${COMPONENTS.button.primary} disabled:opacity-50`}>
              {busy ? 'Importing…' : 'Import SAE'}
            </button>
            {error && <span role="alert" className="text-sm text-red-400">{error}</span>}
            {done && <span className="text-sm text-emerald-400">{done}</span>}
          </div>
        </form>
      )}
    </div>
  );
}
