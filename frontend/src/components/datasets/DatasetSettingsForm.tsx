/**
 * DatasetSettingsForm (ENH-014 PW3b, FR-3b.7; sweep rows A 49, A 50) — rename a dataset and set the junk-filter
 * defaults its tokenizations start from. Neither was reachable from the UI: the route existed, no screen called it.
 *
 * Save sends ONE `PATCH /datasets/{id}` with exactly the fields that changed (an unchanged form sends nothing); the
 * agent's twin is `manage_dataset(action="update")`.
 */

import { useState } from 'react';
import { Save } from 'lucide-react';
import { DatasetPatch, updateDataset } from '../../api/datasets';
import { Dataset } from '../../types/dataset';

const MODES = ['minimal', 'conservative', 'standard', 'aggressive', 'strict'] as const;
type Mode = (typeof MODES)[number];

/** The PATCH body: only the fields that differ from the stored dataset. Exported for its unit test. */
export function datasetChanges(
  dataset: Dataset,
  form: { name: string; enabled: boolean; mode: Mode; threshold: number },
): DatasetPatch {
  const out: DatasetPatch = {};
  if (form.name.trim() !== dataset.name) out.name = form.name.trim();
  if (form.enabled !== (dataset.tokenization_filter_enabled ?? false)) out.tokenization_filter_enabled = form.enabled;
  if (form.mode !== (dataset.tokenization_filter_mode ?? 'conservative')) out.tokenization_filter_mode = form.mode;
  if (form.threshold !== (dataset.tokenization_junk_ratio_threshold ?? 0.7)) {
    out.tokenization_junk_ratio_threshold = form.threshold;
  }
  return out;
}

export function DatasetSettingsForm({
  dataset,
  onSaved,
}: {
  dataset: Dataset;
  onSaved?: (updated: Dataset) => void;
}) {
  const [name, setName] = useState(dataset.name);
  const [enabled, setEnabled] = useState(dataset.tokenization_filter_enabled ?? false);
  const [mode, setMode] = useState<Mode>((dataset.tokenization_filter_mode as Mode) ?? 'conservative');
  const [threshold, setThreshold] = useState(dataset.tokenization_junk_ratio_threshold ?? 0.7);
  const [saving, setSaving] = useState(false);
  const [message, setMessage] = useState<{ ok: boolean; text: string } | null>(null);

  const changes = datasetChanges(dataset, { name, enabled, mode, threshold });
  const changed = Object.keys(changes).length > 0;
  const valid = name.trim().length > 0 && name.length <= 255 && threshold >= 0 && threshold <= 1;

  const handleSave = async () => {
    if (!changed || !valid) return;
    setSaving(true);
    setMessage(null);
    try {
      const updated = await updateDataset(dataset.id, changes);
      setMessage({ ok: true, text: 'Saved' });
      onSaved?.(updated);
    } catch (err) {
      setMessage({ ok: false, text: err instanceof Error ? err.message : 'Save failed' });
    } finally {
      setSaving(false);
    }
  };

  return (
    <section aria-label="Dataset settings" className="rounded-card border border-slate-200 dark:border-slate-800 p-4 space-y-3">
      <h3 className="text-sm font-medium text-slate-800 dark:text-slate-200">Settings</h3>
      <label className="block text-xs text-slate-600 dark:text-slate-400">
        Name
        <input
          value={name}
          onChange={(e) => setName(e.target.value)}
          maxLength={255}
          className="mt-1 w-full rounded-control border border-slate-300 dark:border-slate-700 bg-transparent px-2 py-1 text-sm"
        />
      </label>
      <fieldset className="space-y-2">
        <legend className="text-xs text-slate-600 dark:text-slate-400">Tokenization junk filter (the default a new tokenization starts from)</legend>
        <label className="flex items-center gap-2 text-xs text-slate-700 dark:text-slate-300">
          <input type="checkbox" checked={enabled} onChange={(e) => setEnabled(e.target.checked)} />
          Filter junk rows
        </label>
        <label className="block text-xs text-slate-600 dark:text-slate-400">
          Filter mode
          <select
            value={mode}
            onChange={(e) => setMode(e.target.value as Mode)}
            className="mt-1 w-full rounded-control border border-slate-300 dark:border-slate-700 bg-transparent px-2 py-1 text-sm"
          >
            {MODES.map((m) => (
              <option key={m} value={m}>
                {m}
              </option>
            ))}
          </select>
        </label>
        <label className="block text-xs text-slate-600 dark:text-slate-400">
          Junk ratio threshold (0.0 to 1.0)
          <input
            type="number"
            min={0}
            max={1}
            step={0.05}
            value={threshold}
            onChange={(e) => setThreshold(Number(e.target.value))}
            className="mt-1 w-full rounded-control border border-slate-300 dark:border-slate-700 bg-transparent px-2 py-1 text-sm"
          />
        </label>
      </fieldset>
      <div className="flex items-center gap-3">
        <button
          onClick={() => void handleSave()}
          disabled={!changed || !valid || saving}
          className="flex items-center gap-1 rounded-control bg-emerald-600 px-3 py-1 text-xs text-white disabled:opacity-50"
        >
          <Save className="w-3 h-3" />
          {saving ? 'Saving…' : 'Save settings'}
        </button>
        {message && <span className={`text-xs ${message.ok ? 'text-emerald-400' : 'text-red-400'}`}>{message.text}</span>}
      </div>
    </section>
  );
}
