/**
 * SavedExperimentsList — the saved steering experiments, with Load and Delete
 * (ENH-014 PW3c FR-3c.14, sweep row B 115).
 *
 * No component listed saved experiments, so `DELETE /steering/experiments/{experiment_id}` (the MCP tool
 * `delete_experiment`) had no UI caller. The list is the read the delete needs (`GET /steering/experiments`). Both go
 * through the existing store actions `fetchExperiments` and `deleteExperiment`. The list loads when opened, not on
 * every visit to the Steering panel.
 */

import { useState } from 'react';
import { ChevronDown, ChevronRight, FolderOpen, Trash2 } from 'lucide-react';
import { useSteeringStore } from '../../stores/steeringStore';
import type { SteeringExperiment } from '../../types/steering';
import { COMPONENTS } from '../../config/brand';

/** What a delete loses, named in the confirmation. */
export function deleteConfirmText(e: SteeringExperiment): string {
  return (
    `Delete saved experiment “${e.name}”? Its prompt, its ${e.selected_features?.length ?? 0}-feature selection and every ` +
    `steered output saved with it are lost. This cannot be undone.`
  );
}

export function SavedExperimentsList() {
  const { experiments, experimentsLoading, fetchExperiments, deleteExperiment, loadExperiment } = useSteeringStore();
  const [open, setOpen] = useState(false);
  const [deletingId, setDeletingId] = useState<string | null>(null);

  const toggle = () => {
    const next = !open;
    setOpen(next);
    if (next) void fetchExperiments();
  };

  const handleDelete = async (e: SteeringExperiment) => {
    if (!window.confirm(deleteConfirmText(e))) return;
    setDeletingId(e.id);
    try {
      await deleteExperiment(e.id);
    } catch {
      // The store puts the refusal in the panel's error banner; the row stays.
    } finally {
      setDeletingId(null);
    }
  };

  return (
    <div className={`${COMPONENTS.card.base} p-4`}>
      <button
        onClick={toggle}
        aria-expanded={open}
        className="flex items-center gap-2 text-lg font-medium text-slate-900 dark:text-slate-100"
      >
        {open ? <ChevronDown className="w-4 h-4" /> : <ChevronRight className="w-4 h-4" />}
        Saved experiments
      </button>

      {open && (
        <div className="mt-3">
          {experimentsLoading && experiments.length === 0 ? (
            <p className="text-sm text-slate-500">Loading saved experiments…</p>
          ) : experiments.length === 0 ? (
            <p className="text-sm text-slate-500">No saved experiments. Save a comparison to keep it here.</p>
          ) : (
            <ul className="divide-y divide-slate-200 dark:divide-slate-700">
              {experiments.map((e) => (
                <li key={e.id} className="py-2 flex items-start justify-between gap-3">
                  <div className="min-w-0">
                    <div className="text-sm font-medium text-slate-900 dark:text-slate-100">{e.name}</div>
                    <div className="text-xs text-slate-500 truncate">{e.prompt}</div>
                    <div className="text-xs text-slate-500">
                      {e.selected_features?.length ?? 0} features · {new Date(e.created_at).toLocaleString()}
                      {(e.tags ?? []).length > 0 && ` · ${(e.tags ?? []).join(', ')}`}
                    </div>
                  </div>
                  <div className="flex shrink-0 gap-2">
                    <button
                      onClick={() => loadExperiment(e)}
                      aria-label={`Load ${e.name}`}
                      className="px-2 py-1 text-xs flex items-center gap-1 text-slate-600 dark:text-slate-300 hover:bg-slate-100 dark:hover:bg-slate-700 rounded-control"
                    >
                      <FolderOpen className="w-3 h-3" /> Load
                    </button>
                    <button
                      onClick={() => void handleDelete(e)}
                      disabled={deletingId === e.id}
                      aria-label={`Delete ${e.name}`}
                      className="px-2 py-1 text-xs flex items-center gap-1 text-red-500 hover:bg-red-500/10 rounded-control disabled:opacity-50"
                    >
                      <Trash2 className="w-3 h-3" /> {deletingId === e.id ? 'Deleting…' : 'Delete'}
                    </button>
                  </div>
                </li>
              ))}
            </ul>
          )}
        </div>
      )}
    </div>
  );
}
