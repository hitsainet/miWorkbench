/**
 * ExtractionListModal - Display a list of extractions for selection.
 *
 * Features:
 * - Compact list view of all extractions
 * - Click to view detailed modal
 * - Shows basic info: date, layers, samples, size
 */

import { useState, useEffect } from 'react';
import { Activity, Layers, Database, AlertCircle, Trash2, XCircle, RotateCcw } from 'lucide-react';
import { formatJobTimestamp } from '../../utils/formatters';
import { Model } from '../../types/model';
import { getModelExtractions, deleteExtractions } from '../../api/models';
import { DeleteExtractionsModal } from './DeleteExtractionsModal';
import { useDatasetsStore } from '../../stores/datasetsStore';
import { useModelsStore } from '../../stores/modelsStore';

interface ExtractionStatistics {
  shape: number[];
  mean_magnitude: number;
  max_activation: number;
  min_activation: number;
  std_activation: number;
  sparsity_percent: number;
  size_mb: number;
}

/** The statuses the cancel route accepts (`models.py` cancel_extraction: queued, loading, extracting, saving). */
const CANCELLABLE = new Set(['queued', 'loading', 'extracting', 'saving']);

export interface Extraction {
  extraction_id: string;
  model_id: string;
  dataset_id: string;
  status: string;
  /** Step of a running extraction: extracting, merging or statistics. */
  phase?: string | null;
  architecture?: string;
  quantization?: string;
  dataset_path?: string;
  layer_indices: number[];
  hook_types: string[];
  max_samples: number;
  batch_size?: number;
  samples_processed?: number;
  num_samples_processed?: number;
  created_at: string;
  completed_at?: string;
  saved_files?: string[];
  statistics?: Record<string, ExtractionStatistics>;
  error_message?: string;
  progress?: number;
  can_delete?: boolean;
  used_by_trainings?: Array<{
    training_id: string;
    status: string;
  }>;
}

interface ExtractionListModalProps {
  model: Model;
  onClose: () => void;
  onSelectExtraction: (extraction: Extraction) => void;
}

export function ExtractionListModal({
  model,
  onClose,
  onSelectExtraction
}: ExtractionListModalProps) {
  const [extractions, setExtractions] = useState<Extraction[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [selectedIds, setSelectedIds] = useState<Set<string>>(new Set());
  const [showDeleteModal, setShowDeleteModal] = useState(false);

  // Get datasets and models for name lookups
  const datasets = useDatasetsStore((state) => state.datasets);
  const models = useModelsStore((state) => state.models);
  const fetchDatasets = useDatasetsStore((state) => state.fetchDatasets);
  const fetchModels = useModelsStore((state) => state.fetchModels);
  // ENH-014 PW3a FR-3a.1 (sweep B 8, 9): the two store actions had no caller.
  const cancelExtractionAction = useModelsStore((state) => state.cancelExtractionAction);
  const retryExtractionAction = useModelsStore((state) => state.retryExtractionAction);
  const [actionError, setActionError] = useState<string | null>(null);
  const [busyId, setBusyId] = useState<string | null>(null);

  useEffect(() => {
    fetchExtractions();
    // Ensure datasets and models are loaded for name lookups
    if (datasets.length === 0) {
      fetchDatasets();
    }
    if (models.length === 0) {
      fetchModels();
    }
  }, [model.id]);

  const fetchExtractions = async () => {
    try {
      setLoading(true);
      setError(null);
      const data = await getModelExtractions(model.id);
      setExtractions(data.extractions || []);
    } catch (err) {
      console.error('[ExtractionListModal] Failed to fetch:', err);
      setError(err instanceof Error ? err.message : 'Failed to load extractions');
    } finally {
      setLoading(false);
    }
  };

  const formatTime = (dateString: string) => formatJobTimestamp(dateString) ?? '—';

  const calculateDuration = (startTime: string, endTime: string): string => {
    const start = new Date(startTime).getTime();
    const end = new Date(endTime).getTime();
    const diffMs = end - start;
    const diffSecs = Math.floor(diffMs / 1000);
    const hours = Math.floor(diffSecs / 3600);
    const mins = Math.floor((diffSecs % 3600) / 60);
    const secs = diffSecs % 60;

    if (hours > 0) {
      return `${hours}h ${mins}m`;
    } else if (mins > 0) {
      return `${mins}m ${secs}s`;
    }
    return `${secs}s`;
  };

  const getTotalSize = (extraction: Extraction) => {
    if (!extraction.statistics || Object.keys(extraction.statistics).length === 0) {
      return 'N/A';
    }
    const totalMB = Object.values(extraction.statistics).reduce(
      (sum, stat) => sum + stat.size_mb, 0
    );
    return totalMB >= 1024
      ? `${(totalMB / 1024).toFixed(2)} GB`
      : `${totalMB.toFixed(2)} MB`;
  };

  const getSamplesProcessed = (extraction: Extraction) => {
    return extraction.samples_processed ?? extraction.num_samples_processed ?? 0;
  };

  const getStatusBadge = (status: string) => {
    const baseClasses = 'px-2 py-1 rounded-control text-xs font-medium';

    switch (status.toLowerCase()) {
      case 'completed':
        return <span className={`${baseClasses} bg-emerald-900/30 text-emerald-400`}>Completed</span>;
      case 'failed':
        return <span className={`${baseClasses} bg-red-900/30 text-red-400`}>Failed</span>;
      case 'cancelled':
        return <span className={`${baseClasses} bg-yellow-900/30 text-yellow-400`}>Cancelled</span>;
      default:
        return <span className={`${baseClasses} bg-blue-900/30 text-blue-400`}>{status}</span>;
    }
  };

  const toggleSelection = (extractionId: string, event: React.ChangeEvent<HTMLInputElement>) => {
    event.stopPropagation(); // Prevent opening detail modal
    const newSelected = new Set(selectedIds);
    if (newSelected.has(extractionId)) {
      newSelected.delete(extractionId);
    } else {
      newSelected.add(extractionId);
    }
    setSelectedIds(newSelected);
  };

  const toggleSelectAll = () => {
    if (selectedIds.size === extractions.length) {
      setSelectedIds(new Set());
    } else {
      const allIds = new Set(extractions.map(e => e.extraction_id));
      setSelectedIds(allIds);
    }
  };

  const handleCancel = async (extraction: Extraction) => {
    if (!window.confirm(
      `Cancel extraction ${extraction.extraction_id}? The activations it has written so far are discarded.`,
    )) return;
    setActionError(null);
    setBusyId(extraction.extraction_id);
    try {
      await cancelExtractionAction(model.id, extraction.extraction_id);
      await fetchExtractions();
    } catch (err) {
      setActionError(err instanceof Error ? err.message : 'Failed to cancel the extraction');
    } finally {
      setBusyId(null);
    }
  };

  const handleRetry = async (extraction: Extraction) => {
    setActionError(null);
    setBusyId(extraction.extraction_id);
    try {
      // No overrides: the retry runs with the original extraction's settings and GPU request.
      await retryExtractionAction(model.id, extraction.extraction_id);
      await fetchExtractions();
    } catch (err) {
      setActionError(err instanceof Error ? err.message : 'Failed to retry the extraction');
    } finally {
      setBusyId(null);
    }
  };

  const handleDelete = async (extractionIds: string[]) => {
    try {
      await deleteExtractions(model.id, extractionIds);
      // Refresh the list after deletion
      await fetchExtractions();
      setSelectedIds(new Set());
    } catch (error) {
      console.error('[ExtractionListModal] Failed to delete:', error);
      throw error;
    }
  };

  return (
    <div className="fixed inset-0 bg-black/50 backdrop-blur-xs z-50 flex items-center justify-center p-4">
      <div className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-card max-w-4xl w-full max-h-[90vh] overflow-hidden flex flex-col">
        {/* Header */}
        <div className="flex items-center justify-between p-6 border-b border-slate-200 dark:border-slate-800">
          <div>
            <h2 className="text-2xl font-semibold text-emerald-400">Extraction History</h2>
            <p className="text-sm text-slate-600 dark:text-slate-400 mt-1">
              {model.name} - {extractions.length} extraction{extractions.length !== 1 ? 's' : ''}
              {selectedIds.size > 0 && ` (${selectedIds.size} selected)`}
            </p>
          </div>
          <div className="flex items-center gap-3">
            {extractions.length > 0 && selectedIds.size > 0 && (
              <button
                type="button"
                onClick={() => setShowDeleteModal(true)}
                className="px-4 py-2 bg-red-600 hover:bg-red-700 rounded-control transition-colors text-white flex items-center gap-2"
              >
                <Trash2 className="w-4 h-4" />
                Delete Selected ({selectedIds.size})
              </button>
            )}
            <button
              type="button"
              onClick={onClose}
              className="text-slate-600 dark:text-slate-400 hover:text-slate-800 dark:hover:text-slate-300 transition-colors"
              aria-label="Close"
            >
              <span className="text-2xl">×</span>
            </button>
          </div>
        </div>

        {/* Content */}
        <div className="flex-1 overflow-y-auto p-6">
          {actionError && (
            <div role="alert" className="mb-3 rounded-control border border-red-500/40 bg-red-900/20 p-3 text-sm text-red-400">
              {actionError}
            </div>
          )}
          {loading && (
            <div className="text-center py-12">
              <div className="inline-block animate-spin rounded-full h-8 w-8 border-4 border-slate-200 dark:border-slate-700 border-t-emerald-500"></div>
              <p className="text-slate-600 dark:text-slate-400 mt-4">Loading extractions...</p>
            </div>
          )}

          {error && (
            <div className="text-center py-12">
              <AlertCircle className="w-16 h-16 text-red-400 mx-auto mb-4" />
              <p className="text-red-400 text-lg mb-2">Failed to load extractions</p>
              <p className="text-slate-500">{error}</p>
              <button
                onClick={fetchExtractions}
                className="mt-4 px-4 py-2 bg-white dark:bg-slate-800 hover:bg-slate-100 dark:hover:bg-slate-700 rounded-control transition-colors text-slate-700 dark:text-slate-300"
              >
                Retry
              </button>
            </div>
          )}

          {!loading && !error && extractions.length === 0 && (
            <div className="text-center py-12">
              <Database className="w-16 h-16 text-slate-600 mx-auto mb-4" />
              <p className="text-slate-600 dark:text-slate-400 text-lg">No extractions yet</p>
              <p className="text-slate-500 mt-2">
                Extract activations from this model to see results here
              </p>
            </div>
          )}

          {!loading && !error && extractions.length > 0 && (
            <div className="space-y-3">
              {/* Select All */}
              <div className="flex items-center gap-3 bg-slate-100 dark:bg-slate-800/50 border border-slate-300 dark:border-slate-700 rounded-card p-4">
                <input
                  type="checkbox"
                  checked={selectedIds.size === extractions.length && extractions.length > 0}
                  onChange={toggleSelectAll}
                  className="w-5 h-5 rounded-control border-slate-300 dark:border-slate-600 bg-white dark:bg-slate-800 text-emerald-600 focus:ring-emerald-500 focus:ring-offset-white dark:focus:ring-offset-slate-900 cursor-pointer"
                />
                <span className="text-slate-700 dark:text-slate-300 font-medium">
                  Select All ({extractions.length})
                </span>
              </div>

              {extractions.map((extraction) => (
                <div
                  key={extraction.extraction_id}
                  className={`bg-slate-100 dark:bg-slate-800/50 border rounded-card p-4 transition-colors ${
                    selectedIds.has(extraction.extraction_id)
                      ? 'border-emerald-500/50 bg-emerald-900/10'
                      : 'border-slate-300 dark:border-slate-700 hover:border-slate-400 dark:hover:border-slate-600'
                  }`}
                >
                  <div className="flex items-start justify-between gap-3">
                    {/* Checkbox */}
                    <input
                      type="checkbox"
                      checked={selectedIds.has(extraction.extraction_id)}
                      onChange={(e) => toggleSelection(extraction.extraction_id, e)}
                      onClick={(e) => e.stopPropagation()}
                      className="w-5 h-5 rounded-control border-slate-300 dark:border-slate-600 bg-white dark:bg-slate-800 text-emerald-600 focus:ring-emerald-500 focus:ring-offset-white dark:focus:ring-offset-slate-900 cursor-pointer mt-0.5 shrink-0"
                    />

                    <div className="flex-1 min-w-0 cursor-pointer" onClick={() => onSelectExtraction(extraction)}>
                      <div className="flex items-center gap-2 mb-2">
                        <Activity className="w-4 h-4 text-emerald-400 shrink-0" />
                        <h3 className="text-sm font-mono text-slate-900 dark:text-slate-100 truncate">
                          {extraction.extraction_id.slice(0, 24)}
                        </h3>
                        {getStatusBadge(extraction.status)}
                      </div>

                      {/* Model + Dataset + Split */}
                      <div className="flex items-center gap-2 mb-1 text-xs text-slate-700 dark:text-slate-300">
                        <span>{models.find((m) => m.id === extraction.model_id)?.name || extraction.model_id || 'Unknown Model'}</span>
                        <span className="text-slate-500">+</span>
                        <span>
                          {(() => {
                            const dataset = datasets.find((d) => d.id === extraction.dataset_id);
                            const datasetName = dataset?.name || extraction.dataset_id || 'Unknown Dataset';
                            const split = dataset?.metadata?.download?.split ? ` (${dataset.metadata.download.split})` : '';
                            return `${datasetName}${split}`;
                          })()}
                        </span>
                      </div>

                      {/* Timing Information */}
                      <div className="text-xs text-slate-600 dark:text-slate-400 mb-1">
                        Started: {formatTime(extraction.created_at)}
                        {extraction.completed_at && (
                          <>
                            {' • '}
                            Completed: {formatTime(extraction.completed_at)}
                            {' • '}
                            Duration: {calculateDuration(extraction.created_at, extraction.completed_at)}
                          </>
                        )}
                      </div>

                      <div className="flex items-center gap-4 text-xs text-slate-600 dark:text-slate-400 flex-wrap">
                        <div className="flex items-center gap-1">
                          <Layers className="w-3 h-3" />
                          <span>{extraction.layer_indices.length} layer{extraction.layer_indices.length !== 1 ? 's' : ''}</span>
                        </div>
                        <div className="flex items-center gap-1">
                          <Database className="w-3 h-3" />
                          <span>{getSamplesProcessed(extraction).toLocaleString()} samples</span>
                        </div>
                        <div className="text-slate-500">
                          [{extraction.layer_indices.sort((a, b) => a - b).map(l => `L${l}`).join(', ')}]
                        </div>
                      </div>
                      {extraction.error_message && (
                        <div className="mt-2 text-xs text-red-400 truncate">
                          Error: {extraction.error_message}
                        </div>
                      )}
                    </div>
                    <div className="text-right shrink-0 ml-4">
                      <div className="text-sm font-mono text-emerald-400">
                        {getTotalSize(extraction)}
                      </div>
                      {extraction.saved_files && extraction.saved_files.length > 0 && (
                        <div className="text-xs text-slate-500 mt-1">
                          {extraction.saved_files.length} file{extraction.saved_files.length !== 1 ? 's' : ''}
                        </div>
                      )}
                      {CANCELLABLE.has(extraction.status.toLowerCase()) && (
                        <button
                          type="button"
                          onClick={() => handleCancel(extraction)}
                          disabled={busyId === extraction.extraction_id}
                          className="mt-2 inline-flex items-center gap-1 px-3 py-1 text-xs rounded-control bg-red-900/30 text-red-400 hover:bg-red-900/50 disabled:opacity-50"
                        >
                          <XCircle className="w-3 h-3" />
                          Cancel
                        </button>
                      )}
                      {extraction.status.toLowerCase() === 'failed' && (
                        <button
                          type="button"
                          onClick={() => handleRetry(extraction)}
                          disabled={busyId === extraction.extraction_id}
                          className="mt-2 inline-flex items-center gap-1 px-3 py-1 text-xs rounded-control bg-emerald-900/30 text-emerald-400 hover:bg-emerald-900/50 disabled:opacity-50"
                        >
                          <RotateCcw className="w-3 h-3" />
                          Retry
                        </button>
                      )}
                    </div>
                  </div>
                </div>
              ))}
            </div>
          )}
        </div>

        {/* Footer */}
        <div className="border-t border-slate-200 dark:border-slate-800 p-4 bg-slate-100 dark:bg-slate-900/50">
          <div className="flex items-center justify-between text-sm text-slate-600 dark:text-slate-400">
            <div>
              {selectedIds.size > 0 ? (
                <>
                  <span className="font-medium text-emerald-400">{selectedIds.size}</span> extraction{selectedIds.size !== 1 ? 's' : ''} selected
                </>
              ) : (
                'Click an extraction to view detailed statistics'
              )}
            </div>
            <button
              onClick={onClose}
              className="px-4 py-2 bg-white dark:bg-slate-800 hover:bg-slate-100 dark:hover:bg-slate-700 rounded-control transition-colors text-slate-700 dark:text-slate-300"
            >
              Close
            </button>
          </div>
        </div>
      </div>

      {/* Delete Modal */}
      {showDeleteModal && (
        <DeleteExtractionsModal
          model={model}
          onClose={() => setShowDeleteModal(false)}
          onDelete={handleDelete}
          initialSelectedIds={selectedIds}
        />
      )}
    </div>
  );
}
