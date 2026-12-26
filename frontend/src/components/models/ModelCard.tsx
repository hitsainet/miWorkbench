/**
 * ModelCard - Card component displaying model information and status.
 *
 * Features:
 * - Model name, parameters, quantization, and memory info
 * - Real-time progress bars for download/quantization
 * - Status indicators (ready, downloading, quantizing, error)
 * - Action buttons (extract activations, view history, delete)
 * - Click to view architecture details
 * - Elapsed time display during extraction
 */

import { useState, useEffect } from 'react';
import { Cpu, CheckCircle, Loader, Activity, AlertCircle, Trash2, History, Clock, Pencil, RefreshCw } from 'lucide-react';
import { Model, ModelStatus, QuantizationFormat } from '../../types/model';
import { COMPONENTS } from '../../config/brand';
import { useModelExtractionProgress } from '../../hooks/useModelProgress';
import { extractionStageLabel } from '../../utils/extractionPhase';

interface ModelCardProps {
  model: Model;
  onClick: () => void;
  onExtract: () => void;
  onViewExtractions?: () => void;
  onDeleteExtractions?: () => void;
  onDelete: (id: string) => void;
  onCancel: (id: string) => void;
  /** ENH-014 PW3a FR-3a.2 (sweep B 3): rename the model. */
  onRename?: (id: string, name: string) => void;
  /** ENH-014 PW3a FR-3a.2 (sweep B 10): re-download it at a quantization (READY or ERROR models only, as the route). */
  onRedownload?: (id: string, quantization: QuantizationFormat) => void;
}

export function ModelCard({ model, onClick, onExtract, onViewExtractions, onDelete, onCancel, onRename, onRedownload }: ModelCardProps) {
  // Track this model's extraction from the CARD, which is where the progress
  // bar lives.
  //
  // The subscription used to exist only inside the extraction modal, and only
  // while it was open. Closing the modal unsubscribed, so the bar on the list
  // froze at "queued, waiting for worker" until a browser refresh remounted
  // everything and re-fetched the state (2026-08-26). The card owns the
  // display, so the card owns the subscription.
  useModelExtractionProgress(model.id);

  const [elapsedTime, setElapsedTime] = useState<number>(0);
  const [renaming, setRenaming] = useState(false);
  const [newName, setNewName] = useState(model.name);
  const [redownloading, setRedownloading] = useState(false);
  const [redownloadQuantization, setRedownloadQuantization] = useState<QuantizationFormat>(model.quantization);

  const isActive = model.status === ModelStatus.DOWNLOADING ||
                   model.status === ModelStatus.LOADING ||
                   model.status === ModelStatus.QUANTIZING;

  const isReady = model.status === ModelStatus.READY;
  const isError = model.status === ModelStatus.ERROR;
  const isExtracting = model.extraction_status && model.extraction_status !== 'complete' && model.extraction_status !== 'error' && model.extraction_status !== 'failed';

  // Track elapsed time during extraction
  useEffect(() => {
    if (isExtracting && model.extraction_started_at) {
      // Calculate initial elapsed time
      const initialElapsed = Math.floor((Date.now() - model.extraction_started_at) / 1000);
      setElapsedTime(initialElapsed);

      // Update every second
      const timer = setInterval(() => {
        const elapsed = Math.floor((Date.now() - model.extraction_started_at!) / 1000);
        setElapsedTime(elapsed);
      }, 1000);

      return () => clearInterval(timer);
    }
    setElapsedTime(0);
    return undefined;
  }, [isExtracting, model.extraction_started_at]);

  const formatElapsedTime = (seconds: number): string => {
    const mins = Math.floor(seconds / 60);
    const secs = seconds % 60;
    if (mins > 0) {
      return `${mins}m ${secs}s`;
    }
    return `${secs}s`;
  };

  const formatParams = (count: number): string => {
    if (count >= 1_000_000_000) {
      return `${(count / 1_000_000_000).toFixed(1)}B`;
    } else if (count >= 1_000_000) {
      return `${Math.round(count / 1_000_000)}M`;
    } else if (count >= 1_000) {
      return `${Math.round(count / 1_000)}K`;
    }
    return count.toString();
  };

  const formatMemory = (bytes?: number): string => {
    if (!bytes) return 'N/A';
    const mb = bytes / (1024 * 1024);
    if (mb >= 1024) {
      return `${(mb / 1024).toFixed(1)} GB`;
    }
    return `${Math.round(mb)} MB`;
  };

  const getStatusIcon = () => {
    switch (model.status) {
      case ModelStatus.READY:
        return <CheckCircle className="w-5 h-5 text-emerald-400" />;
      case ModelStatus.DOWNLOADING:
        return <Loader className="w-5 h-5 text-blue-400 animate-spin" />;
      case ModelStatus.LOADING:
      case ModelStatus.QUANTIZING:
        return <Activity className="w-5 h-5 text-yellow-400 animate-pulse" />;
      case ModelStatus.ERROR:
        return <AlertCircle className="w-5 h-5 text-red-400" />;
      default:
        return <Cpu className="w-5 h-5 text-slate-600 dark:text-slate-400" />;
    }
  };

  const getStatusBadge = () => {
    const baseClasses = 'px-3 py-1 rounded-full text-sm font-medium';

    switch (model.status) {
      case ModelStatus.READY:
        return (
          <span className={`${baseClasses} bg-emerald-900/30 text-emerald-400`}>
            Ready
          </span>
        );
      case ModelStatus.DOWNLOADING:
        return (
          <span className={`${baseClasses} bg-blue-900/30 text-blue-400`}>
            Downloading
          </span>
        );
      case ModelStatus.LOADING:
        return (
          <span className={`${baseClasses} bg-yellow-900/30 text-yellow-400`}>
            Loading
          </span>
        );
      case ModelStatus.QUANTIZING:
        return (
          <span className={`${baseClasses} bg-purple-900/30 text-purple-400`}>
            Quantizing
          </span>
        );
      case ModelStatus.ERROR:
        return (
          <span className={`${baseClasses} bg-red-900/30 text-red-400`}>
            Error
          </span>
        );
      default:
        return (
          <span className={`${baseClasses} bg-white dark:bg-slate-800 text-slate-700 dark:text-slate-300`}>
            Unknown
          </span>
        );
    }
  };

  const handleDelete = (e: React.MouseEvent) => {
    e.stopPropagation();
    // Always delete the model when trash can is clicked
    if (confirm(`Are you sure you want to delete ${model.name}? This will also delete all associated extractions.`)) {
      onDelete(model.id);
    }
  };

  const handleCancel = (e: React.MouseEvent) => {
    e.stopPropagation();
    if (confirm(`Are you sure you want to cancel this download? Partial files will be deleted.`)) {
      onCancel(model.id);
    }
  };

  const submitRename = (e: React.FormEvent) => {
    e.preventDefault();
    e.stopPropagation();
    const name = newName.trim();
    if (!name || name === model.name || !onRename) {
      setRenaming(false);
      return;
    }
    onRename(model.id, name);
    setRenaming(false);
  };

  const submitRedownload = (e: React.FormEvent) => {
    e.preventDefault();
    e.stopPropagation();
    if (!onRedownload) return;
    if (confirm(
      `Re-download ${model.name} at ${redownloadQuantization}? Its files on disk are deleted and downloaded again; ` +
      'trainings and tokenizations keep pointing at this model.',
    )) {
      onRedownload(model.id, redownloadQuantization);
      setRedownloading(false);
    }
  };

  const handleExtract = (e: React.MouseEvent) => {
    e.stopPropagation();
    onExtract();
  };

  return (
    <div className={`${COMPONENTS.card.base} p-4 hover:border-slate-300 dark:hover:border-slate-700 transition-colors`}>
      <div className="flex items-center justify-between">
        {/* Model Info */}
        <div
          className="flex items-center gap-3 cursor-pointer hover:opacity-80 transition-opacity flex-1"
          onClick={onClick}
        >
          <Cpu className="w-6 h-6 text-purple-400 shrink-0" />
          <div className="min-w-0">
            <h3 className="font-semibold text-base text-slate-900 dark:text-slate-100 truncate">{model.name}</h3>
            <p className="text-sm text-slate-600 dark:text-slate-400 mt-0.5">
              {formatParams(model.params_count)} params • {model.quantization} quantization
              {model.native_dtype && ` • ${model.native_dtype} checkpoint`}
              {model.loads_at && model.loads_at !== model.native_dtype && ` • loads at ${model.loads_at}`}
              {model.memory_required_bytes && ` • ${formatMemory(model.memory_required_bytes)} memory`}
            </p>
            {model.repo_id && (
              <p className="text-xs text-slate-500 mt-1 font-mono truncate">
                {model.repo_id}
              </p>
            )}
          </div>
        </div>

        {/* Actions & Status */}
        <div className="flex items-center gap-3 shrink-0">
          {isReady && (
            <>
              <button
                type="button"
                onClick={handleExtract}
                className={`text-sm flex items-center gap-2 ${COMPONENTS.button.primary}`}
              >
                <Loader
                  className="w-4 h-4"
                  style={{
                    color: model.has_completed_extractions ? '#10b981' : '#9ca3af'
                  }}
                />
                Extract Activations
              </button>
              {onViewExtractions && (
                <button
                  type="button"
                  onClick={(e) => {
                    e.stopPropagation();
                    onViewExtractions();
                  }}
                  className={`p-2 rounded-control ${COMPONENTS.button.ghost}`}
                  title="View extraction history"
                >
                  <History
                    className="w-5 h-5"
                    style={{
                      color: model.has_completed_extractions ? '#10b981' : '#9ca3af'
                    }}
                  />
                </button>
              )}
            </>
          )}

          {isActive && (
            <button
              type="button"
              onClick={handleCancel}
              className={`p-2 rounded-control ${COMPONENTS.button.ghost}`}
              title="Cancel download"
            >
              <Trash2 className="w-5 h-5" />
            </button>
          )}

          {!isActive && (
            <button
              type="button"
              onClick={handleDelete}
              className={`p-2 rounded-control ${COMPONENTS.button.ghost}`}
              title="Delete model"
            >
              <Trash2 className="w-4 h-4" />
            </button>
          )}

          {onRename && !isActive && (
            <button
              type="button"
              onClick={(e) => { e.stopPropagation(); setNewName(model.name); setRenaming((v) => !v); }}
              className={`text-xs flex items-center gap-1 px-2 py-1 rounded-control ${COMPONENTS.button.ghost}`}
            >
              <Pencil className="w-3 h-3" />
              Rename
            </button>
          )}

          {onRedownload && (isReady || isError) && (
            <button
              type="button"
              onClick={(e) => { e.stopPropagation(); setRedownloading((v) => !v); }}
              className={`text-xs flex items-center gap-1 px-2 py-1 rounded-control ${COMPONENTS.button.ghost}`}
            >
              <RefreshCw className="w-3 h-3" />
              Re-download
            </button>
          )}

          {getStatusIcon()}
          {getStatusBadge()}
        </div>
      </div>

      {renaming && (
        <form onSubmit={submitRename} className="mt-3 flex items-center gap-2" onClick={(e) => e.stopPropagation()}>
          <label htmlFor={`rename-${model.id}`} className="text-xs text-slate-600 dark:text-slate-400">New name</label>
          <input
            id={`rename-${model.id}`}
            value={newName}
            maxLength={255}
            onChange={(e) => setNewName(e.target.value)}
            className="flex-1 px-2 py-1 text-sm rounded-control bg-white dark:bg-slate-800 border border-slate-300 dark:border-slate-700"
          />
          <button type="submit" className={`text-xs px-2 py-1 ${COMPONENTS.button.primary}`}>Save name</button>
          <button type="button" onClick={() => setRenaming(false)} className={`text-xs px-2 py-1 ${COMPONENTS.button.ghost}`}>Close</button>
        </form>
      )}

      {redownloading && (
        <form onSubmit={submitRedownload} className="mt-3 flex items-center gap-2" onClick={(e) => e.stopPropagation()}>
          <label htmlFor={`redownload-${model.id}`} className="text-xs text-slate-600 dark:text-slate-400">Quantization</label>
          <select
            id={`redownload-${model.id}`}
            value={redownloadQuantization}
            onChange={(e) => setRedownloadQuantization(e.target.value as QuantizationFormat)}
            className="px-2 py-1 text-sm rounded-control bg-white dark:bg-slate-800 border border-slate-300 dark:border-slate-700"
          >
            {Object.values(QuantizationFormat).map((q) => (
              <option key={q} value={q}>{q}</option>
            ))}
          </select>
          <button type="submit" className={`text-xs px-2 py-1 ${COMPONENTS.button.primary}`}>Start re-download</button>
          <button type="button" onClick={() => setRedownloading(false)} className={`text-xs px-2 py-1 ${COMPONENTS.button.ghost}`}>Close</button>
        </form>
      )}

      {/* Progress Bar for Active Downloads/Processing */}
      {isActive && model.progress !== undefined && (
        <div className="mt-3 space-y-2">
          <div className="flex items-center justify-between text-sm">
            <span className="text-slate-600 dark:text-slate-400">
              {model.status === ModelStatus.DOWNLOADING && 'Download Progress'}
              {model.status === ModelStatus.LOADING && 'Loading Model'}
              {model.status === ModelStatus.QUANTIZING && 'Quantizing Model'}
            </span>
            <span className="text-emerald-400 font-medium font-mono">
              {model.progress > 0 ? `${model.progress.toFixed(1)}%` : 'Starting...'}
            </span>
          </div>
          <div className="h-2 bg-slate-100 dark:bg-slate-800 rounded-full overflow-hidden">
            {model.progress > 0 ? (
              <div
                className="h-full bg-linear-to-r/srgb from-purple-500 to-purple-400 transition-all duration-500"
                style={{ width: `${model.progress}%` }}
              />
            ) : (
              <div className="h-full bg-linear-to-r/srgb from-purple-500 to-purple-400 animate-pulse" />
            )}
          </div>
        </div>
      )}

      {/* Extraction Progress Bar */}
      {isExtracting && (
        <div className="mt-3 space-y-2">
          <div className="flex items-center justify-between text-sm">
            <span className="text-slate-600 dark:text-slate-400 flex items-center gap-2">
              {extractionStageLabel(model.extraction_status, model.extraction_phase)}
              {/* Elapsed time indicator */}
              {elapsedTime > 0 && (
                <span className="flex items-center gap-1 text-slate-500">
                  <Clock className="w-3 h-3" />
                  {formatElapsedTime(elapsedTime)}
                </span>
              )}
            </span>
            <span className="text-emerald-400 font-medium font-mono">
              {model.extraction_progress !== undefined && model.extraction_progress > 0
                ? `${model.extraction_progress.toFixed(1)}%`
                : 'Starting...'}
            </span>
          </div>
          <div className="h-2 bg-slate-100 dark:bg-slate-800 rounded-full overflow-hidden">
            {model.extraction_progress !== undefined && model.extraction_progress > 0 ? (
              <div
                className="h-full bg-linear-to-r/srgb from-emerald-500 to-emerald-400 transition-all duration-500"
                style={{ width: `${model.extraction_progress}%` }}
              />
            ) : (
              <div className="h-full bg-linear-to-r/srgb from-emerald-500 to-emerald-400 animate-pulse" />
            )}
          </div>
          {model.extraction_message && (
            <p className="text-xs text-slate-500">{model.extraction_message}</p>
          )}
        </div>
      )}

      {/* Extraction Complete Message */}
      {model.extraction_status === 'complete' && (
        <div className="mt-3 p-2 bg-emerald-500/10 border border-emerald-500/30 rounded-control text-emerald-400 text-sm">
          <div className="flex items-start gap-2">
            <CheckCircle className="w-4 h-4 shrink-0 mt-0.5" />
            <span>Extraction completed: {model.extraction_message || 'Activations saved successfully'}</span>
          </div>
        </div>
      )}

      {/* Error Message */}
      {isError && model.error_message && (
        <div className="mt-3 p-2 bg-red-500/10 border border-red-500/30 rounded-control text-red-400 text-sm">
          <div className="flex items-start gap-2">
            <AlertCircle className="w-4 h-4 shrink-0 mt-0.5" />
            <span>{model.error_message}</span>
          </div>
        </div>
      )}
    </div>
  );
}
