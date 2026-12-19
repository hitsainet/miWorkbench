/**
 * SAECard - Card component displaying SAE information and status.
 *
 * Features:
 * - SAE name, model, layer, and feature count info
 * - Real-time progress bars for download/conversion
 * - Status indicators (ready, downloading, converting, error)
 * - Source badge (HuggingFace, trained, file)
 * - Action buttons (use in steering, delete, upload)
 */

import {
  Brain,
  CheckCircle,
  Loader,
  Activity,
  AlertCircle,
  Trash2,
  Upload,
  Play,
  HardDrive,
  Cloud,
  Layers,
  FileJson,
  Send,
  ArrowUpCircle,
  Clock,
  Database,
  Hash,
  Pencil,
  Wand2,
} from 'lucide-react';
import { useEffect, useState } from 'react';
import { useSAEsStore } from '../../stores/saesStore';
import { SAE, SAESource, SAEStatus } from '../../types/sae';
import { COMPONENTS } from '../../config/brand';
import { useModelsStore } from '../../stores/modelsStore';
import { useNeuronpediaPushStore, selectActivePushJob } from '../../stores/neuronpediaPushStore';
import { fetchAPI } from '../../api/client';
import { NeuronpediaPushProgress } from '../../hooks/useNeuronpediaPushWebSocket';

interface SAECardProps {
  sae: SAE;
  onSelect?: () => void;
  onUseSteering?: () => void;
  onUpload?: () => void;
  onExport?: () => void;
  onPushToLocal?: () => void;
  onDelete: (id: string) => void;
  onCancel?: (id: string) => void;
  isSelected?: boolean;
}

export function SAECard({
  sae,
  onSelect,
  onUseSteering,
  onUpload,
  onExport,
  onPushToLocal,
  onDelete,
  onCancel,
  isSelected = false,
}: SAECardProps) {
  const isActive =
    sae.status === SAEStatus.DOWNLOADING ||
    sae.status === SAEStatus.CONVERTING ||
    sae.status === SAEStatus.PENDING;

  const isReady = sae.status === SAEStatus.READY;
  const isError = sae.status === SAEStatus.ERROR;

  // Rename (PATCH /saes/{id}); the same capability as MCP manage_sae rename.
  const updateSAE = useSAEsStore((s) => s.updateSAE);
  const [editing, setEditing] = useState(false);
  const [draftName, setDraftName] = useState(sae.name);
  const [draftDescription, setDraftDescription] = useState(sae.description ?? '');
  const [renameError, setRenameError] = useState<string | null>(null);
  const suggested = sae.suggested_name && sae.suggested_name !== sae.name ? sae.suggested_name : null;
  const rename = async (request: { name?: string; description?: string; use_suggested_name?: boolean }) => {
    setRenameError(null);
    try {
      await updateSAE(sae.id, request);
      setEditing(false);
    } catch (err) {
      setRenameError(err instanceof Error ? err.message : 'Rename failed');
    }
  };

  // Get models store for model name lookup
  const { models } = useModelsStore();

  // Get active push job for this SAE (if any)
  const activePushJob = useNeuronpediaPushStore(selectActivePushJob(sae.id));
  const { updateProgress, completePush, failPush } = useNeuronpediaPushStore();

  // Poll for progress when an active push job exists but the modal isn't open (e.g. after page refresh)
  useEffect(() => {
    if (!activePushJob || activePushJob.isComplete) return;
    const { pushJobId, saeId } = activePushJob;

    const poll = async () => {
      try {
        const data = await fetchAPI<{
          status: string;
          progress: number;
          features_pushed: number;
          total_features: number;
          error_message: string | null;
        }>(`/neuronpedia/push-local/${pushJobId}`);

        if (data.status === 'not_found') return;

        const progress: NeuronpediaPushProgress = {
          push_job_id: pushJobId,
          sae_id: saeId,
          stage: data.status,
          progress: data.progress,
          status: data.status as NeuronpediaPushProgress['status'],
          features_pushed: data.features_pushed || 0,
          total_features: data.total_features || 0,
          message: `Processing feature ${data.features_pushed}/${data.total_features}`,
        };

        if (data.status === 'completed') {
          completePush(saeId, progress);
        } else if (data.status === 'failed') {
          failPush(saeId, data.error_message || 'Push failed', progress);
        } else {
          updateProgress(saeId, progress);
        }
      } catch {
        // Non-critical
      }
    };

    poll();
    const interval = setInterval(poll, 5000);
    return () => clearInterval(interval);
  }, [activePushJob?.pushJobId, activePushJob?.isComplete, updateProgress, completePush, failPush]);

  // Get model name with fallback to store lookup
  const getModelName = (): string | null => {
    if (sae.model_name) return sae.model_name;
    if (sae.model_id) {
      const model = models.find((m) => m.id === sae.model_id);
      if (model) return model.name;
    }
    return null;
  };

  const modelName = getModelName();

  const formatFeatureCount = (count: number): string => {
    if (count >= 1_000_000) {
      return `${(count / 1_000_000).toFixed(1)}M`;
    } else if (count >= 1_000) {
      return `${(count / 1_000).toFixed(0)}K`;
    }
    return count.toString();
  };

  const formatFileSize = (bytes?: number | null): string => {
    if (!bytes) return 'N/A';
    const mb = bytes / (1024 * 1024);
    if (mb >= 1024) {
      return `${(mb / 1024).toFixed(1)} GB`;
    }
    return `${Math.round(mb)} MB`;
  };

  const formatSteps = (steps: number): string => {
    if (steps >= 1_000_000) {
      return `${(steps / 1_000_000).toFixed(1)}M`;
    } else if (steps >= 1_000) {
      return `${(steps / 1_000).toFixed(0)}K`;
    }
    return steps.toString();
  };

  const formatRelativeTime = (dateStr: string): string => {
    const date = new Date(dateStr);
    const now = new Date();
    const diffMs = now.getTime() - date.getTime();
    const diffHours = Math.floor(diffMs / (1000 * 60 * 60));
    const diffDays = Math.floor(diffHours / 24);

    if (diffHours < 1) return 'just now';
    if (diffHours < 24) return `${diffHours}h ago`;
    if (diffDays < 7) return `${diffDays}d ago`;
    return date.toLocaleDateString();
  };

  // Get training info from metadata
  const getTrainingInfo = () => {
    if (sae.source !== SAESource.TRAINED) return null;

    const meta = sae.sae_metadata;
    const totalSteps =
      meta?.training_total_steps || meta?.training_hyperparameters?.total_steps;
    const completedAt = meta?.training_completed_at;
    const datasetNames = meta?.training_dataset_names;

    return { totalSteps, completedAt, datasetNames };
  };

  const trainingInfo = getTrainingInfo();

  const getStatusIcon = () => {
    switch (sae.status) {
      case SAEStatus.READY:
        return <CheckCircle className="w-5 h-5 text-emerald-400" />;
      case SAEStatus.DOWNLOADING:
        return <Loader className="w-5 h-5 text-blue-400 animate-spin" />;
      case SAEStatus.CONVERTING:
        return <Activity className="w-5 h-5 text-yellow-400 animate-pulse" />;
      case SAEStatus.PENDING:
        return <Loader className="w-5 h-5 text-slate-600 dark:text-slate-400 animate-spin" />;
      case SAEStatus.ERROR:
        return <AlertCircle className="w-5 h-5 text-red-400" />;
      default:
        return <Brain className="w-5 h-5 text-slate-600 dark:text-slate-400" />;
    }
  };

  const getStatusBadge = () => {
    const baseClasses = 'px-3 py-1 rounded-full text-sm font-medium';

    switch (sae.status) {
      case SAEStatus.READY:
        return <span className={`${baseClasses} bg-emerald-900/30 text-emerald-400`}>Ready</span>;
      case SAEStatus.DOWNLOADING:
        return <span className={`${baseClasses} bg-blue-900/30 text-blue-400`}>Downloading</span>;
      case SAEStatus.CONVERTING:
        return <span className={`${baseClasses} bg-yellow-900/30 text-yellow-400`}>Converting</span>;
      case SAEStatus.PENDING:
        return <span className={`${baseClasses} bg-white dark:bg-slate-800 text-slate-700 dark:text-slate-300`}>Pending</span>;
      case SAEStatus.ERROR:
        return <span className={`${baseClasses} bg-red-900/30 text-red-400`}>Error</span>;
      default:
        return <span className={`${baseClasses} bg-white dark:bg-slate-800 text-slate-700 dark:text-slate-300`}>Unknown</span>;
    }
  };

  const getSourceBadge = () => {
    const baseClasses = 'px-2 py-0.5 rounded-full text-xs font-medium flex items-center gap-1';

    switch (sae.source) {
      case SAESource.HUGGINGFACE:
        return (
          <span className={`${baseClasses} bg-yellow-900/30 text-yellow-400`}>
            <Cloud className="w-3 h-3" />
            HuggingFace
          </span>
        );
      case SAESource.TRAINED:
        return (
          <span className={`${baseClasses} bg-purple-900/30 text-purple-400`}>
            <Layers className="w-3 h-3" />
            Trained
          </span>
        );
      case SAESource.LOCAL:
        return (
          <span className={`${baseClasses} bg-slate-100 dark:bg-slate-700 text-slate-700 dark:text-slate-300`}>
            <HardDrive className="w-3 h-3" />
            Local File
          </span>
        );
      default:
        return null;
    }
  };

  const handleDelete = (e: React.MouseEvent) => {
    e.stopPropagation();
    if (confirm(`Are you sure you want to delete ${sae.name}? This will delete the local files.`)) {
      onDelete(sae.id);
    }
  };

  const handleCancel = (e: React.MouseEvent) => {
    e.stopPropagation();
    if (confirm(`Are you sure you want to cancel this download?`)) {
      onCancel?.(sae.id);
    }
  };

  const handleUseSteering = (e: React.MouseEvent) => {
    e.stopPropagation();
    onUseSteering?.();
  };

  const handleUpload = (e: React.MouseEvent) => {
    e.stopPropagation();
    onUpload?.();
  };

  const handleExport = (e: React.MouseEvent) => {
    e.stopPropagation();
    onExport?.();
  };

  const handlePushToLocal = (e: React.MouseEvent) => {
    e.stopPropagation();
    onPushToLocal?.();
  };

  return (
    <div
      className={`${COMPONENTS.card.base} p-4 transition-colors ${
        isSelected ? 'border-emerald-500 bg-emerald-500/5' : 'hover:border-slate-300 dark:hover:border-slate-700'
      } ${onSelect ? 'cursor-pointer' : ''}`}
      onClick={onSelect}
    >
      <div className="flex items-center justify-between">
        {/* SAE Info */}
        <div className="flex items-center gap-3 flex-1 min-w-0">
          <Brain className="w-6 h-6 text-purple-400 shrink-0" />
          <div className="min-w-0">
            <div className="flex items-center gap-2">
              {editing ? (
                <form
                  className="flex items-center gap-1 min-w-0"
                  onClick={(e) => e.stopPropagation()}
                  onSubmit={(e) => {
                    e.preventDefault();
                    if (!draftName.trim()) return;
                    // The description is sent only when it changed; '' clears it (PATCH /saes/{id}).
                    const description = draftDescription.trim();
                    void rename({
                      name: draftName.trim(),
                      ...(description !== (sae.description ?? '') ? { description } : {}),
                    });
                  }}
                >
                  <input
                    aria-label="SAE name"
                    autoFocus
                    maxLength={255}
                    value={draftName}
                    onChange={(e) => setDraftName(e.target.value)}
                    onKeyDown={(e) => e.key === 'Escape' && setEditing(false)}
                    className="text-sm px-2 py-0.5 rounded-control border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-900 min-w-0 w-80"
                  />
                  <input
                    aria-label="SAE description"
                    placeholder="description"
                    maxLength={2000}
                    value={draftDescription}
                    onChange={(e) => setDraftDescription(e.target.value)}
                    onKeyDown={(e) => e.key === 'Escape' && setEditing(false)}
                    className="text-xs px-2 py-0.5 rounded-control border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-900 min-w-0 w-64"
                  />
                  <button type="submit" className="text-xs px-2 py-0.5 rounded-control bg-emerald-600 text-white">Save</button>
                  <button type="button" onClick={() => setEditing(false)} className="text-xs px-2 py-0.5 text-slate-500">Cancel</button>
                </form>
              ) : (
                <>
                  <h3 className="font-semibold text-base text-slate-900 dark:text-slate-100 truncate">{sae.name}</h3>
                  <button
                    type="button"
                    aria-label="Rename SAE"
                    title="Rename or describe"
                    onClick={(e) => {
                      e.stopPropagation();
                      setDraftName(sae.name);
                      setDraftDescription(sae.description ?? '');
                      setEditing(true);
                    }}
                    className="p-0.5 text-slate-400 hover:text-slate-700 dark:hover:text-slate-200 shrink-0"
                  >
                    <Pencil className="w-3.5 h-3.5" />
                  </button>
                </>
              )}
              {getSourceBadge()}
            </div>
            {suggested && (
              <button
                type="button"
                aria-label="Use suggested name"
                title={`Use suggested name: ${suggested}`}
                onClick={(e) => {
                  e.stopPropagation();
                  void rename({ use_suggested_name: true });
                }}
                className="flex items-center gap-1 text-xs text-purple-500 hover:text-purple-400 mt-0.5 truncate max-w-full"
              >
                <Wand2 className="w-3 h-3 shrink-0" />
                <span className="truncate">Use suggested name: {suggested}</span>
              </button>
            )}
            {renameError && <p role="alert" className="text-xs text-red-400 mt-0.5">{renameError}</p>}
            <p className="text-sm text-slate-600 dark:text-slate-400 mt-0.5">
              {sae.n_features ? formatFeatureCount(sae.n_features) : '?'} features
              {sae.layer !== undefined && sae.layer !== null && ` • Layer ${sae.layer}`}
              {modelName && ` • ${modelName}`}
              {sae.file_size_bytes && ` • ${formatFileSize(sae.file_size_bytes)}`}
            </p>
            {sae.hf_repo_id && (
              <p className="text-xs text-slate-500 mt-1 font-mono truncate">{sae.hf_repo_id}</p>
            )}
            {sae.description && (
              <p className="text-xs text-slate-500 mt-1 truncate">{sae.description}</p>
            )}
            {/* Training Info for trained SAEs */}
            {trainingInfo && (
              <div className="flex items-center gap-3 mt-1.5 text-xs text-slate-500">
                {trainingInfo.totalSteps && (
                  <span className="flex items-center gap-1" title="Training steps">
                    <Hash className="w-3 h-3" />
                    {formatSteps(trainingInfo.totalSteps)} steps
                  </span>
                )}
                {trainingInfo.completedAt && (
                  <span className="flex items-center gap-1" title={`Completed: ${new Date(trainingInfo.completedAt).toLocaleString()}`}>
                    <Clock className="w-3 h-3" />
                    {formatRelativeTime(trainingInfo.completedAt)}
                  </span>
                )}
                {trainingInfo.datasetNames && trainingInfo.datasetNames.length > 0 && (
                  <span className="flex items-center gap-1" title={`Datasets: ${trainingInfo.datasetNames.join(', ')}`}>
                    <Database className="w-3 h-3" />
                    {trainingInfo.datasetNames.length} dataset{trainingInfo.datasetNames.length > 1 ? 's' : ''}
                  </span>
                )}
              </div>
            )}
          </div>
        </div>

        {/* Actions & Status */}
        <div className="flex items-center gap-3 shrink-0">
          {isReady && (
            <>
              {onUseSteering && (
                <button
                  type="button"
                  onClick={handleUseSteering}
                  className={`text-sm flex items-center gap-2 ${COMPONENTS.button.primary}`}
                >
                  <Play className="w-4 h-4" />
                  Use in Steering
                </button>
              )}
              {onUpload && sae.source !== SAESource.HUGGINGFACE && (
                <button
                  type="button"
                  onClick={handleUpload}
                  className={`p-2 rounded-control ${COMPONENTS.button.ghost}`}
                  title="Upload to HuggingFace"
                >
                  <Upload className="w-5 h-5" />
                </button>
              )}
              {onExport && (
                <button
                  type="button"
                  onClick={handleExport}
                  className={`p-2 rounded-control ${COMPONENTS.button.ghost}`}
                  title="Export to Neuronpedia (ZIP)"
                >
                  <FileJson className="w-5 h-5" />
                </button>
              )}
              {onPushToLocal && (
                <button
                  type="button"
                  onClick={handlePushToLocal}
                  className={`p-2 rounded-control ${COMPONENTS.button.ghost}`}
                  title="Push to Local Neuronpedia"
                >
                  <Send className="w-5 h-5 text-emerald-400" />
                </button>
              )}
            </>
          )}

          {isActive && onCancel && (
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
              title="Delete SAE"
            >
              <Trash2 className="w-4 h-4" />
            </button>
          )}

          {getStatusIcon()}
          {getStatusBadge()}
        </div>
      </div>

      {/* Progress Bar for Active Downloads/Conversions */}
      {isActive && sae.progress !== undefined && (
        <div className="mt-3 space-y-2">
          <div className="flex items-center justify-between text-sm">
            <span className="text-slate-600 dark:text-slate-400">
              {sae.status === SAEStatus.DOWNLOADING && 'Download Progress'}
              {sae.status === SAEStatus.CONVERTING && 'Converting SAE'}
              {sae.status === SAEStatus.PENDING && 'Pending'}
            </span>
            <span className="text-emerald-400 font-medium font-mono">
              {sae.progress > 0 ? `${sae.progress.toFixed(1)}%` : 'Starting...'}
            </span>
          </div>
          <div className="h-2 bg-white dark:bg-slate-800 rounded-full overflow-hidden">
            {sae.progress > 0 ? (
              <div
                className="h-full bg-linear-to-r/srgb from-purple-500 to-purple-400 transition-all duration-500"
                style={{ width: `${sae.progress}%` }}
              />
            ) : (
              <div className="h-full bg-linear-to-r/srgb from-purple-500 to-purple-400 animate-pulse" />
            )}
          </div>
        </div>
      )}

      {/* Error Message */}
      {isError && sae.error_message && (
        <div className="mt-3 p-2 bg-red-500/10 border border-red-500/30 rounded-control text-red-400 text-sm">
          <div className="flex items-start gap-2">
            <AlertCircle className="w-4 h-4 shrink-0 mt-0.5" />
            <span>{sae.error_message}</span>
          </div>
        </div>
      )}

      {/* Neuronpedia Push Status Indicator */}
      {activePushJob && (
        <div
          className={`mt-3 p-2 rounded-control border cursor-pointer transition-colors ${
            activePushJob.error
              ? 'bg-red-500/10 border-red-500/30 hover:bg-red-500/15'
              : activePushJob.isComplete
                ? 'bg-emerald-500/10 border-emerald-500/30 hover:bg-emerald-500/15'
                : 'bg-blue-500/10 border-blue-500/30 hover:bg-blue-500/15'
          }`}
          onClick={(e) => {
            e.stopPropagation();
            onPushToLocal?.();
          }}
          title="Click to view push progress"
        >
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-2">
              {activePushJob.error ? (
                <AlertCircle className="w-4 h-4 text-red-400" />
              ) : activePushJob.isComplete ? (
                <CheckCircle className="w-4 h-4 text-emerald-400" />
              ) : (
                <ArrowUpCircle className="w-4 h-4 text-blue-400 animate-pulse" />
              )}
              <span
                className={`text-sm font-medium ${
                  activePushJob.error
                    ? 'text-red-400'
                    : activePushJob.isComplete
                      ? 'text-emerald-400'
                      : 'text-blue-400'
                }`}
              >
                {activePushJob.error
                  ? 'Push Failed'
                  : activePushJob.isComplete
                    ? 'Push Complete'
                    : 'Pushing to Neuronpedia'}
              </span>
            </div>
            {activePushJob.progress && !activePushJob.isComplete && (
              <span className="text-sm text-blue-400 font-mono">
                {activePushJob.progress.features_pushed?.toLocaleString() || 0}/
                {activePushJob.progress.total_features?.toLocaleString() || '?'} features (
                {activePushJob.progress.progress?.toFixed(1) || 0}%)
              </span>
            )}
            {activePushJob.isComplete && !activePushJob.error && activePushJob.progress && (
              <span className="text-sm text-emerald-400 font-mono">
                {activePushJob.progress.features_pushed?.toLocaleString()} features pushed
              </span>
            )}
          </div>
          {/* Progress bar for active push */}
          {!activePushJob.isComplete && activePushJob.progress && (
            <div className="mt-2 h-1.5 bg-white dark:bg-slate-800 rounded-full overflow-hidden">
              <div
                className="h-full bg-linear-to-r/srgb from-blue-500 to-blue-400 transition-all duration-300"
                style={{ width: `${activePushJob.progress.progress || 0}%` }}
              />
            </div>
          )}
        </div>
      )}
    </div>
  );
}
