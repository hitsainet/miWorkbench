/**
 * Zustand store for model management.
 *
 * This store manages the global state for models, including:
 * - List of models
 * - Loading states
 * - Error handling
 * - CRUD operations (download, delete)
 * - Real-time progress updates via WebSocket
 * - Activation extraction management
 *
 * Connects to REAL backend API at /api/v1/models
 */

import { create } from 'zustand';
import { devtools } from 'zustand/middleware';
import { Model, ModelStatus, QuantizationFormat } from '../types/model';
import { API_BASE_URL } from '../config/api';
import { getModel, cancelExtraction, retryExtraction, updateModel, redownloadModel } from '../api/models';
import { startPolling } from '../utils/polling';
import { activeExtractionMessage } from '../utils/extractionPhase';

/** Valid extraction_status string literals (matches types/model.ts). */
type ExtractionStatus = 'starting' | 'loading' | 'extracting' | 'saving' | 'complete' | 'failed' | 'error';

/**
 * Safely coerce a server-provided string into a ModelStatus enum value.
 * Falls back to ModelStatus.ERROR for unrecognised strings so downstream
 * code always receives a typed value — never an arbitrary string.
 */
function toModelStatus(raw: string): ModelStatus {
  const lower = raw.toLowerCase();
  switch (lower) {
    case 'downloading': return ModelStatus.DOWNLOADING;
    case 'loading':     return ModelStatus.LOADING;
    case 'quantizing':  return ModelStatus.QUANTIZING;
    case 'ready':       return ModelStatus.READY;
    case 'error':       return ModelStatus.ERROR;
    default:
      console.warn(`[modelsStore] Unknown model status from server: "${raw}" — treating as ERROR`);
      return ModelStatus.ERROR;
  }
}

// Callback for subscribing to model progress (set by WebSocket context)
let subscribeToModelCallback: ((modelId: string, channel: 'progress' | 'extraction') => void) | null = null;

export function setModelSubscriptionCallback(callback: (modelId: string, channel: 'progress' | 'extraction') => void) {
  subscribeToModelCallback = callback;
}

interface ModelsState {
  // State
  models: Model[];
  loading: boolean;
  error: string | null;

  // Actions
  fetchModels: () => Promise<void>;
  /** `gpu` is `"auto"` or a GPU UUID — required, so no caller can drop the user's choice. */
  downloadModel: (
    repoId: string,
    quantization: QuantizationFormat,
    accessToken: string | undefined,
    trustRemoteCode: boolean | undefined,
    gpu: string
  ) => Promise<void>;
  deleteModel: (id: string) => Promise<void>;
  cancelDownload: (id: string) => Promise<void>;
  /** ENH-014 PW3a FR-3a.2 (sweep B 3): `PATCH /models/{id}` `{name}`. */
  renameModel: (id: string, name: string) => Promise<void>;
  /** ENH-014 PW3a FR-3a.2 (sweep B 10): `POST /models/{id}/redownload` `{quantization}`. */
  redownloadModelAction: (id: string, quantization: QuantizationFormat) => Promise<void>;
  extractActivations: (modelId: string, config: any) => Promise<void>;
  checkActiveExtraction: (modelId: string) => Promise<boolean>;
  getExtractionHistory: (modelId: string) => Promise<any[]>;
  cancelExtractionAction: (modelId: string, extractionId: string) => Promise<void>;
  retryExtractionAction: (modelId: string, extractionId: string, retryParams?: {batch_size?: number; max_samples?: number}) => Promise<void>;
  updateModelProgress: (id: string, progress: number) => void;
  updateModelStatus: (id: string, status: ModelStatus, errorMessage?: string) => void;
  updateExtractionProgress: (modelId: string, extractionId: string, progress: number, status: string, message: string, phase?: string | null) => void;
  clearExtractionProgress: (modelId: string, completedSuccessfully?: boolean) => void;
  updateExtractionFailure: (modelId: string, extractionId: string, errorType: string, errorMessage: string, suggestedRetryParams?: Record<string, any>) => void;
  setError: (error: string | null) => void;
  clearError: () => void;
}

export const useModelsStore = create<ModelsState>()(
  devtools(
    (set, _get) => ({
      // Initial state
      models: [],
      loading: false,
      error: null,

      // Fetch all models
      fetchModels: async () => {
        set({ loading: true, error: null });
        try {
          const response = await fetch(`${API_BASE_URL}/api/v1/models`);
          if (!response.ok) {
            throw new Error(`HTTP error! status: ${response.status}`);
          }
          const result = await response.json();
          const newModels = result.data || [];

          // Preserve frontend-only extraction state (like extraction_started_at) when refreshing
          set((state) => {
            const existingModelsMap = new Map(
              state.models.map((m) => [m.id, m])
            );

            const mergedModels = newModels.map((newModel: any) => {
              const existing = existingModelsMap.get(newModel.id);
              if (existing && existing.extraction_started_at) {
                // Preserve frontend-only fields during refresh
                return {
                  ...newModel,
                  extraction_started_at: existing.extraction_started_at,
                };
              }
              return newModel;
            });

            return { models: mergedModels, loading: false };
          });
        } catch (error) {
          const errorMessage = error instanceof Error ? error.message : 'Failed to fetch models';
          set({ error: errorMessage, loading: false });
        }
      },

      // Download model from HuggingFace
      downloadModel: async (
        repoId: string,
        quantization: QuantizationFormat,
        accessToken: string | undefined,
        trustRemoteCode: boolean | undefined,
        gpu: string
      ) => {
        console.log('[ModelsStore] downloadModel called for repo:', repoId, 'quantization:', quantization, 'trustRemoteCode:', trustRemoteCode);
        set({ loading: true, error: null });
        try {
          const body: Record<string, any> = {
            repo_id: repoId,
            quantization,
            trust_remote_code: trustRemoteCode || false,
            gpu,
          };

          if (accessToken) {
            body.access_token = accessToken;
          }

          console.log('[ModelsStore] Initiating download request...');
          const response = await fetch(`${API_BASE_URL}/api/v1/models/download`, {
            method: 'POST',
            headers: {
              'Content-Type': 'application/json',
            },
            body: JSON.stringify(body),
          });

          if (!response.ok) {
            const errorData = await response.json();
            throw new Error(errorData.detail || 'Failed to download model');
          }

          const newModel = await response.json();
          console.log('[ModelsStore] Download initiated, model ID:', newModel.id, 'status:', newModel.status);

          // Normalise server status string to typed ModelStatus enum value.
          if (newModel.status) {
            newModel.status = toModelStatus(newModel.status);
          }

          // Proactively subscribe to progress updates BEFORE adding to store
          // This ensures we catch early progress events
          if (subscribeToModelCallback && newModel.id) {
            console.log('[ModelsStore] Proactively subscribing to model progress:', newModel.id, 'with status:', newModel.status);
            subscribeToModelCallback(newModel.id, 'progress');
          }

          // Add model to store
          set((state) => ({
            models: [...state.models, newModel],
            loading: false,
          }));

          // Start polling using shared utility
          startPolling<Model>({
            fetchStatus: () => getModel(newModel.id),
            onUpdate: (updatedModel) => {
              // Update the model in the store
              set((state) => ({
                models: state.models.map((m) =>
                  m.id === updatedModel.id
                    ? { ...m, ...updatedModel, status: toModelStatus(updatedModel.status) }
                    : m
                ),
              }));
            },
            onComplete: (finalModel) => {
              console.log('[ModelsStore] Model polling complete:', finalModel.id, 'final status:', finalModel.status);
            },
            onError: (error) => {
              console.error('[ModelsStore] Model polling error:', error);
              set({ error });
            },
            isTerminal: (model) => {
              const status = model.status.toLowerCase();
              return status !== 'downloading' && status !== 'loading' && status !== 'quantizing';
            },
            interval: 500,
            maxPolls: 1200, // 10 minutes timeout for model downloads (increased from 360 to match dataset timeout)
            resourceId: newModel.id,
            resourceType: 'model',
          });

          return newModel;
        } catch (error) {
          const errorMessage = error instanceof Error ? error.message : 'Failed to download model';
          set({ error: errorMessage, loading: false });
          throw error;
        }
      },

      // Delete model
      deleteModel: async (id: string) => {
        set({ loading: true, error: null });
        try {
          const response = await fetch(`${API_BASE_URL}/api/v1/models/${id}`, {
            method: 'DELETE',
          });

          if (!response.ok) {
            throw new Error('Failed to delete model');
          }

          set((state) => ({
            models: state.models.filter((m) => m.id !== id),
            loading: false,
          }));
        } catch (error) {
          const errorMessage = error instanceof Error ? error.message : 'Failed to delete model';
          set({ error: errorMessage, loading: false });
          throw error;
        }
      },

      // Rename a model (ENH-014 PW3a FR-3a.2). The route answers the updated row.
      renameModel: async (id: string, name: string) => {
        set({ error: null });
        try {
          const updated = await updateModel(id, { name });
          set((state) => ({
            models: state.models.map((m) => (m.id === id ? { ...m, name: updated?.name ?? name } : m)),
          }));
        } catch (error) {
          const errorMessage = error instanceof Error ? error.message : 'Failed to rename model';
          set({ error: errorMessage });
          throw error;
        }
      },

      // Re-download a model at another quantization (ENH-014 PW3a FR-3a.2). The route deletes the files and queues
      // a new download; the row goes back to downloading and its progress arrives on the model's channel.
      redownloadModelAction: async (id: string, quantization: QuantizationFormat) => {
        set({ error: null });
        try {
          await redownloadModel(id, quantization);
          set((state) => ({
            models: state.models.map((m) =>
              m.id === id ? { ...m, status: ModelStatus.DOWNLOADING, progress: 0, quantization } : m
            ),
          }));
          if (subscribeToModelCallback) {
            subscribeToModelCallback(id, 'progress');
          }
        } catch (error) {
          const errorMessage = error instanceof Error ? error.message : 'Failed to re-download model';
          set({ error: errorMessage });
          throw error;
        }
      },

      // Cancel model download
      cancelDownload: async (id: string) => {
        set({ loading: true, error: null });
        try {
          const response = await fetch(`${API_BASE_URL}/api/v1/models/${id}/cancel`, {
            method: 'DELETE',
          });

          if (!response.ok) {
            const errorData = await response.json();
            throw new Error(errorData.detail || 'Failed to cancel download');
          }

          // Remove cancelled model from list
          set((state) => ({
            models: state.models.filter((m) => m.id !== id),
            loading: false,
          }));
        } catch (error) {
          const errorMessage = error instanceof Error ? error.message : 'Failed to cancel download';
          set({ error: errorMessage, loading: false });
          throw error;
        }
      },

      // Extract activations from model
      extractActivations: async (
        modelId: string,
        config: any
      ) => {
        console.log('[ModelsStore] extractActivations called for model:', modelId);
        set({ loading: true, error: null });

        // Set immediate feedback - show "starting" state before API returns
        set((state) => ({
          models: state.models.map((model) =>
            model.id === modelId
              ? {
                  ...model,
                  extraction_id: 'pending',
                  extraction_progress: 0,
                  extraction_status: 'starting' as ExtractionStatus,
                  extraction_message: 'Starting extraction...',
                  extraction_phase: undefined,
                  extraction_started_at: Date.now(),
                }
              : model
          ),
        }));

        try {
          console.log('[ModelsStore] Initiating extraction request...');
          const response = await fetch(`${API_BASE_URL}/api/v1/models/${modelId}/extract-activations`, {
            method: 'POST',
            headers: {
              'Content-Type': 'application/json',
            },
            body: JSON.stringify(config),
          });

          if (!response.ok) {
            const errorData = await response.json();
            throw new Error(errorData.detail || 'Failed to extract activations');
          }

          const result = await response.json();
          console.log('[ModelsStore] Extraction initiated, job_id:', result.job_id);

          // Update with actual extraction ID from backend
          set((state) => ({
            models: state.models.map((model) =>
              model.id === modelId
                ? {
                    ...model,
                    extraction_id: result.extraction_id || result.job_id,
                  }
                : model
            ),
          }));

          // Subscribe to extraction progress updates
          if (subscribeToModelCallback) {
            console.log('[ModelsStore] Subscribing to extraction progress for model:', modelId);
            subscribeToModelCallback(modelId, 'extraction');
          }

          set({ loading: false });

          // Return the result so caller can know extraction started successfully
          return result;
        } catch (error) {
          // Clear extraction state on error
          set((state) => ({
            models: state.models.map((model) =>
              model.id === modelId
                ? {
                    ...model,
                    extraction_id: undefined,
                    extraction_progress: undefined,
                    extraction_status: undefined,
                    extraction_message: undefined,
                    extraction_phase: undefined,
                    extraction_started_at: undefined,
                  }
                : model
            ),
          }));
          const errorMessage = error instanceof Error ? error.message : 'Failed to extract activations';
          set({ error: errorMessage, loading: false });
          throw error;
        }
      },

      // Check for active extraction on a model
      checkActiveExtraction: async (modelId: string): Promise<boolean> => {
        console.log('[ModelsStore] checkActiveExtraction called for model:', modelId);
        try {
          const response = await fetch(`${API_BASE_URL}/api/v1/models/${modelId}/extractions/active`);

          if (!response.ok) {
            throw new Error(`HTTP error! status: ${response.status}`);
          }

          const result = await response.json();

          // Check if data is null (no active extraction)
          if (!result.data) {
            console.log('[ModelsStore] No active extraction found for model:', modelId);

            // RECONCILE: the server is the authority. If this model still shows
            // an unfinished extraction locally, that state is stale and must go.
            //
            // WebSocket events are fire-and-forget with no replay, so anything
            // sent while the socket was down is lost for good. A card that only
            // ever LISTENS therefore sits on its last heard value forever —
            // observed 2026-08-27, where a completed extraction showed
            // "Extracting Activations 90.0%" for 17 minutes because the
            // `status="complete"` event landed 4 seconds after a disconnect.
            // Reloading fixed it only because a fresh page starts with an empty
            // store, which is not a fix, it is a workaround the user performs.
            set((state) => ({
              models: state.models.map((model) => {
                if (model.id !== modelId) return model;
                const status = String(model.extraction_status ?? '');
                const settled =
                  status === '' ||
                  ['complete', 'completed', 'failed', 'error', 'cancelled'].includes(status);
                if (settled) return model;
                console.warn(
                  '[ModelsStore] Clearing stale extraction state for', modelId,
                  '— server reports none active, local said', status,
                );
                return {
                  ...model,
                  extraction_id: undefined,
                  extraction_progress: undefined,
                  extraction_status: undefined,
                  extraction_message: undefined,
                  extraction_phase: undefined,
                  extraction_started_at: undefined,
                };
              }),
            }));
            return false;
          }

          const activeExtraction = result.data;
          console.log('[ModelsStore] Active extraction found:', activeExtraction);

          // Update model state with extraction progress
          set((state) => ({
            models: state.models.map((model) =>
              model.id === modelId
                ? {
                    ...model,
                    extraction_id: activeExtraction.extraction_id,
                    extraction_progress: activeExtraction.progress,
                    extraction_status: activeExtraction.status,
                    // THE PERSISTED STEP. Status stays 'extracting' through the
                    // merge and the statistics, so without this a reload during
                    // either reads "Extracting Activations, 20000/20000".
                    extraction_phase: activeExtraction.phase ?? null,
                    extraction_message: activeExtractionMessage(activeExtraction),
                  }
                : model
            ),
          }));

          // Subscribe to WebSocket for real-time updates
          if (subscribeToModelCallback) {
            console.log('[ModelsStore] Subscribing to extraction progress for model:', modelId);
            subscribeToModelCallback(modelId, 'extraction');
          }

          return true;
        } catch (error) {
          console.error('[ModelsStore] Error checking active extraction:', error);
          return false;
        }
      },

      // Get extraction history for a model
      getExtractionHistory: async (modelId: string): Promise<any[]> => {
        console.log('[ModelsStore] getExtractionHistory called for model:', modelId);
        try {
          const response = await fetch(`${API_BASE_URL}/api/v1/models/${modelId}/extractions`);

          if (!response.ok) {
            throw new Error(`HTTP error! status: ${response.status}`);
          }

          const result = await response.json();
          console.log('[ModelsStore] Extraction history fetched:', result.count, 'extractions');

          return result.extractions || [];
        } catch (error) {
          console.error('[ModelsStore] Error fetching extraction history:', error);
          return [];
        }
      },

      // Cancel an in-progress extraction
      cancelExtractionAction: async (modelId: string, extractionId: string) => {
        console.log('[ModelsStore] cancelExtractionAction called:', {modelId, extractionId});
        set({ loading: true, error: null });
        try {
          const result = await cancelExtraction(modelId, extractionId);
          console.log('[ModelsStore] Extraction cancelled successfully:', result);

          // Clear extraction state immediately
          set((state) => ({
            models: state.models.map((model) =>
              model.id === modelId
                ? {
                    ...model,
                    extraction_id: undefined,
                    extraction_progress: undefined,
                    extraction_status: undefined,
                    extraction_message: undefined,
                    extraction_phase: undefined,
                  }
                : model
            ),
            loading: false,
          }));
        } catch (error) {
          const errorMessage = error instanceof Error ? error.message : 'Failed to cancel extraction';
          set({ error: errorMessage, loading: false });
          throw error;
        }
      },

      // Retry a failed extraction with optional parameter overrides
      retryExtractionAction: async (modelId: string, extractionId: string, retryParams?: {batch_size?: number; max_samples?: number}) => {
        console.log('[ModelsStore] retryExtractionAction called:', {modelId, extractionId, retryParams});
        set({ loading: true, error: null });
        try {
          const result = await retryExtraction(modelId, extractionId, retryParams);
          console.log('[ModelsStore] Extraction retry initiated:', result);

          // Clear failure state and reset to queued
          set((state) => ({
            models: state.models.map((model) =>
              model.id === modelId
                ? {
                    ...model,
                    extraction_id: result.new_extraction_id,
                    extraction_progress: 0,
                    extraction_status: 'starting' as ExtractionStatus,
                    extraction_message: 'Retry extraction queued',
                    extraction_phase: undefined,
                    extraction_error_type: undefined,
                    extraction_suggested_retry_params: undefined,
                  }
                : model
            ),
            loading: false,
          }));

          // Subscribe to new extraction progress
          if (subscribeToModelCallback) {
            console.log('[ModelsStore] Subscribing to retry extraction progress:', modelId);
            subscribeToModelCallback(modelId, 'extraction');
          }
        } catch (error) {
          const errorMessage = error instanceof Error ? error.message : 'Failed to retry extraction';
          set({ error: errorMessage, loading: false });
          throw error;
        }
      },

      // Update model progress (called by WebSocket)
      updateModelProgress: (id: string, progress: number) => {
        set((state) => ({
          models: state.models.map((model) =>
            model.id === id
              ? { ...model, progress }
              : model
          ),
        }));
      },

      // Update model status (called by WebSocket)
      updateModelStatus: (id: string, status: ModelStatus, errorMessage?: string) => {
        set((state) => ({
          models: state.models.map((model) =>
            model.id === id
              ? {
                  ...model,
                  status,
                  error_message: errorMessage,
                  progress: status === ModelStatus.READY ? 100 : model.progress
                }
              : model
          ),
        }));
      },

      // Update extraction progress (called by WebSocket)
      updateExtractionProgress: (modelId: string, extractionId: string, progress: number, status: string, message: string, phase?: string | null) => {
        console.log('[ModelsStore] updateExtractionProgress:', {modelId, extractionId, progress, status, message, phase});
        set((state) => ({
          models: state.models.map((model) =>
            model.id === modelId
              ? {
                  ...model,
                  extraction_id: extractionId,
                  extraction_progress: progress,
                  // Extraction status comes from a WebSocket event string, not
                  // the ModelStatus enum — cast explicitly to the known union.
                  extraction_status: status as unknown as ExtractionStatus,
                  extraction_message: message,
                  // A message without a phase (starting, loading, saving)
                  // leaves the stored one alone; the label ignores it outside
                  // 'extracting' anyway.
                  extraction_phase: phase === undefined ? model.extraction_phase : phase,
                }
              : model
          ),
        }));
      },

      // Clear extraction progress (called when extraction completes or fails)
      // If completedSuccessfully is true, also set has_completed_extractions to true
      clearExtractionProgress: (modelId: string, completedSuccessfully?: boolean) => {
        console.log('[ModelsStore] clearExtractionProgress:', modelId, 'completedSuccessfully:', completedSuccessfully);
        set((state) => ({
          models: state.models.map((model) =>
            model.id === modelId
              ? {
                  ...model,
                  extraction_id: undefined,
                  extraction_progress: undefined,
                  extraction_status: undefined,
                  extraction_message: undefined,
                  extraction_phase: undefined,
                  extraction_started_at: undefined,
                  // Mark that this model has completed extractions if extraction was successful
                  ...(completedSuccessfully ? { has_completed_extractions: true } : {}),
                }
              : model
          ),
        }));
      },

      // Update extraction failure (called when extraction fails with error details)
      updateExtractionFailure: (modelId: string, extractionId: string, errorType: string, errorMessage: string, suggestedRetryParams?: Record<string, any>) => {
        console.log('[ModelsStore] updateExtractionFailure:', {modelId, extractionId, errorType, errorMessage, suggestedRetryParams});
        set((state) => ({
          models: state.models.map((model) =>
            model.id === modelId
              ? {
                  ...model,
                  extraction_id: extractionId,
                  extraction_progress: undefined,
                  extraction_status: 'failed' as ExtractionStatus,
                  extraction_message: errorMessage,
                  extraction_error_type: errorType,
                  extraction_suggested_retry_params: suggestedRetryParams,
                }
              : model
          ),
        }));
      },

      // Set error message
      setError: (error: string | null) => {
        set({ error });
      },

      // Clear error message
      clearError: () => {
        set({ error: null });
      },
    }),
    {
      name: 'ModelsStore',
    }
  )
);
