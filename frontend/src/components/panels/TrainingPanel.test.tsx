/**
 * Unit tests for TrainingPanel component.
 *
 * Tests rendering, state management integration, configuration form,
 * training operations, selection/deletion, status filtering, and WebSocket integration.
 */

import { describe, it, expect, beforeEach, vi, afterEach } from 'vitest';
import { render, screen, fireEvent, waitFor } from '@testing-library/react';
import { TrainingPanel } from './TrainingPanel';
import { useTrainingsStore } from '../../stores/trainingsStore';
import { useModelsStore } from '../../stores/modelsStore';
import { useDatasetsStore } from '../../stores/datasetsStore';
import { useTrainingWebSocket } from '../../hooks/useTrainingWebSocket';
import { useDeletionProgressWebSocket } from '../../hooks/useDeletionProgressWebSocket';
import { useWebSocketContext } from '../../contexts/WebSocketContext';
import { TrainingStatus, SAEArchitectureType } from '../../types/training';
import { DEFAULT_HOLDOUT_FRACTION } from '../../utils/trainingHyperparameters';
import { useUIStore } from '../../stores/uiStore';
import { useHelpTopic } from '../help/helpTopicStore';

// Mock all stores and hooks
vi.mock('../../stores/trainingsStore');
vi.mock('../../stores/modelsStore');
vi.mock('../../stores/datasetsStore');
vi.mock('../../hooks/useTrainingWebSocket');
vi.mock('../../hooks/useDeletionProgressWebSocket');
vi.mock('../../contexts/WebSocketContext');

// Mock child components
vi.mock('../training/TrainingCard', () => ({
  TrainingCard: ({
    training,
    isSelected,
    onToggleSelect,
  }: {
    training: any;
    isSelected: boolean;
    onToggleSelect: (...args: unknown[]) => unknown;
  }) => (
    <div data-testid={`training-card-${training.id}`}>
      <span>{training.id}</span>
      <span>{training.status}</span>
      <input
        type="checkbox"
        checked={isSelected}
        onChange={() => onToggleSelect(training.id)}
        data-testid={`checkbox-${training.id}`}
      />
    </div>
  ),
}));

// Mock window.confirm
global.confirm = vi.fn(() => true);

describe('TrainingPanel', () => {
  const mockFetchTrainings = vi.fn();
  const mockFetchTraining = vi.fn();
  const mockCreateTraining = vi.fn();
  const mockDeleteTraining = vi.fn();
  const mockUpdateConfig = vi.fn();
  const mockSetStatusFilter = vi.fn();
  const mockFetchModels = vi.fn();
  const mockFetchDatasets = vi.fn();

  const mockConfig = {
    model_id: '',
    dataset_ids: [] as string[],
    hidden_dim: 768,
    latent_dim: 8192,
    architecture_type: SAEArchitectureType.STANDARD_SAELENS,
    l1_alpha: 5e-4,
    target_l0: 0.05,
    normalize_activations: 'constant_norm_rescale',
    normalize_decoder: true,
    learning_rate: 4e-4,
    batch_size: 2048,
    total_steps: 50000,
    warmup_steps: 2000,
    sparsity_warmup_steps: 5000,
    weight_decay: 0.0,
    grad_clip_norm: 1.0,
    checkpoint_interval: 2000,
    log_interval: 100,
    dead_neuron_threshold: 10000,
    resample_dead_neurons: true,
    training_layers: [0, 1, 2],
    hook_types: ['residual'],
  };

  const mockModels = [
    {
      id: 'm_gpt2',
      name: 'GPT-2',
      status: 'ready',
      model_type: 'gpt2',
      config: { vocab_size: 50257, n_positions: 1024, n_embd: 768, n_layer: 12, n_head: 12 },
    },
    {
      id: 'm_bert',
      name: 'BERT Base',
      status: 'ready',
      model_type: 'bert',
      config: { vocab_size: 30522, hidden_size: 768, num_hidden_layers: 12, num_attention_heads: 12 },
    },
  ];

  const mockDatasets = [
    {
      id: 'ds_dataset1',
      name: 'Test Dataset 1',
      status: 'ready',
      hf_repo_id: 'test/dataset1',
      source: 'huggingface',
      created_at: '2025-10-19T10:00:00Z',
    },
    {
      id: 'ds_dataset2',
      name: 'Test Dataset 2',
      status: 'ready',
      hf_repo_id: 'test/dataset2',
      source: 'huggingface',
      created_at: '2025-10-19T10:00:00Z',
    },
  ];

  const mockTrainings = [
    {
      id: 'train_123',
      model_id: 'm_gpt2',
      dataset_id: 'ds_dataset1',
      status: TrainingStatus.RUNNING,
      progress: 45.5,
      current_step: 45500,
      total_steps: 100000,
      hyperparameters: {
        hidden_dim: 768,
        latent_dim: 8192,
        architecture_type: 'standard',
        l1_alpha: 0.001,
        learning_rate: 0.0003,
        batch_size: 4096,
        total_steps: 100000,
      },
      created_at: '2025-10-19T10:00:00Z',
      updated_at: '2025-10-19T12:00:00Z',
    },
    {
      id: 'train_456',
      model_id: 'm_bert',
      dataset_id: 'ds_dataset2',
      status: TrainingStatus.COMPLETED,
      progress: 100,
      current_step: 100000,
      total_steps: 100000,
      hyperparameters: {
        hidden_dim: 768,
        latent_dim: 8192,
        architecture_type: 'standard',
        l1_alpha: 0.001,
        learning_rate: 0.0003,
        batch_size: 4096,
        total_steps: 100000,
      },
      created_at: '2025-10-19T09:00:00Z',
      updated_at: '2025-10-19T11:00:00Z',
    },
  ];

  beforeEach(() => {
    vi.clearAllMocks();

    // Default trainingsStore mock
    (useTrainingsStore as any).mockReturnValue({
      trainings: [],
      config: mockConfig,
      updateConfig: mockUpdateConfig,
      fetchTrainings: mockFetchTrainings,
      fetchTraining: mockFetchTraining,
      createTraining: mockCreateTraining,
      deleteTraining: mockDeleteTraining,
      statusFilter: 'all',
      setStatusFilter: mockSetStatusFilter,
      statusCounts: { all: 0, running: 0, completed: 0, failed: 0, pending: 0 },
      isLoading: false,
      error: null,
    });

    // Default modelsStore mock
    (useModelsStore as any).mockReturnValue({
      models: mockModels,
      fetchModels: mockFetchModels,
    });

    // Default datasetsStore mock
    (useDatasetsStore as any).mockReturnValue({
      datasets: mockDatasets,
      fetchDatasets: mockFetchDatasets,
    });

    // Default WebSocket hook mock
    (useTrainingWebSocket as any).mockReturnValue({});

    // Default deletion progress WebSocket hook mock
    (useDeletionProgressWebSocket as any).mockReturnValue(undefined);

    // Default WebSocket context mock
    (useWebSocketContext as any).mockReturnValue({
      isConnected: true,
    });
  });

  afterEach(() => {
    vi.clearAllTimers();
  });

  describe('Initial Rendering', () => {
    it('should render the training panel with title', () => {
      render(<TrainingPanel />);
      expect(screen.getByText('SAE Training')).toBeInTheDocument();
      expect(
        screen.getByText('Configure and launch sparse autoencoder training jobs')
      ).toBeInTheDocument();
    });

    it('should fetch models, datasets, and trainings on mount', () => {
      render(<TrainingPanel />);
      expect(mockFetchModels).toHaveBeenCalledTimes(1);
      expect(mockFetchDatasets).toHaveBeenCalledTimes(1);
      expect(mockFetchTrainings).toHaveBeenCalledTimes(1);
    });

    it('should display WebSocket connection status (connected)', () => {
      (useWebSocketContext as any).mockReturnValue({ isConnected: true });
      render(<TrainingPanel />);
      expect(screen.getByText('Live')).toBeInTheDocument();
    });

    it('should display WebSocket connection status (disconnected)', () => {
      (useWebSocketContext as any).mockReturnValue({ isConnected: false });
      render(<TrainingPanel />);
      expect(screen.getByText('Disconnected')).toBeInTheDocument();
    });

    it('should render configuration form', () => {
      render(<TrainingPanel />);
      expect(screen.getByText('Training Configuration')).toBeInTheDocument();
      expect(screen.getByText(/Datasets/)).toBeInTheDocument();
      expect(screen.getByText('Model')).toBeInTheDocument();
      expect(screen.getByText('Training Framework')).toBeInTheDocument();
    });

    it('should render training jobs section', () => {
      render(<TrainingPanel />);
      expect(screen.getByText('Training Jobs')).toBeInTheDocument();
    });
  });

  describe('Configuration Form', () => {
    it('should display dataset buttons for ready datasets', () => {
      render(<TrainingPanel />);
      // Datasets are now multi-select buttons, not a dropdown
      expect(screen.getByText('Test Dataset 1')).toBeInTheDocument();
      expect(screen.getByText('Test Dataset 2')).toBeInTheDocument();
    });

    it('should populate model dropdown with ready models', () => {
      render(<TrainingPanel />);
      const selects = screen.getAllByRole('combobox');
      const modelSelect = selects[0] as HTMLSelectElement;
      // 1 default option + 2 models
      expect(modelSelect.options.length).toBe(3);
      expect(modelSelect.options[1].value).toBe('m_gpt2');
      expect(modelSelect.options[2].value).toBe('m_bert');
    });

    it('should populate architecture dropdown with framework options', () => {
      render(<TrainingPanel />);
      const selects = screen.getAllByRole('combobox');
      const archSelect = selects[1] as HTMLSelectElement;
      expect(archSelect.options.length).toBe(7);
      expect(archSelect.options[0].value).toBe(SAEArchitectureType.STANDARD_SAELENS);
      expect(archSelect.options[1].value).toBe(SAEArchitectureType.STANDARD_ANTHROPIC);
      expect(archSelect.options[2].value).toBe(SAEArchitectureType.JUMPRELU);
      expect(archSelect.options[3].value).toBe(SAEArchitectureType.TOPK);
      expect(archSelect.options[4].value).toBe(SAEArchitectureType.BATCHTOPK);
      expect(archSelect.options[5].value).toBe(SAEArchitectureType.SKIP);
      expect(archSelect.options[6].value).toBe(SAEArchitectureType.TRANSCODER);
    });

    it('should call updateConfig when dataset button is clicked', () => {
      render(<TrainingPanel />);
      const datasetButton = screen.getByText('Test Dataset 1');
      fireEvent.click(datasetButton);
      expect(mockUpdateConfig).toHaveBeenCalledWith({ dataset_ids: ['ds_dataset1'] });
    });

    it('should call updateConfig when model is selected', () => {
      render(<TrainingPanel />);
      const selects = screen.getAllByRole('combobox');
      const modelSelect = selects[0];
      fireEvent.change(modelSelect, { target: { value: 'm_gpt2' } });
      expect(mockUpdateConfig).toHaveBeenCalledWith({ model_id: 'm_gpt2' });
    });

    it('should call updateConfig when architecture is changed', () => {
      render(<TrainingPanel />);
      const selects = screen.getAllByRole('combobox');
      const archSelect = selects[1];
      fireEvent.change(archSelect, { target: { value: SAEArchitectureType.SKIP } });
      expect(mockUpdateConfig).toHaveBeenCalledWith({
        architecture_type: SAEArchitectureType.SKIP,
      });
    });

    it('should have Start Training button disabled when form is invalid', () => {
      (useTrainingsStore as any).mockReturnValue({
        trainings: [],
        config: { ...mockConfig, model_id: '', dataset_ids: [] },
        updateConfig: mockUpdateConfig,
        fetchTrainings: mockFetchTrainings,
        fetchTraining: mockFetchTraining,
        createTraining: mockCreateTraining,
        deleteTraining: mockDeleteTraining,
        statusFilter: 'all',
        setStatusFilter: mockSetStatusFilter,
        statusCounts: { all: 0, running: 0, completed: 0, failed: 0, pending: 0 },
        isLoading: false,
        error: null,
      });

      render(<TrainingPanel />);
      const startButton = screen.getByRole('button', { name: /Start Training/i });
      expect(startButton).toBeDisabled();
    });

    it('should have Start Training button enabled when form is valid', () => {
      (useTrainingsStore as any).mockReturnValue({
        trainings: [],
        config: { ...mockConfig, model_id: 'm_gpt2', dataset_ids: ['ds_dataset1'] },
        updateConfig: mockUpdateConfig,
        fetchTrainings: mockFetchTrainings,
        fetchTraining: mockFetchTraining,
        createTraining: mockCreateTraining,
        deleteTraining: mockDeleteTraining,
        statusFilter: 'all',
        setStatusFilter: mockSetStatusFilter,
        statusCounts: { all: 0, running: 0, completed: 0, failed: 0, pending: 0 },
        isLoading: false,
        error: null,
      });

      render(<TrainingPanel />);
      const startButton = screen.getByRole('button', { name: /Start Training/i });
      expect(startButton).not.toBeDisabled();
    });
  });

  describe('Advanced Configuration', () => {
    it('should not show advanced config by default', () => {
      render(<TrainingPanel />);
      expect(screen.queryByText('Hidden Dimension')).not.toBeInTheDocument();
    });

    it('should toggle advanced config when clicked', async () => {
      render(<TrainingPanel />);
      const toggleButton = screen.getByText('Advanced Configuration');

      // Show advanced
      fireEvent.click(toggleButton);
      await waitFor(() => {
        expect(screen.getByText('Hidden Dimension')).toBeInTheDocument();
      });

      // Hide advanced
      fireEvent.click(toggleButton);
      await waitFor(() => {
        expect(screen.queryByText('Hidden Dimension')).not.toBeInTheDocument();
      });
    });

    it('should update config when advanced fields are changed', async () => {
      render(<TrainingPanel />);
      const toggleButton = screen.getByText('Advanced Configuration');
      fireEvent.click(toggleButton);

      await waitFor(() => {
        expect(screen.getByText('Hidden Dimension')).toBeInTheDocument();
      });

      const numberInputs = screen.getAllByRole('spinbutton');
      const hiddenDimInput = numberInputs.find(
        (input) => input.getAttribute('min') === '64' && input.getAttribute('max') === '8192'
      );
      expect(hiddenDimInput).toBeDefined();
      fireEvent.change(hiddenDimInput!, { target: { value: '1024' } });
      expect(mockUpdateConfig).toHaveBeenCalledWith({ hidden_dim: 1024 });
    });

    it('shows the λ advice the server gives for the form\'s framework and widths (057 FR-057.1)', async () => {
      const advice = {
        architecture: 'standard_saelens', d_model: 768, latent_dim: 8192, default: 7.07e-4,
        warn_below: 7.07e-5, warn_above: 7.07e-3, formula: '5e-4 * sqrt(16384 / latent_dim)', source: 'SAELens',
      };
      const fetchSpy = vi.fn(async (input: RequestInfo | URL) => {
        const url = String(input);
        const body = url.includes('/training/l1-advice') ? advice : [];
        return new Response(JSON.stringify(body), { status: 200, headers: { 'Content-Type': 'application/json' } });
      });
      vi.stubGlobal('fetch', fetchSpy);
      try {
        render(<TrainingPanel />);
        fireEvent.click(screen.getByText('Advanced Configuration'));
        const hint = await screen.findByTestId('l1-advice');
        expect(hint.textContent).toContain('0.000707');
        const adviceCalls = fetchSpy.mock.calls.map((c) => String(c[0])).filter((u) => u.includes('/training/l1-advice'));
        expect(adviceCalls).toHaveLength(1);
        const url = new URL(adviceCalls[0], 'http://x');
        expect(Object.fromEntries(url.searchParams)).toEqual(
          { architecture: 'standard_saelens', d_model: '768', latent_dim: '8192' });
      } finally {
        vi.unstubAllGlobals();
      }
    });
  });

  describe('Starting Training', () => {
    it('should call createTraining with correct config when Start Training is clicked', async () => {
      const validConfig = {
        ...mockConfig,
        model_id: 'm_gpt2',
        dataset_ids: ['ds_dataset1'],
      };

      (useTrainingsStore as any).mockReturnValue({
        trainings: [],
        config: validConfig,
        updateConfig: mockUpdateConfig,
        fetchTrainings: mockFetchTrainings,
        fetchTraining: mockFetchTraining,
        createTraining: mockCreateTraining,
        deleteTraining: mockDeleteTraining,
        statusFilter: 'all',
        setStatusFilter: mockSetStatusFilter,
        statusCounts: { all: 0, running: 0, completed: 0, failed: 0, pending: 0 },
        isLoading: false,
        error: null,
      });

      mockCreateTraining.mockResolvedValueOnce({ id: 'train_new' });

      render(<TrainingPanel />);
      const startButton = screen.getByRole('button', { name: /Start Training/i });
      fireEvent.click(startButton);

      await waitFor(() => {
        expect(mockCreateTraining).toHaveBeenCalledWith(
          expect.objectContaining({
            model_id: 'm_gpt2',
            dataset_ids: ['ds_dataset1'],
            hyperparameters: expect.objectContaining({
              hidden_dim: 768,
              latent_dim: 8192,
              architecture_type: SAEArchitectureType.STANDARD_SAELENS,
              training_layers: [0, 1, 2],
              l1_alpha: 5e-4,
              target_l0: 0.05,
              learning_rate: 4e-4,
              batch_size: 2048,
              total_steps: 50000,
              warmup_steps: 2000,
              weight_decay: 0.0,
              grad_clip_norm: 1.0,
              checkpoint_interval: 2000,
              log_interval: 100,
              dead_neuron_threshold: 10000,
              resample_dead_neurons: true,
            }),
          })
        );
      });
    });

    const storeWith = (config: Record<string, unknown>) => ({
      trainings: [],
      config,
      updateConfig: mockUpdateConfig,
      fetchTrainings: mockFetchTrainings,
      fetchTraining: mockFetchTraining,
      createTraining: mockCreateTraining,
      deleteTraining: mockDeleteTraining,
      statusFilter: 'all',
      setStatusFilter: mockSetStatusFilter,
      statusCounts: { all: 0, running: 0, completed: 0, failed: 0, pending: 0 },
      isLoading: false,
      error: null,
    });

    it('sends the resampling fields and LR decay for a JumpReLU run', async () => {
      // A JumpReLU request used to omit resample_dead_neurons (the backend
      // default, on, applied unseen) and every request omitted resample_interval.
      (useTrainingsStore as any).mockReturnValue(
        storeWith({
          ...mockConfig,
          model_id: 'm_gpt2',
          dataset_ids: ['ds_dataset1'],
          architecture_type: SAEArchitectureType.JUMPRELU,
          l1_alpha: undefined,
          sparsity_coeff: 1e-3,
          initial_threshold: 0.5,
          bandwidth: 0.01,
          ste_bandwidth: 0.5,
          resample_dead_neurons: false,
          resample_interval: 2500,
          dead_neuron_threshold: 7000,
          lr_decay_steps: 10000,
        })
      );
      mockCreateTraining.mockResolvedValueOnce({ id: 'train_new' });

      render(<TrainingPanel />);
      fireEvent.click(screen.getByRole('button', { name: /Start Training/i }));

      await waitFor(() => expect(mockCreateTraining).toHaveBeenCalledTimes(1));
      expect(mockCreateTraining.mock.calls[0][0].hyperparameters).toMatchObject({
        architecture_type: SAEArchitectureType.JUMPRELU,
        resample_dead_neurons: false,
        resample_interval: 2500,
        dead_neuron_threshold: 7000,
        lr_decay_steps: 10000,
      });
    });

    it('saves a JumpReLU template with the resampling fields and LR decay', async () => {
      // The save-template payload dropped resample_interval and
      // dead_neuron_threshold for every framework, and the flag for JumpReLU.
      const { useTrainingTemplatesStore } = await import('../../stores/trainingTemplatesStore');
      const mockCreateTemplate = vi.fn().mockResolvedValue({ id: 'tmpl_1' });
      useTrainingTemplatesStore.setState({ createTemplate: mockCreateTemplate } as any);
      const alertSpy = vi.spyOn(window, 'alert').mockImplementation(() => {});
      (useTrainingsStore as any).mockReturnValue(
        storeWith({
          ...mockConfig,
          model_id: 'm_gpt2',
          dataset_ids: ['ds_dataset1'],
          architecture_type: SAEArchitectureType.JUMPRELU,
          l1_alpha: undefined,
          sparsity_coeff: 1e-3,
          resample_dead_neurons: true,
          resample_interval: 3000,
          dead_neuron_threshold: 8000,
          lr_decay_steps: 5000,
        })
      );

      render(<TrainingPanel />);
      fireEvent.click(screen.getByRole('button', { name: /Save as Template/i }));
      fireEvent.change(screen.getByLabelText(/Template Name/), { target: { value: 'jump template' } });
      fireEvent.click(screen.getByRole('button', { name: /^Save Template$/ }));

      await waitFor(() => expect(mockCreateTemplate).toHaveBeenCalledTimes(1));
      expect(mockCreateTemplate.mock.calls[0][0].hyperparameters).toMatchObject({
        architecture_type: SAEArchitectureType.JUMPRELU,
        resample_dead_neurons: true,
        resample_interval: 3000,
        dead_neuron_threshold: 8000,
        lr_decay_steps: 5000,
      });
      alertSpy.mockRestore();
    });

    it('loads a template as the architecture first, then its values, with the loop fields written out', async () => {
      // One spread update let the store's architecture reset overwrite the
      // template's resample flag (and learning rate), and left a decay from an
      // earlier edit in place for a template that predates lr_decay_steps.
      const { useTrainingTemplatesStore } = await import('../../stores/trainingTemplatesStore');
      const { configUpdatesFromTemplate } = await import('../../utils/templateConfigUpdates');
      const template = {
        id: 'tmpl_old',
        name: 'old jumprelu template',
        model_id: null,
        dataset_ids: [],
        encoder_type: SAEArchitectureType.JUMPRELU,
        is_favorite: false,
        hyperparameters: {
          hidden_dim: 768,
          latent_dim: 8192,
          architecture_type: SAEArchitectureType.JUMPRELU,
          learning_rate: 1e-5,
          batch_size: 4096,
          total_steps: 30000,
          warmup_steps: 0,
          resample_dead_neurons: false,
        },
      };
      useTrainingTemplatesStore.setState({ templates: [template], loading: false, fetchTemplates: vi.fn() } as any);
      (useTrainingsStore as any).mockReturnValue(
        storeWith({
          ...mockConfig,
          model_id: 'm_gpt2',
          dataset_ids: ['ds_dataset1'],
          lr_decay_steps: 5000,
          resample_interval: 2500,
          dead_neuron_threshold: 7000,
        })
      );

      render(<TrainingPanel />);
      const selector = await screen.findByLabelText(/Load Template/);
      mockUpdateConfig.mockClear();
      fireEvent.change(selector, { target: { value: 'tmpl_old' } });

      const expected = configUpdatesFromTemplate(template as any);
      expect(expected[0]).toEqual({ architecture_type: SAEArchitectureType.JUMPRELU });
      expect(expected[1]).toMatchObject({
        learning_rate: 1e-5,
        resample_dead_neurons: false,
        lr_decay_steps: 0,
        resample_interval: 5000,
        dead_neuron_threshold: 1000,
      });
      // Then the fields the request now sends, written out (review R3-C, R2D-6): the
      // template has none, so each takes the backend default and none keeps the form's.
      const extras = {
        hook_types: ['residual'],
        log_interval: 100,
        holdout_fraction: DEFAULT_HOLDOUT_FRACTION,
        evaluate_ce_delta: undefined,
        evaluation_token_budget: undefined,
        holdout_eval_tokens: undefined,
        holdout_eval_chunk_tokens: undefined,
        seed: undefined,
        dataset_weights_by_extraction: undefined,
      };
      // The panel's latent-multiplier effect also writes latent_dim alone; every
      // other update after the selection must be the template's, in order.
      const sent = mockUpdateConfig.mock.calls
        .map((call) => call[0])
        .filter((update) => !(Object.keys(update).length === 1 && 'latent_dim' in update));
      expect(sent).toStrictEqual([...expected, extras]);
    });

    it('refuses a schedule whose warmup and decay exceed the run, before sending', async () => {
      const alertSpy = vi.spyOn(window, 'alert').mockImplementation(() => {});
      (useTrainingsStore as any).mockReturnValue(
        storeWith({
          ...mockConfig,
          model_id: 'm_gpt2',
          dataset_ids: ['ds_dataset1'],
          total_steps: 50000,
          warmup_steps: 2000,
          lr_decay_steps: 49000,
        })
      );

      render(<TrainingPanel />);
      fireEvent.click(screen.getByRole('button', { name: /Start Training/i }));

      await waitFor(() => expect(alertSpy).toHaveBeenCalledWith(expect.stringMatching(/exceed total steps/)));
      expect(mockCreateTraining).not.toHaveBeenCalled();
      alertSpy.mockRestore();
    });

    it('should show loading state when starting training', async () => {
      const validConfig = {
        ...mockConfig,
        model_id: 'm_gpt2',
        dataset_ids: ['ds_dataset1'],
      };

      (useTrainingsStore as any).mockReturnValue({
        trainings: [],
        config: validConfig,
        updateConfig: mockUpdateConfig,
        fetchTrainings: mockFetchTrainings,
        fetchTraining: mockFetchTraining,
        createTraining: mockCreateTraining,
        deleteTraining: mockDeleteTraining,
        statusFilter: 'all',
        setStatusFilter: mockSetStatusFilter,
        statusCounts: { all: 0, running: 0, completed: 0, failed: 0, pending: 0 },
        isLoading: false,
        error: null,
      });

      // Make createTraining hang so we can check loading state
      mockCreateTraining.mockImplementation(
        () => new Promise((resolve) => setTimeout(() => resolve({ id: 'train_new' }), 1000))
      );

      render(<TrainingPanel />);
      const startButton = screen.getByRole('button', { name: /Start Training/i });
      fireEvent.click(startButton);

      // Check loading state
      await waitFor(() => {
        expect(screen.getByText('Starting Training...')).toBeInTheDocument();
      });
    });
  });

  describe('Training Jobs List', () => {
    it('should display empty state when no trainings exist', () => {
      render(<TrainingPanel />);
      expect(screen.getByText('No training jobs yet')).toBeInTheDocument();
      expect(
        screen.getByText('Configure a training job above to get started')
      ).toBeInTheDocument();
    });

    it('should display loading state when loading trainings', () => {
      (useTrainingsStore as any).mockReturnValue({
        trainings: [],
        config: mockConfig,
        updateConfig: mockUpdateConfig,
        fetchTrainings: mockFetchTrainings,
        fetchTraining: mockFetchTraining,
        createTraining: mockCreateTraining,
        deleteTraining: mockDeleteTraining,
        statusFilter: 'all',
        setStatusFilter: mockSetStatusFilter,
        statusCounts: { all: 0, running: 0, completed: 0, failed: 0, pending: 0 },
        isLoading: true,
        error: null,
      });

      render(<TrainingPanel />);
      // Look for a loader/spinner (Lucide Loader icon is used)
      expect(screen.getByText('Training Jobs')).toBeInTheDocument();
    });

    it('should render TrainingCard for each training', () => {
      (useTrainingsStore as any).mockReturnValue({
        trainings: mockTrainings,
        config: mockConfig,
        updateConfig: mockUpdateConfig,
        fetchTrainings: mockFetchTrainings,
        fetchTraining: mockFetchTraining,
        createTraining: mockCreateTraining,
        deleteTraining: mockDeleteTraining,
        statusFilter: 'all',
        setStatusFilter: mockSetStatusFilter,
        statusCounts: { all: 2, running: 1, completed: 1, failed: 0, pending: 0 },
        isLoading: false,
        error: null,
      });

      render(<TrainingPanel />);
      expect(screen.getByTestId('training-card-train_123')).toBeInTheDocument();
      expect(screen.getByTestId('training-card-train_456')).toBeInTheDocument();
    });

    it('should display error message when error exists', () => {
      (useTrainingsStore as any).mockReturnValue({
        trainings: [],
        config: mockConfig,
        updateConfig: mockUpdateConfig,
        fetchTrainings: mockFetchTrainings,
        fetchTraining: mockFetchTraining,
        createTraining: mockCreateTraining,
        deleteTraining: mockDeleteTraining,
        statusFilter: 'all',
        setStatusFilter: mockSetStatusFilter,
        statusCounts: { all: 0, running: 0, completed: 0, failed: 0, pending: 0 },
        isLoading: false,
        error: 'Failed to load trainings',
      });

      render(<TrainingPanel />);
      expect(screen.getByText('Failed to load trainings')).toBeInTheDocument();
    });
  });

  describe('Status Filtering', () => {
    beforeEach(() => {
      (useTrainingsStore as any).mockReturnValue({
        trainings: mockTrainings,
        config: mockConfig,
        updateConfig: mockUpdateConfig,
        fetchTrainings: mockFetchTrainings,
        fetchTraining: mockFetchTraining,
        createTraining: mockCreateTraining,
        deleteTraining: mockDeleteTraining,
        statusFilter: 'all',
        setStatusFilter: mockSetStatusFilter,
        statusCounts: { all: 2, running: 1, completed: 1, failed: 0, pending: 0 },
        isLoading: false,
        error: null,
      });
    });

    it('should display status filter tabs with counts', () => {
      render(<TrainingPanel />);
      expect(screen.getByText(/All \(2\)/)).toBeInTheDocument();
      expect(screen.getByText(/Running \(1\)/)).toBeInTheDocument();
      expect(screen.getByText(/Completed \(1\)/)).toBeInTheDocument();
      expect(screen.getByText(/Failed \(0\)/)).toBeInTheDocument();
    });

    it('should call setStatusFilter when All tab is clicked', () => {
      render(<TrainingPanel />);
      const allButton = screen.getByRole('button', { name: /All \(2\)/ });
      fireEvent.click(allButton);
      expect(mockSetStatusFilter).toHaveBeenCalledWith('all');
    });

    it('should call setStatusFilter when Running tab is clicked', () => {
      render(<TrainingPanel />);
      const runningButton = screen.getByRole('button', { name: /Running \(1\)/ });
      fireEvent.click(runningButton);
      expect(mockSetStatusFilter).toHaveBeenCalledWith(TrainingStatus.RUNNING);
    });

    it('should call setStatusFilter when Completed tab is clicked', () => {
      render(<TrainingPanel />);
      const completedButton = screen.getByRole('button', { name: /Completed \(1\)/ });
      fireEvent.click(completedButton);
      expect(mockSetStatusFilter).toHaveBeenCalledWith(TrainingStatus.COMPLETED);
    });

    it('should call setStatusFilter when Failed tab is clicked', () => {
      render(<TrainingPanel />);
      const failedButton = screen.getByRole('button', { name: /Failed \(0\)/ });
      fireEvent.click(failedButton);
      expect(mockSetStatusFilter).toHaveBeenCalledWith(TrainingStatus.FAILED);
    });
  });

  describe('Selection and Deletion', () => {
    beforeEach(() => {
      (useTrainingsStore as any).mockReturnValue({
        trainings: mockTrainings,
        config: mockConfig,
        updateConfig: mockUpdateConfig,
        fetchTrainings: mockFetchTrainings,
        fetchTraining: mockFetchTraining,
        createTraining: mockCreateTraining,
        deleteTraining: mockDeleteTraining,
        statusFilter: 'all',
        setStatusFilter: mockSetStatusFilter,
        statusCounts: { all: 2, running: 1, completed: 1, failed: 0, pending: 0 },
        isLoading: false,
        error: null,
      });
    });

    it('should toggle selection when training checkbox is clicked', () => {
      render(<TrainingPanel />);
      const checkbox1 = screen.getByTestId('checkbox-train_123');

      // Select
      fireEvent.click(checkbox1);
      expect(checkbox1).toBeChecked();

      // Deselect
      fireEvent.click(checkbox1);
      expect(checkbox1).not.toBeChecked();
    });

    it('should select all trainings when "Select All" is clicked', () => {
      render(<TrainingPanel />);
      const selectAllCheckbox = screen.getByLabelText('Select All');

      fireEvent.click(selectAllCheckbox);

      expect(screen.getByTestId('checkbox-train_123')).toBeChecked();
      expect(screen.getByTestId('checkbox-train_456')).toBeChecked();
    });

    it('should deselect all when "Select All" is clicked again', () => {
      render(<TrainingPanel />);
      const selectAllCheckbox = screen.getByLabelText('Select All');

      // Select all
      fireEvent.click(selectAllCheckbox);

      // Deselect all
      fireEvent.click(selectAllCheckbox);

      expect(screen.getByTestId('checkbox-train_123')).not.toBeChecked();
      expect(screen.getByTestId('checkbox-train_456')).not.toBeChecked();
    });

    it('should show Delete Selected button when trainings are selected', () => {
      render(<TrainingPanel />);
      const checkbox1 = screen.getByTestId('checkbox-train_123');

      fireEvent.click(checkbox1);

      expect(screen.getByText(/Delete Selected \(1\)/)).toBeInTheDocument();
    });

    it('should call deleteTraining for each selected training when Delete Selected is clicked', async () => {
      global.confirm = vi.fn(() => true);
      mockDeleteTraining.mockResolvedValue(undefined);

      render(<TrainingPanel />);

      // Select both trainings
      fireEvent.click(screen.getByTestId('checkbox-train_123'));
      fireEvent.click(screen.getByTestId('checkbox-train_456'));

      // Click delete
      const deleteButton = screen.getByText(/Delete Selected \(2\)/);
      fireEvent.click(deleteButton);

      await waitFor(() => {
        expect(mockDeleteTraining).toHaveBeenCalledWith('train_123');
        expect(mockDeleteTraining).toHaveBeenCalledWith('train_456');
        expect(mockDeleteTraining).toHaveBeenCalledTimes(2);
      });
    });

    it('should show confirmation dialog when deleting multiple trainings', () => {
      global.confirm = vi.fn(() => false);

      render(<TrainingPanel />);

      // Select trainings
      fireEvent.click(screen.getByTestId('checkbox-train_123'));
      fireEvent.click(screen.getByTestId('checkbox-train_456'));

      // Click delete
      const deleteButton = screen.getByText(/Delete Selected \(2\)/);
      fireEvent.click(deleteButton);

      expect(global.confirm).toHaveBeenCalledWith(
        'Are you sure you want to delete 2 training jobs? This will remove all associated data and cannot be undone.'
      );
    });

    it('should not delete if confirmation is cancelled', () => {
      global.confirm = vi.fn(() => false);

      render(<TrainingPanel />);

      // Select training
      fireEvent.click(screen.getByTestId('checkbox-train_123'));

      // Click delete
      const deleteButton = screen.getByText(/Delete Selected \(1\)/);
      fireEvent.click(deleteButton);

      expect(mockDeleteTraining).not.toHaveBeenCalled();
    });
  });

  describe('WebSocket Integration', () => {
    it('should subscribe to WebSocket updates for all trainings', () => {
      (useTrainingsStore as any).mockReturnValue({
        trainings: mockTrainings,
        config: mockConfig,
        updateConfig: mockUpdateConfig,
        fetchTrainings: mockFetchTrainings,
        fetchTraining: mockFetchTraining,
        createTraining: mockCreateTraining,
        deleteTraining: mockDeleteTraining,
        statusFilter: 'all',
        setStatusFilter: mockSetStatusFilter,
        statusCounts: { all: 2, running: 1, completed: 1, failed: 0, pending: 0 },
        isLoading: false,
        error: null,
      });

      render(<TrainingPanel />);

      expect(useTrainingWebSocket).toHaveBeenCalledWith(['train_123', 'train_456']);
    });

    it('should update WebSocket subscriptions when trainings change', () => {
      const { rerender } = render(<TrainingPanel />);

      expect(useTrainingWebSocket).toHaveBeenCalledWith([]);

      // Update to have trainings
      (useTrainingsStore as any).mockReturnValue({
        trainings: mockTrainings,
        config: mockConfig,
        updateConfig: mockUpdateConfig,
        fetchTrainings: mockFetchTrainings,
        fetchTraining: mockFetchTraining,
        createTraining: mockCreateTraining,
        deleteTraining: mockDeleteTraining,
        statusFilter: 'all',
        setStatusFilter: mockSetStatusFilter,
        statusCounts: { all: 2, running: 1, completed: 1, failed: 0, pending: 0 },
        isLoading: false,
        error: null,
      });

      rerender(<TrainingPanel />);

      expect(useTrainingWebSocket).toHaveBeenCalledWith(['train_123', 'train_456']);
    });
  });
});

describe('TrainingPanel in-flow Help link (ENH-004)', () => {
  it('the configuration form opens Help at the training topic', () => {
    useUIStore.setState({ activePanel: 'training' });
    render(<TrainingPanel />);
    fireEvent.click(screen.getByRole('button', { name: 'Help with these settings' }));
    expect(useUIStore.getState().activePanel).toBe('help');
    expect(useHelpTopic.getState().topic).toBe('training');
  });
});
