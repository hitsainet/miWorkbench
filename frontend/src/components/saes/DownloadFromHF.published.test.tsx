/**
 * Published SAE layouts in the Hub download dialog: a dictionary_learning trainer directory (trainer_0..N) and a
 * Goodfire single-file SAE are each their own selectable group, show what their files say, and download by the path
 * the backend expects (`filepath` = the trainer directory, or the .pth itself). A group the backend would refuse
 * (`import_blocker`) cannot be selected. Through the real store and API client: exactly ONE download request.
 *
 * MCP parity: `manage_sae` preview returns the same `sae_files` fields and `download` takes the same `filepath`.
 */
import { describe, it, expect, beforeEach, vi } from 'vitest';
import { screen, fireEvent, waitFor } from '@testing-library/react';
import { renderWithProviders as render } from '../../test/renderWithProviders';
import { installFetchRecorder } from '../../test/fetchRecorder';
import { DownloadFromHF, groupFilesIntoSAEs } from './DownloadFromHF';
import { useModelsStore } from '../../stores/modelsStore';
import { useSAEsStore } from '../../stores/saesStore';

const dl = (dir: string, extra: Record<string, unknown>) => [
  { filepath: `${dir}/ae.pt`, size_bytes: 0, is_sae: true, layer: 19, sae_format: 'dictionary_learning', ...extra },
  { filepath: `${dir}/config.json`, size_bytes: 0, is_sae: true, layer: 19, sae_format: 'dictionary_learning', ...extra },
];
const t1 = { architecture: 'BatchTopKSAE', n_features: 131072, k: 64, hook_point: 'blocks.19.hook_resid_post',
  model_name: 'meta-llama/Llama-3.1-8B-Instruct', import_blocker: null };
const t2 = { architecture: 'GatedAutoEncoder', import_blocker: "dictionary_learning dict_class 'GatedAutoEncoder' is not supported" };
const gf = { filepath: 'Llama-3.1-8B-Instruct-SAE-l19.pth', size_bytes: 0, is_sae: true, layer: 19, sae_format: 'goodfire',
  architecture: 'SparseAutoEncoder', n_features: 65536, hook_point: 'blocks.19.hook_resid_post' };
const saeFiles = [...dl('resid_post_layer_19/trainer_1', t1), ...dl('resid_post_layer_19/trainer_2', t2), gf];

describe('published SAE layouts in the download dialog', () => {
  beforeEach(() => {
    useModelsStore.setState({
      models: [{ id: 'm_llama', name: 'llama', repo_id: 'meta-llama/Llama-3.1-8B-Instruct', status: 'ready' }],
      fetchModels: vi.fn(async () => {}),
    } as never);
    useSAEsStore.setState({ hfPreview: null, hfPreviewError: null, hfPreviewLoading: false } as never);
  });

  it('groups a trainer directory by directory and a Goodfire file by its own path', () => {
    const groups = groupFilesIntoSAEs(saeFiles as never);
    expect(groups.map((g) => g.dirPath)).toEqual([
      'resid_post_layer_19/trainer_1', 'resid_post_layer_19/trainer_2', 'Llama-3.1-8B-Instruct-SAE-l19.pth',
    ]);
    expect(groups[0]).toMatchObject({ architecture: 'BatchTopKSAE', k: 64, nFeatures: 131072, importBlocker: undefined });
    expect(groups[1].importBlocker).toContain('GatedAutoEncoder');
  });

  it('downloads the chosen trainer directory, once, and will not select a refused one', async () => {
    const net = installFetchRecorder([
      { method: 'POST', path: '/saes/hf/preview', body: {
        repo_id: 'andyrdt/saes-llama-3.1-8b-instruct', repo_type: 'model', description: null, files: saeFiles,
        sae_files: saeFiles, sae_paths: ['resid_post_layer_19/trainer_1', 'resid_post_layer_19/trainer_2'],
        model_name: 'llama', total_size_bytes: null } },
      { method: 'POST', path: '/saes/download', body: { id: 'sae_new', name: 'x', status: 'pending' } },
    ]);
    render(<DownloadFromHF />);
    fireEvent.change(screen.getByPlaceholderText(/jbloom/), { target: { value: 'andyrdt/saes-llama-3.1-8b-instruct' } });
    fireEvent.click(screen.getByRole('button', { name: /preview/i }));
    await screen.findByTestId('sae-group-resid_post_layer_19/trainer_1');
    expect(screen.getAllByTestId('sae-group-architecture')[0].textContent).toBe('BatchTopKSAE (k=64)');
    expect(screen.getByTestId('sae-group-blocker').textContent).toContain('GatedAutoEncoder');

    fireEvent.change(document.getElementById('sae-model')!, { target: { value: 'm_llama' } });
    fireEvent.click(screen.getByTestId('sae-group-resid_post_layer_19/trainer_2'));  // refused: not selectable
    fireEvent.click(screen.getByTestId('sae-group-resid_post_layer_19/trainer_1'));
    fireEvent.click(screen.getByRole('button', { name: /download 1 selected sae$/i }));
    await waitFor(() => expect(net.to('POST', '/saes/download')).toHaveLength(1));
    expect(net.to('POST', '/saes/download')[0].body).toEqual({
      repo_id: 'andyrdt/saes-llama-3.1-8b-instruct', filepath: 'resid_post_layer_19/trainer_1', model_id: 'm_llama',
    });
  });
});
