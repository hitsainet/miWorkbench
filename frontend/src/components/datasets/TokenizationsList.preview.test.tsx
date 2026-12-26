/**
 * ENH-014 PW3b (FR-3b.8; sweep row A 47): `TokenizationPreview` (232 lines, mounted nowhere) is mounted in the create
 * form of the Tokenizations list, for the model picked there, and sends ONE `POST /api/v1/datasets/tokenize-preview`
 * with that model's tokenizer and the form's length. Control: the mount block removed → red.
 */
import { describe, it, expect, beforeEach, vi } from 'vitest';
import { screen, fireEvent, waitFor } from '@testing-library/react';
import { renderWithProviders as render } from '../../test/renderWithProviders';
import { TokenizationsList } from './TokenizationsList';
import { recordFetch } from '../../test/recordFetch';

vi.mock('../../config/api', () => ({ API_BASE_URL: 'http://localhost:8000', WS_URL: '', WS_PATH: '/ws/socket.io' }));
vi.mock('../../stores/datasetsStore', () => ({
  useDatasetsStore: () => ({
    tokenizations: {}, tokenizationProgress: {}, fetchTokenizations: vi.fn(), deleteTokenization: vi.fn(),
    cancelTokenization: vi.fn(), createTokenization: vi.fn(), error: null,
  }),
}));
vi.mock('../../stores/modelsStore', () => ({
  useModelsStore: () => ({
    models: [{ id: 'm_1', name: 'Tiny', status: 'ready', repo_id: 'fixture-org/tiny' }],
    fetchModels: vi.fn(),
  }),
}));
vi.mock('../../hooks/useTokenizationWebSocket', () => ({ useTokenizationWebSocket: vi.fn() }));

let rec: ReturnType<typeof recordFetch>;
beforeEach(() => {
  rec = recordFetch((_m, path) => path.endsWith('/tokenize-preview')
    ? { body: { tokens: [{ id: 1, text: 'hi', type: 'regular', position: 0 }], token_count: 1, sequence_length: 1,
      special_token_count: 0 } }
    : { body: { data: [{ index: 0, data: { text: 'x' } }] } });
});

describe('TokenizationsList preview', () => {
  it('previews the picked model tokenizer in one POST', async () => {
    render(<TokenizationsList datasetId="ds_1" />);
    fireEvent.click(screen.getByRole('button', { name: /add tokenization/i }));
    await screen.findByLabelText(/text column/i);
    expect(screen.queryByLabelText('Sample Text')).not.toBeInTheDocument();
    fireEvent.change(screen.getByLabelText(/select model/i), { target: { value: 'm_1' } });
    fireEvent.change(screen.getByLabelText(/max sequence length/i), { target: { value: '512' } });
    fireEvent.change(screen.getByLabelText('Sample Text'), { target: { value: 'hello' } });
    fireEvent.click(screen.getByText('Preview Tokenization'));
    await waitFor(() => expect(rec.writes()).toHaveLength(1));
    expect(rec.writes()[0]).toEqual({
      method: 'POST', path: '/api/v1/datasets/tokenize-preview',
      body: { tokenizer_name: 'fixture-org/tiny', text: 'hello', max_length: 512, padding: 'max_length',
        truncation: 'longest_first', add_special_tokens: true, return_attention_mask: true },
    });
  });
});
