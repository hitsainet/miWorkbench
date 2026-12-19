/**
 * ENH-014 PW3c FR-3c.4 (sweep row A 74): the feature edit form sets `category`.
 *
 * `PATCH /features/{feature_id}` accepts `category` (FeatureUpdateRequest) and the MCP tool `update_feature_label`
 * sets it; the modal's form sent only name, description and notes. This drives the real modal over the real
 * `featuresStore.updateFeature`.
 *
 * WHERE THE REQUEST IS SEEN: `featuresStore.updateFeature` calls `axios.patch`, not `fetch` (it does not go through
 * `api/client.ts`). So this test mocks the `axios` module, as the existing featuresStore tests do
 * (`featuresStore.stale.test.ts`), and asserts the one PATCH there; it also asserts `fetch` was never called.
 *
 * NEGATIVE CONTROL (PW3c review notes): delete the `category: editedCategory || null,` line from handleSave
 * -> "saves the edited category in the one PATCH" fails.
 */

import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import { act, fireEvent, screen } from '@testing-library/react';
import axios from 'axios';
import { renderWithProviders as render } from '../../test/renderWithProviders';

vi.mock('axios');
vi.mock('../../hooks/useEnhancedLabeling', () => ({
  useEnhancedLabeling: () => ({ job: null, progressPhrase: null, completedLabel: null, startError: null, start: vi.fn() }),
}));

import { FeatureDetailModal } from './FeatureDetailModal';
import { useFeaturesStore } from '../../stores/featuresStore';

const now = new Date().toISOString();
const FEATURE = {
  id: 'feat_1', neuron_index: 7, name: 'a label', description: 'fires on dates', category: 'syntax',
  label_source: 'auto', activation_frequency: 0.4, max_activation: 5,
  mean_activation: 2, is_favorite: false, star_color: null, notes: 'old note',
  created_at: now, updated_at: now,
};

function seed() {
  useFeaturesStore.setState({
    selectedFeature: { ...FEATURE },
    featureExamples: [],
    featuresByTraining: {},
    fetchFeatureDetail: vi.fn().mockResolvedValue(undefined),
    fetchFeatureExamples: vi.fn().mockResolvedValue(undefined),
    // Unmount's analysis-cleanup POST is not under test; stubbing it keeps the request record to the save alone.
    clearSelectedFeature: vi.fn(),
  } as never);
}

describe('FeatureDetailModal — category in the edit form (A 74)', () => {
  let fetchSpy: ReturnType<typeof vi.spyOn>;

  beforeEach(() => {
    vi.clearAllMocks();
    fetchSpy = vi.spyOn(globalThis, 'fetch').mockResolvedValue(new Response('{}'));
    vi.mocked(axios.patch).mockResolvedValue({ data: { ...FEATURE, category: 'entity' } });
    seed();
  });
  afterEach(() => fetchSpy.mockRestore());

  it('prefills the category and saves the edited category in the one PATCH', async () => {
    render(<FeatureDetailModal featureId="feat_1" trainingId={null} onClose={vi.fn()} />);
    fireEvent.click(screen.getByRole('button', { name: 'Edit Details' }));

    const category = screen.getByLabelText('Category') as HTMLInputElement;
    expect(category.value).toBe('syntax');
    fireEvent.change(category, { target: { value: 'entity' } });

    await act(async () => {
      fireEvent.click(screen.getByRole('button', { name: /save changes/i }));
    });

    expect(vi.mocked(axios.patch)).toHaveBeenCalledTimes(1);
    const [url, body] = vi.mocked(axios.patch).mock.calls[0];
    expect(url).toBe('/api/v1/features/feat_1');
    // Exactly the edit form's fields: no star_color, label_source or override_protected rides along.
    expect(body).toEqual({ name: 'a label', description: 'fires on dates', notes: 'old note', category: 'entity' });
    expect(vi.mocked(axios.get)).not.toHaveBeenCalled();
    expect(vi.mocked(axios.post)).not.toHaveBeenCalled();
    expect(vi.mocked(axios.put)).not.toHaveBeenCalled();
    expect(vi.mocked(axios.delete)).not.toHaveBeenCalled();
    expect(fetchSpy).not.toHaveBeenCalled();
    // The form closed on success.
    expect(screen.queryByLabelText('Category')).not.toBeInTheDocument();
  });

  it('Cancel restores the stored category', () => {
    render(<FeatureDetailModal featureId="feat_1" trainingId={null} onClose={vi.fn()} />);
    fireEvent.click(screen.getByRole('button', { name: 'Edit Details' }));
    fireEvent.change(screen.getByLabelText('Category'), { target: { value: 'scratch' } });
    fireEvent.click(screen.getByRole('button', { name: 'Cancel' }));
    fireEvent.click(screen.getByRole('button', { name: 'Edit Details' }));
    expect((screen.getByLabelText('Category') as HTMLInputElement).value).toBe('syntax');
    expect(vi.mocked(axios.patch)).not.toHaveBeenCalled();
  });
});
