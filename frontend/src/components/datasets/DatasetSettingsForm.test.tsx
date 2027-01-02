/**
 * ENH-014 PW3b (FR-3b.7; sweep rows A 49, A 50): rename and the junk-filter defaults, in ONE `PATCH /datasets/{id}`
 * carrying exactly the changed fields, mounted in the dataset modal's overview.
 * Controls: the `updateDataset` call removed → red; the form's mount line in DatasetDetailModal removed → red.
 */
import { describe, it, expect, beforeEach } from 'vitest';
import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { DatasetSettingsForm } from './DatasetSettingsForm';
import { DatasetDetailModal } from './DatasetDetailModal';
import { recordFetch } from '../../test/recordFetch';
import type { Dataset } from '../../types/dataset';

const DATASET = {
  id: 'd1', name: 'corpus', source: 'HuggingFace', status: 'ready', created_at: '', updated_at: '',
  tokenization_filter_enabled: false, tokenization_filter_mode: 'conservative', tokenization_junk_ratio_threshold: 0.7,
} as unknown as Dataset;

let rec: ReturnType<typeof recordFetch>;
beforeEach(() => {
  rec = recordFetch(() => ({ body: { ...DATASET, name: 'renamed' } }));
});

describe('DatasetSettingsForm', () => {
  it('sends one PATCH with only the changed fields', async () => {
    let saved: Dataset | null = null;
    render(<DatasetSettingsForm dataset={DATASET} onSaved={(d) => (saved = d)} />);
    fireEvent.change(screen.getByLabelText('Name'), { target: { value: 'renamed' } });
    fireEvent.click(screen.getByLabelText('Filter junk rows'));
    fireEvent.change(screen.getByLabelText('Filter mode'), { target: { value: 'strict' } });
    fireEvent.click(screen.getByText('Save settings'));
    await waitFor(() => expect(rec.writes()).toHaveLength(1));
    expect(rec.writes()[0]).toEqual({
      method: 'PATCH', path: '/api/v1/datasets/d1',
      body: { name: 'renamed', tokenization_filter_enabled: true, tokenization_filter_mode: 'strict' },
    });
    await waitFor(() => expect(saved).not.toBeNull());
  });

  it('sends nothing while nothing has changed', () => {
    render(<DatasetSettingsForm dataset={DATASET} />);
    fireEvent.click(screen.getByText('Save settings'));
    expect(rec.writes()).toHaveLength(0);
  });

  it('is mounted in the dataset modal', () => {
    render(<DatasetDetailModal dataset={DATASET} onClose={() => {}} />);
    expect(screen.getByRole('region', { name: 'Dataset settings' })).toBeInTheDocument();
  });
});
