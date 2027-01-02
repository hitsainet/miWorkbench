/**
 * ENH-014 PW3b (FR-3b.6; sweep rows A 38 to A 41): the profile edit dialog sends ONE
 * `PATCH /api/v1/cluster-profiles/{id}` with exactly the changed fields, through the real store and API client.
 *
 * Controls (train PW3b record): the `updateProfile` call in `handleSave` removed → red; `sae_id` dropped from
 * `profileChanges` → red; the dialog's mount line in ProfilesMenu removed → the menu test red.
 */
import { describe, it, expect, beforeEach } from 'vitest';
import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { ProfileEditDialog } from './ProfileEditDialog';
import { useClusterProfilesStore } from '../../stores/clusterProfilesStore';
import { useSAEsStore } from '../../stores/saesStore';
import { recordFetch } from '../../test/recordFetch';
import type { ClusterProfile } from '../../types/clusterProfile';

const PROFILE = {
  id: 'cp_1',
  sae_id: 'sae_a',
  model_id: null,
  extraction_id: null,
  source_group_id: null,
  name: 'humor',
  narrative: 'old',
  display_token: null,
  members: [
    { feature_idx: 3, strength: 1.5, label: 'joke' },
    { feature_idx: 9, strength: -0.5, label: null },
  ],
  budget: null,
  schema_version: '1',
  imported_from: null,
  created_at: '',
  updated_at: '',
} as unknown as ClusterProfile;

let rec: ReturnType<typeof recordFetch>;

beforeEach(() => {
  rec = recordFetch((method) => ({ body: method === 'PATCH' ? { ...PROFILE, name: 'humour' } : { data: [], total: 0 } }));
  useClusterProfilesStore.setState({ profiles: [PROFILE], error: null });
  useSAEsStore.setState({
    saes: [
      { id: 'sae_a', name: 'A' },
      { id: 'sae_b', name: 'B' },
    ] as never,
  });
});

describe('ProfileEditDialog', () => {
  it('sends one PATCH carrying exactly the changed fields', async () => {
    render(<ProfileEditDialog profile={PROFILE} onClose={() => {}} />);
    fireEvent.change(screen.getByLabelText('Name'), { target: { value: 'humour' } });
    fireEvent.change(screen.getByLabelText('Strength of feature 9'), { target: { value: '-1' } });
    fireEvent.change(screen.getByLabelText('Bound SAE'), { target: { value: 'sae_b' } });
    fireEvent.click(screen.getByText('Save'));
    await waitFor(() => expect(rec.writes()).toHaveLength(1));
    expect(rec.writes()[0]).toEqual({
      method: 'PATCH',
      path: '/api/v1/cluster-profiles/cp_1',
      body: {
        name: 'humour',
        members: [
          { feature_idx: 3, strength: 1.5, label: 'joke' },
          { feature_idx: 9, strength: -1, label: null },
        ],
        sae_id: 'sae_b',
      },
    });
  });

  it('unbinds with an explicit null', async () => {
    render(<ProfileEditDialog profile={PROFILE} onClose={() => {}} />);
    fireEvent.change(screen.getByLabelText('Bound SAE'), { target: { value: '' } });
    fireEvent.click(screen.getByText('Save'));
    await waitFor(() => expect(rec.writes()).toHaveLength(1));
    expect(rec.writes()[0].body).toEqual({ sae_id: null });
  });

  it('sends nothing while nothing has changed', () => {
    render(<ProfileEditDialog profile={PROFILE} onClose={() => {}} />);
    expect(screen.getByText('Save').closest('button')).toBeDisabled();
    fireEvent.click(screen.getByText('Save'));
    expect(rec.writes()).toHaveLength(0);
  });
});
