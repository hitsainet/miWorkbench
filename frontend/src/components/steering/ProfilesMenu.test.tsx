/**
 * ENH-014 PW3b (FR-3b.6): ProfilesMenu opens the edit dialog, and its import names the SAE the operator picks instead
 * of always sending `bind_sae_id: null`. One request each, through the real stores and API client.
 */
import { describe, it, expect, beforeEach } from 'vitest';
import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { ProfilesMenu } from './ProfilesMenu';
import { useClusterProfilesStore } from '../../stores/clusterProfilesStore';
import { useSteeringStore } from '../../stores/steeringStore';
import { useSAEsStore } from '../../stores/saesStore';
import { recordFetch } from '../../test/recordFetch';

const PROFILE = {
  id: 'cp_1', sae_id: 'sae_a', name: 'humor', narrative: null, members: [{ feature_idx: 3, strength: 1 }],
  imported_from: null, budget: null,
};

let rec: ReturnType<typeof recordFetch>;

beforeEach(() => {
  rec = recordFetch((method, path) => {
    if (path.endsWith('/cluster-profiles/import')) return { body: { imported: 1, blocked: 0, errors: 0, results: [] } };
    return { body: method === 'GET' ? { data: [PROFILE], total: 1 } : PROFILE };
  });
  useSteeringStore.setState({ selectedSAE: { id: 'sae_a', name: 'A', n_features: 64 } as never });
  useSAEsStore.setState({ saes: [] });
  useClusterProfilesStore.setState({ profiles: [], error: null, lastImport: null });
});

async function open() {
  render(<ProfilesMenu />);
  fireEvent.click(screen.getByText('Cluster profiles'));
  await screen.findByText('humor');
}

describe('ProfilesMenu', () => {
  it('opens the edit dialog for a profile', async () => {
    await open();
    fireEvent.click(screen.getByLabelText('Edit profile humor'));
    expect(screen.getByRole('dialog', { name: 'Edit cluster profile' })).toBeInTheDocument();
  });

  it('imports bound to the SAE the operator picked, in one POST', async () => {
    await open();
    fireEvent.change(screen.getByLabelText('Bind the import to'), { target: { value: 'sae_a' } });
    const doc = { kind: 'mistudio.cluster-definition', schema_version: '1' };
    const file = new File([JSON.stringify(doc)], 'x.cluster.json', { type: 'application/json' });
    const input = document.querySelector('input[type="file"]') as HTMLInputElement;
    fireEvent.change(input, { target: { files: [file] } });
    await waitFor(() => expect(rec.writes()).toHaveLength(1));
    expect(rec.writes()[0]).toEqual({
      method: 'POST', path: '/api/v1/cluster-profiles/import', body: { payload: doc, bind_sae_id: 'sae_a' },
    });
  });

  it('leaves the binding to the compatibility check by default', async () => {
    await open();
    const file = new File(['{"kind":"k"}'], 'x.json', { type: 'application/json' });
    fireEvent.change(document.querySelector('input[type="file"]') as HTMLInputElement, { target: { files: [file] } });
    await waitFor(() => expect(rec.writes()).toHaveLength(1));
    expect(rec.writes()[0].body).toEqual({ payload: { kind: 'k' }, bind_sae_id: null });
  });
});
