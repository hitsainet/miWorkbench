/**
 * 057 FR-057.18 (FTASKS 8.3): the dialog writes the signed strength with `sign: 1`, so every reader of the
 * shared rule (effective = sign 1 ? strength : -|strength|) gets the strength back unchanged. It used to
 * write `sign: -1` beside a negative strength, which `sign x strength` turned into an amplification.
 * FR-057.16: the profile also keeps the page's steering scope.
 */
import { describe, it, expect, beforeEach, vi } from 'vitest';
import { act, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { SaveProfileDialog } from './SaveProfileDialog';
import { useClusterProfilesStore } from '../../stores/clusterProfilesStore';
import { useSteeringStore } from '../../stores/steeringStore';
import type { SAE } from '../../types/sae';

const SAE_FIXTURE = { id: 'sae-1', name: 'S', layer: 6, n_features: 4096 } as unknown as SAE;

describe('SaveProfileDialog', () => {
  const saveProfile = vi.fn();

  beforeEach(() => {
    saveProfile.mockReset();
    saveProfile.mockResolvedValue(null);
    act(() => {
      useClusterProfilesStore.setState({ saveDialogOpen: true, saveProfile, error: null } as never);
      useSteeringStore.setState({
        selectedSAE: SAE_FIXTURE,
        selectedFeatures: [
          { feature_idx: 1, layer: 6, strength: -50, label: 'down' },
          { feature_idx: 2, layer: 6, strength: 30, label: 'up' },
        ] as never,
        clusterContext: null,
        clusterBudget: null,
        steeringScope: 'generated',
      });
    });
  });

  it('writes sign 1 beside each signed strength, and the scope', async () => {
    render(<SaveProfileDialog />);
    fireEvent.change(screen.getByPlaceholderText('e.g. Fear response cluster'), { target: { value: 'p' } });
    fireEvent.click(screen.getByText('Save profile'));
    await waitFor(() => expect(saveProfile).toHaveBeenCalledTimes(1));
    const body = saveProfile.mock.calls[0][0];
    expect(body.members.map((m: { strength: number; sign: number }) => [m.strength, m.sign])).toEqual([
      [-50, 1],
      [30, 1],
    ]);
    expect(body.steering_scope).toBe('generated');
  });
});
