/**
 * 057 FR-057.15 (review of 057-B, item 5): the manifest drawer shows how rung 2 was decided — method, Holm over
 * n_tests at α, the prompt minimum, and how many edges were insufficient_prompts — and labels a pre-057 manifest
 * (no `rung2` block) as the legacy sign-fraction rule.
 */
import { describe, it, expect, vi, beforeEach } from 'vitest';
import { render, screen, waitFor } from '@testing-library/react';

vi.mock('../../api/circuits', () => ({
  circuitsApi: {
    getManifest: vi.fn(),
    reproduceManifest: vi.fn(),
    listManifests: vi.fn().mockResolvedValue({ manifests: [] }),
  },
}));

import { circuitsApi } from '../../api/circuits';
import { ManifestDrawer } from './ManifestDrawer';
import type { ValidationManifest } from '../../types/circuits';

const edge = (status: string) => ({
  up: { layer: 0, feature_idx: 1 }, down: { layer: 1, feature_idx: 2 }, effect_size: 0.1, sign_consistency: 1,
  sigma_d: 1, n_prompts: 3, null_percentile_value: 0.05, verdict: { passed: false, reason: 'r', status },
  rung: null, tested_and_failed: true,
});

const manifest = (payload: Record<string, unknown>) => ({
  id: 'man-1', kind: 'edge_batch', discovery_run_id: 'run-1', circuit_id: null, parent_manifest_id: null,
  payload, created_at: '',
}) as unknown as ValidationManifest;

beforeEach(() => vi.clearAllMocks());

describe('ManifestDrawer rung-2 block', () => {
  it('shows the method, Holm over n_tests at alpha, the minimum and the insufficient count', async () => {
    vi.mocked(circuitsApi.getManifest).mockResolvedValue(manifest({
      seeds: [0],
      edges: [edge('insufficient_prompts'), edge('failed'), edge('insufficient_prompts')],
      rung2: { method: '057.rung2', min_prompts: 8, alpha: 0.05, correction: 'holm', n_tests: 1 },
    }));
    render(<ManifestDrawer manifestId="man-1" onClose={() => {}} />);
    const block = await screen.findByTestId('rung2-block');
    await waitFor(() => expect(block.textContent).toContain('057.rung2'));
    expect(block.textContent).toContain('holm over 1 tests at α 0.05');
    expect(block.textContent).toContain('at least 8 prompts/edge');
    expect(block.textContent).toContain('2 insufficient_prompts');
  });

  it('labels a pre-057 manifest as the legacy rule', async () => {
    vi.mocked(circuitsApi.getManifest).mockResolvedValue(manifest({ seeds: [0], edges: [] }));
    render(<ManifestDrawer manifestId="man-1" onClose={() => {}} />);
    const block = await screen.findByTestId('rung2-block');
    expect(block.textContent).toContain('legacy sign fraction');
  });
});
