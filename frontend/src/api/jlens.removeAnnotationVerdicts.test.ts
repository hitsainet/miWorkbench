/**
 * Debt B item 1 (2026-12-15): the UI removes an imported judge verdict through `DELETE /jlens/annotations/verdicts`
 * (MCP twin: remove_jlens_annotation_verdicts), with the feature's key as query values; an omitted key is not sent.
 * Control: the `method: 'DELETE'` dropped -> red (restored from saved bytes).
 */
import { describe, it, expect, vi, beforeEach } from 'vitest';

vi.mock('./client', async () => {
  const actual = await vi.importActual<typeof import('./client')>('./client');
  return { ...actual, fetchAPI: vi.fn() };
});

import { fetchAPI } from './client';
import { jlensApi } from './jlens';

const mocked = vi.mocked(fetchAPI);

describe('jlensApi.removeAnnotationVerdicts', () => {
  beforeEach(() => {
    mocked.mockReset();
    mocked.mockResolvedValue({ removed: 1 });
  });

  it('sends one DELETE with the feature key as query values', async () => {
    await jlensApi.removeAnnotationVerdicts({ sae_id: 's 1', dataset_version: 'dv1', feature_index: 0,
      surface: 'decoder', lens_type: 'JACOBIAN_LENS' });
    expect(mocked).toHaveBeenCalledTimes(1);
    expect(mocked).toHaveBeenCalledWith(
      '/jlens/annotations/verdicts?sae_id=s+1&dataset_version=dv1&feature_index=0&surface=decoder&lens_type=JACOBIAN_LENS',
      { method: 'DELETE' });
  });

  it('sends only the keys it is given (a whole version)', async () => {
    await jlensApi.removeAnnotationVerdicts({ sae_id: 's', dataset_version: 'dv1' });
    expect(mocked).toHaveBeenCalledWith('/jlens/annotations/verdicts?sae_id=s&dataset_version=dv1', { method: 'DELETE' });
  });
});
