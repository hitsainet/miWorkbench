/** 055: the proposer's lens selector reaches the route's query string (`artifact_id`), and is absent when not given. */
import { describe, it, expect, vi, beforeEach } from 'vitest';

vi.mock('./client', async () => {
  const actual = await vi.importActual<typeof import('./client')>('./client');
  return { ...actual, fetchAPI: vi.fn() };
});

import { fetchAPI } from './client';
import { jlensApi } from './jlens';

const mocked = vi.mocked(fetchAPI);

describe('jlensApi.proposeSteeringConcepts', () => {
  beforeEach(() => {
    mocked.mockReset();
    mocked.mockResolvedValue({ sae_id: 's1', layer: null, items: [] });
  });

  it('sends the lens id as artifact_id, once', async () => {
    await jlensApi.proposeSteeringConcepts('s1', 'gemma-2-2b@merge-20261217');
    expect(mocked).toHaveBeenCalledTimes(1);
    const url = String(mocked.mock.calls[0][0]);
    expect(url.startsWith('/jlens/steering-comparisons/proposals?')).toBe(true);
    const params = new URLSearchParams(url.split('?')[1]);
    expect(params.get('sae_id')).toBe('s1');
    expect(params.get('artifact_id')).toBe('gemma-2-2b@merge-20261217');
  });

  it('055 ranking: sends min_score when given, omits it otherwise', async () => {
    await jlensApi.proposeSteeringConcepts('s1', undefined, 0.35);
    await jlensApi.proposeSteeringConcepts('s1');
    expect(mocked).toHaveBeenCalledTimes(2);
    const first = new URLSearchParams(String(mocked.mock.calls[0][0]).split('?')[1]);
    expect(first.get('min_score')).toBe('0.35');
    const second = new URLSearchParams(String(mocked.mock.calls[1][0]).split('?')[1]);
    expect(second.has('min_score')).toBe(false);
  });

  it('omits artifact_id without a lens', async () => {
    await jlensApi.proposeSteeringConcepts('s1');
    const params = new URLSearchParams(String(mocked.mock.calls[0][0]).split('?')[1]);
    expect(params.has('artifact_id')).toBe(false);
  });
});
