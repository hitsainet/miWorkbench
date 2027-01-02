/**
 * The page reaches `GET /wsp/experiments/rows` (2026-12-18): a run or candidate id this probe does not hold is looked
 * up on every probe, and the rows held by OTHER probes are kept for the page.
 * Controls: delete the `findExperimentRows` call in `load` → red; drop the other-probe filter → red.
 */
import { afterEach, describe, expect, it, vi } from 'vitest';

const client = vi.hoisted(() => ({ fetchAPI: vi.fn() }));
vi.mock('../../api/client', () => client);

import { wspApi } from '../../api/wsp';
import { useWspStore } from '../wspStore';

afterEach(() => {
  client.fetchAPI.mockReset();
  useWspStore.setState({ probeId: null, experimentQuery: {}, experimentsElsewhere: [] });
});

const answer = (url: string) => {
  if (url.startsWith('/wsp/experiments/rows')) {
    return Promise.resolve({
      rows: [
        { id: 'wx_1', probe_id: 'pm_other', miforge_run_id: 'wsp_85e19f679756', candidate_id: null, kind: 'repair', mode: 'session', status: 'verdicted', verdict: 'improved' },
        { id: 'wx_2', probe_id: 'pm_1', miforge_run_id: 'wsp_85e19f679756', candidate_id: null, kind: 'repair', mode: 'session', status: 'open', verdict: null },
      ],
      total: 2,
      next_offset: null,
    });
  }
  if (url.startsWith('/wsp/experiments')) return Promise.resolve({ experiments: [], miforge: { reachable: true }, total: 0 });
  if (url.startsWith('/wsp/captures')) return Promise.resolve({ captures: [] });
  return Promise.resolve({ bundles: [] });
};

describe('the experiments search across probes', () => {
  it('asks the compact rows route once and keeps the other probes rows', async () => {
    client.fetchAPI.mockImplementation(answer);
    await useWspStore.getState().setExperimentQuery('pm_1', { search: 'wsp_85e19f679756' });
    const rowsCalls = client.fetchAPI.mock.calls.filter(([url]) => String(url).startsWith('/wsp/experiments/rows'));
    expect(rowsCalls).toEqual([['/wsp/experiments/rows?miforge_run_id=wsp_85e19f679756']]);
    expect(useWspStore.getState().experimentsElsewhere.map((r) => r.id)).toEqual(['wx_1']);
  });

  it('does not ask without an id', async () => {
    client.fetchAPI.mockImplementation(answer);
    await useWspStore.getState().setExperimentQuery('pm_1', { status: 'verdicted' });
    expect(client.fetchAPI.mock.calls.some(([url]) => String(url).startsWith('/wsp/experiments/rows'))).toBe(false);
    expect(await wspApi.findExperimentRows('not an id')).toBeNull();
  });
});
