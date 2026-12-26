/**
 * The experiments search's query (2026-12-18): a `wspc_…` id is miForge's candidate, a `wsp_…` id its run.
 * Controls: swap the two prefixes' branches → red; drop the probe_id or a filter from the URL → red.
 */
import { afterEach, describe, expect, it, vi } from 'vitest';

const client = vi.hoisted(() => ({ fetchAPI: vi.fn() }));
vi.mock('../client', () => client);

import { experimentFilters, wspApi } from '../wsp';

afterEach(() => client.fetchAPI.mockReset());

describe('experimentFilters', () => {
  it('maps a run id, a candidate id, a status and a page size', () => {
    expect(experimentFilters({ search: 'wsp_85e19f679756' })).toEqual({ miforge_run_id: 'wsp_85e19f679756' });
    expect(experimentFilters({ search: ' wspc_23526f109704 ' })).toEqual({ candidate_id: 'wspc_23526f109704' });
    expect(experimentFilters({ status: 'verdicted', limit: 40 })).toEqual({ status: 'verdicted', limit: 40 });
    expect(experimentFilters({ kind: 'construct', mode: 'program', offset: 220 })).toEqual({ kind: 'construct', mode: 'program', offset: 220 });
    expect(experimentFilters({ search: 'something else' })).toEqual({});
  });

  it('listExperiments sends the probe and the filters in one request', async () => {
    client.fetchAPI.mockResolvedValue({});
    await wspApi.listExperiments('pm_1', { search: 'wsp_85e19f679756', status: 'verdicted', limit: 40 });
    expect(client.fetchAPI).toHaveBeenCalledTimes(1);
    expect(client.fetchAPI).toHaveBeenCalledWith(
      '/wsp/experiments?probe_id=pm_1&miforge_run_id=wsp_85e19f679756&status=verdicted&limit=40',
    );
  });
});
