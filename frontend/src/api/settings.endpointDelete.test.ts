/**
 * PW3B-D2 (train W-ENH014b): deleting a saved judge endpoint from the Settings page's Endpoints tab. Its key is
 * `endpoint:<url>`; the page sends it as ONE percent-encoded path segment, and the backend's `DELETE /settings/{key:path}`
 * (tests/unit/test_pw3b_routes.py::test_a_saved_endpoint_can_be_deleted[ui-encoded]) deletes exactly that row.
 *
 * Control (record `0xcc/reviews/train_w-enh014b_2026-11-30.md`): `encodeURIComponent` dropped from `deleteSetting` →
 * this test red.
 */
import { describe, it, expect, vi, beforeEach } from 'vitest';

const fetchAPI = vi.fn();
vi.mock('./client', async (importOriginal) => {
  const actual = await importOriginal<typeof import('./client')>();
  return { ...actual, fetchAPI: (...a: unknown[]) => fetchAPI(...a) };
});

import { deleteSetting } from './settings';

beforeEach(() => {
  fetchAPI.mockReset();
  fetchAPI.mockResolvedValue(undefined);
});

describe('deleteSetting', () => {
  it('sends a saved endpoint key as ONE encoded segment, once, with DELETE', async () => {
    await deleteSetting('endpoint:http://judge.lan:8000/v1?x=1');
    expect(fetchAPI).toHaveBeenCalledTimes(1);
    expect(fetchAPI).toHaveBeenCalledWith('/settings/endpoint%3Ahttp%3A%2F%2Fjudge.lan%3A8000%2Fv1%3Fx%3D1', {
      method: 'DELETE',
    });
  });
});
