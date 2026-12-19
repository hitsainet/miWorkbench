/**
 * Train 3 fix A (2026-12-13): `POST /jlens/documents/validate` reads the four v1 kinds its answer contract lists and
 * refuses `mistudio.jlens-artifact/v2` with `jlens_document_wrong_route`. The UI's validator (the twin of
 * `validate_jlens_document`) sends a v2 document to `POST /jlens/documents/validate-v2` and every other kind to the v1
 * route. Pinned here by path, body and call count.
 */

import { describe, it, expect, vi, beforeEach } from 'vitest';

vi.mock('./client', async () => {
  const actual = await vi.importActual<typeof import('./client')>('./client');
  return { ...actual, fetchAPI: vi.fn() };
});

import { fetchAPI } from './client';
import { jlensApi } from './jlens';

const mocked = vi.mocked(fetchAPI);

describe('jlensApi.validateDocument', () => {
  beforeEach(() => {
    mocked.mockReset();
    mocked.mockResolvedValue({ kind: 'k', document: {} });
  });

  it('sends a v2 artifact document to the v2 route', async () => {
    const doc = { kind: 'mistudio.jlens-artifact/v2', slug: 'llama@neuronpedia' };
    await jlensApi.validateDocument(doc);
    expect(mocked).toHaveBeenCalledTimes(1);
    expect(mocked).toHaveBeenCalledWith('/jlens/documents/validate-v2', {
      method: 'POST',
      body: JSON.stringify(doc),
    });
  });

  it('sends every other kind, unknown ones included, to the v1 route', async () => {
    for (const kind of ['mistudio.jlens-artifact/v1', 'mistudio.jspace-watchlist/v1', 'nonsense']) {
      await jlensApi.validateDocument({ kind });
    }
    expect(mocked.mock.calls.map((c) => c[0])).toEqual([
      '/jlens/documents/validate',
      '/jlens/documents/validate',
      '/jlens/documents/validate',
    ]);
  });
});
