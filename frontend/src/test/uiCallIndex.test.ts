/**
 * The UI call index (ENH-014 PW0 FR-6, FR-7; Q-A1 (a), Q-A3 (a)).
 *
 * `parity/ui-call-index.json` lists every HTTP call the MOUNTED UI makes. The backend parity guard
 * (`backend/tests/unit/test_ui_mcp_parity.py`) reads the committed file and needs no Node. This test is what keeps it
 * current: it regenerates the index from source and requires the committed bytes (FR-7). Regenerate with
 * `node scripts/parity/ui-call-index.mjs` from `frontend/`.
 *
 * The fixtures under `scripts/parity/fixtures/` hold one case per call style this app uses: the `fetchAPI` wrapper
 * through an api table and a path builder, a store action reached through a destructured hook, a finite-union path
 * part, `axios.post` with a body, a direct `fetch`, a `lazy()` default export, a dead component, an api member and a
 * store action nothing calls, and a free-string URL (unresolved).
 */
import { readFileSync } from 'node:fs';
import path from 'node:path';
import { describe, expect, it } from 'vitest';
import { buildIndex, INDEX_PATH, serialise, FRONTEND_ROOT } from '../../scripts/parity/ui-call-index.mjs';

const FIXTURES = path.join(FRONTEND_ROOT, 'scripts', 'parity', 'fixtures');
const BASIC = ['main.tsx', 'App.tsx', 'api/client.ts', 'api/things.ts', 'stores/thingStore.ts',
  'components/Mounted.tsx', 'components/LazyPanel.tsx', 'components/Dead.tsx'].map((f) => `src/${f}`);

describe('the UI call index', () => {
  it('is the generator output, byte for byte (FR-7)', () => {
    const committed = readFileSync(INDEX_PATH, 'utf8');
    const fresh = serialise(buildIndex());
    expect(fresh === committed, 'parity/ui-call-index.json is stale: run node scripts/parity/ui-call-index.mjs').toBe(true);
  }, 180_000);

  describe('on the call-style fixtures', () => {
    const index = buildIndex({ root: path.join(FIXTURES, 'basic'), files: BASIC });
    const mounted = index.entries.map((e) => `${e.method} ${e.path}`);
    const unmounted = index.unmounted.map((e) => `${e.method} ${e.path}`);

    it('reads the wrapper, a path builder, a store action, axios, fetch and a lazy panel', () => {
      expect(mounted.sort()).toEqual([
        'DELETE /api/v1/widgets/{}',
        'PATCH /api/v1/things/{}',
        'POST /api/v1/things/{}/archive',
        'POST /api/v1/widgets/{}/save',
        'PUT /api/v1/lazy/run',
      ]);
      expect(index.entries.find((e) => e.method === 'PATCH')?.body_keys).toEqual(['name']);
      expect(index.entries.find((e) => e.path.endsWith('/save'))?.body_keys).toEqual(['colour']);
      expect(index.unresolved).toEqual([]);
    });

    it('does not count a dead component, an uncalled api member or an uncalled store action', () => {
      expect(unmounted.sort()).toEqual([
        'DELETE /api/v1/things/{}',
        'POST /api/v1/dead/preview',
        'POST /api/v1/things/{}/disable',
        'POST /api/v1/things/{}/enable',
      ]);
    });

    it('expands a finite union of path literals', () => {
      expect(unmounted.filter((m) => m.includes('able')).length).toBe(2);
    });

    it('gives the chain from the entry module to the call site', () => {
      const archive = index.entries.find((e) => e.path.endsWith('/archive'));
      expect(archive?.chain).toEqual(['src/main.tsx', 'src/App.tsx#App', 'src/api/things.ts#thingsApi.archive']);
    });
  });

  it('reports a free-string URL as unresolved, never as a call (fail closed)', () => {
    const index = buildIndex({ root: path.join(FIXTURES, 'unresolved'), files: ['src/main.tsx'], wrappers: {} });
    expect(index.entries).toEqual([]);
    expect(index.unresolved.map((u) => u.reason)).toEqual(['the base of the URL is not a literal']);
  });
});
