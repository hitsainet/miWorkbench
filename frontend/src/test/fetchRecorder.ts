/**
 * A `fetch` stand-in for the ENH-014 PW3a component tests (FR-3.0.6): every request the real store and API client
 * make is recorded as `{method, path, body}`, and each is answered by the first route whose method and path match.
 * A request no route answers is recorded and answered 599, so a test that reached the wrong route cannot pass by
 * luck. Tests assert the method, path and JSON body of exactly ONE request to the route under test.
 */
import { vi } from 'vitest';

export interface RecordedRequest {
  method: string;
  /** The path after `/api/v1`, without the query string. */
  path: string;
  /** The query string, without `?` ('' when none). */
  query: string;
  /** The parsed JSON body, or `undefined` when none was sent. */
  body: unknown;
}

export interface FakeRoute {
  method: string;
  /** A path after `/api/v1`, matched exactly, or a RegExp tested against it. */
  path: string | RegExp;
  status?: number;
  body?: unknown;
}

export function installFetchRecorder(routes: FakeRoute[]) {
  const calls: RecordedRequest[] = [];
  const unmatched: RecordedRequest[] = [];
  const fetchMock = vi.fn(async (input: RequestInfo | URL, init: RequestInit = {}) => {
    const url = new URL(String(input), 'http://localhost');
    const path = url.pathname.replace(/^\/api\/v1/, '');
    const method = (init.method || 'GET').toUpperCase();
    let body: unknown = undefined;
    if (typeof init.body === 'string' && init.body !== '') {
      try {
        body = JSON.parse(init.body);
      } catch {
        body = init.body;
      }
    }
    const recorded = { method, path, query: url.search.replace(/^\?/, ''), body };
    calls.push(recorded);
    const route = routes.find(
      (r) => r.method === method && (typeof r.path === 'string' ? r.path === path : r.path.test(path)),
    );
    if (!route) {
      unmatched.push(recorded);
      return new Response(JSON.stringify({ detail: `unmatched ${method} ${path}` }), { status: 599 });
    }
    const status = route.status ?? 200;
    if (status === 204) return new Response(null, { status });
    return new Response(JSON.stringify(route.body ?? {}), {
      status,
      headers: { 'Content-Type': 'application/json' },
    });
  });
  globalThis.fetch = fetchMock as never;
  return {
    calls,
    unmatched,
    fetchMock,
    /** The requests to one method and path (exact string or RegExp). */
    to(method: string, path: string | RegExp) {
      return calls.filter(
        (c) => c.method === method && (typeof path === 'string' ? c.path === path : path.test(c.path)),
      );
    },
  };
}
