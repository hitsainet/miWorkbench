/**
 * A `globalThis.fetch` spy that answers by method and path (ENH-014 PW3c UI tests).
 *
 * The REAL `api/*.ts` function runs, so a test reads back the request exactly as it
 * left the browser: method, path and JSON body. An unrouted request answers 500 with
 * its own method and path, so a call the test did not expect shows up as a refusal on
 * screen and in `requests()`, never as a silent success.
 */

import { vi } from 'vitest';

export interface FetchRoute {
  method: string;
  /** The path after `/api/v1`, e.g. `/jlens/probe`, or a pattern over it. */
  path: string | RegExp;
  status?: number;
  body: unknown;
}

export interface SeenRequest {
  method: string;
  /** The path after `/api/v1`, query string included. */
  path: string;
  /** The parsed JSON body, or undefined when none was sent. */
  body: unknown;
}

export function routeFetch(routes: FetchRoute[]) {
  const seen: SeenRequest[] = [];
  const spy = vi.spyOn(globalThis, 'fetch').mockImplementation(async (input, init) => {
    const url = typeof input === 'string' ? input : input instanceof URL ? input.href : input.url;
    const parsed = new URL(url, 'http://localhost');
    const path = parsed.pathname.replace(/^\/api\/v1/, '') + parsed.search;
    const method = (init?.method ?? 'GET').toUpperCase();
    const raw = init?.body;
    seen.push({ method, path, body: typeof raw === 'string' ? JSON.parse(raw) : undefined });
    const hit = routes.find(
      (r) =>
        r.method === method &&
        (typeof r.path === 'string' ? r.path === parsed.pathname.replace(/^\/api\/v1/, '') : r.path.test(path))
    );
    if (!hit) {
      return new Response(JSON.stringify({ detail: `unrouted ${method} ${path}` }), {
        status: 500,
        headers: { 'Content-Type': 'application/json' },
      });
    }
    return new Response(JSON.stringify(hit.body), {
      status: hit.status ?? 200,
      headers: { 'Content-Type': 'application/json' },
    });
  });
  return {
    spy,
    /** Every request seen, in order. */
    requests: () => [...seen],
    /** The requests that are not GETs: the actions. */
    writes: () => seen.filter((r) => r.method !== 'GET'),
    /** The requests to one method and path (query string ignored). */
    to: (method: string, path: string) =>
      seen.filter((r) => r.method === method && r.path.split('?')[0] === path),
  };
}
