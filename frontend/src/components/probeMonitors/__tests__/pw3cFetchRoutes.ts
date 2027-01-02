/**
 * ENH-014 PW3c test seam: `globalThis.fetch` spied, so the real `api/*.ts` functions run and every request is
 * recorded as the server would see it (method, path under `/api/v1`, parsed JSON body). Reads are answered from the
 * routes given; anything unrouted answers 404 with a structured refusal, so a request nobody expected is visible
 * in `calls` instead of silently succeeding.
 */
import { vi } from 'vitest';

export interface Call {
  method: string;
  path: string;
  body: unknown;
}

type Answer = unknown | ((call: Call) => unknown);
export type Route = [method: string, path: string | RegExp, answer: Answer, status?: number];

export function routeFetch(routes: Route[]) {
  const calls: Call[] = [];
  const spy = vi.spyOn(globalThis, 'fetch').mockImplementation(async (input, init) => {
    const url = typeof input === 'string' ? input : input instanceof URL ? input.href : input.url;
    const at = url.indexOf('/api/v1');
    const path = at >= 0 ? url.slice(at + '/api/v1'.length) : url;
    const method = (init?.method ?? 'GET').toUpperCase();
    const body = init?.body == null ? undefined : JSON.parse(String(init.body));
    const call = { method, path, body };
    calls.push(call);
    for (const [m, p, answer, status] of routes) {
      if (m !== method || !(typeof p === 'string' ? p === path : p.test(path))) continue;
      const value = typeof answer === 'function' ? (answer as (c: Call) => unknown)(call) : answer;
      return new Response(JSON.stringify(value), { status: status ?? 200, headers: { 'Content-Type': 'application/json' } });
    }
    return new Response(JSON.stringify({ detail: { code: 'not_routed', message: `${method} ${path}`, next: [] } }), {
      status: 404,
      headers: { 'Content-Type': 'application/json' },
    });
  });
  return {
    calls,
    spy,
    /** Every request that is not a read. */
    writes: () => calls.filter((c) => c.method !== 'GET'),
    /** The requests to one method and path. */
    to: (method: string, path: string) => calls.filter((c) => c.method === method && c.path === path),
  };
}
