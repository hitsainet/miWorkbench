/**
 * A recording `fetch` for the ENH-014 PW3 component tests (FR-3.0.6: one request, its method, path and body).
 *
 * Every request is answered by `answer(method, path)` (JSON, 200 unless it says otherwise) and recorded; `writes()`
 * is every non-GET request, so a test asserts that exactly ONE write was sent and what it carried.
 */
import { vi } from 'vitest';

export interface Recorded {
  method: string;
  path: string;
  body: unknown;
}

export function recordFetch(answer: (method: string, path: string) => { status?: number; body: unknown }) {
  const calls: Recorded[] = [];
  const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = new URL(typeof input === 'string' ? input : input.toString(), 'http://localhost');
    const method = (init?.method ?? 'GET').toUpperCase();
    const raw = init?.body;
    calls.push({ method, path: url.pathname + url.search, body: typeof raw === 'string' ? JSON.parse(raw) : raw ?? null });
    const { status = 200, body } = answer(method, url.pathname);
    return new Response(status === 204 ? null : JSON.stringify(body), {
      status,
      headers: { 'Content-Type': 'application/json' },
    });
  });
  globalThis.fetch = fetchMock as unknown as typeof fetch;
  return {
    calls,
    writes: () => calls.filter((c) => c.method !== 'GET'),
  };
}
