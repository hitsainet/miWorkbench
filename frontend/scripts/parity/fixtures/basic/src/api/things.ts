import { fetchAPI } from './client';

const BASE = '/things';
const one = (id: string) => `${BASE}/${encodeURIComponent(id)}`;

export const thingsApi = {
  archive: (id: string) => fetchAPI<void>(`${one(id)}/archive`, { method: 'POST' }),
  /** Defined, never called: NOT mounted. */
  purge: (id: string) => fetchAPI<void>(one(id), { method: 'DELETE' }),
  toggle: (id: string, mode: 'enable' | 'disable') => fetchAPI<void>(`${one(id)}/${mode}`, { method: 'POST' }),
  rename: (id: string, name: string) =>
    fetchAPI<void>(one(id), { method: 'PATCH', body: JSON.stringify({ name }) }),
};
