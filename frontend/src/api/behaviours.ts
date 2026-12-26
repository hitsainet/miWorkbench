/**
 * Behaviour catalogue API client (Feature 037, FR-13). Thin: every response is the server's shape.
 */
import { fetchAPI } from './client';
import type {
  Behaviour,
  BehaviourChecklist,
  BehaviourDefinition,
  BehaviourDefinitionBody,
  BehaviourDetail,
  BehaviourHistoryEntry,
  BehaviourList,
  BehaviourStatus,
  BehaviourVersionChange,
  BehaviourWriteResult,
  ProbeRole,
} from '../types/behaviour';

/** `POST /behaviours/{key}/views/{dataset_id}` (`BehaviourViewLink`): both fields optional. */
export interface BehaviourViewLinkBody {
  use?: 'train' | 'eval' | 'calibration' | 'blend_fit';
  reason?: string;
}

/** `POST /behaviours/{key}/behaviour-verdict/export` (`BehaviourVerdictExport`). */
export interface BehaviourVerdictExportBody {
  model: string;
  report_id: string;
  candidate: string;
  windows?: string[];
  acknowledge_over_budget?: string;
}

/** Its answer: the document, the sha256 of its canonical bytes, and their length. */
export interface BehaviourVerdictExportAnswer {
  definition: Record<string, unknown>;
  definition_sha256: string;
  bytes: number;
}

const BASE = '/probe-monitors/behaviours';
const k = (key: string) => `${BASE}/${encodeURIComponent(key)}`;

export const behavioursApi = {
  /** One page of the catalogue (Feature 040 FR-6). Pass the previous page's `next_cursor` for the next. */
  list: (includeArchived = false, page: { cursor?: string | null; limit?: number; q?: string; status?: BehaviourStatus } = {}) => {
    const params = new URLSearchParams({ include_uncatalogued: 'true' });
    if (includeArchived) params.set('include_archived', 'true');
    if (page.limit) params.set('limit', String(page.limit));
    if (page.cursor) params.set('cursor', page.cursor);
    if (page.q) params.set('q', page.q);
    if (page.status) params.set('status', page.status);
    return fetchAPI<BehaviourList>(`${BASE}?${params.toString()}`);
  },
  get: (key: string) => fetchAPI<BehaviourDetail>(k(key)),
  create: (body: BehaviourDefinitionBody & { key: string }) =>
    fetchAPI<BehaviourWriteResult>(BASE, { method: 'POST', body: JSON.stringify(body) }),
  versions: (key: string) => fetchAPI<{ key: string; versions: BehaviourDefinition[] }>(`${k(key)}/versions`),
  /** A full replacement (037), or a change against `base_version` (040 FR-3). */
  newVersion: (key: string, body: BehaviourDefinitionBody | BehaviourVersionChange) =>
    fetchAPI<BehaviourWriteResult>(`${k(key)}/versions`, { method: 'POST', body: JSON.stringify(body) }),
  setRole: (key: string, probeId: string, role: ProbeRole) =>
    fetchAPI<BehaviourDetail>(`${k(key)}/probes/${encodeURIComponent(probeId)}/role`, {
      method: 'PUT',
      body: JSON.stringify({ role }),
    }),
  unlinkView: (key: string, datasetId: string) =>
    fetchAPI<BehaviourDetail>(`${k(key)}/views/${encodeURIComponent(datasetId)}`, { method: 'DELETE' }),
  /** ENH-014 PW3c (B 28): link a registered view to the behaviour; `use` omitted = the view's own role. */
  linkView: (key: string, datasetId: string, body: BehaviourViewLinkBody) =>
    fetchAPI<BehaviourDetail>(
      `/probe-monitors/behaviours/${encodeURIComponent(key)}/views/${encodeURIComponent(datasetId)}`,
      { method: 'POST', body: JSON.stringify(body) },
    ),
  /** ENH-014 PW3c (B 19): the `mistudio.behaviour-verdict/v1` document of one candidate of a done blend report. */
  exportVerdict: (key: string, body: BehaviourVerdictExportBody) =>
    fetchAPI<BehaviourVerdictExportAnswer>(
      `/probe-monitors/behaviours/${encodeURIComponent(key)}/behaviour-verdict/export`,
      { method: 'POST', body: JSON.stringify(body) },
    ),
  confirmPositive: (datasetId: string, key: string) =>
    fetchAPI<unknown>(`/probe-monitors/datasets/${encodeURIComponent(datasetId)}/confirm-positive`, {
      method: 'POST',
      body: JSON.stringify({ key }),
    }),
  archive: (key: string) => fetchAPI<Behaviour>(`${k(key)}/archive`, { method: 'POST', body: JSON.stringify({}) }),
  unarchive: (key: string) => fetchAPI<Behaviour>(`${k(key)}/unarchive`, { method: 'POST' }),
  remove: (key: string) => fetchAPI<void>(k(key), { method: 'DELETE' }),
  checklist: (key: string) => fetchAPI<BehaviourChecklist>(`${k(key)}/checklist`),
  history: (key: string) =>
    fetchAPI<{ key: string; total: number; entries: BehaviourHistoryEntry[] }>(`${k(key)}/history?limit=50`),
};
