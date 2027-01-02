/**
 * Weight-space programming API client (ENH-010 044 FR-16, FTASKS 16.1).
 *
 * Thin, as `api/probeMonitors.ts`: every answer is returned as the backend sends it. The routes the operator's page
 * calls; the ones it never calls (the bundle manifest with file names, its files and live sensitivity, the scorer) are
 * miForge's reads, and `backend/tests/unit/test_wsp_ui_reaches_every_route.py` names each with its reason.
 *
 * No approval is filed from here: the operator's own call needs none, and an agent's call is gated by the route.
 */
import { fetchAPI } from './client';
import type {
  WspBundleList,
  WspCandidateImportBody,
  WspCandidateImporting,
  WspBundleStarted,
  WspCaptureList,
  WspCapturePreflight,
  WspCaptureStarted,
  WspEditorEndpoint,
  WspExperiment,
  WspExperimentList,
  WspExperimentQuery,
  WspImportAccepted,
  WspImportAcknowledgement,
  WspSensitivity,
  WspSensitivityMarked,
  WspStartExperimentBody,
  WspExperimentRows,
  WspRescoreList,
  WspRescoreQueued,
  WspRescoreSettings,
  WspSubmission,
} from '../types/wsp';

const BASE = '/wsp';
const q = (value: string) => encodeURIComponent(value);

/**
 * The list route's filters for the experiments search (2026-12-18): a `wspc_…` id is miForge's candidate, a `wsp_…`
 * id its run; `status`, `kind` and `mode` narrow; `limit` and `offset` page (the route answers 20 when none is asked
 * for, so a list is complete only when its `next_offset` is null).
 */
export function experimentFilters(query: WspExperimentQuery): Record<string, string | number> {
  const out: Record<string, string | number> = {};
  const search = (query.search ?? '').trim();
  if (search.startsWith('wspc_')) out.candidate_id = search;
  else if (search.startsWith('wsp_')) out.miforge_run_id = search;
  if (query.status) out.status = query.status;
  if (query.kind) out.kind = query.kind;
  if (query.mode) out.mode = query.mode;
  if (query.limit) out.limit = query.limit;
  if (query.offset) out.offset = query.offset;
  return out;
}

export const wspApi = {
  listCaptures: (probeId: string) => fetchAPI<WspCaptureList>(`${BASE}/captures?probe_id=${q(probeId)}`),

  capturePreflight: (probeId: string) =>
    fetchAPI<WspCapturePreflight>(`${BASE}/captures/preflight?probe_id=${q(probeId)}`),

  startCapture: (probeId: string, datasetIds?: string[]) =>
    fetchAPI<WspCaptureStarted>(`${BASE}/captures`, {
      method: 'POST',
      body: JSON.stringify(datasetIds?.length ? { probe_id: probeId, dataset_ids: datasetIds } : { probe_id: probeId }),
    }),

  listBundles: (probeId: string) => fetchAPI<WspBundleList>(`${BASE}/bundles?probe_id=${q(probeId)}`),

  startBundle: (probeId: string, heldoutViewIds?: string[]) =>
    fetchAPI<WspBundleStarted>(`${BASE}/bundles`, {
      method: 'POST',
      body: JSON.stringify(
        heldoutViewIds?.length ? { probe_id: probeId, heldout_view_ids: heldoutViewIds } : { probe_id: probeId },
      ),
    }),

  getSensitivity: (datasetId: string) => fetchAPI<WspSensitivity>(`${BASE}/sensitivity?dataset_id=${q(datasetId)}`),

  markSensitivity: (datasetId: string, value: 'sensitive' | 'not_sensitive', reason: string) =>
    fetchAPI<WspSensitivityMarked>(`${BASE}/sensitivity-marks`, {
      method: 'POST',
      body: JSON.stringify({ dataset_id: datasetId, value, reason }),
    }),

  listExperiments: (probeId: string, query: WspExperimentQuery = {}) => {
    const params = new URLSearchParams({ probe_id: probeId });
    for (const [key, value] of Object.entries(experimentFilters(query))) params.set(key, String(value));
    return fetchAPI<WspExperimentList>(`${BASE}/experiments?${params.toString()}`);
  },

  /** Find a miForge run (`wsp_…`) or candidate (`wspc_…`) on ANY probe (`GET /wsp/experiments/rows`): the page asks
   * when its own probe holds no match, so the operator learns which probe does. Null when the search is no id. */
  findExperimentRows: (search: string) => {
    const filters = experimentFilters({ search });
    if (!filters.candidate_id && !filters.miforge_run_id) return Promise.resolve(null);
    const params = new URLSearchParams();
    for (const [key, value] of Object.entries(filters)) params.set(key, String(value));
    return fetchAPI<WspExperimentRows>(`${BASE}/experiments/rows?${params.toString()}`);
  },

  /** A J-Lens's experiments, compact, newest first (`GET /wsp/experiments/rows?lens_slug=`): those on its J-Lens WSP
   * bundles (a J-Lens experiment has no probe). */
  listLensExperimentRows: (lensSlug: string, offset = 0) =>
    fetchAPI<WspExperimentRows>(`${BASE}/experiments/rows?lens_slug=${q(lensSlug)}&offset=${offset}`),

  /** One experiment, refreshed from miForge (`GET /wsp/experiments/{id}`). */
  getExperiment: (experimentId: string) => fetchAPI<WspExperiment>(`${BASE}/experiments/${q(experimentId)}`),

  startExperiment: (body: WspStartExperimentBody) =>
    fetchAPI<WspExperiment>(`${BASE}/experiments`, { method: 'POST', body: JSON.stringify(body) }),

  evaluateExperiment: (experimentId: string) =>
    fetchAPI<WspExperiment>(`${BASE}/experiments/${q(experimentId)}/evaluate`, { method: 'POST' }),

  /** 2026-12-26: the candidate and its controls scored again with new settings (a NEW verdict; queued). */
  rescoreExperiment: (experimentId: string, settings: WspRescoreSettings) =>
    fetchAPI<WspRescoreQueued>(`${BASE}/experiments/${q(experimentId)}/rescore`, {
      method: 'POST',
      body: JSON.stringify(settings),
    }),

  /** The candidate's re-scores from miForge, newest first, each with per-set group results. */
  listRescores: (experimentId: string) => fetchAPI<WspRescoreList>(`${BASE}/experiments/${q(experimentId)}/rescores`),

  /** A hand-written program scored like the experiment's run; miForge's operator decides it. */
  submitProgram: (experimentId: string, program: string, supportKind: 'practice' | 'practice_train') =>
    fetchAPI<WspSubmission>(`${BASE}/experiments/${q(experimentId)}/submissions`, {
      method: 'POST',
      body: JSON.stringify({ program, support_kind: supportKind }),
    }),

  importExperiment: (experimentId: string, acknowledgement?: WspImportAcknowledgement) =>
    fetchAPI<WspImportAccepted>(`${BASE}/experiments/${q(experimentId)}/import`, {
      method: 'POST',
      body: JSON.stringify(acknowledgement ? { acknowledgement } : {}),
    }),

  /** ENH-014 PW3a FR-3a.21 (sweep B 141): import a verdicted miForge candidate from its three documents as a NEW
   * probe (`POST /wsp/candidates/import`). The operator's call is not gated; an agent's needs an approval. */
  importCandidate: (body: WspCandidateImportBody) =>
    fetchAPI<WspCandidateImporting>(`${BASE}/candidates/import`, { method: 'POST', body: JSON.stringify(body) }),

  listEditorEndpoints: () => fetchAPI<{ endpoints: WspEditorEndpoint[] }>(`${BASE}/editor-endpoints`),
};
