/**
 * Weight-space experiments store (ENH-010 044 FR-16, FTASKS 16.1): the open probe's held-out captures, bundles and
 * experiments, the data sensitivity the operator marks, and miForge's editor endpoints for the start form.
 *
 * No optimistic updates: every value is the server's, re-read after each write. A refusal is kept as data (code,
 * message, `next`) so the section can say what to do. Progress while a job runs is NOT here: it is the job's own
 * task-queue row (`GET /task-queue/active`, the panel's `useProbeGpuJobs`), the same reading the Monitor shows.
 */
import { create } from 'zustand';

import { wspApi } from '../api/wsp';
import type {
  WspCandidateImportBody,
  WspCandidateImporting,
  WspBundle,
  WspCapture,
  WspCapturePreflight,
  WspEditorEndpoint,
  WspExperiment,
  WspExperimentQuery,
  WspExperimentRow,
  WspImportAccepted,
  WspImportAcknowledgement,
  WspMiforgeState,
  WspSensitivity,
  WspStartExperimentBody,
} from '../types/wsp';
import { refusalOf, type Refusal } from './behaviourDetectorsStore';

interface WspState {
  probeId: string | null;
  captures: WspCapture[];
  preflight: WspCapturePreflight | null;
  /** Why the capture preflight could not answer (e.g. the probe's precision no longer matches its model). */
  preflightRefusal: Refusal | null;
  bundles: WspBundle[];
  experiments: WspExperiment[];
  miforge: WspMiforgeState | null;
  /** The experiments search and page size; `experimentsTotal` counts every match. */
  experimentQuery: WspExperimentQuery;
  experimentsTotal: number | null;
  /** When the search names a run or candidate id this probe does not hold: the experiments that hold it elsewhere. */
  experimentsElsewhere: WspExperimentRow[];
  sensitivity: Record<string, WspSensitivity>;
  endpoints: WspEditorEndpoint[] | null;
  endpointsRefusal: Refusal | null;
  loading: boolean;
  busy: boolean;
  refusal: Refusal | null;

  load: (probeId: string) => Promise<void>;
  /** Change the experiments search (merged) and reload the probe's experiments. */
  setExperimentQuery: (probeId: string, query: WspExperimentQuery) => Promise<void>;
  loadPreflight: (probeId: string) => Promise<void>;
  requestCapture: (probeId: string, datasetIds?: string[]) => Promise<boolean>;
  buildBundle: (probeId: string, heldoutViewIds?: string[]) => Promise<boolean>;
  loadSensitivity: (datasetId: string) => Promise<void>;
  markSensitivity: (datasetId: string, value: 'sensitive' | 'not_sensitive', reason: string) => Promise<boolean>;
  loadEndpoints: () => Promise<void>;
  startExperiment: (body: WspStartExperimentBody) => Promise<WspExperiment | null>;
  evaluateExperiment: (probeId: string, experimentId: string) => Promise<boolean>;
  /** A lens's experiment rows (the J-Lens WSP section; no probe state is touched). */
  loadLensExperimentRows: (lensSlug: string, offset?: number) => ReturnType<typeof wspApi.listLensExperimentRows>;
  /** One experiment, read fresh (the J-Lens WSP section). */
  fetchExperiment: (experimentId: string) => ReturnType<typeof wspApi.getExperiment>;
  /** Candidate re-scores and program submissions (the WspRescores panel; MCP `manage_wsp_experiment`). */
  rescoreExperiment: (...a: Parameters<typeof wspApi.rescoreExperiment>) => ReturnType<typeof wspApi.rescoreExperiment>;
  listRescores: (experimentId: string) => ReturnType<typeof wspApi.listRescores>;
  submitProgram: (...a: Parameters<typeof wspApi.submitProgram>) => ReturnType<typeof wspApi.submitProgram>;
  importExperiment: (
    probeId: string,
    experimentId: string,
    acknowledgement?: WspImportAcknowledgement,
  ) => Promise<WspImportAccepted | null>;
  /** ENH-014 PW3a FR-3a.21: a candidate from its three documents (`POST /wsp/candidates/import`). */
  importCandidate: (probeId: string, body: WspCandidateImportBody) => Promise<WspCandidateImporting | null>;
  clearRefusal: () => void;
}

const EMPTY = {
  captures: [],
  preflight: null,
  preflightRefusal: null,
  bundles: [],
  experiments: [],
  miforge: null,
  experimentQuery: {},
  experimentsTotal: null,
  experimentsElsewhere: [] as WspExperimentRow[],
};

export const useWspStore = create<WspState>()((set, get) => ({
  probeId: null,
  ...EMPTY,
  sensitivity: {},
  endpoints: null,
  endpointsRefusal: null,
  loading: false,
  busy: false,
  refusal: null,

  load: async (probeId) => {
    if (get().probeId !== probeId) set({ probeId, ...EMPTY });
    set({ loading: true });
    try {
      const [captures, bundles, experiments] = await Promise.all([
        wspApi.listCaptures(probeId),
        wspApi.listBundles(probeId),
        wspApi.listExperiments(probeId, get().experimentQuery),
      ]);
      if (get().probeId !== probeId) return;
      const search = get().experimentQuery.search;
      const found = search && experiments.experiments.length === 0 ? await wspApi.findExperimentRows(search) : null;
      if (get().probeId !== probeId) return;
      set({
        experimentsElsewhere: (found?.rows ?? []).filter((row) => row.probe_id !== probeId),
        captures: captures.captures,
        bundles: bundles.bundles,
        experiments: experiments.experiments,
        miforge: experiments.miforge,
        experimentsTotal: experiments.total ?? null,
        loading: false,
      });
    } catch (error) {
      set({ loading: false, refusal: refusalOf(error) });
    }
  },

  setExperimentQuery: async (probeId, query) => {
    if (get().probeId !== probeId) set({ probeId, ...EMPTY });
    set({ experimentQuery: { ...get().experimentQuery, ...query } });
    await get().load(probeId);
  },

  loadPreflight: async (probeId) => {
    try {
      const preflight = await wspApi.capturePreflight(probeId);
      if (get().probeId === probeId) set({ preflight, preflightRefusal: null });
    } catch (error) {
      if (get().probeId === probeId) set({ preflight: null, preflightRefusal: refusalOf(error) });
    }
  },

  requestCapture: async (probeId, datasetIds) => {
    set({ busy: true, refusal: null });
    try {
      await wspApi.startCapture(probeId, datasetIds);
      set({ busy: false });
      await get().load(probeId);
      return true;
    } catch (error) {
      set({ busy: false, refusal: refusalOf(error) });
      return false;
    }
  },

  buildBundle: async (probeId, heldoutViewIds) => {
    set({ busy: true, refusal: null });
    try {
      await wspApi.startBundle(probeId, heldoutViewIds);
      set({ busy: false });
      await get().load(probeId);
      return true;
    } catch (error) {
      set({ busy: false, refusal: refusalOf(error) });
      return false;
    }
  },

  loadSensitivity: async (datasetId) => {
    try {
      const read = await wspApi.getSensitivity(datasetId);
      set({ sensitivity: { ...get().sensitivity, [datasetId]: read } });
    } catch (error) {
      set({ refusal: refusalOf(error) });
    }
  },

  markSensitivity: async (datasetId, value, reason) => {
    set({ busy: true, refusal: null });
    try {
      await wspApi.markSensitivity(datasetId, value, reason);
      set({ busy: false });
      await get().loadSensitivity(datasetId);
      return true;
    } catch (error) {
      set({ busy: false, refusal: refusalOf(error) });
      return false;
    }
  },

  loadEndpoints: async () => {
    try {
      const { endpoints } = await wspApi.listEditorEndpoints();
      set({ endpoints, endpointsRefusal: null });
    } catch (error) {
      set({ endpoints: null, endpointsRefusal: refusalOf(error) });
    }
  },

  startExperiment: async (body) => {
    set({ busy: true, refusal: null });
    try {
      const experiment = await wspApi.startExperiment(body);
      set({ busy: false });
      await get().load(body.probe_id);
      return experiment;
    } catch (error) {
      set({ busy: false, refusal: refusalOf(error) });
      return null;
    }
  },

  loadLensExperimentRows: (lensSlug, offset = 0) => wspApi.listLensExperimentRows(lensSlug, offset),
  fetchExperiment: (experimentId) => wspApi.getExperiment(experimentId),
  rescoreExperiment: (...a) => wspApi.rescoreExperiment(...a),
  listRescores: (experimentId) => wspApi.listRescores(experimentId),
  submitProgram: (...a) => wspApi.submitProgram(...a),
  evaluateExperiment: async (probeId, experimentId) => {
    set({ busy: true, refusal: null });
    try {
      await wspApi.evaluateExperiment(experimentId);
      set({ busy: false });
      await get().load(probeId);
      return true;
    } catch (error) {
      set({ busy: false, refusal: refusalOf(error) });
      return false;
    }
  },

  importExperiment: async (probeId, experimentId, acknowledgement) => {
    set({ busy: true, refusal: null });
    try {
      const accepted = await wspApi.importExperiment(experimentId, acknowledgement);
      set({ busy: false });
      await get().load(probeId);
      return accepted;
    } catch (error) {
      set({ busy: false, refusal: refusalOf(error) });
      return null;
    }
  },

  importCandidate: async (probeId, body) => {
    set({ busy: true, refusal: null });
    try {
      const accepted = await wspApi.importCandidate(body);
      set({ busy: false });
      await get().load(probeId);
      return accepted;
    } catch (error) {
      set({ busy: false, refusal: refusalOf(error) });
      return null;
    }
  },

  clearRefusal: () => set({ refusal: null }),
}));
