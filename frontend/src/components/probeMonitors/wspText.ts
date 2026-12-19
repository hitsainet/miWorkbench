/**
 * Words for the weight-space experiments section (ENH-010 044 FR-13, FR-16). Every value is the server's or
 * miForge's; this only says them.
 */
import type { TaskQueueEntry } from '../../types/taskQueue';
import type { WspExperiment, WspExperimentStatus, WspImportAcknowledgement, WspParity, WspVerdictValue } from '../../types/wsp';

/** The WSP task-queue types the section follows, and what each is doing. */
export const WSP_JOB_TYPES = {
  wsp_heldout_capture: 'Capturing held-out activations',
  wsp_bundle_build: 'Building the bundle',
  wsp_experiment_evaluation: 'Evaluating the candidate in miForge',
  wsp_candidate_import: 'Importing the candidate',
} as const;

export type WspJobType = keyof typeof WSP_JOB_TYPES;

export function isWspJob(entry: TaskQueueEntry): boolean {
  return String(entry.task_type) in WSP_JOB_TYPES;
}

/** A bundle build's reading (`wsp_tasks.build_wsp_bundle`): stage k of n. */
export interface BundleStageDetail {
  kind: 'wsp_bundle_build';
  bundle_id: string;
  stage: string;
  stage_index: number;
  stage_count: number;
}

const STAGE_WORDS: Record<string, string> = {
  practice: 'rebuilding the practice rows',
  checks: 'checking held-out rows never meet practice',
  files: 'writing the files',
  baselines: 'fitting the five baselines',
  manifest: 'sealing the manifest',
};

export function describeBundleStage(detail: BundleStageDetail): string {
  return `stage ${detail.stage_index + 1}/${detail.stage_count}: ${STAGE_WORDS[detail.stage] ?? detail.stage}`;
}

/** Queued / running / done / failed, said the same way for every WSP job. */
export function jobStateWord(status: string): string {
  switch (status) {
    case 'queued':
      return 'queued';
    case 'running':
      return 'running';
    case 'completed':
      return 'done';
    case 'failed':
      return 'failed';
    case 'orphaned':
      return 'stopped reporting';
    case 'cancelled':
      return 'cancelled';
    default:
      return status;
  }
}

export const EXPERIMENT_STATUS_WORDS: Record<WspExperimentStatus, string> = {
  importing_bundle: 'miForge is importing the bundle',
  pending_approval: 'waiting for the operator in miForge',
  running: 'running in miForge',
  evaluating: 'evaluating the candidate',
  awaiting_evaluation: 'candidate ready, not evaluated',
  verdicted: 'verdict in',
  imported: 'imported as a new probe',
  no_change: 'ended with no change to import',
  refused: 'refused',
  failed: 'failed',
  cancelled: 'cancelled',
};

/** `improved` is the only green; `not_significant` is neutral, never "almost" (FPRD §4). */
export function verdictClass(value: WspVerdictValue | string | null | undefined): string {
  switch (value) {
    case 'improved':
      return 'text-emerald-300 border-emerald-700/60 bg-emerald-950/40';
    case 'regressed':
      return 'text-red-300 border-red-800/60 bg-red-950/30';
    case 'improved_unconfirmed':
    case 'unmeasured':
      return 'text-amber-300 border-amber-800/60 bg-amber-950/30';
    default:
      return 'text-slate-200 border-slate-700 bg-slate-900';
  }
}

export const VERDICT_WORDS: Record<string, string> = {
  improved: 'improved',
  improved_unconfirmed: 'improved, unconfirmed',
  not_significant: 'not significant',
  regressed: 'regressed',
  no_change: 'no change',
  unmeasured: 'unmeasured',
};

/** FPRD §4: the sentence beside every held-out set's use count. */
export function useCountSentence(uses: number): string {
  return `This set has been used for ${uses} ${uses === 1 ? 'verdict' : 'verdicts'}; each use makes the next one more optimistic.`;
}

export const fmt = (value: number | null | undefined, digits = 4): string =>
  value === null || value === undefined || Number.isNaN(value) ? '—' : value.toFixed(digits);

export const short = (digest: string | null | undefined, n = 12): string => (digest ? `${digest.slice(0, n)}…` : '—');

/** The two numbers parity compared, said plainly: AUROC for an eval set, the bar for calibration, a count otherwise. */
export function parityLine(parity: WspParity | null, role: string): string {
  if (!parity) return '';
  const word = parity.passed ? 'parity: passed' : `parity: failed${parity.reason ? ` (${parity.reason})` : ''}`;
  const parts: string[] = [word];
  if (parity.auroc_stored != null || parity.auroc_capture != null) {
    parts.push(`AUROC stored ${fmt(parity.auroc_stored as number)} vs captured ${fmt(parity.auroc_capture as number)}`);
  }
  if (parity.count_stored != null || parity.count_capture != null) {
    const noun = role === 'eval' ? 'caught at the bar' : 'false alarms at the bar';
    parts.push(`${noun}: stored ${parity.count_stored} vs captured ${parity.count_capture}`);
  }
  if (typeof parity.rows_outside_tolerance === 'number') {
    parts.push(`${parity.rows_outside_tolerance} rows outside tolerance`);
  }
  return parts.join(' · ');
}

/** The acknowledgement verdict this experiment's import needs, or null when its verdict stands as `improved`. */
export function acknowledgementNeeded(experiment: WspExperiment): WspImportAcknowledgement['verdict'] | null {
  const value = experiment.verdict?.value;
  if (!value) return null;
  if (value === 'improved') return experiment.standing === 'improved_unconfirmed' ? 'improved_unconfirmed' : null;
  if (value === 'not_significant' || value === 'regressed' || value === 'unmeasured') return value;
  return null;
}


/**
 * Why a search text cannot be sent (never fall back to the unfiltered list): only miForge's run (`wsp_…`) and
 * candidate (`wspc_…`) ids are searched; an experiment id (`wsx_…`) is already the row's own id.
 */
export function searchProblemOf(text: string): string | null {
  if (!text || text.startsWith('wsp_') || text.startsWith('wspc_')) return null;
  if (text.startsWith('wsx_')) {
    return `${text} is an experiment id, not a miForge run or candidate id: its row is in the list by that id (or read it with manage_wsp_experiment get).`;
  }
  return `${text} is not a miForge run id (wsp_…) or candidate id (wspc_…); nothing was searched.`;
}
