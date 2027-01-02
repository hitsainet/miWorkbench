/**
 * Words for the weight-space experiments section (ENH-010 044 FR-13, FR-16). Every value is the server's or
 * miForge's; this only says them.
 */
import type { TaskQueueEntry } from '../../types/taskQueue';
import type {
  WspExperiment,
  WspExperimentStatus,
  WspImportAcknowledgement,
  WspImportRefusal,
  WspParity,
  WspVerdictValue,
} from '../../types/wsp';

/** Whether an experiment may be evaluated: the backend's `services.wsp_experiments.evaluable`. A candidate with no
 * verdict, or a `verdicted` one whose `unmeasured` verdict never reached the scorer (no `scorer.call_id`); an answered
 * verdict is never re-scored. */
export function canEvaluate(x: Pick<WspExperiment, 'status' | 'run' | 'verdict'>): boolean {
  if (!x.run?.candidate_id) return false;
  if (x.status === 'awaiting_evaluation') return true;
  return x.status === 'verdicted' && x.verdict?.value === 'unmeasured' && !x.verdict?.scorer?.call_id;
}

/** True when the Evaluate action is offered again because the earlier evaluation never reached the scorer. */
export function isReEvaluation(x: Pick<WspExperiment, 'status' | 'run' | 'verdict'>): boolean {
  return x.status === 'verdicted' && canEvaluate(x);
}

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
  baselines: 'fitting the baselines',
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
    case 'out_of_scope':
      return 'text-amber-300 border-amber-800/60 bg-amber-950/30';
    default:
      if (typeof value === 'string' && (value === 'mixed' || value.startsWith('mixed:'))) {
        return 'text-amber-300 border-amber-800/60 bg-amber-950/30';
      }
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
  mixed: 'mixed',
  out_of_scope: 'out of scope',
};

/** A verdict value as words; `mixed:<guard>` names the guard that stopped `improved` (A2, D33). */
export function verdictWords(value: string | null | undefined): string {
  if (!value) return '';
  if (value.startsWith('mixed:')) return `mixed: the primary metric won, guard ${value.slice(6)} failed`;
  return VERDICT_WORDS[value] ?? value;
}

/** A2 (D33, D34): the value as shown, as the backend's `wsp_standing.rendered`: miForge may store
 * `not_significant` with `mixed_guards` / `out_of_scope_moves`; out of scope wins. */
export function renderedVerdict(v: { value: string; mixed_guards?: string[]; out_of_scope_moves?: string[] }): string {
  const moves = v.out_of_scope_moves ?? [];
  const guards = v.mixed_guards ?? [];
  if (v.value === 'out_of_scope' || (v.value === 'not_significant' && moves.length)) return 'out_of_scope';
  if (v.value === 'mixed' || (v.value === 'not_significant' && guards.length)) return guards.length ? `mixed:${guards[0]}` : 'mixed';
  return v.value;
}

/** WR-66: the repair-versus-acquisition boundary. */
export const ACQUISITION_TEXT =
  'Acquisition: the parent was at chance on every primary set, so this run taught it a new behaviour rather than ' +
  'repairing one. Weight-space programming repairs; it is not for acquiring a behaviour.';

/** D35: eta_twin is reported until miForge marks it gating. */
export const TWIN_NOT_GATING = 'reported, not gating';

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
  const shown = (experiment.standing ?? renderedVerdict(experiment.verdict!)) as WspImportAcknowledgement['verdict'];
  // A2 (FR-24, FR-29): `mixed:<guard>` and `out_of_scope` are acknowledged by that exact name.
  if (shown === 'out_of_scope' || shown === 'mixed' || shown.startsWith('mixed:')) return shown;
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

// ── ENH-019 071: non-linear bundle kinds ─────────────────────────────────────

/** Plain words for a bundle kind (miForge's names); an unknown kind is shown as sent. */
export const BUNDLE_KIND_WORDS: Record<string, string> = {
  linear_probe: 'linear probe',
  mlp_probe: 'MLP probe',
  barrier_probe: 'barrier probe',
};

export function bundleKindWords(kind: string | null | undefined): string {
  if (!kind) return 'linear probe';
  return BUNDLE_KIND_WORDS[kind] ?? kind;
}

/** Plain words for a probe architecture (`ml/probe_architectures.py` type names); null is a pre-069 linear row. */
export function architectureWords(architecture: string | null | undefined): string {
  switch (architecture ?? 'linear') {
    case 'linear':
      return 'linear';
    case 'mlp':
      return 'MLP';
    case 'barrier_mlp':
      return 'barrier';
    default:
      return String(architecture);
  }
}

/**
 * The sentence under a `wsp_phase_not_enabled` refusal (409; its detail names the runtime `setting`): the kind is
 * switched off, and only the operator turns it on, in Settings → Environment. Null for any other refusal.
 */
export function phaseRefusalHint(refusal: { code: string; setting?: string } | null | undefined): string | null {
  if (!refusal || refusal.code !== 'wsp_phase_not_enabled') return null;
  const key = refusal.setting ?? 'its runtime setting';
  return `This probe's bundle kind is switched off by ${key}. Turn ${key} on in Settings → Environment (miForge's ${key} must be on too), then build again.`;
}

/** The fitted baseline kinds a held-out set has no `baseline:<kind>` head for (scored before the kind existed). */
export function baselinesMissingFrom(available: readonly string[] | null | undefined, headLabels: readonly string[]): string[] {
  const scored = new Set(headLabels.filter((l) => l.startsWith('baseline:')).map((l) => l.slice('baseline:'.length)));
  return (available ?? []).filter((kind) => !scored.has(kind));
}

/** At most this many row ids are listed per line; the rest are counted. */
const ROW_IDS_SHOWN = 20;

function rowIds(ids: readonly number[]): string {
  const shown = ids.slice(0, ROW_IDS_SHOWN).join(', ');
  return ids.length > ROW_IDS_SHOWN ? `${shown}, … (${ids.length - ROW_IDS_SHOWN} more)` : shown;
}

/**
 * A refused import's coverage lines (ENH-019 071 barrier half, `coverage_regressed`): per held-out set, the unsafe rows
 * the candidate stopped covering, composed and per sub-barrier, by row id; a sub-barrier's gained rows are shown
 * beside its losses (they never offset one). Empty for any other refusal.
 */
export function coverageRefusalLines(refusal: WspImportRefusal | null | undefined): string[] {
  if (!refusal || refusal.code !== 'coverage_regressed' || !refusal.sets?.length) return [];
  const lines: string[] = [];
  for (const set of refusal.sets) {
    if (set.rows_lost > 0) {
      lines.push(`${set.name}: the composed barrier lost ${set.rows_lost} unsafe row(s): ${rowIds(set.lost_row_ids)}`);
    }
    for (const one of set.per_barrier ?? []) {
      if (one.rows_lost > 0) {
        lines.push(
          `${set.name}: sub-barrier ${one.k} (${one.name}) lost ${one.rows_lost} unsafe row(s): ${rowIds(one.lost_row_ids)}` +
            (one.rows_gained ? `; gained ${one.rows_gained} (a gain never offsets a loss)` : ''),
        );
      }
    }
  }
  return lines;
}
