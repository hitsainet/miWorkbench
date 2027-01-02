/**
 * One WSP experiment (ENH-010 044 FR-13, FTASKS 16.3, 16.4): verdict first, every head on the same rows, the use
 * count with its sentence, miForge's state while it runs, the program digest, and the gated import with its
 * acknowledgement for a verdict that is not `improved`.
 *
 * Controls (record 0xcc/reviews/train_w2_wsp_ui_2026-11-28.md):
 *   V1  SetBlock drops a head row (render only parent and candidate)   → "shows every baseline and the use count" red
 *   V2  WspImportDialog stops sending the acknowledgement            → "a not_significant verdict…" red
 *   V3  acknowledgementNeeded ignores `standing`                      → "an unconfirmed improved…" red
 */
import { fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import { beforeEach, describe, expect, it, vi } from 'vitest';

import type { WspExperiment } from '../../../types/wsp';

const wsp = vi.hoisted(() => ({
  listCaptures: vi.fn(),
  capturePreflight: vi.fn(),
  startCapture: vi.fn(),
  listBundles: vi.fn(),
  startBundle: vi.fn(),
  getSensitivity: vi.fn(),
  markSensitivity: vi.fn(),
  listExperiments: vi.fn(),
  startExperiment: vi.fn(),
  evaluateExperiment: vi.fn(),
  importExperiment: vi.fn(),
  listEditorEndpoints: vi.fn(),
  listRescores: vi.fn(),
  rescoreExperiment: vi.fn(),
  submitProgram: vi.fn(),
}));
vi.mock('../../../api/wsp', () => ({ wspApi: wsp }));

import { WspExperimentView } from '../WspExperimentView';
import { WspLineage } from '../WspLineage';
import { acknowledgementNeeded } from '../wspText';
import { useWspStore } from '../../../stores/wspStore';

const PROBE = 'pm_wsp000000001';
const LABELS = [
  'parent', 'candidate', 'control', 'baseline:logistic_regression', 'baseline:lda', 'baseline:diff_of_means',
  'baseline:threshold_recut', 'baseline:affine_recalibration',
];

function verdict(value = 'improved', uses = 3) {
  return {
    verdict_id: 'wsv_mine', value, primary_metric: 'auroc', ci: 0.95, reasons: [], evaluated_at: '2026-11-28T11:00:00Z',
    per_set: [{
      name: 'eval-a', role: 'eval', primary: true, value, rows: 100, positives: 40, negatives: 60,
      excluded_truncated: 2, heldout_uses: uses,
      heads: LABELS.map((label, i) => ({ label, auroc: 0.9 + i / 1000, recall_at_bar: 0.8, false_alarms_at_bar: 3, false_alarm_rate: 0.05, identical_to_parent: label === 'baseline:threshold_recut' ? true : undefined })),
      deltas: [{ against: 'parent', metric: 'auroc', estimate: 0.012, lower: 0.004, upper: 0.02, worse_if: 'lower' }],
    }],
  };
}

function experiment(over: Partial<WspExperiment> = {}): WspExperiment {
  return {
    id: 'wsx_1', probe_id: PROBE, bundle_id: 'wsb_1', origin: 'miworkbench', kind: 'repair', mode: 'session',
    status: 'verdicted', open: false, task: 'cut false alarms', objective: null, endpoint_id: 'ep_local', primary_sets: ['eval-a'],
    sensitivity: 'unknown', miforge_run_id: 'wsr_7', request_sha256: 'd'.repeat(64), approval: null,
    run: { status: 'completed', stop_reason: null, outcome: 'candidate', outcome_reason: null, failure: null, usage: { requests: 3, input_tokens: 100, output_tokens: 20 }, progress: null, candidate_id: 'wspc_000000000001', started_at: null, finished_at: null },
    verdict: verdict() as never, verdict_id: 'wsv_mine', standing: 'improved',
    heldout_uses: [{ name: 'eval-a', role: 'eval', primary: true, miforge_uses: 3, our_score_calls: 3, disagrees: false }],
    program_sha256: null, reruns: [], evaluation_task_id: 'celery-e', jobs: { evaluation: null, import: null },
    imported_probe_id: null, import_acknowledgement: null, error: null, last_synced_at: null, created_at: null,
    ...over,
  };
}

beforeEach(() => {
  Object.values(wsp).forEach((fn) => fn.mockReset());
  useWspStore.setState({ probeId: PROBE, busy: false, refusal: null });
  wsp.listCaptures.mockResolvedValue({ probe_id: PROBE, captures: [] });
  wsp.listBundles.mockResolvedValue({ probe_id: PROBE, bundles: [] });
  wsp.listExperiments.mockResolvedValue({ probe_id: PROBE, experiments: [], miforge: { reachable: true, reason: null } });
  wsp.importExperiment.mockResolvedValue({ experiment_id: 'wsx_1', task_id: 't', status: 'importing' });
});

const view = (x: WspExperiment) => render(<ul><WspExperimentView probeId={PROBE} experiment={x} jobs={[]} /></ul>);

describe('the verdict', () => {
  it('shows every baseline and the use count', () => {
    view(experiment());
    const card = screen.getByTestId('wsp-experiment');
    // The verdict is the FIRST thing in the card.
    expect(card.firstElementChild).toBe(screen.getByTestId('wsp-verdict'));
    expect(screen.getByTestId('wsp-verdict')).toHaveTextContent('Verdict: improved');
    expect(screen.getAllByTestId('wsp-head').map((h) => h.getAttribute('data-label'))).toEqual(LABELS);
    expect(screen.getByTestId('wsp-use-count')).toHaveTextContent(
      'Used 3 times. This set has been used for 3 verdicts; each use makes the next one more optimistic.');
    expect(screen.getByTestId('wsp-deltas')).toHaveTextContent('candidate vs parent, auroc: +0.0120 [0.0040, 0.0200]');
    expect(screen.queryByTestId('wsp-use-count-disagrees')).toBeNull();
  });

  it('only improved is green; not significant is neutral; an unconfirmed improved says so', () => {
    const { unmount } = view(experiment());
    expect(screen.getByTestId('wsp-verdict').className).toContain('emerald');
    unmount();
    const second = view(experiment({ verdict: verdict('not_significant') as never, standing: 'not_significant' }));
    expect(screen.getByTestId('wsp-verdict').className).not.toContain('emerald');
    expect(screen.getByTestId('wsp-verdict')).toHaveTextContent('Verdict: not significant');
    second.unmount();
    view(experiment({ standing: 'improved_unconfirmed' }));
    expect(screen.getByTestId('wsp-verdict')).toHaveTextContent('Verdict: improved, unconfirmed');
    expect(screen.getByTestId('wsp-verdict').className).not.toContain('emerald');
  });

  it('flags a use count of ours above miForge\'s', () => {
    view(experiment({ heldout_uses: [{ name: 'eval-a', role: 'eval', primary: true, miforge_uses: 3, our_score_calls: 5, disagrees: true }] }));
    expect(screen.getByTestId('wsp-use-count-disagrees')).toHaveTextContent('recorded 5 score calls');
  });
});

describe('while miForge has it', () => {
  it('waiting for the operator in miForge, then the run\'s live reading', () => {
    const { unmount } = view(experiment({ status: 'pending_approval', open: true, verdict: null, approval: { approval_id: 'ap_1', action: 'wsp_session', decide_in: 'miforge' } }));
    expect(screen.getByTestId('wsp-experiment-approval')).toHaveTextContent("Decide it in miForge's Approvals view: approval ap_1 (wsp_session)");
    unmount();
    view(experiment({
      status: 'running', open: true, verdict: null,
      run: { ...experiment().run!, status: 'running', progress: { calls: 12, tokens: 34000, elapsed_s: 600, queue_position: null, budgets: [{ name: 'forward_passes', fraction: 0.4 }] } },
    }));
    expect(screen.getByTestId('wsp-experiment-status')).toHaveTextContent('running in miForge (miForge: running)');
    expect(screen.getByTestId('wsp-experiment-progress')).toHaveTextContent('12 editor calls · 34,000 tokens · 10 min');
    expect(screen.getByTestId('wsp-experiment-progress')).toHaveTextContent('forward_passes 40%');
  });

  it('a program-mode run shows its digest and re-runs', () => {
    view(experiment({ mode: 'program', program_sha256: 'a'.repeat(64), reruns: ['wsr_8', 'wsr_9'] }));
    expect(screen.getByTestId('wsp-program')).toHaveTextContent(`Program sha256 ${'a'.repeat(16)}… · re-runs: wsr_8, wsr_9`);
  });

  it('shows the evaluation and the import by their job state, failed with why', () => {
    view(experiment({ jobs: { evaluation: { task_id: 'celery-e', task_queue_id: 'tq_e', status: 'completed', progress: 100, error_message: null, entity_id: PROBE }, import: { task_id: 'celery-i', task_queue_id: 'tq_i', status: 'failed', progress: null, error_message: 'refused persistence_mismatch: scores differ', entity_id: PROBE } } }));
    const states = screen.getAllByTestId('wsp-experiment-job');
    expect(states.map((s) => s.textContent)).toEqual(['Evaluation: done', 'Import: failed — refused persistence_mismatch: scores differ']);
  });

  it('shows an evaluation miForge took over as handed off, never failed (debt 2026-12-26)', () => {
    const handed = { kind: 'wsp_handed_off' as const, miforge_refusal: 'wsp_candidate_reproduction_pending', replay_run_id: 'wsr_9', replay_queued: true, evaluates_when_reproduced: true, message: 'Replay wsr_9 is queued now' };
    view(experiment({ status: 'awaiting_evaluation', verdict: null, jobs: { evaluation: { task_id: 'celery-e', task_queue_id: 'tq_e', status: 'completed', progress: 100, error_message: null, entity_id: PROBE, handed_off: handed }, import: null } }));
    const state = screen.getByTestId('wsp-experiment-job');
    expect(state).toHaveAttribute('data-status', 'handed_off');
    expect(state.textContent).toBe('Evaluation: handed to miForge — replay wsr_9 rebuilds the candidate, then miForge evaluates it itself; the verdict appears here');
  });

  it('asks for the evaluation of a waiting candidate once', async () => {
    wsp.evaluateExperiment.mockResolvedValue({});
    view(experiment({ status: 'awaiting_evaluation', verdict: null, origin: 'miforge' }));
    fireEvent.click(screen.getByTestId('wsp-experiment-evaluate'));
    await waitFor(() => expect(wsp.evaluateExperiment).toHaveBeenCalledTimes(1));
    expect(wsp.evaluateExperiment).toHaveBeenCalledWith('wsx_1');
  });
});

describe('re-evaluating a verdict that never reached the scorer', () => {
  const unanswered = (callId: string, value = 'unmeasured') =>
    ({ ...verdict(value), reasons: ['scorer_unreachable'], scorer: { call_id: callId } }) as never;

  it('offers the evaluation again for an unmeasured verdict with no scorer call', async () => {
    wsp.evaluateExperiment.mockResolvedValue({});
    view(experiment({ verdict: unanswered('') }));
    expect(screen.getByTestId('wsp-experiment-reevaluate-note').textContent).toMatch(/never reached the scorer/);
    expect(screen.getByTestId('wsp-experiment-evaluate').textContent).toBe('Evaluate the candidate again');
    fireEvent.click(screen.getByTestId('wsp-experiment-evaluate'));
    await waitFor(() => expect(wsp.evaluateExperiment).toHaveBeenCalledWith('wsx_1'));
  });

  it('never offers it for an answered verdict', () => {
    view(experiment({ verdict: unanswered('call_1') }));
    expect(screen.queryByTestId('wsp-experiment-evaluate')).toBeNull();
    expect(screen.queryByTestId('wsp-experiment-reevaluate-note')).toBeNull();
  });

  it('never offers it for a measured verdict or an imported experiment', () => {
    const { unmount } = view(experiment({ verdict: unanswered('', 'regressed') }));
    expect(screen.queryByTestId('wsp-experiment-evaluate')).toBeNull();
    unmount();
    view(experiment({ status: 'imported', verdict: unanswered('') }));
    expect(screen.queryByTestId('wsp-experiment-evaluate')).toBeNull();
  });
});

describe('the import', () => {
  it('an improved verdict imports once with no acknowledgement', async () => {
    view(experiment());
    fireEvent.click(screen.getByTestId('wsp-experiment-import'));
    expect(screen.queryByTestId('probe-acknowledge-dialog')).toBeNull();
    fireEvent.click(screen.getByTestId('wsp-import-go'));
    await waitFor(() => expect(wsp.importExperiment).toHaveBeenCalledTimes(1));
    expect(wsp.importExperiment).toHaveBeenCalledWith('wsx_1', undefined);
  });

  it('a not_significant verdict asks the acknowledgement, and sends it once naming the verdict', async () => {
    view(experiment({ verdict: verdict('not_significant') as never, standing: 'not_significant' }));
    fireEvent.click(screen.getByTestId('wsp-experiment-import'));
    const dialog = screen.getByTestId('probe-acknowledge-dialog');
    expect(dialog).toHaveTextContent('Import a candidate whose verdict is not significant');
    expect(within(dialog).getByTestId('probe-acknowledge-confirm')).toBeDisabled();
    fireEvent.change(within(dialog).getByTestId('probe-acknowledge-reason'), { target: { value: 'a starting point for another repair' } });
    fireEvent.click(within(dialog).getByTestId('probe-acknowledge-confirm'));
    await waitFor(() => expect(wsp.importExperiment).toHaveBeenCalledTimes(1));
    expect(wsp.importExperiment).toHaveBeenCalledWith('wsx_1', { verdict: 'not_significant', reason: 'a starting point for another repair' });
  });

  it('an unconfirmed improved needs the acknowledgement naming improved_unconfirmed', () => {
    expect(acknowledgementNeeded(experiment())).toBeNull();
    expect(acknowledgementNeeded(experiment({ standing: 'improved_unconfirmed' }))).toBe('improved_unconfirmed');
    expect(acknowledgementNeeded(experiment({ verdict: verdict('regressed') as never }))).toBe('regressed');
  });

  it('an imported experiment opens its new probe', () => {
    const open = vi.fn();
    render(<ul><WspExperimentView probeId={PROBE} experiment={experiment({ status: 'imported', imported_probe_id: 'pm_new' })} jobs={[]} onOpenProbe={open} /></ul>);
    expect(screen.queryByTestId('wsp-experiment-import')).toBeNull();
    fireEvent.click(screen.getByTestId('wsp-experiment-imported'));
    expect(open).toHaveBeenCalledWith('pm_new');
  });
});

describe('a derived probe\'s lineage', () => {
  it('names its parent, the patch, the provider and the verdict', () => {
    const open = vi.fn();
    render(
      <WspLineage
        derivedFrom={{ parent_probe_id: 'pm_parent', parent_detector_digest: null, patch_sha256: 'b'.repeat(64), provider: 'miwsp_engine', provider_version: '0.3.0', verdict: { value: 'improved', run_sha256: 'c'.repeat(64) }, miforge_run_id: 'wsr_7', candidate_id: 'wspc_000000000001' }}
        experimentId="wsx_1"
        onOpenProbe={open}
      />,
    );
    const block = screen.getByTestId('wsp-lineage');
    expect(block).toHaveTextContent('From probe pm_parent by miwsp_engine 0.3.0; verdict improved');
    expect(block).toHaveTextContent(`patch sha256 ${'b'.repeat(16)}… · miForge run wsr_7 · candidate wspc_000000000001 · experiment wsx_1`);
    fireEvent.click(screen.getByTestId('wsp-lineage-parent'));
    expect(open).toHaveBeenCalledWith('pm_parent');
  });

  it('a trained probe shows none', () => {
    const { container } = render(<WspLineage derivedFrom={null} />);
    expect(container).toBeEmptyDOMElement();
  });
});

describe('A2 (044 FTASKS 23.3, 23.4, 24.8)', () => {
  const a2 = (over: Record<string, unknown>) => ({ ...verdict('mixed'), ...over }) as never;

  it('shows mixed verdict with the guard name', () => {
    view(experiment({ verdict: a2({ mixed_guards: ['false_alarms:everyday', 'affine_dominance'] }), standing: 'mixed:false_alarms:everyday' }));
    expect(screen.getByTestId('wsp-verdict')).toHaveTextContent('Verdict: mixed: the primary metric won, guard false_alarms:everyday failed');
    expect(screen.getByTestId('wsp-mixed-guards')).toHaveTextContent('false_alarms:everyday, affine_dominance');
  });

  it('renders a stored not_significant with guards as mixed, and out_of_scope over it, without a standing', () => {
    view(experiment({ verdict: a2({ value: 'not_significant', mixed_guards: ['affine_dominance'] }), standing: null }));
    expect(screen.getByTestId('wsp-verdict')).toHaveTextContent('guard affine_dominance failed');
  });

  it('shows the A2 verdict fields', () => {
    view(experiment({
      objective: 'fewer false alarms on everyday text',
      verdict: a2({
        value: 'out_of_scope', out_of_scope_moves: ['tensor:bias'], not_blind: ['heldout_reused:eval-a'], acquisition: true,
        controls: [{ label: 'control', n: 0, variant: 'permuted', selection: 'selected', practice_auroc: null, evaluations: 0 },
          { label: null, n: 1, variant: 'targeted', selection: 'not_selected', practice_auroc: null, evaluations: 4 }],
        control_selection: { k: 30, selected: 29, not_selected: 1, n_eval: 120 }, same_support: 'applied',
        twin: { gating: false, eta: { 'eval-a': 0.125 } },
        sensitivity_grid: [{ min_gain_pp: 0.5, tau_ret_pp: 2, value: 'improved' }],
      }),
      standing: 'out_of_scope',
    }));
    expect(screen.getByTestId('wsp-verdict')).toHaveTextContent('Verdict: out of scope');
    expect(screen.getByTestId('wsp-objective')).toHaveTextContent('fewer false alarms on everyday text');
    expect(screen.getByTestId('wsp-out-of-scope')).toHaveTextContent('tensor:bias');
    expect(screen.getByTestId('wsp-not-blind')).toHaveTextContent('Not blind (a flag, not a block): heldout_reused:eval-a');
    expect(screen.getByTestId('wsp-acquisition')).toHaveTextContent('repairs; it is not for acquiring');
    expect(screen.getByTestId('wsp-controls')).toHaveTextContent('Controls: 2 (K 30; 29 selected, 1 not selected; 120 practice evaluations) · same-support control applied');
    expect(screen.getByTestId('wsp-twin')).toHaveTextContent('η_twin (reported, not gating): eval-a 0.125');
    expect(screen.getByTestId('wsp-sensitivity-grid')).toHaveTextContent('gain 0.5 / retention 2: improved');
  });

  it('a mixed or out-of-scope import is acknowledged by that exact name', async () => {
    expect(acknowledgementNeeded(experiment({ verdict: a2({ value: 'not_significant', out_of_scope_moves: ['tensor:bias'] }), standing: null }))).toBe('out_of_scope');
    view(experiment({ verdict: a2({ mixed_guards: ['false_alarms:everyday'] }), standing: 'mixed:false_alarms:everyday' }));
    fireEvent.click(screen.getByTestId('wsp-experiment-import'));
    const dialog = screen.getByTestId('probe-acknowledge-dialog');
    fireEvent.change(within(dialog).getByTestId('probe-acknowledge-reason'), { target: { value: 'the everyday guard is a known gap' } });
    fireEvent.click(within(dialog).getByTestId('probe-acknowledge-confirm'));
    await waitFor(() => expect(wsp.importExperiment).toHaveBeenCalledTimes(1));
    expect(wsp.importExperiment).toHaveBeenCalledWith('wsx_1', { verdict: 'mixed:false_alarms:everyday', reason: 'the everyday guard is a known gap' });
  });
});

describe('re-scores and groups (2026-12-26, run contract revision 10)', () => {
  it('mounts the re-scores section on an experiment with a miForge run, and reads them on demand', async () => {
    wsp.listRescores.mockResolvedValue({ experiment_id: 'wsx_1', candidate_id: 'wspc_000000000001', items: [], count: 0 });
    view(experiment());
    fireEvent.click(screen.getByTestId('wsp-rescores-load'));
    await waitFor(() => expect(wsp.listRescores).toHaveBeenCalledTimes(1));
    expect(wsp.listRescores).toHaveBeenCalledWith('wsx_1');
  });

  it("shows a set's per-group breakdown in the run's own verdict", () => {
    const v = verdict() as Record<string, unknown> & { per_set: Record<string, unknown>[] };
    v.per_set[0].groups = { key: 'template', count: 1, truncated: false,
      items: [{ id: 'g_7', rows: 12, positives: 5, negatives: 7, auroc: { candidate: 0.93, parent: null } }] };
    view(experiment({ verdict: v as never }));
    const groups = screen.getByTestId('wsp-groups');
    expect(groups.getAttribute('data-key')).toBe('template');
    expect(within(groups).getByTestId('wsp-group').textContent).toContain('0.9300');
  });
});
