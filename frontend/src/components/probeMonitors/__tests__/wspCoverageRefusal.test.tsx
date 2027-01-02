/**
 * ENH-019 071 barrier half (FTASKS 7.5, UI/MCP parity): a barrier import refused `coverage_regressed` in its task shows,
 * on the experiment's Import line, the unsafe rows the candidate stopped covering, per held-out set, composed and per
 * sub-barrier, by row id (`jobs.import.refusal`, `wsp_experiments._task_state`), not only the refusal's sentence.
 *
 * Control (071 controls record): drop the `coverageRefusalLines` list from `JobState` → red.
 */
import { render, screen, within } from '@testing-library/react';
import { beforeEach, describe, expect, it, vi } from 'vitest';

import type { WspExperiment, WspJobState } from '../../../types/wsp';

const wsp = vi.hoisted(() => ({
  listCaptures: vi.fn(),
  listBundles: vi.fn(),
  listExperiments: vi.fn(),
  listEditorEndpoints: vi.fn(),
  listRescores: vi.fn(),
}));
vi.mock('../../../api/wsp', () => ({ wspApi: wsp }));

import { WspExperimentView } from '../WspExperimentView';
import { coverageRefusalLines } from '../wspText';
import { useWspStore } from '../../../stores/wspStore';

const PROBE = 'pm_wsp000000001';

const REFUSED: WspJobState = {
  task_id: 'celery-i', task_queue_id: 'tq_1', status: 'failed', progress: null, entity_id: 'wsx_1',
  error_message: 'refused coverage_regressed: the candidate no longer covers unsafe held-out rows its parent covered',
  refusal: {
    kind: 'wsp_import_refused', code: 'coverage_regressed', message: 'the candidate no longer covers …',
    sets: [{
      name: 'eval-a', role: 'eval', rows_lost: 0, rows_gained: 0, lost_row_ids: [],
      per_barrier: [
        { k: 0, name: 'a', rows_lost: 0, rows_gained: 0, lost_row_ids: [] },
        { k: 1, name: 'b', rows_lost: 1, rows_gained: 5, lost_row_ids: [17] },
      ],
    }],
  },
};

function experiment(job: WspJobState): WspExperiment {
  return {
    id: 'wsx_1', probe_id: PROBE, bundle_id: 'wsb_1', origin: 'miworkbench', kind: 'repair', mode: 'session',
    status: 'verdicted', open: false, task: 'cover more', objective: null, endpoint_id: 'ep_local', primary_sets: ['eval-a'],
    sensitivity: 'unknown', miforge_run_id: 'wsr_7', request_sha256: 'd'.repeat(64), approval: null,
    run: null, verdict: null, verdict_id: null, standing: null, heldout_uses: [], program_sha256: null, reruns: [],
    evaluation_task_id: null, jobs: { evaluation: null, import: job }, imported_probe_id: null,
    import_acknowledgement: null, error: null, last_synced_at: null, created_at: null,
  } as unknown as WspExperiment;
}

beforeEach(() => {
  Object.values(wsp).forEach((fn) => fn.mockReset());
  useWspStore.setState({ probeId: PROBE, busy: false, refusal: null });
});

describe('a coverage_regressed import refusal', () => {
  it('names the lost row ids per sub-barrier on the Import line', () => {
    render(<ul><WspExperimentView probeId={PROBE} experiment={experiment(REFUSED)} jobs={[]} /></ul>);
    const list = screen.getByTestId('wsp-coverage-regressed');
    const items = within(list).getAllByRole('listitem').map((li) => li.textContent);
    expect(items).toEqual(['eval-a: sub-barrier 1 (b) lost 1 unsafe row(s): 17; gained 5 (a gain never offsets a loss)']);
    expect(screen.getByTestId('wsp-experiment-job').textContent).toContain('coverage_regressed');
  });

  it('lists composed losses too, and says nothing for any other refusal', () => {
    const composed = { ...REFUSED.refusal!, sets: [{ ...REFUSED.refusal!.sets![0], rows_lost: 2, lost_row_ids: [3, 9] }] };
    expect(coverageRefusalLines(composed)[0]).toBe('eval-a: the composed barrier lost 2 unsafe row(s): 3, 9');
    expect(coverageRefusalLines({ kind: 'wsp_import_refused', code: 'persistence_mismatch', message: 'x' })).toEqual([]);
    render(<ul><WspExperimentView probeId={PROBE} experiment={experiment({ ...REFUSED, refusal: null })} jobs={[]} /></ul>);
    expect(screen.queryByTestId('wsp-coverage-regressed')).toBeNull();
  });
});
