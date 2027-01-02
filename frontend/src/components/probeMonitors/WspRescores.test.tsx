import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { beforeEach, describe, expect, it, vi } from 'vitest';

import { wspApi } from '../../api/wsp';
import type { WspExperiment } from '../../types/wsp';
import { WspRescores } from './WspRescores';

const experiment = {
  id: 'wsx_000000000001',
  miforge_run_id: 'wsp_000000000001',
  run: { candidate_id: 'wspc_000000000001' },
  verdict: { verdict_id: 'v1', value: 'improved', per_set: [] },
} as unknown as WspExperiment;

describe('WspRescores', () => {
  beforeEach(() => vi.restoreAllMocks());

  it('lists re-scores with their settings and per-group breakdown', async () => {
    const list = vi.spyOn(wspApi, 'listRescores').mockResolvedValue({
      experiment_id: experiment.id,
      candidate_id: 'wspc_000000000001',
      count: 1,
      items: [
        {
          verdict_id: 'v2', value: 'not_significant', primary_metric: 'auroc', ci: 0.95, reasons: [],
          evaluated_at: '2026-12-26T00:00:00Z',
          rescore: { of_request_sha256: 'a'.repeat(64), settings: { min_gain_pp: 2 } },
          per_set: [{
            name: 'heldout', role: 'eval', primary: true, value: 'not_significant', rows: 10, positives: 5,
            negatives: 5, excluded_truncated: 0, heldout_uses: 2, deltas: [],
            heads: [{ label: 'candidate', auroc: 0.8 } as never],
            groups: { key: 'source', count: 1, truncated: false,
              items: [{ id: 'g_1', rows: 10, positives: 5, negatives: 5, auroc: { candidate: 0.81, parent: 0.7 } }] },
          }],
        },
      ],
    });
    render(<WspRescores experiment={experiment} />);
    fireEvent.click(screen.getByTestId('wsp-rescores-load'));
    await waitFor(() => expect(screen.getByTestId('wsp-rescore')).toBeTruthy());
    expect(list).toHaveBeenCalledWith(experiment.id);
    expect(screen.getByTestId('wsp-rescore').textContent).toContain('gain floor 2 pp');
    expect(screen.getByTestId('wsp-groups').getAttribute('data-key')).toBe('source');
    expect(screen.getByTestId('wsp-group').textContent).toContain('0.8100');
  });

  it('sends only the settings given to the re-score route', async () => {
    const rescore = vi.spyOn(wspApi, 'rescoreExperiment').mockResolvedValue({
      experiment_id: experiment.id, candidate_id: 'wspc_000000000001', settings: { B: 500 }, task_id: 't1',
      status: 'queued',
    });
    render(<WspRescores experiment={experiment} />);
    fireEvent.change(screen.getByTestId('wsp-rescore-b'), { target: { value: '500' } });
    fireEvent.click(screen.getByTestId('wsp-rescore-start'));
    await waitFor(() => expect(screen.getByTestId('wsp-rescore-note')).toBeTruthy());
    expect(rescore).toHaveBeenCalledWith(experiment.id, { B: 500 });
  });

  it("submits a program and shows miForge's approval", async () => {
    const submit = vi.spyOn(wspApi, 'submitProgram').mockResolvedValue({
      experiment_id: experiment.id, like_run_id: 'wsp_000000000001', support_kind: 'practice_train',
      status: 'pending_approval', approval: { approval_id: 'apr_1', action: 'wsp_session' },
    });
    render(<WspRescores experiment={experiment} />);
    fireEvent.change(screen.getByTestId('wsp-submit-program'), { target: { value: 'print(1)' } });
    fireEvent.click(screen.getByTestId('wsp-submit-start'));
    await waitFor(() => expect(screen.getByTestId('wsp-submission').textContent).toContain('apr_1'));
    expect(submit).toHaveBeenCalledWith(experiment.id, 'print(1)', 'practice_train');
  });
});
