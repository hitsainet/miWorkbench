/**
 * A lens's WSP experiments (2026-12-23, UI and MCP parity): listed by lens, read whole with the verdict and its
 * per-set figures, evaluated on request, and the candidate imported as a NEW LENS through
 * `POST /jlens/wsp/candidates/import` with `experiment_id` (never the probe import).
 *
 * MUTATION CONTROLS: unmount <JLensWspExperiments/> from ArtifactsStrip -> the strip test finds no section; send
 * the probe import (or drop experiment_id) -> the payload assertion fails.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { fireEvent, render, screen, waitFor } from '@testing-library/react';

import { JLensWspExperiments } from './JLensWspExperiments';
import { ArtifactsStrip } from './ArtifactsStrip';
import { routeFetch } from '../../test/fetchRoutes';
import { useSystemMonitorStore } from '../../stores/systemMonitorStore';

const ROW = {
  id: 'wsx_338d9f92f780', probe_id: null, miforge_run_id: 'wsp_0123456789ab', candidate_id: 'wspc_0123456789ab',
  kind: 'repair', mode: 'session', status: 'verdicted', verdict: 'regressed', standing: null, origin: 'miforge',
};

const EXPERIMENT = {
  id: ROW.id, probe_id: null, bundle_id: 'wsb_c00b442a07f4', origin: 'miforge', kind: 'repair', mode: 'session',
  status: 'verdicted', open: false, task: null, objective: null, endpoint_id: null, primary_sets: null,
  sensitivity: null, miforge_run_id: ROW.miforge_run_id, request_sha256: null, approval: null,
  run: { status: 'completed', candidate_id: ROW.candidate_id },
  verdict: {
    verdict_id: 'wsv_1', value: 'regressed', primary_metric: 'auroc', ci: 0.95, reasons: ['retention fell on eval-a'],
    per_set: [{
      name: 'eval-a', role: 'eval', primary: true, value: 'regressed', rows: 120, positives: 60, negatives: 60,
      heldout_uses: 1, heads: [{ label: 'candidate', auroc: 0.71, recall_at_bar: 0.5, false_alarms_at_bar: 3 }],
      deltas: [],
    }],
  },
  verdict_id: 'wsv_1', standing: null, heldout_uses: [], program_sha256: null, reruns: [], evaluation_task_id: null,
  jobs: { evaluation: { task_id: 'te', task_queue_id: 'q', status: 'completed', progress: 100, error_message: null, entity_id: null }, import: null },
  imported_probe_id: null, import_acknowledgement: null, error: null, last_synced_at: null, created_at: null,
  miforge: { reachable: true, reason: null },
};

function fakes() {
  return {
    api: {
      listLensExperimentRows: vi.fn().mockResolvedValue({ rows: [ROW], total: 1, next_offset: null }),
      getExperiment: vi.fn().mockResolvedValue(EXPERIMENT),
      evaluateExperiment: vi.fn().mockResolvedValue(EXPERIMENT),
    },
    importApi: {
      importWspCandidate: vi.fn().mockResolvedValue({
        task_id: 't9', status: 'importing', derived_slug: 'tiny-lm--wsp-abcdef12', gate_path: 'partial',
      }),
    },
  };
}

beforeEach(() => {
  useSystemMonitorStore.setState({ gpuList: { gpu_count: 0, gpus: [] } } as never);
});
afterEach(() => vi.restoreAllMocks());

describe('JLensWspExperiments', () => {
  it("lists the lens's experiments and shows one whole: verdict, reasons, per-set figures, job state", async () => {
    const { api, importApi } = fakes();
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    render(<JLensWspExperiments slug="tiny-lm" api={api as any} importApi={importApi as any} initiallyOpen />);
    await waitFor(() => expect(api.listLensExperimentRows).toHaveBeenCalledWith('tiny-lm', 0));
    const row = await screen.findByTestId('jlens-wsp-experiment-row');
    expect(row.textContent).toContain('wsx_338d9f92f780');
    expect(row.textContent).toContain('candidate wspc_0123456789ab');
    fireEvent.click(row.querySelector('button')!);
    await waitFor(() => expect(api.getExperiment).toHaveBeenCalledWith('wsx_338d9f92f780'));
    expect((await screen.findByTestId('wsp-verdict')).textContent).toContain('retention fell on eval-a');
    expect(screen.getByTestId('wsp-set').getAttribute('data-set')).toBe('eval-a');
    expect(screen.getByTestId('wsp-experiment-job').getAttribute('data-status')).toBe('completed');
  });

  it('imports the candidate as a NEW LENS with ONE request naming the experiment', async () => {
    const { api, importApi } = fakes();
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    render(<JLensWspExperiments slug="tiny-lm" api={api as any} importApi={importApi as any} initiallyOpen />);
    fireEvent.click((await screen.findByTestId('jlens-wsp-experiment-row')).querySelector('button')!);
    fireEvent.click(await screen.findByRole('button', { name: 'Import as a new lens…' }));
    fireEvent.change(screen.getByLabelText(/Band prompts/), { target: { value: ' one \n\ntwo\n' } });
    fireEvent.change(screen.getByLabelText(/say why you accept it/), { target: { value: 'accepted for the pilot' } });
    fireEvent.click(screen.getByTestId('jlens-wsp-experiment-import-submit'));
    await screen.findByText(/new lens tiny-lm--wsp-abcdef12, partial gate/);
    expect(importApi.importWspCandidate).toHaveBeenCalledTimes(1);
    expect(importApi.importWspCandidate).toHaveBeenCalledWith({
      experiment_id: 'wsx_338d9f92f780',
      band_prompts: ['one', 'two'],
      acknowledgement: { verdict: 'regressed', reason: 'accepted for the pilot' },
    });
  });

  it('names the imported lens once the experiment reads imported', async () => {
    const { api, importApi } = fakes();
    api.getExperiment.mockResolvedValue({ ...EXPERIMENT, status: 'imported', imported_lens_slug: 'tiny-lm--wsp-abcdef12' });
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    render(<JLensWspExperiments slug="tiny-lm" api={api as any} importApi={importApi as any} initiallyOpen />);
    fireEvent.click((await screen.findByTestId('jlens-wsp-experiment-row')).querySelector('button')!);
    expect((await screen.findByTestId('wsp-experiment-imported-lens')).textContent).toContain('tiny-lm--wsp-abcdef12');
  });

  it('asks for the evaluation of an experiment awaiting one', async () => {
    const { api, importApi } = fakes();
    api.getExperiment.mockResolvedValue({ ...EXPERIMENT, status: 'awaiting_evaluation', verdict: null, verdict_id: null, jobs: { evaluation: null, import: null } });
    vi.spyOn(window, 'confirm').mockReturnValue(true);
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    render(<JLensWspExperiments slug="tiny-lm" api={api as any} importApi={importApi as any} initiallyOpen />);
    fireEvent.click((await screen.findByTestId('jlens-wsp-experiment-row')).querySelector('button')!);
    fireEvent.click(await screen.findByTestId('wsp-experiment-evaluate'));
    await waitFor(() => expect(api.evaluateExperiment).toHaveBeenCalledWith('wsx_338d9f92f780'));
    expect(api.evaluateExperiment).toHaveBeenCalledTimes(1);
  });

  it('is mounted in the J-Lens artifacts strip for the lens', async () => {
    const f = routeFetch([
      { method: 'GET', path: /^\/wsp\/experiments\/rows\?lens_slug=tiny-lm/, body: { rows: [ROW], total: 1, next_offset: null } },
    ]);
    render(
      <ArtifactsStrip
        artifacts={[{ slug: 'tiny-lm', directory: '/d', lens_file: 'lens.pt', size_bytes: 1, has_config: true, layers: [0], degenerate_layers: [], target_layer: null, intervention_records: 0 } as never]}
        expectedSlug="tiny-lm"
        dims={{ d_model: 64, n_layers: 4, n_vocab: 100 }}
        modelId="m_1"
        onChanged={vi.fn()}
      />,
    );
    fireEvent.click(screen.getByTestId('jlens-wsp-experiments-toggle'));
    expect((await screen.findByTestId('jlens-wsp-experiment-row')).textContent).toContain('wsx_338d9f92f780');
    expect(f).toBeDefined();
  });
});
