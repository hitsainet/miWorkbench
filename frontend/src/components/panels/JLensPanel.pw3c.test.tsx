/**
 * ENH-014 PW3c (FR-3c.7, 3c.8, 3c.9): the J-lens actions reached THROUGH THE MOUNTED PANEL.
 *
 * Every test renders `JLensPanel`, the component `App.tsx` routes to, so a card that is
 * implemented but not rendered fails here. The real `api/jlens.ts` runs against a fetch
 * spy, so each test reads back the request as it left the browser: method, path, the
 * exact JSON body, and that the click made exactly one request.
 *
 * Rows: A 88 attention mode, A 90 decompose a cell, A 95 J-lens probe, A 89 band report,
 * A 93 GO / NO-GO (refused without a rationale), A 84 annotation sweep.
 *
 * NEGATIVE CONTROLS (recorded in the hand-back): each call site in AttentionReadoutCard,
 * DecomposeCell, ProbeCard, PhaseZeroCard (x2) and AnnotationSweepCard broken in turn,
 * and each mount line in JLensPanel / LensModeTabs / ReadoutGrid removed, turns this red.
 */

import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import { act, fireEvent, screen, waitFor, within } from '@testing-library/react';
import { renderWithProviders as render } from '../../test/renderWithProviders';
import { routeFetch, type FetchRoute } from '../../test/fetchRoutes';
import { JLensPanel } from './JLensPanel';
import { useJLensStore } from '../../stores/jlensStore';
import { useSystemMonitorStore } from '../../stores/systemMonitorStore';
import { READOUT_NOT_CAUSAL } from '../../config/jspaceClaims';
import { RUNG_LADDER } from '../jlens/rungLadder';
import { GATE_CLAIMS } from '../jlens/PhaseZeroCard';
import type { LensType, ReadoutResponse } from '../../types/jlens';

vi.mock('../../stores/modelsStore');
import { useModelsStore } from '../../stores/modelsStore';

const MODELS = [
  {
    id: 'm_1',
    name: 'tiny-lm',
    status: 'ready',
    repo_id: 'org/tiny-lm',
    file_path: '/data/models/tiny',
    architecture_config: { hidden_size: 64, num_hidden_layers: 4, vocab_size: 100 },
  },
];

const ARTIFACT = {
  slug: 'tiny-lm',
  directory: '/data/jlens/tiny-lm',
  lens_file: 'lens.pt',
  size_bytes: 1_000_000,
  has_config: true,
  layers: [0, 1, 2, 3],
  degenerate_layers: [],
  target_layer: null,
  intervention_records: 0,
};

function readout(types: LensType[]): ReadoutResponse {
  const layers = [0, 1, 2, 3];
  const tokens = ['The', ' capital', ' of', ' France', ' is'].map((tok, pos) => ({
    kind: 'token' as const,
    position: pos,
    token: tok,
    id: 10 + pos,
    is_generated: false,
    results: types.map((type) => ({
      type,
      top_tokens: layers.map(() => [' Paris', ' Rome']),
      top_probs: layers.map(() => [0.5, 0.2]),
    })),
  }));
  return {
    meta: {
      kind: 'meta',
      model: 'tiny-lm',
      types,
      layers_by_type: Object.fromEntries(types.map((t) => [t, layers])),
      top_n: 2,
      prompt_len: tokens.length,
    },
    tokens,
  };
}

function seed(over: Partial<ReturnType<typeof useJLensStore.getState>> = {}) {
  act(() => {
    useJLensStore.setState({
      modelId: 'm_1',
      modelRepoId: 'org/tiny-lm',
      prompt: 'The capital of France is',
      readoutPrompt: 'The capital of France is',
      artifacts: [ARTIFACT],
      ...over,
    });
  });
}

const BASE: FetchRoute[] = [{ method: 'GET', path: '/jlens/artifacts', body: [ARTIFACT] }];

beforeEach(() => {
  act(() => useJLensStore.getState().reset());
  useSystemMonitorStore.setState({ gpuList: { gpu_count: 0, gpus: [] } } as never);
  vi.spyOn(window, 'confirm').mockReturnValue(true);
  const modelsState = { models: MODELS, fetchModels: vi.fn() };
  const hook = useModelsStore as unknown as ReturnType<typeof vi.fn> & {
    getState: () => typeof modelsState;
  };
  hook.mockImplementation((selector?: (s: typeof modelsState) => unknown) =>
    selector ? selector(modelsState) : modelsState
  );
  hook.getState = () => modelsState;
});

afterEach(() => {
  vi.restoreAllMocks();
});

/** The requests one action made: everything after `from`. */
const after = (f: ReturnType<typeof routeFetch>, from: number) => f.requests().slice(from);

describe('A 88: the attention mode', () => {
  it('opens from the Attention tab and posts exactly the fields typed', async () => {
    const f = routeFetch([
      ...BASE,
      {
        method: 'POST',
        path: '/jlens/attention-readout',
        body: {
          layer: 2,
          head_dim: 16,
          lens_type: 'LOGIT_LENS',
          evidence_rung: 0,
          matrices: {
            o_proj: {
              side: 'write',
              checkpoint_key: 'model.layers.2.self_attn.o_proj.weight',
              n_heads: 4,
              heads: [
                { head: 1, component: 0, singular_value: 3.2, energy_fraction: 0.41, toward_tokens: [' Paris'], away_tokens: [' the'] },
              ],
            },
          },
        },
      },
    ]);
    render(<JLensPanel />);
    seed();
    expect(screen.queryByTestId('jlens-attention')).toBeNull();
    fireEvent.click(screen.getByRole('button', { name: /^attention$/i }));
    const card = await screen.findByTestId('jlens-attention');

    fireEvent.change(within(card).getByLabelText('Layer'), { target: { value: '2' } });
    fireEvent.change(within(card).getByLabelText(/^Heads/), { target: { value: '0, 1' } });
    const from = f.requests().length;
    fireEvent.click(within(card).getByRole('button', { name: /read attention/i }));

    await screen.findByTestId('jlens-attention-result');
    expect(after(f, from)).toEqual([
      {
        method: 'POST',
        path: '/jlens/attention-readout',
        body: { model_id: 'm_1', layer: 2, heads: [0, 1], components: 1, top_k: 8 },
      },
    ]);
    expect(screen.getByText(/head 1 c0/)).toBeTruthy();
  });
});

describe('A 90: decompose the selected readout cell', () => {
  it('sends the selected cell (layer and position) and the prompt read out, with no artifact on a logit read', async () => {
    const f = routeFetch([
      ...BASE,
      { method: 'POST', path: '/jlens/decompose', status: 202, body: { task_id: 't-dec', model_id: 'm_1', control_seed: 99, status: 'queued' } },
    ]);
    render(<JLensPanel />);
    const r = readout(['LOGIT_LENS']);
    seed({ meta: r.meta, tokens: r.tokens, lensMode: 'LOGIT_LENS', selPos: 3, selLayerIdx: 2 });
    const cell = await screen.findByTestId('jlens-decompose-cell');
    expect(within(cell).getByText('Decompose L2 · pos 3')).toBeTruthy();

    const from = f.requests().length;
    fireEvent.click(within(cell).getByRole('button', { name: /decompose this cell/i }));
    await within(cell).findByRole('button', { name: /cancel decomposition/i });
    expect(after(f, from)).toEqual([
      {
        method: 'POST',
        path: '/jlens/decompose',
        body: {
          model_id: 'm_1',
          prompt: 'The capital of France is',
          layers: [2],
          positions: [3],
          k: 8,
          gpu: 'auto',
        },
      },
    ]);
  });

  it('credits the Jacobian artifact only on a Jacobian read', async () => {
    const f = routeFetch([
      ...BASE,
      { method: 'POST', path: '/jlens/decompose', status: 202, body: { task_id: 't-dec', model_id: 'm_1', control_seed: 99, status: 'queued' } },
    ]);
    render(<JLensPanel />);
    const r = readout(['JACOBIAN_LENS', 'LOGIT_LENS']);
    seed({ meta: r.meta, tokens: r.tokens, lensMode: 'JACOBIAN_LENS', selPos: 1, selLayerIdx: 0 });
    const cell = await screen.findByTestId('jlens-decompose-cell');
    const from = f.requests().length;
    fireEvent.click(within(cell).getByRole('button', { name: /decompose this cell/i }));
    await within(cell).findByRole('button', { name: /cancel decomposition/i });
    const sent = after(f, from);
    expect(sent).toHaveLength(1);
    expect(sent[0].body).toEqual({
      model_id: 'm_1',
      prompt: 'The capital of France is',
      layers: [0],
      positions: [1],
      k: 8,
      artifact_id: 'tiny-lm',
      gpu: 'auto',
    });
  });
});

describe('A 95: the J-lens probe card', () => {
  it('pre-fills from the readout and pins, states the rungs, and posts one probe', async () => {
    const f = routeFetch([
      ...BASE,
      { method: 'POST', path: '/jlens/probe', status: 202, body: { task_id: 't-probe', model_id: 'm_1', status: 'queued' } },
    ]);
    render(<JLensPanel />);
    seed({ pinned: [' Paris', ' Rome'] });
    const card = screen.getByTestId('jlens-probe');
    fireEvent.click(within(card).getByRole('button', { name: /probe…/i }));
    fireEvent.change(within(card).getByLabelText(/^Layers/), { target: { value: '2 3' } });
    fireEvent.click(within(card).getByLabelText(/through the fitted j-lens/i));
    expect(within(card).getByTestId('jlens-probe-claims').textContent).toBe(
      `${READOUT_NOT_CAUSAL} ${RUNG_LADDER}`
    );

    const from = f.requests().length;
    fireEvent.click(within(card).getByRole('button', { name: /run probe/i }));
    await within(card).findByRole('button', { name: /cancel probe/i });
    expect(after(f, from)).toEqual([
      {
        method: 'POST',
        path: '/jlens/probe',
        body: {
          model_id: 'm_1',
          prompt: 'The capital of France is',
          tokens: [' Paris', ' Rome'],
          layers: [2, 3],
          artifact_id: 'tiny-lm',
          gpu: 'auto',
        },
      },
    ]);
  });
});

describe('A 89 and A 93: Phase 0', () => {
  const STORED_REPORT = {
    model_id: 'm_1',
    has_bands: true,
    boundaries: { workspace_start: 1, motor_start: 3 },
    derivation: 'kurtosis profile',
    control_seed: 7,
    profiles: [],
  };

  async function openPhaseZero(f: ReturnType<typeof routeFetch>) {
    render(<JLensPanel />);
    seed();
    const card = screen.getByTestId('jlens-phase-zero');
    fireEvent.click(within(card).getByRole('button', { name: /phase 0…/i }));
    await waitFor(() => expect(f.to('GET', '/jlens/artifacts/tiny-lm/gate')).toHaveLength(1));
    return card;
  }

  it('A 89: computes a band report from the typed prompts and the REQUIRED seed', async () => {
    const f = routeFetch([
      ...BASE,
      { method: 'GET', path: '/jlens/artifacts/tiny-lm/band-report', body: null },
      { method: 'GET', path: '/jlens/artifacts/tiny-lm/gate', body: null },
      { method: 'POST', path: '/jlens/band-report', status: 202, body: { task_id: 't-band', model_id: 'm_1', queue: 'extraction' } },
    ]);
    const card = await openPhaseZero(f);
    fireEvent.change(within(card).getByLabelText(/profiling prompts/i), {
      target: { value: 'The capital of France is\n\nTwo plus two is\n' },
    });
    const button = within(card).getByRole('button', { name: /compute band report/i });
    // No seed, no request: a control that cannot be reproduced is not evidence.
    expect(button).toBeDisabled();
    fireEvent.change(within(card).getByLabelText(/control seed/i), { target: { value: '20261130' } });

    const from = f.requests().length;
    fireEvent.click(button);
    await within(card).findByRole('button', { name: /cancel band report/i });
    expect(after(f, from)).toEqual([
      {
        method: 'POST',
        path: '/jlens/band-report',
        body: {
          model_id: 'm_1',
          prompts: ['The capital of France is', 'Two plus two is'],
          control_seed: 20261130,
          use_artifact: true,
          gpu: 'auto',
        },
      },
    ]);
  });

  it('A 93: refuses to record a decision without a rationale, then records the findings of the chosen decision', async () => {
    const f = routeFetch([
      ...BASE,
      { method: 'GET', path: '/jlens/artifacts/tiny-lm/band-report', body: STORED_REPORT },
      { method: 'GET', path: '/jlens/artifacts/tiny-lm/gate', body: null },
      { method: 'POST', path: '/jlens/gate', status: 202, body: { task_id: 't-gate', model_id: 'm_1', queue: 'extraction' } },
    ]);
    const card = await openPhaseZero(f);
    await within(card).findByText(/Stored: workspace_start L1/);
    expect(within(card).getByTestId('jlens-gate-claims').textContent).toContain(GATE_CLAIMS);
    expect(within(card).getByTestId('jlens-gate-claims').textContent).toContain(RUNG_LADDER);

    fireEvent.click(within(card).getByLabelText(/^GO at larger scale/));
    const record = within(card).getByRole('button', { name: /record decision/i });
    // Whitespace is not a rationale.
    fireEvent.change(within(card).getByLabelText(/rationale/i), { target: { value: '   ' } });
    expect(record).toBeDisabled();
    expect(within(card).getByTestId('jlens-gate-blocked').textContent).toMatch(/rationale is mandatory/i);
    fireEvent.click(record);
    expect(f.to('POST', '/jlens/gate')).toHaveLength(0);

    fireEvent.change(within(card).getByLabelText(/rationale/i), {
      target: { value: '  Two of five workspace claims replicated at 1B; the band is too narrow to judge.  ' },
    });
    const from = f.requests().length;
    fireEvent.click(record);
    await within(card).findByText('Recording…');
    expect(after(f, from)).toEqual([
      {
        method: 'POST',
        path: '/jlens/gate',
        body: {
          model_id: 'm_1',
          claim_set_replicated: false,
          larger_scale_indicated: true,
          rationale: 'Two of five workspace claims replicated at 1B; the band is too narrow to judge.',
          replication_report_id: null,
        },
      },
    ]);
  });

  it('A 93: GO records claim_set_replicated, and a gate with no band report to weigh is refused before the request', async () => {
    const f = routeFetch([
      ...BASE,
      { method: 'GET', path: '/jlens/artifacts/tiny-lm/band-report', body: null },
      { method: 'GET', path: '/jlens/artifacts/tiny-lm/gate', body: null },
    ]);
    const card = await openPhaseZero(f);
    fireEvent.click(within(card).getByLabelText(/^GO — the full workspace claim set/));
    fireEvent.change(within(card).getByLabelText(/rationale/i), { target: { value: 'replicated' } });
    expect(within(card).getByRole('button', { name: /record decision/i })).toBeDisabled();
    expect(within(card).getByTestId('jlens-gate-blocked').textContent).toMatch(/compute a band report first/i);
  });
});

describe('A 84: the annotation sweep', () => {
  it("offers only this model's SAEs and posts one bounded sweep", async () => {
    const sae = (id: string, model_id: string, layer: number | null) => ({
      id,
      name: id,
      model_id,
      layer,
      n_features: 16384,
      status: 'ready',
    });
    const f = routeFetch([
      ...BASE,
      {
        method: 'GET',
        path: '/saes',
        body: {
          data: [sae('sae_mine', 'm_1', 2), sae('sae_other_model', 'm_2', 2), sae('sae_no_layer', 'm_1', null)],
          pagination: { skip: 0, limit: 100, total: 3, has_more: false },
        },
      },
      { method: 'POST', path: '/jlens/annotation-sweeps', status: 202, body: { task_id: 't-sweep', sae_id: 'sae_mine', status: 'queued' } },
    ]);
    render(<JLensPanel />);
    seed();
    const card = screen.getByTestId('jlens-annotation-sweep');
    fireEvent.click(within(card).getByRole('button', { name: /sweep annotations…/i }));
    const picker = (await within(card).findByLabelText('SAE')) as HTMLSelectElement;
    await waitFor(() => expect(Array.from(picker.options).map((o) => o.value)).toEqual(['sae_mine']));
    expect(f.to('GET', '/saes')[0].path).toBe('/saes?limit=100&status=ready');

    fireEvent.change(within(card).getByLabelText('Surface'), { target: { value: 'encoder' } });
    fireEvent.change(within(card).getByLabelText('From feature'), { target: { value: '4096' } });
    fireEvent.change(within(card).getByLabelText(/^Features/), { target: { value: '512' } });
    const from = f.requests().length;
    fireEvent.click(within(card).getByRole('button', { name: /^sweep annotations$/i }));
    await within(card).findByRole('button', { name: /cancel sweep/i });
    expect(after(f, from)).toEqual([
      {
        method: 'POST',
        path: '/jlens/annotation-sweeps',
        body: { sae_id: 'sae_mine', surface: 'encoder', offset: 4096, max_features: 512, top_k: 8 },
      },
    ]);
  });
});
