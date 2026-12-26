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

const BASE: FetchRoute[] = [
  { method: 'GET', path: '/jlens/artifacts', body: [ARTIFACT] },
  // 050 FTASKS 7.4: Phase 0 lists the lens's overrides when it opens.
  { method: 'GET', path: '/jlens/overrides', body: { overrides: [] } },
];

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
    // One read by the panel's gate banner (050 7.1), one by Phase 0.
    await waitFor(() => expect(f.to('GET', '/jlens/artifacts/tiny-lm/gate')).toHaveLength(2));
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
          // ENH-016 B5: stored beside the lens the panel reads through (here the default lens).
          lens_id: 'tiny-lm',
          prompts_source: 'free text', // 053 FR-9: the prompts' provenance, stored with the report
          disjoint_from_fit_corpus: 'unknown',
        },
      },
    ]);
  });

  it('Part C gap 6: samples the band prompts from a dataset, named by the server', async () => {
    const f = routeFetch([
      ...BASE,
      { method: 'GET', path: '/jlens/artifacts/tiny-lm/band-report', body: null },
      { method: 'GET', path: '/jlens/artifacts/tiny-lm/gate', body: null },
      { method: 'POST', path: '/jlens/band-report', status: 202, body: { task_id: 't-band', model_id: 'm_1', queue: 'extraction', lens_id: 'tiny-lm' } },
    ]);
    const card = await openPhaseZero(f);
    fireEvent.change(within(card).getByLabelText(/sample from dataset/i), { target: { value: 'ds_1' } });
    fireEvent.change(within(card).getByLabelText(/prompts to sample/i), { target: { value: '60' } });
    fireEvent.change(within(card).getByLabelText(/sample seed/i), { target: { value: '7' } });
    fireEvent.change(within(card).getByLabelText(/control seed/i), { target: { value: '3' } });
    const from = f.requests().length;
    fireEvent.click(within(card).getByRole('button', { name: /compute band report/i }));
    await within(card).findByRole('button', { name: /cancel band report/i });
    expect(after(f, from)).toEqual([
      {
        method: 'POST',
        path: '/jlens/band-report',
        body: {
          model_id: 'm_1',
          dataset_id: 'ds_1',
          n_prompts: 60,
          sample_seed: 7,
          control_seed: 3,
          use_artifact: true,
          gpu: 'auto',
          lens_id: 'tiny-lm',
          disjoint_from_fit_corpus: 'unknown',
        },
      },
    ]);
  });

  it('053 FR-8: the consumer checks post exactly one request for this lens, and not_run says why', async () => {
    const f = routeFetch([
      ...BASE,
      { method: 'POST', path: '/jlens/artifacts/tiny-lm/consumer-checks', status: 202, body: {
        status: 'not_run', slug: 'tiny-lm', lens_sha256: 'abc', task_id: null, model_id: 'm_1', miserver_lens_id: null,
        reason: 'miServer is not reachable', next: [], results: {},
      } },
    ]);
    render(<JLensPanel />);
    seed();
    const card = screen.getByTestId('jlens-consumer-checks');
    fireEvent.click(within(card).getByTestId('jlens-consumer-checks-open'));
    const from = f.requests().length;
    fireEvent.click(within(card).getByTestId('jlens-consumer-checks-run'));
    await within(card).findByTestId('jlens-consumer-checks-not-run');
    expect(after(f, from)).toEqual([
      { method: 'POST', path: '/jlens/artifacts/tiny-lm/consumer-checks', body: { gpu: 'auto' } },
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
          lens_id: 'tiny-lm',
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

  const BLOCKED_GATE = {
    model_id: 'm_1',
    decision: 'NO_GO',
    rationale: 'did not replicate',
    blocking: true,
    has_bands: true,
    gate: { applies: true, slug: 'tiny-lm', decision: 'NO_GO', state: 'no_go', identity_check: 'match' },
  };
  const GRANT = {
    approval_id: 'ap_1',
    approved_at: '2026-12-10T05:00:00+00:00',
    reason: 'one ablation for the write-up',
    lens_sha256: 'a'.repeat(64),
    path_class: 'intervention',
    slug: 'tiny-lm',
    requested_by: null,
    decided_in: 'miworkbench',
    revoked_at: null,
    revoke_reason: null,
    standing: true,
  };

  it('050 7.4: overrides a blocked use with the use and the MANDATORY reason, in exactly one request, then re-reads', async () => {
    const f = routeFetch([
      ...BASE.filter((r) => r.path !== '/jlens/overrides'),
      { method: 'GET', path: '/jlens/overrides', body: { overrides: [] } },
      { method: 'GET', path: '/jlens/artifacts/tiny-lm/band-report', body: STORED_REPORT },
      { method: 'GET', path: '/jlens/artifacts/tiny-lm/gate', body: BLOCKED_GATE },
      {
        method: 'POST',
        path: '/jlens/overrides',
        status: 201,
        body: { status: 'granted', override: GRANT, gate: { ...BLOCKED_GATE.gate, override: GRANT } },
      },
    ]);
    const card = await openPhaseZero(f);
    await within(card).findByTestId('jlens-overrides-empty');
    expect(f.to('GET', '/jlens/overrides')[0].path).toBe('/jlens/overrides?slug=tiny-lm');
    expect(within(card).getByTestId('jlens-gate-state').textContent).toMatch(/NO-GO/);

    fireEvent.click(within(card).getByRole('button', { name: /override a blocked use/i }));
    const dialog = within(card).getByRole('dialog');
    const submit = within(dialog).getByRole('button', { name: /record override/i });
    expect(submit).toBeDisabled();
    fireEvent.change(within(dialog).getByLabelText('Use'), { target: { value: 'intervention' } });
    // A use and no reason: still nothing sent.
    expect(submit).toBeDisabled();
    expect(within(dialog).getByTestId('jlens-override-blocked').textContent).toMatch(/reason is mandatory/i);
    fireEvent.change(within(dialog).getByLabelText(/reason/i), { target: { value: '  one ablation for the write-up ' } });

    const from = f.requests().length;
    fireEvent.click(submit);
    await within(dialog).findByText(/override recorded/i);
    expect(after(f, from).filter((r) => r.method !== 'GET')).toEqual([
      {
        method: 'POST',
        path: '/jlens/overrides',
        body: { slug: 'tiny-lm', path_class: 'intervention', reason: 'one ablation for the write-up' },
      },
    ]);
    // The standing list and the gate are re-read after the grant.
    // + the panel's re-read (050-2 review R-1: the banner and the governed cards follow a grant made in Phase 0).
    await waitFor(() => expect(f.to('GET', '/jlens/overrides')).toHaveLength(4));
    await waitFor(() => expect(f.to('GET', '/jlens/artifacts/tiny-lm/gate')).toHaveLength(4)); // + the banner's read
  });

  it('050 7.4: lists a standing grant and revokes it with a MANDATORY reason, in exactly one request', async () => {
    let revoked = false;
    const f = routeFetch([
      ...BASE.filter((r) => r.path !== '/jlens/overrides'),
      { method: 'GET', path: '/jlens/artifacts/tiny-lm/band-report', body: STORED_REPORT },
      { method: 'GET', path: '/jlens/artifacts/tiny-lm/gate', body: BLOCKED_GATE },
      {
        method: 'POST',
        path: '/jlens/overrides/ap_1/revoke',
        body: { ...GRANT, revoked_at: '2026-12-10T06:00:00+00:00', revoke_reason: 'done', standing: false },
      },
    ]);
    // The list answers the grant until the revoke has been sent, then the revoked row.
    const inner = f.spy.getMockImplementation()!;
    f.spy.mockImplementation(async (input, init) => {
      const url = typeof input === 'string' ? input : input instanceof URL ? input.href : input.url;
      if (url.includes('/jlens/overrides/ap_1/revoke')) revoked = true;
      if (url.includes('/jlens/overrides?')) {
        await inner(input, init); // recorded as seen
        const row = revoked
          ? { ...GRANT, revoked_at: '2026-12-10T06:00:00+00:00', revoke_reason: 'done', standing: false }
          : GRANT;
        return new Response(JSON.stringify({ overrides: [row] }), {
          status: 200,
          headers: { 'Content-Type': 'application/json' },
        });
      }
      return inner(input, init);
    });

    const card = await openPhaseZero(f);
    const row = await within(card).findByTestId('jlens-override-ap_1');
    expect(within(row).getByTestId('jlens-override-state-ap_1').textContent).toBe('stands');
    fireEvent.click(within(row).getByRole('button', { name: /revoke…/i }));
    const confirm = within(row).getByRole('button', { name: /confirm revoke/i });
    expect(confirm).toBeDisabled();
    fireEvent.change(within(row).getByLabelText(/why the override ends/i), { target: { value: ' done ' } });

    const from = f.requests().length;
    fireEvent.click(confirm);
    await waitFor(() =>
      expect(within(card).getByTestId('jlens-override-state-ap_1').textContent).toMatch(/^revoked 2026-12-10T06:00/)
    );
    expect(after(f, from).filter((r) => r.method !== 'GET')).toEqual([
      { method: 'POST', path: '/jlens/overrides/ap_1/revoke', body: { reason: 'done' } },
    ]);
    // The gate is re-read after the revocation, by Phase 0 and by the panel (050-2 review R-1).
    await waitFor(() => expect(f.to('GET', '/jlens/artifacts/tiny-lm/gate')).toHaveLength(4)); // + the banner's read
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
    // 055's steering comparison lists SAEs too; the sweep's own request is the bounded one.
    expect(f.to('GET', '/saes').map((r) => r.path)).toContain('/saes?limit=100&status=ready');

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
        // 055: the panel's shown lens travels as the sweep's J-lens (never the logit lens).
        body: { sae_id: 'sae_mine', surface: 'encoder', offset: 4096, max_features: 512, top_k: 8,
          artifact_id: 'tiny-lm' },
      },
    ]);
  });
});

describe('050 7.1 and 7.2: the gate banner and the governed cards, through the mounted panel', () => {
  const NO_GO = {
    model_id: 'm_1', decision: 'NO_GO', rationale: 'did not replicate', blocking: true, has_bands: true,
    gate: { applies: true, slug: 'tiny-lm', decision: 'NO_GO', state: 'no_go', identity_check: 'match' },
  };

  it('reads the gate once, says NO-GO, blocks the sweep, and "Acknowledge ungated…" opens the dialog on that use', async () => {
    const f = routeFetch([
      ...BASE,
      { method: 'GET', path: '/jlens/artifacts/tiny-lm/gate', body: NO_GO },
    ]);
    render(<JLensPanel />);
    seed();
    const banner = await screen.findByTestId('jlens-gate-banner');
    await waitFor(() => expect(banner.dataset.form).toBe('no_go'));
    expect(f.to('GET', '/jlens/artifacts/tiny-lm/gate')).toHaveLength(1);
    const gated = screen.getByTestId('jlens-gated-annotation');
    expect(gated.dataset.blocked).toBe('true');
    expect(within(gated).getByRole('button', { name: /sweep annotations…/i })).toBeDisabled();
    fireEvent.click(within(gated).getByRole('button', { name: /acknowledge ungated/i }));
    expect((await screen.findByLabelText('Use') as HTMLSelectElement).value).toBe('annotation');
  });

  it('a standing override for the sweep opens that card only', async () => {
    routeFetch([
      ...BASE.filter((r) => r.path !== '/jlens/overrides'),
      { method: 'GET', path: '/jlens/artifacts/tiny-lm/gate', body: NO_GO },
      { method: 'GET', path: '/jlens/overrides', body: { overrides: [{
        approval_id: 'ap_2', reason: 'r', lens_sha256: 'a'.repeat(64), path_class: 'annotation', slug: 'tiny-lm',
        revoked_at: null, standing: true }] } },
    ]);
    render(<JLensPanel />);
    seed();
    await waitFor(() => expect(screen.getByTestId('jlens-gate-banner').dataset.form).toBe('overridden'));
    expect(screen.getByTestId('jlens-gated-annotation').dataset.blocked).toBe('false');
    expect(screen.getByTestId('jlens-gated-watchlist').dataset.blocked).toBe('true');
  });

  it('D-050-7: a blocked gate disables the Jacobian column\'s Steer and Swap, never the logit lens\'s', async () => {
    const f = routeFetch([
      ...BASE,
      { method: 'GET', path: '/jlens/artifacts/tiny-lm/gate', body: NO_GO },
    ]);
    render(<JLensPanel />);
    const r = readout(['JACOBIAN_LENS', 'LOGIT_LENS']);
    seed({ meta: r.meta, tokens: r.tokens, lensMode: 'JACOBIAN_LENS', selPos: 1, selLayerIdx: 0 });
    await waitFor(() => expect(screen.getByTestId('jlens-gate-banner').dataset.form).toBe('no_go'));
    const jac = screen.getByTestId('ranked-JACOBIAN_LENS');
    const jacButtons = within(jac).getAllByRole('button', { name: /^(steer|swap)$/i });
    expect(jacButtons.length).toBeGreaterThan(0);
    for (const b of jacButtons) {
      expect(b).toBeDisabled();
      expect(b.getAttribute('title')).toMatch(/blocked: its gate reads/);
    }
    const logit = screen.getByTestId('ranked-LOGIT_LENS');
    for (const b of within(logit).getAllByRole('button', { name: /^(steer|swap)$/i })) expect(b).not.toBeDisabled();
    fireEvent.click(jacButtons[0]);
    expect(f.to('POST', '/jlens/interventions')).toHaveLength(0);
  });
});

describe('050 7.5: the report picker and the identity row', () => {
  it('Phase 0 cites a report picked from the lens’s list, never a legacy one, in exactly one request', async () => {
    const report = (id: string) => ({ model_id: 'm_1', reference_commit: '581d3986', complete: true, missing: {},
      evaluation_sets: [], notes: '', results: [], report_id: id, created_at: '2026-12-10T14:00:00Z' });
    const f = routeFetch([
      ...BASE,
      { method: 'GET', path: '/jlens/artifacts/tiny-lm/band-report', body: {
        model_id: 'm_1', has_bands: true, boundaries: { workspace_start: 1 }, derivation: 'kurtosis profile', control_seed: 7, profiles: [] } },
      { method: 'GET', path: '/jlens/artifacts/tiny-lm/gate', body: null },
      { method: 'GET', path: '/jlens/artifacts/tiny-lm/replication-reports',
        body: { reports: [report('rr_new'), report('legacy-unbound')] } },
      { method: 'POST', path: '/jlens/gate', status: 202, body: { task_id: 't-gate', model_id: 'm_1', queue: 'extraction' } },
    ]);
    render(<JLensPanel />);
    seed();
    const card = screen.getByTestId('jlens-phase-zero');
    fireEvent.click(within(card).getByRole('button', { name: /phase 0…/i }));
    const picker = (await within(card).findByLabelText(/replication report/i)) as HTMLSelectElement;
    await waitFor(() => expect(Array.from(picker.options).map((o) => o.value)).toEqual(['', 'rr_new']));
    fireEvent.change(picker, { target: { value: 'rr_new' } });
    fireEvent.click(within(card).getByLabelText(/NO-GO — it did not replicate/));
    fireEvent.change(within(card).getByLabelText(/rationale/i), { target: { value: 'six sets, none replicated' } });
    fireEvent.click(within(card).getByRole('button', { name: /record decision/i }));
    await waitFor(() => expect(f.to('POST', '/jlens/gate')).toHaveLength(1));
    expect(f.to('POST', '/jlens/gate')[0].body).toMatchObject({ replication_report_id: 'rr_new' });
  });

  it('the artifact strip says the lens’s weights identity', async () => {
    const stale = { ...ARTIFACT, gate: { applies: true, slug: 'tiny-lm', state: 'stale', identity_check: 'stale' } };
    routeFetch([{ method: 'GET', path: '/jlens/artifacts', body: [stale] }, ...BASE.slice(1)]);
    render(<JLensPanel />);
    seed({ artifacts: [stale] as never });
    expect((await screen.findByTestId('jlens-artifact-identity')).textContent).toMatch(/STALE/);
  });
});

describe('050 8.1: the J-Lens Help links lead to the gate, override and replication sections of the manual', () => {
  it('Phase 0, the artifact strip, the replication card and the overrides list each link their own section', async () => {
    const stale = { ...ARTIFACT, gate: { applies: true, slug: 'tiny-lm', state: 'stale', identity_check: 'stale' } };
    routeFetch([{ method: 'GET', path: '/jlens/artifacts', body: [stale] }, ...BASE.slice(1)]);
    render(<JLensPanel />);
    seed({ artifacts: [stale] as never });
    await screen.findByTestId('jlens-artifact-identity');
    const hrefs = (id: string) => screen.queryAllByTestId(`manual-link-${id}`).map((a) => a.getAttribute('href'));
    const gate = hrefs('jlens-gate');
    expect(gate.length).toBeGreaterThanOrEqual(2); // Phase 0 and the artifact strip
    for (const h of gate) expect(h).toMatch(/core-workflow\/jlens#the-gate$/);
    const replication = hrefs('jlens-replication');
    expect(replication).toHaveLength(1);
    expect(replication[0]).toMatch(/core-workflow\/jlens#replication$/);
    // ENH-016 B3: the pass@k card sits on the panel with its own Help topic.
    expect(screen.getByTestId('jlens-passk')).toBeTruthy();
    // ENH-016 053: the consumer checks and the measured fits sit on the panel too (removal turns this red).
    expect(screen.getByTestId('jlens-consumer-checks')).toBeTruthy();
    expect(screen.getByTestId('jlens-fit-measurements')).toBeTruthy();
    expect(hrefs('jlens-pass-at-k')).toHaveLength(1);
    const card = screen.getByTestId('jlens-phase-zero');
    fireEvent.click(within(card).getByRole('button', { name: /phase 0…/i }));
    const override = await waitFor(() => {
      const found = hrefs('jlens-override');
      expect(found.length).toBeGreaterThanOrEqual(1);
      return found;
    });
    for (const h of override) expect(h).toMatch(/core-workflow\/jlens#overrides$/);
    expect(hrefs('jlens')).toHaveLength(0); // no J-Lens gate card still points at the readout page's top section
  });
});

describe('050-2 review R-1: a gate Phase 0 records reaches the banner', () => {
  it('the recorded task succeeding re-reads the panel’s gate, so the banner shows the new decision', async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    try {
      let recorded = false;
      const GO = { model_id: 'm_1', decision: 'GO', rationale: 'replicated', blocking: false, has_bands: true,
        gate: { applies: true, slug: 'tiny-lm', decision: 'GO', state: 'go', identity_check: 'match' } };
      const f = routeFetch([
        ...BASE,
        { method: 'GET', path: '/jlens/artifacts/tiny-lm/band-report', body: {
          model_id: 'm_1', has_bands: true, boundaries: { workspace_start: 1 }, derivation: 'kurtosis profile', control_seed: 7, profiles: [] } },
        { method: 'GET', path: '/jlens/artifacts/tiny-lm/gate', get body() { return recorded ? GO : null; } },
        { method: 'GET', path: '/jlens/artifacts/tiny-lm/replication-reports', body: { reports: [] } },
        { method: 'POST', path: '/jlens/gate', status: 202, body: { task_id: 't-gate', model_id: 'm_1', queue: 'extraction' } },
        { method: 'GET', path: '/models/tasks/t-gate', get body() { recorded = true; return { task_id: 't-gate', state: 'SUCCESS', ready: true, successful: true, failed: false, result: { decision: 'GO' } }; } },
      ] as FetchRoute[]);
      render(<JLensPanel />);
      seed();
      await waitFor(() => expect(screen.getByTestId('jlens-gate-banner').dataset.form).toBe('none'));
      const card = screen.getByTestId('jlens-phase-zero');
      fireEvent.click(within(card).getByRole('button', { name: /phase 0…/i }));
      await within(card).findByText(/Stored: workspace_start L1/);
      fireEvent.click(within(card).getByLabelText(/NO-GO — it did not replicate/));
      fireEvent.change(within(card).getByLabelText(/rationale/i), { target: { value: 'six sets' } });
      fireEvent.click(within(card).getByRole('button', { name: /record decision/i }));
      await waitFor(() => expect(f.to('POST', '/jlens/gate')).toHaveLength(1));
      await act(async () => { await vi.advanceTimersByTimeAsync(6000); });
      await waitFor(() => expect(screen.getByTestId('jlens-gate-banner').dataset.form).toBe('go'));
    } finally {
      vi.useRealTimers();
    }
  });
});

describe('050-2 review: the gate on the cards no earlier test drove (surviving mutations F03, F09, F12, F13, F21, R-1)', () => {
  const NO_GO = {
    model_id: 'm_1', decision: 'NO_GO', rationale: 'did not replicate', blocking: true, has_bands: true,
    gate: { applies: true, slug: 'tiny-lm', decision: 'NO_GO', state: 'no_go', identity_check: 'match' },
  };

  it('F09, F12: a Jacobian read blocks the intervention and decomposition cards; a logit-lens read leaves both open', async () => {
    routeFetch([...BASE, { method: 'GET', path: '/jlens/artifacts/tiny-lm/gate', body: NO_GO }]);
    render(<JLensPanel />);
    const r = readout(['JACOBIAN_LENS', 'LOGIT_LENS']);
    seed({ meta: r.meta, tokens: r.tokens, lensMode: 'JACOBIAN_LENS', selPos: 1, selLayerIdx: 0 });
    await waitFor(() => expect(screen.getByTestId('jlens-gate-banner').dataset.form).toBe('no_go'));
    // 055: the steering comparison is a second intervention-class card; it stays blocked under a logit-lens read,
    // because its J-lens arm uses the Jacobian lens whatever the grid shows.
    const comparison = () =>
      within(screen.getByTestId('jlens-steering-comparison-slot')).getByTestId('jlens-gated-intervention');
    const intervention = () => {
      const all = screen.getAllByTestId('jlens-gated-intervention').filter((g) => g !== comparison());
      expect(all).toHaveLength(1);
      return all[0];
    };
    expect(intervention().dataset.blocked).toBe('true');
    expect(comparison().dataset.blocked).toBe('true');
    expect(screen.getByTestId('jlens-gated-decomposition').dataset.blocked).toBe('true');
    act(() => useJLensStore.setState({ lensMode: 'LOGIT_LENS' }));
    await waitFor(() => expect(intervention().dataset.blocked).toBe('false'));
    expect(screen.getByTestId('jlens-gated-decomposition').dataset.blocked).toBe('false');
    expect(comparison().dataset.blocked).toBe('true');
  });

  it('F13: a REVOKED override does not open its use', async () => {
    routeFetch([
      ...BASE.filter((r) => r.path !== '/jlens/overrides'),
      { method: 'GET', path: '/jlens/artifacts/tiny-lm/gate', body: NO_GO },
      { method: 'GET', path: '/jlens/overrides', body: { overrides: [{
        approval_id: 'ap_3', reason: 'r', lens_sha256: 'a'.repeat(64), path_class: 'annotation', slug: 'tiny-lm',
        revoked_at: '2026-12-10T15:00:00Z' }] } },
    ]);
    render(<JLensPanel />);
    seed();
    await waitFor(() => expect(screen.getByTestId('jlens-gate-banner').dataset.form).toBe('no_go'));
    expect(screen.getByTestId('jlens-gated-annotation').dataset.blocked).toBe('true');
  });

  it('F03: a gate that does not apply to this lens governs nothing and shows no banner', async () => {
    routeFetch([...BASE, { method: 'GET', path: '/jlens/artifacts/tiny-lm/gate',
      body: { ...NO_GO, gate: { applies: false, state: 'no_go' } } }]);
    render(<JLensPanel />);
    seed();
    await waitFor(() => expect(screen.getByTestId('jlens-gated-annotation')).toBeTruthy());
    await act(async () => { await Promise.resolve(); });
    expect(screen.queryByTestId('jlens-gate-banner')).toBeNull();
    expect(screen.getByTestId('jlens-gated-annotation').dataset.blocked).toBe('false');
  });

  it('F21: a gate read that fails invents no state: no banner, nothing blocked (the server still decides)', async () => {
    const f = routeFetch([...BASE, { method: 'GET', path: '/jlens/artifacts/tiny-lm/gate', status: 500, body: { detail: 'boom' } }]);
    render(<JLensPanel />);
    seed();
    await waitFor(() => expect(f.to('GET', '/jlens/artifacts/tiny-lm/gate').length).toBeGreaterThanOrEqual(1));
    await act(async () => { await Promise.resolve(); });
    expect(screen.queryByTestId('jlens-gate-banner')).toBeNull();
    expect(screen.getByTestId('jlens-gated-annotation').dataset.blocked).toBe('false');
    expect(screen.getByTestId('jlens-gated-watchlist').dataset.blocked).toBe('false');
  });

  it('R-1: an override granted from the panel’s own dialog re-reads the gate, and the banner and card follow it', async () => {
    const GRANT = { approval_id: 'ap_9', reason: 'one sweep', lens_sha256: 'a'.repeat(64), path_class: 'annotation',
      slug: 'tiny-lm', revoked_at: null, standing: true };
    let granted = false;
    const f = routeFetch([
      ...BASE.filter((r) => r.path !== '/jlens/overrides'),
      { method: 'GET', path: '/jlens/artifacts/tiny-lm/gate', body: NO_GO },
      { method: 'GET', path: '/jlens/overrides', get body() { return { overrides: granted ? [GRANT] : [] }; } },
      { method: 'POST', path: '/jlens/overrides', status: 201,
        get body() { granted = true; return { status: 'granted', override: GRANT, gate: { ...NO_GO.gate, override: GRANT } }; } },
    ] as FetchRoute[]);
    render(<JLensPanel />);
    seed();
    const gated = await screen.findByTestId('jlens-gated-annotation');
    await waitFor(() => expect(gated.dataset.blocked).toBe('true'));
    fireEvent.click(within(gated).getByRole('button', { name: /acknowledge ungated/i }));
    const dialog = await screen.findByRole('dialog');
    fireEvent.change(within(dialog).getByLabelText(/reason/i), { target: { value: 'one sweep' } });
    fireEvent.click(within(dialog).getByRole('button', { name: /record override/i }));
    await waitFor(() => expect(f.to('POST', '/jlens/overrides')).toHaveLength(1));
    await waitFor(() => expect(screen.getByTestId('jlens-gated-annotation').dataset.blocked).toBe('false'));
    expect(screen.getByTestId('jlens-gate-banner').dataset.form).toBe('overridden');
  });
});

describe('054: the swap demonstration is mounted in the panel', () => {
  it('renders the card and lists the model\'s demos with one GET', async () => {
    const f = routeFetch([
      ...BASE,
      { method: 'GET', path: '/jlens/swap-demos', body: { demos: [], total: 0 } },
    ]);
    render(<JLensPanel />);
    seed();
    expect(await screen.findByTestId('swap-demo-card')).toBeTruthy();
    await waitFor(() =>
      expect(f.requests().filter((r) => r.method === 'GET' && r.path === '/jlens/swap-demos?model_id=m_1')).toHaveLength(1),
    );
  });
});

describe('055: the corpus band and the steering comparison are mounted in the panel', () => {
  it('the mounted cards read the band for this model repository and the comparisons for this model', async () => {
    const f = routeFetch([
      ...BASE,
      { method: 'GET', path: '/jlens/corpus-bands', body: { items: [] } },
      { method: 'GET', path: '/jlens/steering-comparisons', body: { items: [] } },
    ]);
    render(<JLensPanel />);
    seed();
    await waitFor(() => expect(f.to('GET', '/jlens/corpus-bands')).toHaveLength(1));
    expect(f.to('GET', '/jlens/corpus-bands')[0].path).toBe('/jlens/corpus-bands?target_model=org%2Ftiny-lm');
    await waitFor(() => expect(f.to('GET', '/jlens/steering-comparisons').length).toBeGreaterThanOrEqual(1));
    expect(f.to('GET', '/jlens/steering-comparisons')[0].path).toBe('/jlens/steering-comparisons?model_id=m_1');
    expect(screen.getByTestId('jlens-steering-comparison-slot')).toBeTruthy();
  });
});

describe('055 FR-2: the decompose cell prices the request before it queues', () => {
  it('posts the cell request to the price check and shows the refusal before the click', async () => {
    const f = routeFetch([
      ...BASE,
      { method: 'POST', path: '/jlens/price-check', body: {
        operation: 'decomposition', price_seconds: 7200, budget_seconds: 3600,
        setting: 'jlens_decomposition_budget_seconds', basis: 'b', within_budget: false } },
    ]);
    render(<JLensPanel />);
    const r = readout(['LOGIT_LENS']);
    seed({ meta: r.meta, tokens: r.tokens, lensMode: 'LOGIT_LENS', selPos: 3, selLayerIdx: 2 });
    const cell = await screen.findByTestId('jlens-decompose-cell');
    const line = await within(cell).findByTestId('jlens-price-line');
    expect(line.textContent).toMatch(/would be refused/);
    expect(f.to('POST', '/jlens/price-check').map((q) => q.body)).toContainEqual({
      operation: 'decomposition',
      request: { model_id: 'm_1', prompt: 'The capital of France is', layers: [2], positions: [3], k: 8 },
    });
  });
});
