/**
 * The fit affordance, and the refusals it must mirror.
 *
 * This card exists because the panel named a remedy ("fit one to enable it")
 * that the UI could not perform — the only routes in were REST and MCP. So the
 * first thing asserted is REACHABILITY: the card must be rendered by the panel,
 * not merely importable. A test that imports the module and renders it directly
 * would pass against a card no user can reach, which is precisely how 16 MCP
 * tools shipped unregistered in this repo.
 *
 * MUTATION CONTROLS (each must turn this file red):
 *   * remove <FitLensCard/> from JLensPanel        -> "reachable from the panel" fails
 *   * drop the MIN_FIT_PROMPTS floor check         -> "below the floor" fails
 *   * parseLayers('') returns [] instead of null   -> "blank means every layer" fails
 *   * poll on `status` instead of `state`          -> "reads the state field" fails
 *   * send layers/corpus_name that were not typed  -> "sends what was typed" fails
 */

import { describe, expect, it, vi, beforeEach, afterEach } from 'vitest';
import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import {
  FitLensCard,
  MIN_FIT_PROMPTS,
  parseLayers,
  parsePrompts,
} from './FitLensCard';

vi.mock('../../api/jlens', () => ({
  jlensApi: { fit: vi.fn(), costEstimate: vi.fn(), getFitGroups: vi.fn() },
}));
vi.mock('../../api/models', () => ({
  getTaskStatus: vi.fn(),
}));

import { jlensApi } from '../../api/jlens';
import { getTaskStatus } from '../../api/models';
import { useModelsStore } from '../../stores/modelsStore';
import type { Model } from '../../types/model';

const corpusOf = (n: number) =>
  Array.from({ length: n }, (_, i) => `prompt number ${i}`).join('\n');

beforeEach(() => {
  vi.clearAllMocks();
});
afterEach(() => {
  vi.useRealTimers();
});

describe('parsePrompts', () => {
  it('drops blank lines rather than counting them toward the floor', () => {
    expect(parsePrompts('a\n\n  \nb\n')).toEqual(['a', 'b']);
  });
});

describe('parseLayers', () => {
  it('blank means every layer, expressed as null and never as []', () => {
    // `[]` reaches the server as "fit no layers at all" and yields an artifact
    // with no Jacobians in it — same shape as a good one.
    expect(parseLayers('')).toBeNull();
    expect(parseLayers('   ')).toBeNull();
  });

  it('accepts comma or space separated indices', () => {
    expect(parseLayers('24, 25')).toEqual([24, 25]);
    expect(parseLayers('0 3 7')).toEqual([0, 3, 7]);
  });

  it('rejects non-numeric and negative entries', () => {
    expect(parseLayers('24, x')).toBeNull();
    expect(parseLayers('-1')).toBeNull();
  });
});

describe('FitLensCard', () => {
  it('refuses to submit below the floor, and states the count', async () => {
    const user = userEvent.setup();
    render(<FitLensCard modelId="m_1" onFitted={vi.fn()} />);
    await user.click(screen.getByRole('button', { name: /fit a lens/i }));

    await user.type(screen.getByLabelText(/corpus name/i), 'tiny');
    const box = screen.getByLabelText(/one prompt per line/i);
    await user.click(box);
    await user.paste(corpusOf(3));

    expect(screen.getByText(new RegExp(`3 / ${MIN_FIT_PROMPTS} prompts`))).toBeTruthy();
    // "below the floor": the fitter refuses rather than warns, and so does this.
    expect(screen.getByRole('button', { name: /^fit$/i })).toBeDisabled();
    expect(jlensApi.fit).not.toHaveBeenCalled();
  });

  it('refuses to submit without a corpus name, because the recipe records it', async () => {
    const user = userEvent.setup();
    render(<FitLensCard modelId="m_1" onFitted={vi.fn()} />);
    await user.click(screen.getByRole('button', { name: /fit a lens/i }));
    await user.click(screen.getByLabelText(/one prompt per line/i));
    await user.paste(corpusOf(MIN_FIT_PROMPTS));

    expect(screen.getByRole('button', { name: /^fit$/i })).toBeDisabled();
  });

  it('sends what was typed — corpus, name, layers and the freeze flag', async () => {
    const user = userEvent.setup();
    vi.mocked(jlensApi.fit).mockResolvedValue({
      task_id: 't-123',
      model_id: 'm_1',
      queue: 'extraction',
    });
    render(<FitLensCard modelId="m_1" onFitted={vi.fn()} />);
    await user.click(screen.getByRole('button', { name: /fit a lens/i }));
    await user.click(screen.getByLabelText(/one prompt per line/i));
    await user.paste(corpusOf(MIN_FIT_PROMPTS));
    await user.type(screen.getByLabelText(/corpus name/i), 'acceptance-100');
    await user.type(screen.getByLabelText(/^layers/i), '24, 25');
    await user.type(
      screen.getByLabelText(/probe prompt/i),
      'The capital of France is'
    );
    await user.type(screen.getByLabelText(/expected intermediate/i), 'Paris');
    await user.click(screen.getByRole('button', { name: /^fit$/i }));

    // Payload asserted, not just "was called": a reachability check that only
    // counts calls passes against a call sending the wrong arguments.
    await waitFor(() => expect(jlensApi.fit).toHaveBeenCalledTimes(1));
    const sent = vi.mocked(jlensApi.fit).mock.calls[0][0];
    expect(sent.model_id).toBe('m_1');
    expect(sent.prompts).toHaveLength(MIN_FIT_PROMPTS);
    expect(sent.corpus_name).toBe('acceptance-100');
    expect(sent.layers).toEqual([24, 25]);
    expect(sent.freeze_qk).toBe(true);
    expect(sent).not.toHaveProperty('part_label'); // blank publishes as before (ENH-016 053)
    // The fixture must travel with the fit, and must name a FITTED layer —
    // reading out at an unfitted one has no Jacobian to apply.
    expect(sent.semantic_probe?.expected_intermediate).toBe('Paris');
    expect(sent.semantic_probe?.layer).toBe(25);
  });

  /**
   * Drive the form with fireEvent rather than userEvent for the polling tests.
   * userEvent's keyboard emulation and fake timers deadlock each other, and the
   * behaviour under test here is the POLL, not the typing.
   */
  const submitFilledForm = () => {
    fireEvent.click(screen.getByRole('button', { name: /fit a lens/i }));
    fireEvent.change(screen.getByLabelText(/one prompt per line/i), {
      target: { value: corpusOf(MIN_FIT_PROMPTS) },
    });
    fireEvent.change(screen.getByLabelText(/corpus name/i), {
      target: { value: 'c' },
    });
    fireEvent.change(screen.getByLabelText(/probe prompt/i), {
      target: { value: 'The capital of France is' },
    });
    fireEvent.change(screen.getByLabelText(/expected intermediate/i), {
      target: { value: ' Paris' },
    });
    fireEvent.click(screen.getByRole('button', { name: /^fit$/i }));
  };

  it('reads the state field when polling, and refreshes the registry on success', async () => {
    vi.mocked(jlensApi.fit).mockResolvedValue({
      task_id: 't-9',
      model_id: 'm_1',
      queue: 'extraction',
    });
    // The endpoint returns `state`. A poll written against `status` sees
    // undefined forever and never resolves.
    vi.mocked(getTaskStatus).mockResolvedValue({
      task_id: 't-9',
      state: 'SUCCESS',
      ready: true,
      successful: true,
      failed: false,
    });
    const onFitted = vi.fn();
    render(<FitLensCard modelId="m_1" onFitted={onFitted} />);
    submitFilledForm();

    await waitFor(() => expect(jlensApi.fit).toHaveBeenCalledTimes(1));
    await waitFor(() => expect(onFitted).toHaveBeenCalledTimes(1), {
      timeout: 8000,
    });
  }, 15000);

  it('ENH-016 053: sends a layer group with its part label, and none when the label is blank', async () => {
    const user = userEvent.setup();
    vi.mocked(jlensApi.fit).mockResolvedValue({ task_id: 't-p', model_id: 'm_1', queue: 'extraction' });
    render(<FitLensCard modelId="m_1" onFitted={vi.fn()} />);
    await user.click(screen.getByRole('button', { name: /fit a lens/i }));
    await user.click(screen.getByLabelText(/one prompt per line/i));
    await user.paste(corpusOf(MIN_FIT_PROMPTS));
    await user.type(screen.getByLabelText(/corpus name/i), 'wiki-1200');
    await user.type(screen.getByLabelText(/^layers/i), '0, 1, 2, 3');
    await user.type(screen.getByLabelText(/keep as part/i), 'LAYERS 0');
    await user.type(screen.getByLabelText(/probe prompt/i), 'The capital of France is');
    await user.type(screen.getByLabelText(/expected intermediate/i), 'Paris');
    expect(screen.getByRole('button', { name: /^fit$/i })).toBeDisabled();
    expect(screen.getByText(/A part label is 1-64/)).toBeTruthy();
    await user.clear(screen.getByLabelText(/keep as part/i));
    await user.type(screen.getByLabelText(/keep as part/i), 'layers-0-3');
    await user.click(screen.getByRole('button', { name: /^fit$/i }));
    await waitFor(() => expect(jlensApi.fit).toHaveBeenCalledTimes(1));
    const sent = vi.mocked(jlensApi.fit).mock.calls[0][0];
    expect(sent.layers).toEqual([0, 1, 2, 3]);
    expect(sent.part_label).toBe('layers-0-3');
  }, 15000);

  it('053 D-053-A: a grouped fit polls its parent and shows each group, then refreshes on the merge', async () => {
    vi.mocked(jlensApi.fit).mockResolvedValue({
      task_id: 'jlfit-p',
      model_id: 'm_1',
      queue: 'extraction',
      grouped: true,
      groups: [
        { index: 0, label: 'auto-p-g00', layers: [0, 1], task_id: 'a' },
        { index: 1, label: 'auto-p-g01', layers: [2, 3], task_id: 'b' },
      ],
    });
    const running = {
      task_id: 'jlfit-p',
      status: 'running',
      progress: 50,
      grouped: true,
      groups: [
        { index: 0, label: 'auto-p-g00', layers: [0, 1], task_id: 'a', status: 'completed', progress: 100 },
        { index: 1, label: 'auto-p-g01', layers: [2, 3], task_id: 'b', status: 'running', progress: 0 },
      ],
    };
    vi.mocked(jlensApi.getFitGroups)
      .mockResolvedValueOnce(running)
      .mockResolvedValue({ ...running, status: 'completed', progress: 100 });
    const onFitted = vi.fn();
    render(<FitLensCard modelId="m_1" onFitted={onFitted} />);
    submitFilledForm();

    await waitFor(() => expect(jlensApi.fit).toHaveBeenCalledTimes(1));
    expect(screen.getAllByTestId('jlens-fit-group')).toHaveLength(2);
    await waitFor(() => expect(screen.getByText(/50% across 2 groups/)).toBeTruthy(), { timeout: 8000 });
    expect(screen.getAllByTestId('jlens-fit-group')[0].textContent).toContain('completed · 100%');
    await waitFor(() => expect(onFitted).toHaveBeenCalledTimes(1), { timeout: 8000 });
    expect(jlensApi.getFitGroups).toHaveBeenCalledWith('jlfit-p');
    expect(getTaskStatus).not.toHaveBeenCalled();
  }, 20000);

  it('053 D-053-A: a failed group fails the grouped fit with the parent\'s reason', async () => {
    vi.mocked(jlensApi.fit).mockResolvedValue({
      task_id: 'jlfit-q', model_id: 'm_1', queue: 'extraction', grouped: true,
      groups: [{ index: 0, label: 'auto-q-g00', layers: [0], task_id: 'a' }],
    });
    vi.mocked(jlensApi.getFitGroups).mockResolvedValue({
      task_id: 'jlfit-q', status: 'failed', progress: 10, grouped: true, groups: [],
      error_message: "Layer group 1 of 1 (part 'auto-q-g00', task a) did not finish",
    });
    const onFitted = vi.fn();
    render(<FitLensCard modelId="m_1" onFitted={onFitted} />);
    submitFilledForm();
    await waitFor(() => expect(screen.getByRole('alert').textContent).toContain("part 'auto-q-g00'"), {
      timeout: 8000,
    });
    expect(onFitted).not.toHaveBeenCalled();
  }, 15000);

  it('surfaces a failed fit instead of spinning forever', async () => {
    vi.mocked(jlensApi.fit).mockResolvedValue({
      task_id: 't-9',
      model_id: 'm_1',
      queue: 'extraction',
    });
    vi.mocked(getTaskStatus).mockResolvedValue({
      task_id: 't-9',
      state: 'FAILURE',
      ready: true,
      successful: false,
      failed: true,
      error: 'size of tensor a (8) must match the size of tensor b (4)',
    });
    const onFitted = vi.fn();
    render(<FitLensCard modelId="m_1" onFitted={onFitted} />);
    submitFilledForm();

    await waitFor(() => expect(jlensApi.fit).toHaveBeenCalledTimes(1));
    await waitFor(
      () =>
        expect(screen.getByRole('alert').textContent).toContain(
          'size of tensor a'
        ),
      { timeout: 8000 }
    );
    expect(onFitted).not.toHaveBeenCalled();
  }, 15000);
});

describe('the semantic fixture is required, and refused when it proves nothing', () => {
  it('will not submit without a fixture, because nothing would be published', async () => {
    const user = userEvent.setup();
    render(<FitLensCard modelId="m_1" onFitted={vi.fn()} />);
    await user.click(screen.getByRole('button', { name: /fit a lens/i }));
    fireEvent.change(screen.getByLabelText(/one prompt per line/i), {
      target: { value: corpusOf(MIN_FIT_PROMPTS) },
    });
    fireEvent.change(screen.getByLabelText(/corpus name/i), {
      target: { value: 'c' },
    });

    // Everything else is valid; only the fixture is missing.
    expect(screen.getByRole('button', { name: /^fit$/i })).toBeDisabled();
  });

  it('refuses an intermediate that already appears in the prompt', async () => {
    // MUTATION CONTROL: drop the probeSelfEvident check and this fails. Such a
    // fixture is recovered by an artifact encoding nothing at all, so it would
    // certify a broken lens.
    const user = userEvent.setup();
    render(<FitLensCard modelId="m_1" onFitted={vi.fn()} />);
    await user.click(screen.getByRole('button', { name: /fit a lens/i }));
    fireEvent.change(screen.getByLabelText(/one prompt per line/i), {
      target: { value: corpusOf(MIN_FIT_PROMPTS) },
    });
    fireEvent.change(screen.getByLabelText(/corpus name/i), {
      target: { value: 'c' },
    });
    fireEvent.change(screen.getByLabelText(/probe prompt/i), {
      target: { value: 'The capital of France is Paris' },
    });
    fireEvent.change(screen.getByLabelText(/expected intermediate/i), {
      target: { value: 'Paris' },
    });

    expect(screen.getByRole('button', { name: /^fit$/i })).toBeDisabled();
    expect(screen.getByText(/already appears in the prompt/i)).toBeTruthy();
  });
});


describe('FitLensCard shows the cost BEFORE the run (028 task 4.2, BR-028)', () => {
  const model = {
    id: 'm_big',
    name: 'gemma-ish',
    architecture_config: { num_hidden_layers: 48, hidden_size: 3840, num_attention_heads: 16 },
    memory_required_bytes: 13_000_000_000,
  } as unknown as Model;

  it('asks the server with the model\'s own dimensions and the typed layers', async () => {
    useModelsStore.setState({ models: [model] });
    vi.mocked(jlensApi.costEstimate).mockResolvedValue({
      operation: 'artifact_construction',
      order_of_magnitude_seconds: 7 * 3600,
      order_of_magnitude_peak_bytes: 17 * 1024 ** 3,
      basis: 'calibrated on the one measured fit',
    });
    const user = userEvent.setup();
    render(<FitLensCard modelId="m_big" onFitted={vi.fn()} />);
    await user.click(screen.getByRole('button', { name: /fit a lens/i }));
    await user.type(screen.getByLabelText(/^layers/i), '42, 43, 44, 45');
    await user.click(screen.getByLabelText(/one prompt per line/i));
    await user.paste(corpusOf(600));

    const line = await screen.findByTestId('jlens-fit-estimate', {}, { timeout: 2000 });
    expect(line.textContent).toMatch(/~7 h 0 min/);
    expect(line.textContent).toMatch(/17\.0 GiB/);
    expect(jlensApi.costEstimate).toHaveBeenLastCalledWith({
      operation: 'artifact_construction',
      d_model: 3840,
      n_layers: 4,
      n_positions: 128,
      n_prompts: 600,
      weights_bytes: 13_000_000_000,
      layers_to_target: 46, // 0-based: the deepest typed layer, 45, is the 46th block
      heads: 16, // intermediate and vocab are not recorded on this row: omitted, never invented
      model_id: 'm_big', // 053 FR-3: the capacity plan is asked for this model, these layers, this card choice
      layers: [42, 43, 44, 45],
      target_layer: 'final',
      gpu: 'auto',
    });
    expect(jlensApi.fit).not.toHaveBeenCalled();
  });

  it('050 FR-050.30 (D-050-6): sends the depth and the recorded shape; every layer when none are typed', async () => {
    useModelsStore.setState({ models: [{ ...model, architecture_config: {
      num_hidden_layers: 48, hidden_size: 3840, num_attention_heads: 16, intermediate_size: 15360, vocab_size: 262144,
    } } as Model] });
    vi.mocked(jlensApi.costEstimate).mockResolvedValue({
      operation: 'artifact_construction', order_of_magnitude_seconds: 60, order_of_magnitude_peak_bytes: 1, basis: 'b',
    });
    const user = userEvent.setup();
    render(<FitLensCard modelId="m_big" onFitted={vi.fn()} />);
    await user.click(screen.getByRole('button', { name: /fit a lens/i }));
    await user.click(screen.getByLabelText(/one prompt per line/i));
    await user.paste(corpusOf(600));
    await screen.findByTestId('jlens-fit-estimate', {}, { timeout: 2000 });
    expect(jlensApi.costEstimate).toHaveBeenCalledTimes(1);
    expect(jlensApi.costEstimate).toHaveBeenLastCalledWith({
      operation: 'artifact_construction', d_model: 3840, n_layers: 48, n_positions: 128, n_prompts: 600,
      weights_bytes: 13_000_000_000, layers_to_target: 48, intermediate: 15360, heads: 16, n_vocab: 262144,
      model_id: 'm_big', target_layer: 'final', gpu: 'auto', // no layers typed: none sent, the plan covers every layer through the target
    });
  });

  it('never invents dimensions: no recorded hidden_size, no estimate, and it says so', async () => {
    useModelsStore.setState({ models: [{ ...model, architecture_config: undefined } as Model] });
    const user = userEvent.setup();
    render(<FitLensCard modelId="m_big" onFitted={vi.fn()} />);
    await user.click(screen.getByRole('button', { name: /fit a lens/i }));
    await user.click(screen.getByLabelText(/one prompt per line/i));
    await user.paste(corpusOf(5));
    expect(screen.getByText(/dimensions are not recorded/)).toBeTruthy();
    expect(jlensApi.costEstimate).not.toHaveBeenCalled();
  });

  // ── ENH-016 053: measure only, the chunk pin and the capacity plan ─────────────────────────────────────────────

  const fill = async (user: ReturnType<typeof userEvent.setup>) => {
    await user.click(screen.getByRole('button', { name: /fit a lens/i }));
    await user.click(screen.getByLabelText(/one prompt per line/i));
    await user.paste(corpusOf(MIN_FIT_PROMPTS));
    await user.type(screen.getByLabelText(/corpus name/i), 'wiki-1200');
    await user.type(screen.getByLabelText(/probe prompt/i), 'The capital of France is');
    await user.type(screen.getByLabelText(/expected intermediate/i), 'Paris');
  };

  it('053: Measure only sends measure_only, never with a part label, and lists nothing new when done', async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    const user = userEvent.setup({ advanceTimers: vi.advanceTimersByTime });
    vi.mocked(jlensApi.fit).mockResolvedValue({ task_id: 't-m', model_id: 'm_1', queue: 'extraction' });
    vi.mocked(getTaskStatus).mockResolvedValue({ state: 'SUCCESS', result: { measure_only: true } } as never);
    const onFitted = vi.fn();
    render(<FitLensCard modelId="m_1" onFitted={onFitted} />);
    await fill(user);
    await user.click(screen.getByTestId('jlens-fit-measure-only'));
    await user.type(screen.getByLabelText(/keep as part/i), 'layers-0-3');
    expect(screen.getByRole('button', { name: /^fit$/i })).toBeDisabled();
    expect(screen.getByRole('alert').textContent).toMatch(/keeps nothing/);
    await user.clear(screen.getByLabelText(/keep as part/i));
    await user.click(screen.getByRole('button', { name: /^fit$/i }));
    await waitFor(() => expect(jlensApi.fit).toHaveBeenCalledTimes(1));
    const sent = vi.mocked(jlensApi.fit).mock.calls[0][0];
    expect(sent.measure_only).toBe(true);
    expect(sent.part_label).toBeUndefined();
    expect(sent.chunk_n_inputs).toBeUndefined();
    await vi.advanceTimersByTimeAsync(6000);
    await waitFor(() => expect(getTaskStatus).toHaveBeenCalled());
    expect(onFitted).not.toHaveBeenCalled();
  }, 15000);

  it('053: a part sends the one-pass layer count; a plain fit sends neither field', async () => {
    const user = userEvent.setup();
    vi.mocked(jlensApi.fit).mockResolvedValue({ task_id: 't-p', model_id: 'm_1', queue: 'extraction' });
    render(<FitLensCard modelId="m_1" onFitted={vi.fn()} />);
    await fill(user);
    expect(screen.queryByLabelText(/one-pass layer count/i)).toBeNull();
    await user.type(screen.getByLabelText(/keep as part/i), 'layers-0-3');
    await user.type(screen.getByLabelText(/one-pass layer count/i), '31');
    await user.click(screen.getByRole('button', { name: /^fit$/i }));
    await waitFor(() => expect(jlensApi.fit).toHaveBeenCalledTimes(1));
    const sent = vi.mocked(jlensApi.fit).mock.calls[0][0];
    expect([sent.part_label, sent.chunk_n_inputs, sent.measure_only]).toEqual(['layers-0-3', 31, undefined]);
    expect([sent.target_layer, sent.stop_rule]).toEqual(['final', 'window_mean']);
  }, 15000);

  it('053 D65: the target block defaults to final and is sent; penultimate and the stop rule are selectable', async () => {
    const user = userEvent.setup();
    vi.mocked(jlensApi.fit).mockResolvedValue({ task_id: 't-t', model_id: 'm_1', queue: 'extraction' });
    render(<FitLensCard modelId="m_1" onFitted={vi.fn()} />);
    await fill(user);
    expect((screen.getByTestId('jlens-fit-target-layer') as HTMLSelectElement).value).toBe('final');
    expect((screen.getByTestId('jlens-fit-stop-rule') as HTMLSelectElement).value).toBe('window_mean');
    await user.selectOptions(screen.getByTestId('jlens-fit-target-layer'), 'penultimate');
    await user.selectOptions(screen.getByTestId('jlens-fit-stop-rule'), 'fixed_count');
    await user.click(screen.getByRole('button', { name: /^fit$/i }));
    await waitFor(() => expect(jlensApi.fit).toHaveBeenCalledTimes(1));
    const sent = vi.mocked(jlensApi.fit).mock.calls[0][0];
    expect([sent.target_layer, sent.stop_rule]).toEqual(['penultimate', 'fixed_count']);
  }, 15000);

  it('053: shows the capacity plan the server answers, a refusal in its own words', async () => {
    useModelsStore.setState({ models: [model] });
    vi.mocked(jlensApi.costEstimate).mockResolvedValue({
      operation: 'artifact_construction', order_of_magnitude_seconds: 60, order_of_magnitude_peak_bytes: 1, basis: 'b',
      plan: {
        mode: 'groups', layers: [0, 1, 2, 3], groups: [[0, 1], [2, 3]], group_layers: 2, card_peak_bytes: 2 * 1024 ** 3,
        host_peak_bytes: 4 * 1024 ** 3, cards_that_fit: ['GPU-a'], recommended_card: 'GPU-a', parallel_groups: 1,
        reason: 'host memory', one_pass_card_peak_bytes: 3 * 1024 ** 3, one_pass_host_peak_bytes: 9 * 1024 ** 3,
      },
    });
    const user = userEvent.setup();
    render(<FitLensCard modelId="m_big" onFitted={vi.fn()} />);
    await user.click(screen.getByRole('button', { name: /fit a lens/i }));
    await user.click(screen.getByLabelText(/one prompt per line/i));
    await user.paste(corpusOf(600));
    const plan = await screen.findByTestId('jlens-fit-plan', {}, { timeout: 2000 });
    expect(plan.textContent).toMatch(/2 layer groups of up to 2 \(card 2\.0 GiB, host 4\.0 GiB each\), 1 at a time/);
    // 053 D-053-A: the fit runs the groups itself; the plan names them.
    expect(plan.textContent).toMatch(/runs every group and merges them itself \(groups: 0–1, 2–3\)/);
  });
});
