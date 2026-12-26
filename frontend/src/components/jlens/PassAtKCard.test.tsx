/**
 * ENH-016 B3: the pass@k card — the acceptance gate as recorded, the table per set for both lenses, a failed set with
 * its reason, and one start request with its payload.
 */
import { describe, expect, it, vi } from 'vitest';
import { fireEvent, render, screen } from '@testing-library/react';

import { PassAtKCard } from './PassAtKCard';
import type { JLensPassAtKAnswer } from '../../types/jlens';

const FIG = (p1: number, p5: number, p10: number, auc: number) => ({
  pass_at_1: p1, pass_at_5: p5, pass_at_10: p10, auc, items: 93,
});

const ANSWER: JLensPassAtKAnswer = {
  slug: 'tiny-lm',
  acceptance: {
    rule: 'PASS iff ...', set: 'multihop', k: 10, jlens_pass_at_10: 0.71, logit_pass_at_10: 0.22, passed: true,
  },
  report: {
    slug: 'tiny-lm',
    lens_sha256: 'abc',
    eval_sets_commit: '581d398613e5602a5af361e1c34d3a92ea82ba8e',
    layers: [0, 1, 2],
    created_at: '2026-12-12T16:00:00Z',
    gate: null,
    sets: {
      multihop: {
        status: 'measured',
        record: { name: 'multihop', commit: '581d3986', sha256: 's', rows: 93, readout: 'token_before_target' },
        lenses: { jlens: FIG(0.4, 0.6, 0.71, 0.55), logit: FIG(0.1, 0.15, 0.22, 0.12) },
      },
      poetry: {
        status: 'failed',
        reason: 'ValueError: no newline',
        record: { name: 'poetry', commit: '581d3986', sha256: 's', rows: 98, readout: 'last_newline' },
      },
    },
  },
};

function makeApi(answer: JLensPassAtKAnswer = ANSWER) {
  return {
    getPassAtK: vi.fn().mockResolvedValue(answer),
    startPassAtK: vi.fn().mockResolvedValue({
      task_id: 'task-0123456789', slug: 'tiny-lm', model_id: 'm', sets: [], eval_sets_commit: 'x', queue: 'extraction',
    }),
  };
}

describe('PassAtKCard (ENH-016 B3)', () => {
  it('shows the recorded acceptance gate and both lenses per set, and a failed set with its reason', async () => {
    const api = makeApi();
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    render(<PassAtKCard modelId="m" slug="tiny-lm" api={api as any} taskStatus={vi.fn()} />);
    const gate = await screen.findByTestId('jlens-passk-acceptance');
    expect(gate.textContent).toMatch(/multihop pass@10\): lens 0\.710 vs logit lens 0\.220 — accepted/);
    expect(api.getPassAtK).toHaveBeenCalledWith('tiny-lm');
    const jrow = screen.getByTestId('jlens-passk-row-multihop-J-lens');
    expect(jrow.textContent).toContain('0.400');
    expect(jrow.textContent).toContain('0.710');
    expect(screen.getByTestId('jlens-passk-row-multihop-logit lens').textContent).toContain('0.220');
    expect(screen.getByTestId('jlens-passk-failed-poetry').textContent).toMatch(/no newline/);
  });

  it('says "not measured" and "no gate" rather than drawing zeros', async () => {
    const api = makeApi({ slug: 'tiny-lm', report: null, acceptance: null });
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    render(<PassAtKCard modelId="m" slug="tiny-lm" api={api as any} taskStatus={vi.fn()} />);
    expect(await screen.findByTestId('jlens-passk-none')).toBeTruthy();
    expect(screen.getByTestId('jlens-passk-acceptance-none')).toBeTruthy();
  });

  it('a rejected gate reads "not accepted"', async () => {
    const api = makeApi({ ...ANSWER, acceptance: { ...ANSWER.acceptance!, passed: false, jlens_pass_at_10: 0.1 } });
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    render(<PassAtKCard modelId="m" slug="tiny-lm" api={api as any} taskStatus={vi.fn()} />);
    expect((await screen.findByTestId('jlens-passk-acceptance')).textContent).toMatch(/not accepted/);
  });

  it('start sends exactly one request with the slug and GPU', async () => {
    const api = makeApi();
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    render(<PassAtKCard modelId="m" slug="tiny-lm" api={api as any} taskStatus={vi.fn().mockResolvedValue({ state: 'PENDING' })} />);
    await screen.findByTestId('jlens-passk-acceptance');
    fireEvent.click(screen.getByTestId('jlens-passk-open'));
    fireEvent.click(screen.getByRole('button', { name: /measure pass@k/i }));
    await screen.findByTestId('jlens-passk-running');
    expect(api.startPassAtK).toHaveBeenCalledTimes(1);
    expect(api.startPassAtK).toHaveBeenCalledWith({ slug: 'tiny-lm', gpu: 'auto' });
  });

  it('is blocked without a lens', async () => {
    const api = makeApi();
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    render(<PassAtKCard modelId="m" slug="" api={api as any} taskStatus={vi.fn()} />);
    fireEvent.click(screen.getByTestId('jlens-passk-open'));
    expect(screen.getByRole('button', { name: /measure pass@k/i })).toBeDisabled();
    expect(api.getPassAtK).not.toHaveBeenCalled();
  });

  it('keeps the GPU select and the start button closed until asked (the panel keeps selects out of its scroller)', async () => {
    const api = makeApi();
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    render(<PassAtKCard modelId="m" slug="tiny-lm" api={api as any} taskStatus={vi.fn()} />);
    await screen.findByTestId('jlens-passk-acceptance');
    expect(screen.queryByRole('combobox')).toBeNull();
    expect(screen.queryByRole('button', { name: /measure pass@k/i })).toBeNull();
    fireEvent.click(screen.getByTestId('jlens-passk-open'));
    expect(screen.getByRole('combobox', { name: 'GPU' })).toBeTruthy();
  });
});

/** 057 FR-057.27. CONTROLS: drop the interval span in GateLine; drop the <SixSets/> render. */
describe('PassAtKCard paired interval and six-set figures (057 FR-057.27)', () => {
  const interval = (diff: number, low: number, high: number) => ({
    diff, low, high, n: 93, resamples: 2000, alpha: 0.05, seed: 0, method: 'paired_percentile_bootstrap/1',
    excludes_zero: low > 0,
  });
  const gate = {
    rule: 'PASS iff the lower bound ...', set: 'multihop', k: 10, jlens_pass_at_10: 0.5, logit_pass_at_10: 0.48,
    passed: false, interval: interval(0.02, -0.03, 0.07),
    six_sets: {
      multihop: { status: 'measured', jlens_pass_at_10: 0.5, logit_pass_at_10: 0.48, items: 93,
        interval: interval(0.02, -0.03, 0.07) },
      poetry: { status: 'failed' },
    },
  };

  it('shows the gate interval (diff, low, high, excludes 0) and every set beside it', async () => {
    const answer = { ...ANSWER, acceptance: gate, report: { ...ANSWER.report!, gate } };
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    render(<PassAtKCard modelId="m" slug="tiny-lm" api={makeApi(answer) as any} taskStatus={vi.fn()} />);
    const line = await screen.findByTestId('jlens-passk-acceptance-interval');
    expect(line).toHaveTextContent('paired difference +0.020, 95% interval [-0.030, +0.070] (includes 0; 93 items');
    expect(screen.getByTestId('jlens-passk-acceptance')).toHaveTextContent('not accepted');
    expect(screen.getByTestId('jlens-passk-six-multihop')).toHaveTextContent('0.500');
    expect(screen.getByTestId('jlens-passk-six-multihop')).toHaveTextContent('[-0.030, +0.070]');
    expect(screen.getByTestId('jlens-passk-six-poetry')).toHaveTextContent('failed');
  });

  it('a gate recorded under the old rule says so instead of inventing an interval', async () => {
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    render(<PassAtKCard modelId="m" slug="tiny-lm" api={makeApi() as any} taskStatus={vi.fn()} />);
    expect(await screen.findByTestId('jlens-passk-acceptance-old-rule')).toHaveTextContent('old rule');
    expect(screen.queryByTestId('jlens-passk-six-sets')).toBeNull();
  });
});
