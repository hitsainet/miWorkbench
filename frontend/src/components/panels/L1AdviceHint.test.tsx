/**
 * The λ help reads the server's advice (057 FR-057.1, finding N1): one GET to /api/v1/training/l1-advice with the
 * architecture and both widths, the advised value shown, an empty field filled with it, "Use" sets it.
 */
import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import { fireEvent, render, screen, waitFor } from '@testing-library/react';

import { L1AdviceHint } from './L1AdviceHint';

const ADVICE = {
  architecture: 'standard_anthropic', d_model: 64, latent_dim: 256, default: 0.078125,
  warn_below: 0.0078125, warn_above: 0.78125, formula: '5 / d_model', source: 'paper',
};

describe('L1AdviceHint', () => {
  let fetchMock: ReturnType<typeof vi.fn>;

  beforeEach(() => {
    fetchMock = vi.fn(async () => new Response(JSON.stringify(ADVICE), {
      status: 200, headers: { 'Content-Type': 'application/json' },
    }));
    vi.stubGlobal('fetch', fetchMock);
  });
  afterEach(() => vi.unstubAllGlobals());

  it('reads the route once with the architecture and widths, and shows the advice', async () => {
    const onUse = vi.fn();
    render(<L1AdviceHint architecture="standard_anthropic" dModel={64} latentDim={256} value={5} onUse={onUse} />);
    await screen.findByTestId('l1-advice');
    expect(fetchMock).toHaveBeenCalledTimes(1);
    const url = new URL(String(fetchMock.mock.calls[0][0]), 'http://x');
    expect(url.pathname).toBe('/api/v1/training/l1-advice');
    expect(Object.fromEntries(url.searchParams)).toEqual(
      { architecture: 'standard_anthropic', d_model: '64', latent_dim: '256' });
    expect(screen.getByTestId('l1-advice').textContent).toContain('0.0781');
    expect(screen.getByTestId('l1-advice').textContent).toContain('outside that range');
    expect(onUse).not.toHaveBeenCalled();
    fireEvent.click(screen.getByText('Use'));
    expect(onUse).toHaveBeenCalledWith(0.078125);
  });

  it('fills an empty field with the advised value', async () => {
    const onUse = vi.fn();
    render(<L1AdviceHint architecture="standard_anthropic" dModel={64} latentDim={256} value={undefined} onUse={onUse} />);
    await waitFor(() => expect(onUse).toHaveBeenCalledWith(0.078125));
  });
});
