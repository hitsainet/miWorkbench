/**
 * 050 FTASKS 7.1 and 7.2 (FR-050.18): the banner's six forms, and the governed card's run button disabled in exactly
 * the three blocking states (none, NO-GO, stale) and not when a standing override covers its use.
 */
import { describe, expect, it, vi } from 'vitest';
import { fireEvent, render, screen } from '@testing-library/react';

import { GateBanner } from './GateBanner';
import { GatedCard } from './GatedCard';
import { GateContext, type GateView } from './gateState';
import type { JLensGateBlock, JLensPathClass } from '../../types/jlens';

const block = (state: JLensGateBlock['state'], extra: Partial<JLensGateBlock> = {}): JLensGateBlock => ({
  applies: true,
  slug: 'tiny-lm',
  state,
  ...extra,
});

const CASES: [string, JLensGateBlock | null, JLensPathClass[], RegExp, boolean][] = [
  ['none', null, [], /no decision recorded/i, true],
  ['go', block('go'), [], /^Gate: GO\.$/, false],
  ['no_go', block('no_go'), [], /NO-GO/, true],
  ['go_at_larger_scale', block('go_at_larger_scale', { note: 'Measured on a smaller model than the claim needs.' }), [],
    /GO at larger scale\. Measured on a smaller model/, false],
  ['stale', block('stale', { stale_reason: 'weights_changed' }), [], /stale — the model weights changed/, true],
  ['overridden', block('no_go'), ['intervention'], /overridden for Interventions/, false],
];

function renderWith(gate: JLensGateBlock | null, standing: JLensPathClass[], acknowledge = vi.fn()) {
  const view: GateView = { slug: 'tiny-lm', gate, standing, acknowledge };
  render(
    <GateContext.Provider value={view}>
      <GateBanner slug="tiny-lm" gate={gate} standing={standing} />
      <GatedCard use="intervention">
        <button type="button">Run intervention</button>
      </GatedCard>
    </GateContext.Provider>
  );
  return acknowledge;
}

describe('GateBanner and GatedCard (050 7.1, 7.2)', () => {
  it.each(CASES)('form %s: says it, and the run button is disabled only in a blocking state', (form, gate, standing, text, disabled) => {
    renderWith(gate, standing);
    const banner = screen.getByTestId('jlens-gate-banner');
    expect(banner.dataset.form).toBe(form);
    expect(banner.textContent).toMatch(text);
    const run = screen.getByRole('button', { name: 'Run intervention' });
    if (disabled) {
      expect(run).toBeDisabled();
      expect(screen.getByRole('button', { name: /acknowledge ungated/i })).toBeEnabled();
    } else {
      expect(run).toBeEnabled();
      expect(screen.queryByRole('button', { name: /acknowledge ungated/i })).toBeNull();
    }
  });

  it('exactly three of the six forms block', () => {
    expect(CASES.filter((c) => c[4]).map((c) => c[0])).toEqual(['none', 'no_go', 'stale']);
  });

  it('an override covers only its own use', () => {
    const view: GateView = { slug: 'tiny-lm', gate: block('stale'), standing: ['watchlist'], acknowledge: vi.fn() };
    render(
      <GateContext.Provider value={view}>
        <GatedCard use="watchlist"><button type="button">Create watchlist</button></GatedCard>
        <GatedCard use="annotation"><button type="button">Start sweep</button></GatedCard>
      </GateContext.Provider>
    );
    expect(screen.getByRole('button', { name: 'Create watchlist' })).toBeEnabled();
    expect(screen.getByRole('button', { name: 'Start sweep' })).toBeDisabled();
  });

  it('"Acknowledge ungated…" asks for the override of the card’s own use, once', () => {
    const acknowledge = renderWith(block('no_go'), []);
    fireEvent.click(screen.getByRole('button', { name: /acknowledge ungated/i }));
    expect(acknowledge).toHaveBeenCalledTimes(1);
    expect(acknowledge).toHaveBeenCalledWith('intervention');
  });

  it('no lens, a gate that does not apply, or an inactive card: nothing is governed', () => {
    const view: GateView = { slug: '', gate: null, standing: [], acknowledge: vi.fn() };
    const { unmount } = render(
      <GateContext.Provider value={view}>
        <GateBanner slug="" gate={null} standing={[]} />
        <GatedCard use="intervention"><button type="button">Run intervention</button></GatedCard>
      </GateContext.Provider>
    );
    expect(screen.queryByTestId('jlens-gate-banner')).toBeNull();
    expect(screen.getByRole('button', { name: 'Run intervention' })).toBeEnabled();
    unmount();
    render(
      <GateContext.Provider value={{ ...view, slug: 'tiny-lm', gate: block('no_go') }}>
        <GatedCard use="intervention" active={false}><button type="button">Run intervention</button></GatedCard>
      </GateContext.Provider>
    );
    expect(screen.getByRole('button', { name: 'Run intervention' })).toBeEnabled();
  });
});
