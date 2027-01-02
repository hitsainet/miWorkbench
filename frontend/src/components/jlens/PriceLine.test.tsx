/** ENH-016 055 FR-2/FR-5: the price is shown before start, over budget says so with the setting, unpriced says why. */
import { describe, expect, it, vi } from 'vitest';
import { render, screen } from '@testing-library/react';

import { PriceLine } from './PriceLine';

const PRICE = { operation: 'decomposition' as const, price_seconds: 7200, budget_seconds: 3600,
  setting: 'jlens_decomposition_budget_seconds', basis: 'cells x ...', within_budget: false };

describe('PriceLine (ENH-016 055)', () => {
  it('prices the request once and says an over-budget run would be refused, naming the setting', async () => {
    const api = { priceCheck: vi.fn().mockResolvedValue(PRICE) };
    render(<PriceLine operation="decomposition" request={{ model_id: 'm', layers: [3] }} api={api} />);
    const line = await screen.findByTestId('jlens-price-line', {}, { timeout: 2000 });
    expect(line.textContent).toMatch(/120 min, over the 60 min budget: it would be refused/);
    expect(line.textContent).toContain('jlens_decomposition_budget_seconds');
    expect(api.priceCheck).toHaveBeenCalledTimes(1);
    expect(api.priceCheck).toHaveBeenCalledWith('decomposition', { model_id: 'm', layers: [3] });
  });

  it('says within budget plainly', async () => {
    const api = { priceCheck: vi.fn().mockResolvedValue({ ...PRICE, price_seconds: 9, within_budget: true }) };
    render(<PriceLine operation="decomposition" request={{ model_id: 'm' }} api={api} />);
    expect((await screen.findByTestId('jlens-price-line', {}, { timeout: 2000 })).textContent)
      .toBe('Priced at about 9 s, within the 60 min budget.');
  });

  it('shows why a request is not priced', async () => {
    const api = { priceCheck: vi.fn().mockRejectedValue(new Error('No price can be stated: shape unknown')) };
    render(<PriceLine operation="template_lens_build" request={{ model_id: 'm' }} api={api} />);
    expect((await screen.findByTestId('jlens-price-line', {}, { timeout: 2000 })).textContent)
      .toContain('Not priced: No price can be stated');
  });

  it('asks nothing while the form is incomplete', async () => {
    const api = { priceCheck: vi.fn() };
    render(<PriceLine operation="decomposition" request={null} api={api} />);
    await new Promise((r) => setTimeout(r, 500));
    expect(api.priceCheck).not.toHaveBeenCalled();
    expect(screen.queryByTestId('jlens-price-line')).toBeNull();
  });
});
