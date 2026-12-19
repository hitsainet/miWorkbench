/**
 * ENH-016 055 FTASKS 1.5: the template-lens form prices its request before it is built (`POST /jlens/price-check`)
 * and says, before the click, when the build would be refused over budget. Negative control: remove the PriceLine
 * mount from TemplateLensForm -> both tests red.
 */
import { describe, it, expect, vi, beforeEach } from 'vitest';
import { fireEvent, screen, waitFor } from '@testing-library/react';
import { renderWithProviders as render } from '../../test/renderWithProviders';
import { TemplateLensForm } from './TemplateLensForm';
import { jlensApi } from '../../api/jlens';

vi.mock('../../api/jlens', () => ({
  jlensApi: { priceCheck: vi.fn(), templateLens: vi.fn(), templateLensResult: vi.fn() },
}));

const BASELINE = Array.from({ length: 8 }, (_, i) => `baseline context ${i}`);

function fill() {
  fireEvent.click(screen.getByRole('button', { name: /build template lens/i }));
  fireEvent.change(screen.getByLabelText(/vocabulary|phrases/i, { selector: '#jlens-template-vocab' }), {
    target: { value: 'capital :: The capital of France is || Paris is the capital' },
  });
  fireEvent.change(document.getElementById('jlens-template-baseline')!, { target: { value: BASELINE.join('\n') } });
  fireEvent.change(document.getElementById('jlens-template-layers')!, { target: { value: '2' } });
}

beforeEach(() => vi.mocked(jlensApi.priceCheck).mockReset());

describe('TemplateLensForm: the price line', () => {
  it('prices exactly the request the build would send', async () => {
    vi.mocked(jlensApi.priceCheck).mockResolvedValue({
      operation: 'template_lens_build', price_seconds: 60, budget_seconds: 3600,
      setting: 'jlens_template_lens_budget_seconds', basis: 'b', within_budget: true,
    });
    render(<TemplateLensForm modelId="m_1" />);
    fill();
    await waitFor(() => expect(jlensApi.priceCheck).toHaveBeenCalled());
    const calls = vi.mocked(jlensApi.priceCheck).mock.calls;
    expect(calls[calls.length - 1]).toEqual([
      'template_lens_build',
      { model_id: 'm_1', vocabulary: { capital: ['The capital of France is', 'Paris is the capital'] },
        baseline_contexts: BASELINE, layers: [2] },
    ]);
    expect((await screen.findByTestId('jlens-price-line')).textContent).toMatch(/within the .* budget/);
  });

  it('says the build would be refused when it is over budget, naming the setting', async () => {
    vi.mocked(jlensApi.priceCheck).mockResolvedValue({
      operation: 'template_lens_build', price_seconds: 7200, budget_seconds: 3600,
      setting: 'jlens_template_lens_budget_seconds', basis: 'b', within_budget: false,
    });
    render(<TemplateLensForm modelId="m_1" />);
    fill();
    const line = await screen.findByTestId('jlens-price-line');
    expect(line.textContent).toMatch(/over the .* budget: it would be refused/);
    expect(line.textContent).toContain('jlens_template_lens_budget_seconds');
  });
});
