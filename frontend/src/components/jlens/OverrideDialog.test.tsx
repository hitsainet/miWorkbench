/**
 * 050 FTASKS 7.4: the override dialog and the standing list on their own. The mounted-panel tests
 * (`JLensPanel.pw3c.test.tsx`, "050 7.4") hold the request bodies and counts; these hold what the dialog SAYS for each
 * answer the server can give, and that a refusal is shown, never swallowed.
 */
import { describe, expect, it, vi } from 'vitest';
import { fireEvent, render, screen, waitFor } from '@testing-library/react';

import { OverrideDialog } from './OverrideDialog';
import { StandingOverrides } from './StandingOverrides';
import type { JLensOverrideGrant, JLensOverrideRecord } from '../../types/jlens';

const GATE = { applies: true, slug: 'tiny-lm', state: 'stale' as const, identity_check: 'stale' as const };

function fill() {
  fireEvent.change(screen.getByLabelText('Use'), { target: { value: 'export_hf' } });
  fireEvent.change(screen.getByLabelText(/reason/i), { target: { value: 'publish the NO-GO lens as evidence' } });
}

describe('OverrideDialog', () => {
  it.each([
    ['granted', /override recorded/i],
    ['standing', /already stands; nothing new was written/i],
    ['not_needed', /does not block this use, so no override was written/i],
  ] as const)('says what the server answered: %s', async (status, text) => {
    const answer: JLensOverrideGrant = { status, override: null, gate: GATE };
    const api = { requestOverride: vi.fn().mockResolvedValue(answer) };
    const onDone = vi.fn();
    render(<OverrideDialog slug="tiny-lm" gate={GATE} onClose={vi.fn()} onDone={onDone} api={api} />);
    expect(screen.getByTestId('jlens-override-state').textContent).toMatch(/stale/);
    fill();
    fireEvent.click(screen.getByRole('button', { name: /record override/i }));
    await screen.findByText(text);
    expect(api.requestOverride).toHaveBeenCalledTimes(1);
    expect(api.requestOverride).toHaveBeenCalledWith({
      slug: 'tiny-lm',
      path_class: 'export_hf',
      reason: 'publish the NO-GO lens as evidence',
    });
    expect(onDone).toHaveBeenCalledWith(answer);
  });

  it('shows a refusal and stays open with the form', async () => {
    const api = { requestOverride: vi.fn().mockRejectedValue(new Error('jlens_stale_lens: the weights changed')) };
    const onDone = vi.fn();
    render(<OverrideDialog slug="tiny-lm" gate={GATE} onClose={vi.fn()} onDone={onDone} api={api} />);
    fill();
    fireEvent.click(screen.getByRole('button', { name: /record override/i }));
    expect((await screen.findByRole('alert')).textContent).toMatch(/jlens_stale_lens/);
    expect(onDone).not.toHaveBeenCalled();
    expect(screen.getByRole('button', { name: /record override/i })).toBeEnabled();
  });

  it('closes on Escape and sends nothing', () => {
    const api = { requestOverride: vi.fn() };
    const onClose = vi.fn();
    render(<OverrideDialog slug="tiny-lm" onClose={onClose} onDone={vi.fn()} api={api} />);
    fireEvent.keyDown(window, { key: 'Escape' });
    expect(onClose).toHaveBeenCalledTimes(1);
    expect(api.requestOverride).not.toHaveBeenCalled();
  });
});

describe('StandingOverrides', () => {
  const row = (over: Partial<JLensOverrideRecord>): JLensOverrideRecord => ({
    approval_id: 'ap_1',
    approved_at: '2026-12-10T05:00:00+00:00',
    reason: 'r',
    lens_sha256: 'a'.repeat(64),
    path_class: 'watchlist',
    slug: 'tiny-lm',
    standing: true,
    ...over,
  });

  it('offers Revoke only on a grant that stands, and keeps revoked and voided rows visible', async () => {
    const api = {
      listOverrides: vi.fn().mockResolvedValue({
        overrides: [
          row({ approval_id: 'ap_s' }),
          row({ approval_id: 'ap_r', revoked_at: '2026-12-10T06:00:00+00:00', revoke_reason: 'done', standing: false }),
          row({ approval_id: 'ap_v', standing: false }),
        ],
      }),
      revokeOverride: vi.fn(),
    };
    render(<StandingOverrides slug="tiny-lm" api={api} />);
    await screen.findByTestId('jlens-override-ap_s');
    expect(api.listOverrides).toHaveBeenCalledWith('tiny-lm');
    expect(screen.getByTestId('jlens-override-state-ap_s').textContent).toBe('stands');
    expect(screen.getByTestId('jlens-override-state-ap_r').textContent).toBe('revoked 2026-12-10T06:00:00+00:00 — done');
    expect(screen.getByTestId('jlens-override-state-ap_v').textContent).toMatch(/no longer stands/);
    expect(screen.getAllByRole('button', { name: /revoke…/i })).toHaveLength(1);
  });

  it('re-reads when the card bumps refreshKey', async () => {
    const api = { listOverrides: vi.fn().mockResolvedValue({ overrides: [] }), revokeOverride: vi.fn() };
    const { rerender } = render(<StandingOverrides slug="tiny-lm" refreshKey={0} api={api} />);
    await screen.findByTestId('jlens-overrides-empty');
    rerender(<StandingOverrides slug="tiny-lm" refreshKey={1} api={api} />);
    await waitFor(() => expect(api.listOverrides).toHaveBeenCalledTimes(2));
  });
});
