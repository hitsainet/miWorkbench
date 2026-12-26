/**
 * Hub profiles (operator 2026-12-18): "Publish profiles to Hub" on a stored handoff row. A current handoff offers it, a
 * stale one does not; the request is sent ONCE with the token and the watchlist choice; the token field is a password
 * input and is empty again after the request; a refusal is shown as the server answers.
 */
import { describe, expect, it, vi } from 'vitest';
import { fireEvent, render, screen, waitFor } from '@testing-library/react';

import { HandoffExportCard } from './HandoffExportCard';
import type { JLensHandoffList } from '../../types/jlens';

const TOKEN = 'hf_exampleWriteToken123';

function row(id: string, stale: boolean) {
  return { handoff_id: id, created_at: '2026-12-18T18:00:00Z', slug: 'org--m', lens_sha256: '1',
    shipped_lens_sha256: '2', lens_gate: 'go', watchlists: 1, profiles: 2, stale,
    stale_reasons: stale ? ['publication_changed'] : [], valid: true };
}

function listing(): JLensHandoffList {
  return {
    slug: 'org--m',
    handoffs: [row('ho_cur', false), row('ho_old', true)],
    readiness: { lens_sha256: '1'.repeat(64), published: true, publication_current: true, publication: null,
      refusal: null, watchlist_store: false, profiles: [] },
  } as JLensHandoffList;
}

function makeApi(publish = vi.fn().mockResolvedValue({ repo: 'o/r', revision: 'f'.repeat(40), path_in_repo: 'p',
  handoff_id: 'ho_cur', lens_sha256: '2'.repeat(64), files: [{ file: 'profiles/a.json', kind: 'profile', sha256: 'x' }],
  index_sha256: 'y', published_at: 'now', published_by: 'operator' })) {
  return {
    listHandoffs: vi.fn().mockResolvedValue(listing()),
    getHandoff: vi.fn(),
    exportHandoff: vi.fn(),
    publishHandoffToHub: publish,
  };
}

describe('HandoffExportCard: publish profiles to Hub', () => {
  it('a current handoff publishes once with the token and the watchlist choice; a stale one is not offered', async () => {
    const api = makeApi();
    render(<HandoffExportCard modelId="m" slug="org--m" api={api} taskStatus={vi.fn()} />);
    fireEvent.click(await screen.findByTestId('jlens-hub-publish-open-ho_cur'));
    expect(screen.queryByTestId('jlens-hub-publish-open-ho_old')).toBeNull();
    const field = screen.getByTestId('jlens-hub-publish-token-ho_cur') as HTMLInputElement;
    expect(field.type).toBe('password');
    fireEvent.change(field, { target: { value: TOKEN } });
    fireEvent.click(screen.getByTestId('jlens-hub-publish-watchlists-ho_cur'));
    fireEvent.click(screen.getByTestId('jlens-hub-publish-submit-ho_cur'));
    expect((await screen.findByTestId('jlens-hub-published-ho_cur')).textContent).toMatch(/o\/r/);
    expect(api.publishHandoffToHub).toHaveBeenCalledTimes(1);
    expect(api.publishHandoffToHub).toHaveBeenCalledWith('ho_cur',
      { include_profiles: true, include_watchlists: true, access_token: TOKEN });
    expect(document.body.innerHTML).not.toContain(TOKEN);
  });

  it('shows a refusal and keeps no token', async () => {
    const api = makeApi(vi.fn().mockRejectedValue(new Error('jlens_hub_lens_mismatch: the lens on the Hub differs')));
    render(<HandoffExportCard modelId="m" slug="org--m" api={api} taskStatus={vi.fn()} />);
    fireEvent.click(await screen.findByTestId('jlens-hub-publish-open-ho_cur'));
    fireEvent.change(screen.getByTestId('jlens-hub-publish-token-ho_cur'), { target: { value: TOKEN } });
    fireEvent.click(screen.getByTestId('jlens-hub-publish-submit-ho_cur'));
    await waitFor(() => expect(screen.getByTestId('jlens-hub-publish-error-ho_cur').textContent)
      .toMatch(/jlens_hub_lens_mismatch/));
    expect((screen.getByTestId('jlens-hub-publish-token-ho_cur') as HTMLInputElement).value).toBe('');
    expect(api.publishHandoffToHub).toHaveBeenCalledWith('ho_cur', { include_profiles: true, include_watchlists: false,
      access_token: TOKEN });
  });
});
