/**
 * Gap G-M (2026-12-19): "Record identity" on the artifact strip, the twin of MCP `record_jlens_identity`. Shown only
 * for a lens whose identity check reads not_checked (an acquired lens). The real `api/jlens.ts` runs against a fetch
 * spy; each test asserts the method, the path, the exact JSON body and that one click made exactly one request.
 * Controls (record: 0xcc/reviews/debt_1219_2026-12-19.md): the UI call stubbed out, the revision dropped from the body.
 */

import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import { fireEvent, render, screen } from '@testing-library/react';
import { routeFetch } from '../../test/fetchRoutes';
import { ArtifactsStrip } from './ArtifactsStrip';
import { useSystemMonitorStore } from '../../stores/systemMonitorStore';

const ACQUIRED = {
  slug: 'tiny-lm@neuronpedia',
  directory: '/data/jlens/tiny-lm@neuronpedia',
  lens_file: 'lens.pt',
  size_bytes: 1_000_000,
  has_config: true,
  layers: [0, 1, 2, 3],
  degenerate_layers: [],
  target_layer: null,
  intervention_records: 0,
  gate: { identity_check: 'not_checked', warnings: ['identity_unrecorded'] },
};

const DIMS = { d_model: 64, n_layers: 4, n_vocab: 100 };

function mount(artifact: Record<string, unknown> = ACQUIRED, onChanged = vi.fn()) {
  render(
    <ArtifactsStrip
      artifacts={[artifact as never]}
      expectedSlug={String(artifact.slug)}
      dims={DIMS}
      modelId="m_1"
      onChanged={onChanged}
    />
  );
  return onChanged;
}

const ANSWER = {
  slug: 'tiny-lm@neuronpedia',
  identity_check: 'match',
  changed: [],
  identity: {},
  attestation: { basis: 'operator_recorded', by: 'operator', reason: 'card', at: 't', approval_id: null,
    revision_source: 'loaded_weights' },
};

beforeEach(() => {
  useSystemMonitorStore.setState({ gpuList: { gpu_count: 0, gpus: [] } } as never);
});
afterEach(() => vi.restoreAllMocks());

describe('gap G-M: Record identity', () => {
  it('records with ONE POST carrying the reason, and re-lists the registry', async () => {
    const f = routeFetch([{ method: 'POST', path: '/jlens/identity-records', body: ANSWER }]);
    const onChanged = mount();
    fireEvent.click(screen.getByTestId('jlens-record-identity'));
    fireEvent.change(screen.getByLabelText('Identity reason'), { target: { value: ' the card names it ' } });
    fireEvent.click(screen.getByRole('button', { name: 'Record' }));
    await screen.findByText(/now matches the loaded weights/);
    expect(f.writes()).toEqual([
      { method: 'POST', path: '/jlens/identity-records', body: { slug: 'tiny-lm@neuronpedia', reason: 'the card names it' } },
    ]);
    expect(onChanged).toHaveBeenCalledTimes(1);
  });

  it('sends a stated commit when one is typed, and says what differs', async () => {
    const f = routeFetch([{ method: 'POST', path: '/jlens/identity-records',
      body: { ...ANSWER, identity_check: 'stale', changed: ['revision'] } }]);
    mount();
    fireEvent.click(screen.getByTestId('jlens-record-identity'));
    fireEvent.change(screen.getByLabelText('Identity reason'), { target: { value: 'card' } });
    fireEvent.change(screen.getByLabelText('Identity revision'), { target: { value: 'b'.repeat(40) } });
    fireEvent.click(screen.getByRole('button', { name: 'Record' }));
    await screen.findByText(/reads stale \(revision differ\)/);
    expect(f.writes()).toEqual([
      { method: 'POST', path: '/jlens/identity-records',
        body: { slug: 'tiny-lm@neuronpedia', reason: 'card', revision: 'b'.repeat(40) } },
    ]);
  });

  it('needs a reason before it sends anything', () => {
    const f = routeFetch([]);
    mount();
    fireEvent.click(screen.getByTestId('jlens-record-identity'));
    expect(screen.getByRole('button', { name: 'Record' })).toHaveProperty('disabled', true);
    expect(f.writes()).toEqual([]);
  });

  it('is not offered for a lens whose identity is recorded', () => {
    routeFetch([]);
    mount({ ...ACQUIRED, gate: { identity_check: 'match', warnings: [] } });
    expect(screen.queryByTestId('jlens-record-identity')).toBeNull();
  });
});
