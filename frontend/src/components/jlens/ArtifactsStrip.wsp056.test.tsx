/**
 * 056 (5.1, 5.2 import half): a derived lens shows what it was derived from, and the strip carries the UI twin of
 * MCP `import_jlens_wsp_candidate`: one POST to /jlens/wsp/candidates/import with the three documents and the prompts.
 */

import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import { fireEvent, render, screen } from '@testing-library/react';
import { routeFetch } from '../../test/fetchRoutes';
import { ArtifactsStrip } from './ArtifactsStrip';
import { useSystemMonitorStore } from '../../stores/systemMonitorStore';

const DERIVED = {
  slug: 'tiny-lm@wsp-abcdef12',
  directory: '/data/jlens/tiny-lm@wsp-abcdef12',
  lens_file: 'lens.pt',
  size_bytes: 1_000,
  has_config: true,
  layers: [0, 1, 2, 3],
  degenerate_layers: [],
  target_layer: null,
  intervention_records: 0,
  derived_from: { parent_slug: 'tiny-lm', patch_sha256: 'abcdef1234567890' },
};

function mount(artifact: Record<string, unknown> = DERIVED) {
  render(
    <ArtifactsStrip artifacts={[artifact as never]} expectedSlug={String(artifact.slug)}
      dims={{ d_model: 64, n_layers: 4, n_vocab: 100 }} modelId="m_1" onChanged={vi.fn()} />
  );
}

beforeEach(() => {
  useSystemMonitorStore.setState({ gpuList: { gpu_count: 0, gpus: [] } } as never);
});
afterEach(() => vi.restoreAllMocks());

describe('056 derived lens', () => {
  it('shows the parent and the patch of a derived lens', () => {
    mount();
    expect(screen.getByTestId('jlens-artifact-derived').textContent).toBe('derived from tiny-lm (WSP patch abcdef12)');
  });

  it('shows no badge on a lens that was not derived', () => {
    mount({ ...DERIVED, slug: 'tiny-lm', derived_from: null });
    expect(screen.queryByTestId('jlens-artifact-derived')).toBeNull();
  });

  it('imports a candidate with ONE POST carrying the documents and the prompts', async () => {
    const f = routeFetch([{ method: 'POST', path: '/jlens/wsp/candidates/import', body: { task_id: 't1' } }]);
    mount();
    const files = (label: RegExp, file: File) =>
      fireEvent.change(screen.getByLabelText(label), { target: { files: [file] } });
    files(/Run document/, new File(['{"run":1}'], 'run.json'));
    files(/Patch manifest/, new File(['{"patch":2}'], 'patch.json'));
    files(/Edit arrays/, new File(['ab'], 'edit.npz'));
    fireEvent.change(screen.getByLabelText(/Band prompts/), { target: { value: ' one \n\ntwo\n' } });
    fireEvent.click(screen.getByRole('button', { name: 'Import candidate' }));
    await screen.findByText('Import queued (task t1).');
    expect(f.writes()).toEqual([{
      method: 'POST', path: '/jlens/wsp/candidates/import',
      body: { run_document: { run: 1 }, patch_manifest: { patch: 2 }, edit_npz_b64: 'YWI=', band_prompts: ['one', 'two'] },
    }]);
  });
  it('without edit.npz sends the run\'s candidate id, so miWorkbench fetches the arrays from miForge', async () => {
    const f = routeFetch([{ method: 'POST', path: '/jlens/wsp/candidates/import', body: { task_id: 't2' } }]);
    mount();
    const files = (label: RegExp, file: File) =>
      fireEvent.change(screen.getByLabelText(label), { target: { files: [file] } });
    files(/Run document/, new File(['{"candidate_id":"wspc_00000000a001"}'], 'run.json'));
    files(/Patch manifest/, new File(['{"patch":2}'], 'patch.json'));
    fireEvent.change(screen.getByLabelText(/Band prompts/), { target: { value: 'one' } });
    fireEvent.click(screen.getByRole('button', { name: 'Import candidate' }));
    await screen.findByText('Import queued (task t2).');
    expect(f.writes()).toEqual([{
      method: 'POST', path: '/jlens/wsp/candidates/import',
      body: { run_document: { candidate_id: 'wspc_00000000a001' }, patch_manifest: { patch: 2 }, band_prompts: ['one'],
        candidate_id: 'wspc_00000000a001' },
    }]);
  });
});
