/**
 * ENH-014 PW3a FR-3a.21 (sweep B 141): "Import candidate" in a probe's weight-space section, through the REAL WSP
 * client over the fetch recorder: exactly ONE `POST /wsp/candidates/import`, its body the three documents (the
 * `edit.npz` bytes as base64) and, when given, the operator's acknowledgement (FR-3.0.6). The server's refusal
 * (`{code, message}`) is shown with its code.
 *
 * Controls (PW3a record): the `<WspCandidateImport …/>` mount removed from WspSection; the
 * `wspApi.importCandidate(body)` call replaced by a resolved promise: each red here.
 */
import { describe, it, expect } from 'vitest';
import { render, screen, fireEvent, waitFor } from '@testing-library/react';
import { installFetchRecorder } from '../../../test/fetchRecorder';
import { WspSection } from '../WspSection';
import { useWspStore } from '../../../stores/wspStore';

const RUN = { kind: 'miforge.wsp-run/v1', run_id: 'wspr_1', candidate_id: 'wspc_0123456789ab' };
const PATCH = { kind: 'miforge.wsp-probe-patch/v1', files: ['edit.npz'] };
const NPZ = new Uint8Array([0x50, 0x4b, 0x03, 0x04, 0xff]);

function world(status = 202, body: unknown = {
  bundle_id: 'wspb_1', parent_probe_id: 'pm_1', miforge_run_id: 'wspr_1', score_call_id: 'sc_1',
  task_id: 'task_9', task_queue_id: 'tq_9', status: 'importing',
}) {
  return installFetchRecorder([
    { method: 'GET', path: '/wsp/captures', body: { captures: [] } },
    { method: 'GET', path: '/wsp/bundles', body: { bundles: [] } },
    { method: 'GET', path: '/wsp/experiments', body: { experiments: [], miforge: { reachable: true, reason: null } } },
    { method: 'POST', path: '/wsp/candidates/import', status, body },
  ]);
}

function file(name: string, content: BlobPart) {
  return new File([content], name);
}

async function fillAndSubmit(acknowledge = false) {
  useWspStore.setState({ probeId: null } as never);
  render(<WspSection probeId="pm_1" datasets={[]} trainViewId={null} initiallyOpen />);
  const form = await screen.findByRole('form', { name: 'Import candidate' });
  fireEvent.change(screen.getByLabelText(/run document/i), { target: { files: [file('run.json', JSON.stringify(RUN))] } });
  fireEvent.change(screen.getByLabelText(/patch manifest/i), { target: { files: [file('patch.json', JSON.stringify(PATCH))] } });
  fireEvent.change(screen.getByLabelText(/edit arrays/i), { target: { files: [file('edit.npz', NPZ)] } });
  if (acknowledge) {
    fireEvent.change(screen.getByLabelText(/accept a verdict/i), { target: { value: 'not_significant' } });
    fireEvent.change(screen.getByLabelText(/why you accept it/i), { target: { value: 'operator reviewed the run' } });
  }
  fireEvent.submit(form);
}

describe('WSP candidate import from files', () => {
  it('posts one import carrying the three documents, the arrays as base64', async () => {
    const net = world();
    await fillAndSubmit();
    await waitFor(() => expect(net.to('POST', '/wsp/candidates/import')).toHaveLength(1));
    expect(net.to('POST', '/wsp/candidates/import')[0].body).toEqual({
      run_document: RUN, patch_manifest: PATCH, edit_npz_b64: btoa(String.fromCharCode(...NPZ)),
    });
    await screen.findByText(/import of miforge run wspr_1 queued \(task task_9\)/i);
    expect(net.unmatched.filter((c) => c.method !== 'GET')).toEqual([]);
  });

  it('carries the acknowledgement when the operator accepts another verdict', async () => {
    const net = world();
    await fillAndSubmit(true);
    await waitFor(() => expect(net.to('POST', '/wsp/candidates/import')).toHaveLength(1));
    expect((net.to('POST', '/wsp/candidates/import')[0].body as Record<string, unknown>).acknowledgement)
      .toEqual({ verdict: 'not_significant', reason: 'operator reviewed the run' });
  });

  it('shows the server refusal with its code', async () => {
    world(409, { detail: { code: 'verdict_not_acknowledged', message: 'the verdict is not_significant' } });
    await fillAndSubmit();
    expect(await screen.findByText(/verdict_not_acknowledged: the verdict is not_significant/)).toBeInTheDocument();
  });
});
