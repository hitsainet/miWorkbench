/**
 * 056 task 5.1: the J-Lens WSP export card — one build request with its payload (layers, GPU, watchlist version),
 * the bundle list read on open, and the held-out capture offered for a ready bundle not yet captured.
 *
 * MUTATION CONTROLS: unmount <WspExportCard/> from ArtifactsStrip -> the strip test reads no card; drop the watchlist
 * version from the payload -> the payload assertion fails.
 */
import { describe, expect, it, vi } from 'vitest';
import { fireEvent, render, screen, waitFor } from '@testing-library/react';

import { WspExportCard, parseCalibrationSource, parseLayers } from './WspExportCard';
import { ArtifactsStrip } from './ArtifactsStrip';

const READY = {
  bundle_id: 'wsb_0123456789ab', bundle_kind: 'jlens_layers', status: 'ready', layers: [12, 13],
  heldout_capture: null,
};

function fakeApi() {
  return {
    listWspBundles: vi.fn().mockResolvedValue({ slug: 'tiny-lm', bundles: [READY] }),
    buildWspBundle: vi.fn().mockResolvedValue({
      bundle_id: 'wsb_ffffffffffff', bundle_kind: 'jlens_watchlist', status: 'building', task_id: 't1',
      slug: 'tiny-lm', layers: [12, 13],
    }),
    fitWspBaseline: vi.fn().mockResolvedValue({
      bundle_id: READY.bundle_id, status: 'fitting', task_id: 't3', slug: 'tiny-lm', layers: [12, 13], n_prompts: 400,
    }),
    captureWspHeldout: vi.fn().mockResolvedValue({
      bundle_id: READY.bundle_id, bundle_kind: 'jlens_layers', status: 'capturing', task_id: 't2', slug: 'tiny-lm',
      layers: [12, 13],
    }),
  };
}

describe('WspExportCard (056 5.1)', () => {
  it('parses a layer list', () => {
    expect(parseLayers('13, 12 12 x -1')).toEqual([12, 13]);
  });

  it('sends one build request with layers, GPU and the watchlist version', async () => {
    const api = fakeApi();
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    render(<WspExportCard slug="tiny-lm" api={api as any} />);
    fireEvent.click(screen.getByTestId('jlens-wsp-export-open'));
    await waitFor(() => expect(api.listWspBundles).toHaveBeenCalledWith('tiny-lm'));
    fireEvent.change(screen.getByTestId('jlens-wsp-export-layers'), { target: { value: '13, 12' } });
    fireEvent.change(screen.getByTestId('jlens-wsp-export-watchlist'), { target: { value: 'jwv_1' } });
    expect((screen.getByTestId('jlens-wsp-export-build') as HTMLButtonElement).disabled).toBe(true);
    fireEvent.change(screen.getByTestId('jlens-wsp-export-calibration'), { target: { value: 'dwv_7' } });
    fireEvent.click(screen.getByTestId('jlens-wsp-export-build'));
    await screen.findByText(/Building jlens_watchlist bundle wsb_ffffffffffff/);
    expect(api.buildWspBundle).toHaveBeenCalledTimes(1);
    expect(api.buildWspBundle).toHaveBeenCalledWith('tiny-lm', [12, 13], 'auto', 'jwv_1', {
      kind: 'midataworks',
      version_id: 'dwv_7',
    }, null);
  });

  it('sends the held-out sets named in the field, and none when it is empty', async () => {
    const api = fakeApi();
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    render(<WspExportCard slug="tiny-lm" api={api as any} />);
    fireEvent.click(screen.getByTestId('jlens-wsp-export-open'));
    fireEvent.change(screen.getByTestId('jlens-wsp-export-layers'), { target: { value: '16' } });
    fireEvent.change(screen.getByTestId('jlens-wsp-export-heldout'), { target: { value: 'poetry_heldout, multihop' } });
    fireEvent.click(screen.getByTestId('jlens-wsp-export-build'));
    await screen.findByText(/Building/);
    expect(api.buildWspBundle).toHaveBeenCalledTimes(1);
    expect(api.buildWspBundle).toHaveBeenCalledWith('tiny-lm', [16], 'auto', null, null, ['poetry_heldout', 'multihop']);
    fireEvent.change(screen.getByTestId('jlens-wsp-export-heldout'), { target: { value: '' } });
    fireEvent.click(screen.getByTestId('jlens-wsp-export-build'));
    await waitFor(() => expect(api.buildWspBundle).toHaveBeenCalledTimes(2));
    expect(api.buildWspBundle).toHaveBeenLastCalledWith('tiny-lm', [16], 'auto', null, null, null);
  });

  it('offers the held-out capture for a ready bundle', async () => {
    const api = fakeApi();
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    render(<WspExportCard slug="tiny-lm" api={api as any} />);
    fireEvent.click(screen.getByTestId('jlens-wsp-export-open'));
    fireEvent.click(await screen.findByTestId(`jlens-wsp-capture-${READY.bundle_id}`));
    await screen.findByText(/Capturing the held-out sets/);
    expect(api.captureWspHeldout).toHaveBeenCalledTimes(1);
    expect(api.captureWspHeldout).toHaveBeenCalledWith(READY.bundle_id, 'auto');
  });

  it('offers the refit baseline for a ready lens-layers bundle (056 FTDD §4)', async () => {
    const api = fakeApi();
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    render(<WspExportCard slug="tiny-lm" api={api as any} />);
    fireEvent.click(screen.getByTestId('jlens-wsp-export-open'));
    fireEvent.click(await screen.findByTestId(`jlens-wsp-refit-${READY.bundle_id}`));
    await screen.findByText(/Fitting the refit baseline of wsb_0123456789ab on 400 prompts/);
    expect(api.fitWspBaseline).toHaveBeenCalledTimes(1);
    expect(api.fitWspBaseline).toHaveBeenCalledWith(READY.bundle_id, 'auto');
  });

  it('parses a calibration source', () => {
    expect(parseCalibrationSource(' dwv_1 ')).toEqual({ kind: 'midataworks', version_id: 'dwv_1' });
    expect(parseCalibrationSource('{"kind":"dataset","dataset_id":"d","split":"s"}')).toEqual({
      kind: 'dataset', dataset_id: 'd', split: 's',
    });
    expect(parseCalibrationSource('')).toBeNull();
  });

  it('is mounted on the artifacts strip for the selected lens', () => {
    const artifact = { slug: 'tiny-lm', size_bytes: 1, has_config: true, validation: null };
    render(
      // eslint-disable-next-line @typescript-eslint/no-explicit-any
      <ArtifactsStrip artifacts={[artifact as any]} expectedSlug="tiny-lm" dims={null} />,
    );
    expect(screen.getByTestId('jlens-wsp-export')).toBeTruthy();
  });
});
