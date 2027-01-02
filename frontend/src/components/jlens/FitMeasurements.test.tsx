/**
 * ENH-016 053 FR-1: the measured fits list — one read for this model, measured figures beside the quote, and "—" for
 * anything not measured, never zero.
 */
import { describe, expect, it, vi } from 'vitest';
import { fireEvent, render, screen } from '@testing-library/react';

import { FitMeasurements, fmtBytes, fmtSeconds } from './FitMeasurements';

const ROW = {
  id: 'fm_1', kind: 'measure_only' as const, model_id: 'm_1', repo_id: 'org/m', layers: [2, 3, 4, 5],
  layers_to_target: 6, d_model: 4096, n_prompts: 20, max_seq_len: 128, recipe: {}, seconds_total: 300,
  seconds_per_prompt: 15, card_peak_allocated_bytes: 10 * 1024 ** 3, card_peak_reserved_bytes: 12 * 1024 ** 3,
  host_peak_rss_bytes: null, gpu_uuid: 'GPU-x', gpu_name: 'Some card',
  quoted: { plan_mode: 'one_pass', card_peak_bytes: 11 * 1024 ** 3, host_peak_bytes: 3 * 1024 ** 3, seconds: null },
};

describe('FitMeasurements (053 FR-1)', () => {
  it('reads this model once and shows measured beside quoted', async () => {
    const api = { listFitMeasurements: vi.fn().mockResolvedValue({ measurements: [ROW] }) };
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    render(<FitMeasurements modelId="m_1" api={api as any} />);
    expect(api.listFitMeasurements).not.toHaveBeenCalled();
    fireEvent.click(screen.getByTestId('jlens-fit-measurements-open'));
    const row = await screen.findByTestId('jlens-fit-measurement-fm_1');
    expect(api.listFitMeasurements).toHaveBeenCalledTimes(1);
    expect(api.listFitMeasurements).toHaveBeenCalledWith({ model_id: 'm_1', limit: 50 });
    expect(row.textContent).toContain('measure only');
    expect(row.textContent).toContain('2–5 (4)');
    expect(row.textContent).toContain('12.00 GiB (11.00 GiB)');
    expect(row.textContent).toContain('— (3.00 GiB)');
    expect(row.textContent).toContain('5.0 min (—)');
  });

  it('formats an absent figure as a dash, never zero', () => {
    expect(fmtBytes(null)).toBe('—');
    expect(fmtSeconds(undefined)).toBe('—');
    expect(fmtSeconds(0)).toBe('0.0 s');
  });
});
