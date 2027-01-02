/**
 * 055 route A (2026-12-17): the sweep reads through the lens the panel shows, never the logit lens. The card sends
 * that lens id once, and says which lens it reads and when that lens has no band report.
 */
import { describe, expect, it, vi } from 'vitest';
import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { AnnotationSweepCard } from './AnnotationSweepCard';

vi.mock('../../api/saes', () => ({
  getSAEs: vi.fn().mockResolvedValue({ data: [{ id: 'sae-7', model_id: 'm1', layer: 3, name: 's' }] }),
}));
vi.mock('../../api/models', () => ({ getTaskStatus: vi.fn(() => new Promise(() => {})) }));
vi.mock('../../api/jlens', () => ({
  jlensApi: {
    listAnnotations: vi.fn().mockResolvedValue({ annotations: [] }),
    importAnnotationLabels: vi.fn(),
    startAnnotationSweep: vi.fn().mockResolvedValue({
      task_id: 'abcdef123456', sae_id: 'sae-7', status: 'queued', lens_id: 'gemma-2-2b@merge-20261217',
      lens_type: 'JACOBIAN_LENS', has_bands: false,
    }),
  },
}));

describe('AnnotationSweepCard reads through the shown J-lens (055)', () => {
  it('sends the lens id once and names the lens and the missing bands', async () => {
    render(<AnnotationSweepCard modelId="m1" lensId="gemma-2-2b@merge-20261217" />);
    expect(screen.getByTestId('jlens-annotation-sweep').textContent).toContain('gemma-2-2b@merge-20261217');
    fireEvent.click(screen.getByRole('button', { name: /sweep annotations…/i }));
    await screen.findByRole('option', { name: /s · L3/ });
    fireEvent.click(screen.getByRole('button', { name: /^sweep annotations$/i }));
    const { jlensApi } = await import('../../api/jlens');
    await waitFor(() => expect(vi.mocked(jlensApi.startAnnotationSweep)).toHaveBeenCalledTimes(1));
    expect(vi.mocked(jlensApi.startAnnotationSweep)).toHaveBeenCalledWith({
      sae_id: 'sae-7', surface: 'decoder', offset: 0, max_features: 1024, top_k: 8,
      artifact_id: 'gemma-2-2b@merge-20261217',
    });
    const status = await screen.findByRole('status');
    expect(status.textContent).toContain('through gemma-2-2b@merge-20261217');
    expect(status.textContent).toContain('no band report');
  });
});
