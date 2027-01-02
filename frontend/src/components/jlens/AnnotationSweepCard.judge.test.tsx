/**
 * 054 debt (train 2 control): the judge-verdict panel is reachable only through its mount inside the open
 * AnnotationSweepCard, bound to the chosen SAE. Removing the mount must fail here.
 */
import { describe, expect, it, vi } from 'vitest';
import { fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import { AnnotationSweepCard } from './AnnotationSweepCard';

vi.mock('../../api/saes', () => ({
  getSAEs: vi.fn().mockResolvedValue({ data: [{ id: 'sae-7', model_id: 'm1', layer: 3, name: 's' }] }),
}));
vi.mock('../../api/models', () => ({ getTaskStatus: vi.fn() }));
vi.mock('../../api/jlens', () => ({
  jlensApi: { listAnnotations: vi.fn().mockResolvedValue({ annotations: [] }), importAnnotationLabels: vi.fn(),
    annotationSweep: vi.fn() },
}));

describe('AnnotationSweepCard mounts the judge verdicts for the chosen SAE', () => {
  it('shows the judge panel once open, for the SAE it lists', async () => {
    render(<AnnotationSweepCard modelId="m1" />);
    expect(screen.queryByTestId('judge-annotations')).toBeNull();
    fireEvent.click(screen.getByRole('button', { name: /sweep annotations/i }));
    const panel = await screen.findByTestId('judge-annotations');
    expect(within(screen.getByTestId('jlens-annotation-sweep')).getByTestId('judge-annotations')).toBe(panel);
    const show = within(panel).getByRole('button', { name: /show verdicts/i });
    await waitFor(() => expect((show as HTMLButtonElement).disabled).toBe(false));
    fireEvent.click(show);
    const { jlensApi } = await import('../../api/jlens');
    await waitFor(() => expect(vi.mocked(jlensApi.listAnnotations)).toHaveBeenCalledWith('sae-7'));
  });
});
