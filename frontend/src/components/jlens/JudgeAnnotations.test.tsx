/** 054 FR-5. MUTATION CONTROL: send another source shape -> "import sends the version id" fails.
 *  Debt B item 1 (2026-12-15) controls: the Remove button's removeAnnotationVerdicts call replaced by a resolved
 *  promise, and the call's feature_index dropped: "removes one verdict" red each time (restored from saved bytes). */
import { describe, expect, it, vi, beforeEach } from 'vitest';
import { render, screen, fireEvent, waitFor } from '@testing-library/react';
import { JudgeAnnotations } from './JudgeAnnotations';

vi.mock('../../api/jlens', () => ({ jlensApi: { listAnnotations: vi.fn(), importAnnotationLabels: vi.fn(),
  removeAnnotationVerdicts: vi.fn() } }));
import { jlensApi } from '../../api/jlens';

beforeEach(() => vi.clearAllMocks());

describe('JudgeAnnotations', () => {
  it('import sends the version id and reports that no label was written', async () => {
    vi.mocked(jlensApi.importAnnotationLabels).mockResolvedValue({ dataset_version: 'v', attached: 2, unmatched_count: 1,
      labels_written: 0, warnings: [] });
    vi.mocked(jlensApi.listAnnotations).mockResolvedValue({ sae_id: 's', total: 0, annotations: [] });
    render(<JudgeAnnotations saeId="s" />);
    const btn = screen.getByRole('button', { name: /import labels/i });
    expect(btn).toBeDisabled();
    fireEvent.change(screen.getByLabelText('miDataworks dataset version'), { target: { value: 'dv1' } });
    fireEvent.click(btn);
    await waitFor(() => expect(jlensApi.importAnnotationLabels).toHaveBeenCalledTimes(1));
    expect(vi.mocked(jlensApi.importAnnotationLabels).mock.calls[0][0]).toEqual({
      source: { kind: 'midataworks', version_id: 'dv1' } });
    expect(await screen.findByText(/labels written: 0/)).toBeInTheDocument();
  });

  it('shows verdicts beside the existing label, its labeler and the lens digest', async () => {
    vi.mocked(jlensApi.listAnnotations).mockResolvedValue({ sae_id: 's', total: 1, annotations: [{
      feature_index: 3, surface: 'decoder', lens_type: 'JACOBIAN_LENS', layer: 1, top_tokens: [], disagreement_score: 0.4,
      has_disagreement: true, model_id: 'org/m', lens_ref: { slug: 'lens', lens_sha256: 'abcdef12'.repeat(8),
        shipped_lens_sha256: null }, lens_ref_reason: null, existing_label: 'cats', existing_labeler: 'human',
      verdicts: [{ dataset_version: 'dv1', run_id: null, rubric: null, judges: [], verdict: 'agree', reviewed_label: null,
        lexical_disagreement: null, warnings: [{ code: 'judge_is_subject' }], imported_at: null }],
    }] });
    render(<JudgeAnnotations saeId="s" />);
    fireEvent.click(screen.getByRole('button', { name: /show verdicts/i }));
    expect(await screen.findByText('agree @dv1')).toBeInTheDocument();
    expect(screen.getByText('cats (human)')).toBeInTheDocument();
    expect(screen.getByText('lens abcdef12')).toBeInTheDocument();
    expect(screen.getByText('judge_is_subject')).toBeInTheDocument();
  });

  it('removes one verdict by its feature key and its dataset version, then reloads', async () => {
    const row = {
      feature_index: 3, surface: 'decoder', lens_type: 'JACOBIAN_LENS', layer: 1, top_tokens: [], disagreement_score: 0.4,
      has_disagreement: true, model_id: 'org/m', lens_ref: null, lens_ref_reason: 'not_recorded', existing_label: 'cats',
      existing_labeler: 'human',
      verdicts: [{ dataset_version: 'dv1', run_id: null, rubric: null, judges: [], verdict: 'agree', reviewed_label: null,
        lexical_disagreement: null, warnings: [], imported_at: null }],
    };
    vi.mocked(jlensApi.listAnnotations)
      .mockResolvedValueOnce({ sae_id: 's', total: 1, annotations: [row] } as never)
      .mockResolvedValueOnce({ sae_id: 's', total: 1, annotations: [{ ...row, verdicts: [] }] } as never);
    vi.mocked(jlensApi.removeAnnotationVerdicts).mockResolvedValue({ sae_id: 's', dataset_version: 'dv1',
      feature_index: 3, surface: 'decoder', lens_type: 'JACOBIAN_LENS', removed: 1, labels_written: 0 });
    render(<JudgeAnnotations saeId="s" />);
    fireEvent.click(screen.getByRole('button', { name: /show verdicts/i }));
    fireEvent.click(await screen.findByRole('button', { name: 'Remove verdict dv1 from feature 3' }));
    await waitFor(() => expect(jlensApi.removeAnnotationVerdicts).toHaveBeenCalledTimes(1));
    expect(vi.mocked(jlensApi.removeAnnotationVerdicts).mock.calls[0][0]).toEqual({
      sae_id: 's', dataset_version: 'dv1', feature_index: 3, surface: 'decoder', lens_type: 'JACOBIAN_LENS' });
    expect(await screen.findByText(/1 verdict removed from feature 3; labels written: 0/)).toBeInTheDocument();
    await waitFor(() => expect(screen.queryByText('agree @dv1')).toBeNull());
    expect(screen.getByText('cats (human)')).toBeInTheDocument();
  });
});
