/**
 * "Why can't I select Jacobian lens for a readout?" (operator, 2026-12-15). The readout on screen was made
 * WITHOUT the lens (before the model's lens was published, before the lens list loaded, or restored from an
 * earlier session), and the tab was disabled with "Fit and validate one" while the lens was listed. A model
 * with a lens now re-reads with it; a model without one still refuses, saying why.
 *
 * MUTATION CONTROLS (each turns this file red):
 *   * drop `if (hasArtifact) return REREAD_JACOBIAN;` in modeAvailability -> "re-reads" fails
 *   * call onChange instead of onReread for a re-read tab                -> "re-reads" fails
 */
import { fireEvent, render, screen } from '@testing-library/react';
import { describe, expect, it, vi } from 'vitest';
import { LensModeTabs } from './LensModeTabs';
import type { LensMetaMessage } from '../../types/jlens';

const logitOnly: LensMetaMessage = {
  kind: 'meta',
  model: 'google/gemma-2-2b',
  types: ['LOGIT_LENS'],
  layers_by_type: { LOGIT_LENS: [0, 1, 2] },
  top_n: 5,
  prompt_len: 3,
};

const tab = (name: string) => screen.getByRole('button', { name }) as HTMLButtonElement;

describe('Jacobian tab over a readout made without the lens', () => {
  it('re-reads with the lens when the model has one, and says so', () => {
    const onChange = vi.fn();
    const onReread = vi.fn();
    render(<LensModeTabs meta={logitOnly} mode="LOGIT_LENS" onChange={onChange} onReread={onReread} hasArtifact />);
    expect(tab('Jacobian').disabled).toBe(false);
    expect(screen.getByText(/made without the Jacobian lens/)).toBeTruthy();
    fireEvent.click(tab('Jacobian'));
    expect(onReread).toHaveBeenCalledTimes(1);
    expect(onReread).toHaveBeenCalledWith('JACOBIAN_LENS');
    expect(onChange).not.toHaveBeenCalled();
    fireEvent.click(tab('Diff'));
    expect(onReread).toHaveBeenLastCalledWith('DIFF');
  });

  it('stays disabled, with the fit instruction, when the model has no lens', () => {
    const onReread = vi.fn();
    render(<LensModeTabs meta={logitOnly} mode="LOGIT_LENS" onChange={vi.fn()} onReread={onReread} />);
    expect(tab('Jacobian').disabled).toBe(true);
    expect(screen.getByText(/Fit and validate one/)).toBeTruthy();
    fireEvent.click(tab('Jacobian'));
    expect(onReread).not.toHaveBeenCalled();
  });

  it('switches directly when the readout carries the lens', () => {
    const onChange = vi.fn();
    const onReread = vi.fn();
    const both = { ...logitOnly, types: ['LOGIT_LENS', 'JACOBIAN_LENS'] as LensMetaMessage['types'] };
    render(<LensModeTabs meta={both} mode="LOGIT_LENS" onChange={onChange} onReread={onReread} hasArtifact />);
    fireEvent.click(tab('Jacobian'));
    expect(onChange).toHaveBeenCalledWith('JACOBIAN_LENS');
    expect(onReread).not.toHaveBeenCalled();
  });
});
