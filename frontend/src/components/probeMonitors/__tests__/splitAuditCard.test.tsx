/** 057 FR-057.33 (FTASKS 11.3): the probe run's split audit card, and its place on the run tile. */
import { render, screen } from '@testing-library/react';
import { describe, expect, it } from 'vitest';

import { SplitAuditCard } from '../SplitAuditCard';

const audit = {
  method: 'group_split_audit/1', group_key_source: 'pair_id', group_column: null, train_rows: 96, train_groups: 48,
  passed: true,
  views: { pmd_cal: { name: 'cal view', role: 'calibration', rows: 60, overlap_groups: 0, overlap_digests: 0, passed: true } },
};

describe('SplitAuditCard', () => {
  it('states the key, the training rows and each view with its counts', () => {
    render(<SplitAuditCard audit={audit} />);
    expect(screen.getByTestId('split-audit')).toHaveTextContent('grouped by the pair id · 96 training rows');
    expect(screen.getByTestId('split-audit-view-pmd_cal')).toHaveTextContent(
      'cal view (calibration): 60 rows, 0 shared groups, 0 shared texts');
  });

  it('never reads an unchecked audit as passed, and says when a run predates the audit', () => {
    const { rerender } = render(<SplitAuditCard audit={{ method: 'group_split_audit/1', checked: false, passed: null,
      reason: 'the views could not be read for the audit (FileNotFoundError)' }} />);
    expect(screen.getByTestId('split-audit')).toHaveTextContent('not checked — the views could not be read');
    rerender(<SplitAuditCard audit={null} />);
    expect(screen.getByTestId('split-audit')).toHaveTextContent('not run');
  });
});
