/** ENH-016 055 FR-1: the corpus-band card reads this model's bands and measures one with its payload. */
import { describe, expect, it, vi } from 'vitest';
import { fireEvent, render, screen, waitFor } from '@testing-library/react';

import { CorpusBandCard } from './CorpusBandCard';
import type { JLensCorpusBand } from '../../types/jlens';

const BAND: JLensCorpusBand = {
  id: 'jcb_1', target_model: 'org/target', target_revision: 'tttttttt1', target_band: [510, 1700],
  reference_model: 'org/ref', reference_revision: 'rrrrrrrr1', reference_band: [600, 2000], ratio_reference: 4,
  ratio_target: 3.4, n_texts: 500, source: {}, created_at: null,
};

describe('CorpusBandCard (ENH-016 055)', () => {
  it('shows the latest band with both revisions and measures a new one with the payload', async () => {
    const api = {
      listCorpusBands: vi.fn().mockResolvedValue({ items: [BAND] }),
      measureCorpusBand: vi.fn().mockResolvedValue({ ...BAND, id: 'jcb_2', target_band: [520, 1710] }),
    };
    render(<CorpusBandCard modelId="m_t" repoId="org/target" models={[{ id: 'm_t', name: 'target' }, { id: 'm_r', name: 'ref' }]}
      api={api} listDatasets={async () => [{ id: 'ds1', name: 'texts' }]} />);
    const latest = await screen.findByTestId('jlens-corpus-band-latest');
    expect(latest.textContent).toMatch(/510–1700 characters/);
    expect(latest.textContent).toMatch(/tttttttt \/ rrrrrrrr/);
    expect(api.listCorpusBands).toHaveBeenCalledWith('org/target');
    fireEvent.change(screen.getByLabelText('Reference model'), { target: { value: 'm_r' } });
    await screen.findByRole('option', { name: 'texts' });
    fireEvent.change(screen.getByLabelText('Dataset'), { target: { value: 'ds1' } });
    fireEvent.click(screen.getByText('Measure the band'));
    await waitFor(() => expect(api.measureCorpusBand).toHaveBeenCalledTimes(1));
    expect(api.measureCorpusBand).toHaveBeenCalledWith({ reference_model_id: 'm_r', target_model_id: 'm_t',
      dataset_id: 'ds1', n_texts: 500 });
    expect((await screen.findByTestId('jlens-corpus-band-latest')).textContent).toMatch(/520–1710/);
  });

  it('offers no measurement until a reference and a dataset are chosen, and never the model itself', async () => {
    const api = { listCorpusBands: vi.fn().mockResolvedValue({ items: [] }), measureCorpusBand: vi.fn() };
    render(<CorpusBandCard modelId="m_t" repoId="org/target" models={[{ id: 'm_t', name: 'target' }]} api={api}
      listDatasets={async () => []} />);
    expect(await screen.findByText('No band measured for this model.')).toBeTruthy();
    expect(screen.queryByRole('option', { name: 'target' })).toBeNull();
    expect((screen.getByText('Measure the band') as HTMLButtonElement).disabled).toBe(true);
  });
});
