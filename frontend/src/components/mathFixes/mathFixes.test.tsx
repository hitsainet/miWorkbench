/**
 * 057 FTASKS 12.2: the Settings "Re-run list" tab and the "computed before" chip read the math-fixes routes.
 * The network is the only fake; each assertion checks the path and the call count.
 */
import { describe, it, expect, beforeEach, vi } from 'vitest';
import { screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { renderWithProviders as render } from '../../test/renderWithProviders';
import { fetchAPI } from '../../api/client';
import { ComputedBeforeChip } from './ComputedBeforeChip';
import { RerunListTab } from './RerunListTab';
import { SettingsPanel } from '../panels/SettingsPanel';
import { RunTile } from '../probeMonitors/RunTile';

import { useSettingsStore } from '../../stores/settingsStore';

vi.mock('../../stores/settingsStore');
vi.mock('../../stores/trainingsStore');
vi.mock('../../api/client', async (importOriginal) => {
  const actual = await importOriginal<typeof import('../../api/client')>();
  return { ...actual, fetchAPI: vi.fn() };
});
const api = vi.mocked(fetchAPI);

const FIX = { id: '057.rung2', findings: ['T1', 'N7'], kinds: ['circuit_run'], label: 'computed before ENH-018 fix 057.rung2',
  applies_to: 'any', count: 1, unchecked_kinds: [] };

beforeEach(() => api.mockReset());

describe('ComputedBeforeChip', () => {
  it('shows the label of each missing fix, after one stamps read', async () => {
    api.mockResolvedValueOnce({ kind: 'training', id: 't1', stamps: [],
      missing: [{ id: '057.l1_default', label: 'computed before ENH-018 fix 057.l1_default', findings: ['N1'] }] });
    render(<ComputedBeforeChip kind="training" artifactId="t1" />);
    expect(await screen.findByText('computed before ENH-018 fix 057.l1_default')).toBeInTheDocument();
    expect(api).toHaveBeenCalledTimes(1);
    expect(api.mock.calls[0][0]).toBe('/math-fixes/stamps?kind=training&artifact_id=t1');
  });

  it('shows nothing when the artifact carries every fix', async () => {
    api.mockResolvedValueOnce({ kind: 'training', id: 't1', stamps: ['057.l1_default'], missing: [] });
    render(<ComputedBeforeChip kind="training" artifactId="t1" />);
    await waitFor(() => expect(api).toHaveBeenCalledTimes(1));
    expect(screen.queryByTestId('computed-before-chip')).toBeNull();
  });
});

describe('RerunListTab', () => {
  it('lists the fixes and opens one fix\'s items with its tool and arguments', async () => {
    api.mockResolvedValueOnce({ fixes: [FIX], counted_at: 't' });
    api.mockResolvedValueOnce({ counted_at: 't', fixes: [{ ...FIX, items: [
      { kind: 'circuit_run', id: 'r1', name: 'run one', created_at: null,
        rerun: { tool: 'validate_circuit_edges', args: { circuit_id: 'c1' } } }] }] });
    render(<RerunListTab />);
    expect(await screen.findByTestId('fix-057.rung2')).toBeInTheDocument();
    expect(api.mock.calls[0][0]).toBe('/math-fixes');
    await userEvent.click(screen.getByRole('button', { name: 'Show' }));
    expect(await screen.findByText('validate_circuit_edges({"circuit_id":"c1"})')).toBeInTheDocument();
    expect(api).toHaveBeenCalledTimes(2);
    expect(api.mock.calls[1][0]).toBe('/math-fixes/rerun-list?fix_id=057.rung2&limit=50&offset=0');
  });

  it('links its Help topic and the manual page (057 FTASKS 15.3)', async () => {
    api.mockResolvedValueOnce({ fixes: [FIX], counted_at: 't' });
    render(<RerunListTab />);
    expect(await screen.findByTestId('help-link-math-fixes')).toBeInTheDocument();
    expect(screen.getByTestId('manual-link-math-fixes').getAttribute('href')).toContain('advanced/math-corrections');
  });

  it('is a Settings tab', async () => {
    window.scrollTo = vi.fn() as never;
    (useSettingsStore as never as { mockReturnValue: (v: unknown) => void }).mockReturnValue({
      settings: [], isLoading: false, fetchAll: vi.fn().mockResolvedValue(undefined),
      getByCategory: vi.fn().mockReturnValue([]), upsert: vi.fn(), remove: vi.fn(),
    });
    api.mockImplementation(async (path: string) => (path === '/math-fixes' ? { fixes: [FIX], counted_at: 't' } : []) as never);
    render(<SettingsPanel />);
    await userEvent.click(screen.getByRole('button', { name: 'Re-run list' }));
    expect(await screen.findByTestId('rerun-list')).toBeInTheDocument();
  });
});

describe('the chip on a finished probe run', () => {
  it('reads the stamps of that run once', async () => {
    api.mockResolvedValue({ kind: 'probe_run', id: 'pmr_1', stamps: [],
      missing: [{ id: '057.probe_groups', label: 'computed before ENH-018 fix 057.probe_groups', findings: ['X38'] }] } as never);
    render(<ul><RunTile run={{ id: 'pmr_1', model_id: 'm', train_dataset_id: 'd', eval_dataset_ids: [], calibration_dataset_id: null,
      config: {}, stage: 'rung', status: 'completed', progress: 100, error_message: null, celery_task_id: null,
      gpu_request: 'auto', gpu_uuid: null, artifact_dir: null, environment: {}, layer_selection: null,
      created_at: '2026-09-26T09:00:00.000Z', updated_at: '2026-09-26T10:00:00.000Z',
      completed_at: '2026-09-26T10:00:00.000Z' } as never} modelNames={{}} datasetNames={{}}
      onCancel={vi.fn()} onDelete={vi.fn()} /></ul>);
    expect(await screen.findByText('computed before ENH-018 fix 057.probe_groups')).toBeInTheDocument();
    expect(api.mock.calls.filter((c) => String(c[0]).startsWith('/math-fixes/stamps'))).toEqual(
      [['/math-fixes/stamps?kind=probe_run&artifact_id=pmr_1']]);
  });
});
