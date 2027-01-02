/**
 * ENH-006 D79 (built in miWorkbench by ENH014-PW3B-D1): "Approve all settings changes (N)" on the banner and the
 * Approvals page. Only the network is mocked; the banner and page are the real components reading the real store.
 *
 * Controls (record `0xcc/reviews/train_w-enh014b_2026-11-30.md`): `SETTINGS_BATCH_MIN = 1` → the one-request test
 * red; send only the first id → the payload test red; drop the settings filter → the mixed-queue test red; remove the
 * banner's or the page's `<ApproveAllSettings>` line → the banner or page test red; the kind sent as `code_rules` →
 * the payload test red.
 */
import { describe, it, expect, vi, beforeEach } from 'vitest';
import { act, render, screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import type { ApprovalRequest } from '../../types/featureGroups';
import fixture from './approvalTools.fixture.json';

const listApprovals = vi.fn();
const listDecidedApprovals = vi.fn();
const approveBatch = vi.fn();
const getCodeRuleState = vi.fn();
vi.mock('../../api/featureGroups', () => ({
  listApprovals: (...a: unknown[]) => listApprovals(...a),
  listDecidedApprovals: (...a: unknown[]) => listDecidedApprovals(...a),
  getCodeRuleState: (...a: unknown[]) => getCodeRuleState(...a),
  approveBatch: (...a: unknown[]) => approveBatch(...a),
  approveRequest: vi.fn(),
  denyRequest: vi.fn(),
  HISTORY_PAGE: 200,
}));
vi.mock('../../api/models', () => ({ getModel: vi.fn() }));
vi.mock('../../api/probeMonitors', () => ({ probeMonitorsApi: { listDatasets: vi.fn().mockResolvedValue([]) } }));
vi.mock('../../api/system', () => ({ getGPUList: vi.fn().mockResolvedValue({ gpus: [] }) }));
vi.mock('../../contexts/WebSocketContext', () => ({
  useWebSocketContext: () => ({ on: vi.fn(), off: vi.fn(), subscribe: vi.fn(), unsubscribe: vi.fn(), isConnected: false }),
}));

import { ApprovalsBanner } from '../layout/ApprovalsBanner';
import { ApprovalsPanel } from '../panels/ApprovalsPanel';
import { settingsLine } from './ApproveAllSettings';
import { SETTINGS_CHANGE_TOOLS } from './approvalLabels';
import { APIError } from '../../api/client';
import { useApprovalsStore } from '../../stores/approvalsStore';
import { useUIStore } from '../../stores/uiStore';

const hex = (n: number) => Array.from({ length: n }, () => '0123456789abcdef'[Math.floor(Math.random() * 16)]).join('');

function prune(method: 'PUT' | 'DELETE', key = 'checkpoint_prune_enabled', value = 'true'): ApprovalRequest {
  const payload: Record<string, unknown> =
    method === 'PUT'
      ? { _method: 'PUT', _route: '/api/v1/settings', category: 'general', key, value }
      : { _method: 'DELETE', _route: '/api/v1/settings/{key}', key };
  return {
    id: `pp-${hex(8)}`, tool_name: 'set_checkpoint_prune_policy', status: 'pending', reason: null,
    steering_task_id: null, created_at: new Date().toISOString(), resolved_at: null, requested_by: 'mcp', payload,
  };
}

function codeRule(): ApprovalRequest {
  return {
    id: `cr-${hex(8)}`, tool_name: 'code_rule_approve', status: 'pending', reason: null, steering_task_id: null,
    created_at: new Date().toISOString(), resolved_at: null, requested_by: 'mcp',
    payload: { code_sha256: hex(64), document: { source: 'def f(t, p):\n    return 0\n', functions: [{ name: 'f' }] } },
  };
}

function setPending(rows: ApprovalRequest[]) {
  useApprovalsStore.setState({ pending: rows, loaded: true, error: null, history: [], historyLoaded: false });
  listApprovals.mockResolvedValue({ approvals: rows, total: rows.length });
}

beforeEach(() => {
  vi.clearAllMocks();
  getCodeRuleState.mockResolvedValue({ code_sha256: 'x', state: 'pending' });
  listDecidedApprovals.mockResolvedValue({ approvals: [], total: 0 });
  useUIStore.setState({ activePanel: 'datasets' });
});

describe('Approve all settings changes', () => {
  it('batches exactly the backend’s settings-change actions (the generated fixture)', () => {
    expect([...SETTINGS_CHANGE_TOOLS].sort()).toEqual(fixture.settings_change);
    expect(fixture.settings_change.length).toBeGreaterThan(0);
  });

  it('is not offered for ONE waiting settings change, on the banner or the page', () => {
    setPending([prune('PUT')]);
    const { unmount } = render(<ApprovalsBanner />);
    expect(screen.queryByTestId('approve-all-settings-button')).toBeNull();
    unmount();
    useUIStore.setState({ activePanel: 'approvals' });
    render(<ApprovalsPanel />);
    expect(screen.queryByTestId('approve-all-settings-button')).toBeNull();
  });

  it('counts only settings changes: one beside two code rules is still no button', () => {
    setPending([prune('PUT'), codeRule(), codeRule()]);
    render(<ApprovalsBanner />);
    expect(screen.queryByTestId('approve-all-settings-button')).toBeNull();
    expect(screen.getByTestId('approve-all-code-rules-button')).toHaveTextContent('Approve all code rules (2)');
  });

  it('on the banner, names the action and counts every waiting settings change, beyond the cards shown', () => {
    setPending([prune('PUT'), prune('DELETE'), prune('PUT', 'checkpoint_prune_keep_last', '3'), prune('PUT'), codeRule()]);
    render(<ApprovalsBanner />);
    expect(screen.getByTestId('approve-all-settings-button')).toHaveTextContent('Approve all settings changes (4)');
  });

  it('on the page, confirm lists each change, then sends ONE call of kind settings with exactly their ids', async () => {
    const user = userEvent.setup();
    const a = prune('PUT', 'checkpoint_prune_keep_last', '<b>7</b>');
    const b = prune('DELETE');
    const c = codeRule();
    setPending([a, c, b]);
    useUIStore.setState({ activePanel: 'approvals' });
    approveBatch.mockResolvedValue({
      batch_id: 'batch-9', kind: 'settings',
      results: [{ id: a.id, status: 'approved' }, { id: b.id, status: 'failed', error: 'decided meanwhile' }],
    });
    render(<ApprovalsPanel />);
    await user.click(screen.getByTestId('approve-all-settings-button'));
    expect(approveBatch).not.toHaveBeenCalled(); // the button only opens the confirm

    const items = within(screen.getByTestId('approve-all-settings-list')).getAllByTestId('approve-all-settings-item');
    expect(items).toHaveLength(2);
    expect(items[0]).toHaveTextContent('checkpoint_prune_keep_last becomes <b>7</b>'); // a text node, never markup
    expect(items[0]).toHaveTextContent('asked by agent mcp');
    expect(items[1]).toHaveTextContent('checkpoint_prune_enabled goes back to its default');
    expect(settingsLine(a).action).toBe("Change the checkpoint-pruning setting (what the daily sweep deletes)");

    await user.click(screen.getByTestId('approve-all-settings-confirm-button'));
    await waitFor(() => expect(approveBatch).toHaveBeenCalledTimes(1));
    expect(approveBatch).toHaveBeenCalledWith('settings', [a.id, b.id]);
    const outcome = await screen.findByTestId('approve-all-settings-outcome');
    expect(outcome).toHaveTextContent('Approved 1 of 2 settings changes together (batch batch-9)');
    expect(outcome).toHaveTextContent(`Not approved: ${b.id} — decided meanwhile`);
    expect(listApprovals).toHaveBeenCalled(); // refreshed after
  });

  it('sends the confirm\u2019s snapshot, not the list a poll changed after it opened (train review survivor)', async () => {
    // ENH-014 train review: the confirm lists a SNAPSHOT and must send exactly those ids. Control: send
    // `changes.map(...)` (the live filtered list) instead of `confirming.map(...)` → red.
    const user = userEvent.setup();
    const a = prune('PUT');
    const b = prune('DELETE');
    setPending([a, b]);
    useUIStore.setState({ activePanel: 'approvals' });
    approveBatch.mockResolvedValue({ batch_id: 'batch-s', kind: 'settings', results: [] });
    render(<ApprovalsPanel />);
    await user.click(screen.getByTestId('approve-all-settings-button'));
    expect(within(screen.getByTestId('approve-all-settings-list')).getAllByTestId('approve-all-settings-item')).toHaveLength(2);
    // A poll lands while the operator reads the confirm: a third settings change the operator has NOT seen.
    const late = prune('PUT', 'checkpoint_prune_keep_best', '9');
    act(() => {
      useApprovalsStore.setState({ pending: [a, b, late] });
    });
    await user.click(screen.getByTestId('approve-all-settings-confirm-button'));
    await waitFor(() => expect(approveBatch).toHaveBeenCalledTimes(1));
    expect(approveBatch).toHaveBeenCalledWith('settings', [a.id, b.id]);
  });

  it('a refused batch says nothing was approved and keeps the list open', async () => {
    const user = userEvent.setup();
    setPending([prune('PUT'), prune('DELETE')]);
    approveBatch.mockRejectedValue(new APIError(409, 'not waiting settings requests: pp-x'));
    render(<ApprovalsBanner />);
    await user.click(screen.getByTestId('approve-all-settings-button'));
    await user.click(screen.getByTestId('approve-all-settings-confirm-button'));
    expect(await screen.findByTestId('approve-all-settings-problem')).toHaveTextContent('Nothing was approved');
    expect(screen.getByTestId('approve-all-settings-confirm')).toBeInTheDocument();
  });

  it('there is no reject-all', () => {
    setPending([prune('PUT'), prune('DELETE')]);
    render(<ApprovalsBanner />);
    expect(screen.queryByText(/reject all/i)).toBeNull();
  });
});
