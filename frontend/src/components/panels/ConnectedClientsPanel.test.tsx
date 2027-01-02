/**
 * ENH-015 (FR-7, FR-14 – FR-16; Q1 (a), Q3 (a)): the Connected clients page, its nav entry beside Approvals, the key
 * shown once, revoke, and the client-connection card with its non-loopback warning.
 *
 * NEGATIVE CONTROLS (record 0xcc/reviews/train_enh015_miworkbench_2026-12-01.md): delete the connected-clients
 * navItems entry → the nav test red; delete the `<ClientConnectCard …/>` line in ApprovalCard → the card tests red;
 * delete the `revokeConnectedClient` call → the revoke test red.
 */
import { describe, it, expect, vi, beforeEach } from 'vitest';
import { fireEvent, render, screen, waitFor } from '@testing-library/react';

vi.mock('../../api/featureGroups', () => ({
  listApprovals: vi.fn(), listDecidedApprovals: vi.fn(() => new Promise(() => {})), approveRequest: vi.fn(),
  denyRequest: vi.fn(), getCodeRuleState: vi.fn(), HISTORY_PAGE: 200,
}));
vi.mock('../../api/models', () => ({ getModel: vi.fn() }));
vi.mock('../../api/probeMonitors', () => ({ probeMonitorsApi: { listDatasets: vi.fn(() => Promise.resolve([])) } }));
vi.mock('../../api/system', () => ({ getGPUList: vi.fn(() => Promise.resolve({ gpus: [] })) }));
vi.mock('../../api/mcpClients', () => ({
  listConnectedClients: vi.fn(),
  revokeConnectedClient: vi.fn(),
  issueClientKey: vi.fn(),
}));

import { ConnectedClientsPanel } from './ConnectedClientsPanel';
import { ApprovalCard, ClientConnectCard, EMPTY_CONTEXT } from '../approvals/ApprovalCard';
import { navItems } from '../layout/Sidebar';
import { PANEL_IDS } from '../../config/panels';
import * as api from '../../api/mcpClients';
import type { ApprovalRequest } from '../../types/featureGroups';

const ROW: api.ConnectedClient = {
  client_id: 'mwb_cl_AAAAAAAAAAAAAAAAAAAAAA', client_name: 'Codex', kind: 'oauth',
  redirect_uris: ['http://127.0.0.1:1455/callback/x'], resource: 'https://mcp-workbench.hitsai.net/mcp',
  approved_by: 'operator', approved_at: '2026-12-01T10:00:00Z', last_used_at: null, last_source_address: null,
  last_user_agent: null, status: 'active', revoked_at: null, revoked_by: null, revoked_reason: null,
};

beforeEach(() => {
  vi.mocked(api.listConnectedClients).mockReset().mockResolvedValue({ clients: [ROW] });
  vi.mocked(api.revokeConnectedClient).mockReset().mockResolvedValue({ ...ROW, status: 'revoked' });
  vi.mocked(api.issueClientKey).mockReset();
});

describe('Connected clients', () => {
  it('has its own nav entry immediately before Approvals (Approvals sits just above Help, 2026-12-29)', () => {
    const ids = navItems.map((i) => i.id);
    expect(ids.indexOf('connected-clients')).toBe(ids.indexOf('approvals') - 1);
    expect(PANEL_IDS).toContain('connected-clients');
  });

  it('lists a client and revokes it once', async () => {
    vi.spyOn(window, 'confirm').mockReturnValue(true);
    render(<ConnectedClientsPanel />);
    await screen.findByText('Codex');
    fireEvent.click(screen.getByTestId('connected-client-revoke'));
    await waitFor(() => expect(api.revokeConnectedClient).toHaveBeenCalledTimes(1));
    expect(api.revokeConnectedClient).toHaveBeenCalledWith(ROW.client_id);
  });

  it('shows a per-client key once, behind its button, and forgets it', async () => {
    const key = 'mwb_ck_' + 'k'.repeat(43);
    vi.mocked(api.issueClientKey).mockResolvedValue({
      client_id: 'mwb_cl_BBBBBBBBBBBBBBBBBBBBBB', client_name: 'Old client', kind: 'key', key, shown_once: true,
    });
    render(<ConnectedClientsPanel />);
    await screen.findByText('Codex');
    expect(screen.queryByTestId('add-client-key-name')).toBeNull();
    fireEvent.click(screen.getByTestId('add-client-key'));
    fireEvent.change(screen.getByTestId('add-client-key-name'), { target: { value: 'Old client' } });
    fireEvent.click(screen.getByTestId('add-client-key-issue'));
    expect((await screen.findByTestId('client-key-value')).textContent).toBe(key);
    expect(api.issueClientKey).toHaveBeenCalledWith('Old client');
    fireEvent.click(screen.getByTestId('client-key-done'));
    expect(screen.queryByText(key)).toBeNull();
  });
});

function connect(loopback: boolean): ApprovalRequest {
  const c = {
    client_id: 'mwb_cl_AAAAAAAAAAAAAAAAAAAAAA', client_name: 'claude.ai',
    redirect_uri: loopback ? 'http://127.0.0.1:5/cb' : 'https://claude.ai/api/mcp/auth_callback',
    redirect_is_loopback: loopback, warnings: loopback ? [] : ['non_loopback_redirect'], source_address: '10.0.0.9',
    user_agent: 'UA/1', scope: 'full', resource: 'https://mcp-workbench.hitsai.net/mcp',
    issuer: 'https://mcp-workbench.hitsai.net', requested_at: '2026-12-01T10:00:00Z', expires_at: '2026-12-01T10:10:00Z',
  };
  return { id: 'a1', tool_name: 'mcp_client_connect', payload: c, client_connection: c, status: 'pending', reason: null,
    steering_task_id: null, created_at: c.requested_at, resolved_at: null };
}

describe('the client-connection card (FR-7)', () => {
  it('says who wants what in plain words and warns on a non-loopback redirect', () => {
    render(<ClientConnectCard request={connect(false)} />);
    expect(screen.getByTestId('approval-client-connect-sentence').textContent)
      .toBe("claude.ai on 10.0.0.9 wants to use miWorkbench's tools.");
    expect(screen.getByTestId('approval-non-loopback-warning')).toBeTruthy();
    expect(screen.getByText('https://claude.ai/api/mcp/auth_callback')).toBeTruthy();
  });

  it('names the trusted source, never the proxy-reported forwarded_for (ENH015-F7-CFIP)', () => {
    const r = connect(false);
    const c = { ...r.client_connection, forwarded_for: '192.168.244.10' } as typeof r.client_connection;
    render(<ClientConnectCard request={{ ...r, payload: c, client_connection: c }} />);
    expect(screen.getByTestId('approval-client-connect-sentence').textContent)
      .toBe("claude.ai on 10.0.0.9 wants to use miWorkbench's tools.");
    expect(screen.getByText('10.0.0.9 (proxy says 192.168.244.10)')).toBeTruthy();
  });

  it('shows no warning for a loopback redirect', () => {
    render(<ClientConnectCard request={connect(true)} />);
    expect(screen.queryByTestId('approval-non-loopback-warning')).toBeNull();
  });
});

describe('the approval card renders a client connection (FR-7 wiring)', () => {
  it('shows the connection facts and the warning on the shared card, without opening details', () => {
    render(<ApprovalCard request={connect(false)} context={EMPTY_CONTEXT} />);
    expect(screen.getByTestId('approval-action').textContent).toBe('Connect an MCP client');
    expect(screen.getByTestId('approval-client-connect-sentence')).toBeTruthy();
    expect(screen.getByTestId('approval-non-loopback-warning')).toBeTruthy();
  });
});
