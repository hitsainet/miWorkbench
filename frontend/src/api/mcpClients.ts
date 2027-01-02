/**
 * ENH-015 (FR-14 – FR-16): the Connected clients routes. Operator only: the backend refuses the agent header, and no
 * MCP tool calls them (BR-10).
 */
import { fetchAPI } from './client';

/** One row (contract `ConnectedClientRow`): never a token, key or hash. */
export interface ConnectedClient {
  client_id: string;
  client_name: string;
  kind: 'oauth' | 'key';
  redirect_uris: string[];
  resource: string | null;
  approved_by: string;
  approved_at: string | null;
  last_used_at: string | null;
  last_source_address: string | null;
  last_user_agent: string | null;
  status: 'active' | 'revoked';
  revoked_at: string | null;
  revoked_by: string | null;
  revoked_reason: 'operator' | 'refresh_token_reuse' | 'authorization_code_reuse' | null;
}

/** The one answer that shows a per-client key (contract `ClientKeyIssueAnswer`), once. */
export interface ClientKeyIssued {
  client_id: string;
  client_name: string;
  kind: 'key';
  key: string;
  shown_once: true;
}

export async function listConnectedClients(): Promise<{ clients: ConnectedClient[] }> {
  return fetchAPI('/mcp/clients');
}

export async function revokeConnectedClient(clientId: string): Promise<ConnectedClient> {
  return fetchAPI(`/mcp/clients/${encodeURIComponent(clientId)}/revoke`, { method: 'POST' });
}

export async function issueClientKey(clientName: string): Promise<ClientKeyIssued> {
  return fetchAPI('/mcp/clients/keys', { method: 'POST', body: JSON.stringify({ client_name: clientName }) });
}
