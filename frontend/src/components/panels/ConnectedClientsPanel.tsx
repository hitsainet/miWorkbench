/**
 * ENH-015 Connected clients (FPRD FR-14 – FR-17; Q1 (a), Q3 (a)): every MCP client the operator approved and every
 * per-client key, revoked ones kept; Revoke on a row; and, behind "Add a client that cannot connect itself", a
 * per-client key shown ONCE. Operator only: the backend refuses the agent header and no MCP tool reaches these.
 *
 * Every field is a text node. The key is held only in this component's state until the operator closes the notice.
 */
import { useCallback, useEffect, useState } from 'react';
import { Copy, KeyRound } from 'lucide-react';
import {
  issueClientKey,
  listConnectedClients,
  revokeConnectedClient,
  type ClientKeyIssued,
  type ConnectedClient,
} from '../../api/mcpClients';
import { formatLocal } from '../../utils/formatLocal';

const REVOKED_WHY: Record<string, string> = {
  operator: 'revoked by the operator',
  refresh_token_reuse: 'revoked: an old refresh token was used again',
  authorization_code_reuse: 'revoked: a sign-in code was used twice',
};

function when(value: string | null): string {
  return value ? formatLocal(value).text : 'never';
}

export function ConnectedClientsPanel() {
  const [clients, setClients] = useState<ConnectedClient[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState<string | null>(null);
  const [adding, setAdding] = useState(false);
  const [name, setName] = useState('');
  const [issued, setIssued] = useState<ClientKeyIssued | null>(null);
  const [copied, setCopied] = useState(false);

  const load = useCallback(async () => {
    try {
      setClients((await listConnectedClients()).clients);
      setError(null);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    }
  }, []);

  useEffect(() => {
    void load();
  }, [load]);

  const revoke = async (client: ConnectedClient) => {
    if (!window.confirm(`Revoke ${client.client_name}? Its next call to the MCP server is refused.`)) return;
    setBusy(client.client_id);
    try {
      await revokeConnectedClient(client.client_id);
      await load();
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(null);
    }
  };

  const issue = async () => {
    const trimmed = name.trim();
    if (!trimmed) return;
    setBusy('issue');
    try {
      setIssued(await issueClientKey(trimmed));
      setCopied(false);
      setName('');
      setAdding(false);
      await load();
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(null);
    }
  };

  const copyKey = async () => {
    if (!issued) return;
    try {
      await navigator.clipboard?.writeText(issued.key);
      setCopied(true);
    } catch {
      setCopied(false);
    }
  };

  return (
    <div className="p-4 sm:p-6 space-y-6 max-w-full" data-testid="connected-clients-panel">
      <header>
        <h1 className="text-xl font-semibold text-slate-900 dark:text-slate-100 flex items-center gap-2">
          <KeyRound className="w-5 h-5 text-emerald-500" aria-hidden="true" />
          Connected clients
        </h1>
        <p className="text-sm text-slate-600 dark:text-slate-400">
          AI clients you approved to use miWorkbench's MCP server, and keys you issued. A client asks once, in Approvals;
          revoking it here refuses its next call.
        </p>
      </header>

      {error && (
        <p className="text-xs text-red-600 dark:text-red-400" role="alert" data-testid="connected-clients-error">
          {error}
        </p>
      )}

      {issued && (
        <section
          className="border border-amber-400 bg-amber-50 dark:bg-amber-950/40 rounded-control p-3 space-y-2"
          data-testid="client-key-issued"
          aria-live="polite"
        >
          <p className="text-sm font-semibold text-amber-900 dark:text-amber-100">
            The key for {issued.client_name}. It is shown once: copy it now. It cannot be read again.
          </p>
          <p className="font-mono text-xs break-all text-slate-900 dark:text-slate-100" data-testid="client-key-value">
            {issued.key}
          </p>
          <p className="text-xs text-slate-700 dark:text-slate-300">
            Give it to the client as <span className="font-mono">Authorization: Bearer &lt;key&gt;</span>.
          </p>
          <div className="flex flex-wrap gap-2">
            <button type="button" onClick={() => void copyKey()}
              className="px-2 py-1 text-xs rounded-control border border-slate-300 dark:border-slate-600 flex items-center gap-1">
              <Copy className="w-3 h-3" aria-hidden="true" /> {copied ? 'Copied' : 'Copy the key'}
            </button>
            <button type="button" onClick={() => setIssued(null)} data-testid="client-key-done"
              className="px-2 py-1 text-xs rounded-control bg-slate-800 text-white dark:bg-slate-200 dark:text-slate-900">
              I have copied it
            </button>
          </div>
        </section>
      )}

      <section className="space-y-2" aria-labelledby="connected-clients-heading">
        <h2 id="connected-clients-heading" className="text-base font-medium text-slate-900 dark:text-slate-100">
          Clients ({clients?.length ?? 0})
        </h2>
        {clients === null ? (
          <p className="text-sm text-slate-500">Loading…</p>
        ) : clients.length === 0 ? (
          <p className="text-sm text-slate-500" data-testid="connected-clients-empty">No client is connected yet.</p>
        ) : (
          <ul className="space-y-2">
            {clients.map((c) => (
              <li key={c.client_id} data-testid="connected-client-row" data-client-id={c.client_id}
                className="border border-slate-200 dark:border-slate-700 rounded-control px-3 py-2 space-y-1 bg-white dark:bg-slate-900/60">
                <div className="flex flex-wrap items-center gap-2">
                  <span className="text-sm font-semibold text-slate-900 dark:text-slate-100">{c.client_name}</span>
                  <span className="text-[11px] px-1.5 py-0.5 rounded-full border border-slate-300 dark:border-slate-600">
                    {c.kind === 'key' ? 'Per-client key' : 'OAuth'}
                  </span>
                  <span data-testid="connected-client-status"
                    className={`text-[11px] px-1.5 py-0.5 rounded-full ${c.status === 'active'
                      ? 'bg-emerald-100 text-emerald-800 dark:bg-emerald-900/60 dark:text-emerald-200'
                      : 'bg-slate-200 text-slate-700 dark:bg-slate-700 dark:text-slate-200'}`}>
                    {c.status === 'active' ? 'Active' : REVOKED_WHY[c.revoked_reason ?? 'operator'] ?? 'Revoked'}
                  </span>
                </div>
                <dl className="text-xs grid grid-cols-[auto_1fr] gap-x-3 gap-y-0.5">
                  {c.kind === 'oauth' && (
                    <>
                      <dt className="text-slate-500">Redirect address</dt>
                      <dd className="break-all">{c.redirect_uris.join(', ')}</dd>
                    </>
                  )}
                  <dt className="text-slate-500">Approved</dt>
                  <dd>{`${when(c.approved_at)} by ${c.approved_by}`}</dd>
                  <dt className="text-slate-500">Last used</dt>
                  <dd>{c.last_used_at ? `${when(c.last_used_at)} from ${c.last_source_address ?? 'unknown'}` : 'never'}</dd>
                  {c.last_user_agent && (
                    <>
                      <dt className="text-slate-500">User agent</dt>
                      <dd className="break-all">{c.last_user_agent}</dd>
                    </>
                  )}
                  {c.revoked_at && (
                    <>
                      <dt className="text-slate-500">Revoked</dt>
                      <dd>{`${when(c.revoked_at)} by ${c.revoked_by ?? 'the system'}`}</dd>
                    </>
                  )}
                </dl>
                {c.status === 'active' && (
                  <button type="button" disabled={busy === c.client_id} onClick={() => void revoke(c)}
                    data-testid="connected-client-revoke"
                    className="px-2 py-1 text-xs rounded-control border border-red-300 text-red-700 dark:text-red-300 dark:border-red-800 disabled:opacity-50">
                    Revoke
                  </button>
                )}
              </li>
            ))}
          </ul>
        )}
      </section>

      <section className="space-y-2">
        {!adding ? (
          <button type="button" onClick={() => setAdding(true)} data-testid="add-client-key"
            className="px-3 py-1.5 text-sm rounded-control border border-slate-300 dark:border-slate-600">
            Add a client that cannot connect itself
          </button>
        ) : (
          <div className="space-y-2 border border-slate-200 dark:border-slate-700 rounded-control p-3">
            <p className="text-xs text-slate-700 dark:text-slate-300">
              For a client that cannot sign in by itself. miWorkbench makes a key for it and shows the key once; only
              its hash is kept. You can revoke it here at any time.
            </p>
            <label className="block text-xs text-slate-700 dark:text-slate-300">
              Client name
              <input value={name} onChange={(e) => setName(e.target.value)} maxLength={200}
                data-testid="add-client-key-name"
                className="mt-1 block w-full max-w-sm px-2 py-1 rounded-control border border-slate-300 dark:border-slate-600 bg-white dark:bg-slate-900" />
            </label>
            <div className="flex gap-2">
              <button type="button" disabled={!name.trim() || busy === 'issue'} onClick={() => void issue()}
                data-testid="add-client-key-issue"
                className="px-2 py-1 text-xs rounded-control bg-slate-800 text-white dark:bg-slate-200 dark:text-slate-900 disabled:opacity-50">
                Make the key
              </button>
              <button type="button" onClick={() => setAdding(false)}
                className="px-2 py-1 text-xs rounded-control border border-slate-300 dark:border-slate-600">
                Cancel
              </button>
            </div>
          </div>
        )}
      </section>
    </div>
  );
}
