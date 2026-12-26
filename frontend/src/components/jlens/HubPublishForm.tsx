/**
 * "Publish profiles to Hub" on one stored handoff (operator 2026-12-18): the UI twin of `publish_jlens_handoff_to_hub`.
 *
 * Uploads the handoff's intervention profiles (and, when ticked, its watchlists) beside the lens on the Hub, with an
 * index miServer reads before it imports. The token field is a password input held only in this form's state: it is
 * sent with the request and cleared after it, never stored or shown back. The server refuses a stale handoff and a Hub
 * lens that is not the file the handoff binds; the refusal is shown as it answers.
 */

import { useState } from 'react';
import { Loader2 } from 'lucide-react';
import type { JLensHubDocumentsPublication, JLensHubDocumentsPublishRequest } from '../../types/jlens';

interface HubPublishFormProps {
  handoffId: string;
  hasWatchlists: boolean;
  publish: (handoffId: string, request: JLensHubDocumentsPublishRequest) => Promise<JLensHubDocumentsPublication>;
}

export function HubPublishForm({ handoffId, hasWatchlists, publish }: HubPublishFormProps) {
  const [open, setOpen] = useState(false);
  const [token, setToken] = useState('');
  const [withWatchlists, setWithWatchlists] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [done, setDone] = useState<JLensHubDocumentsPublication | null>(null);

  const submit = async () => {
    setBusy(true);
    setError(null);
    try {
      const request: JLensHubDocumentsPublishRequest = { include_profiles: true, include_watchlists: withWatchlists };
      if (token.trim()) request.access_token = token.trim();
      setDone(await publish(handoffId, request));
      setOpen(false);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setToken('');
      setBusy(false);
    }
  };

  if (done) {
    return (
      <span className="text-emerald-700 dark:text-emerald-400" data-testid={`jlens-hub-published-${handoffId}`}>
        on the Hub: {done.repo} @ {done.revision.slice(0, 10)}… ({done.files.length} files)
      </span>
    );
  }
  if (!open) {
    return (
      <button
        type="button"
        data-testid={`jlens-hub-publish-open-${handoffId}`}
        onClick={() => setOpen(true)}
        className="rounded-control border border-slate-300 px-2 py-0.5 text-slate-700 hover:bg-slate-100 dark:border-slate-600 dark:text-slate-300 dark:hover:bg-slate-700"
      >
        Publish profiles to Hub
      </button>
    );
  }
  return (
    <span className="flex flex-wrap items-center gap-2" data-testid={`jlens-hub-publish-${handoffId}`}>
      <input
        type="password"
        autoComplete="off"
        aria-label="Hugging Face write token"
        placeholder="Hugging Face write token (blank: the configured one)"
        value={token}
        onChange={(e) => setToken(e.target.value)}
        data-testid={`jlens-hub-publish-token-${handoffId}`}
        className="w-64 rounded-control border border-slate-300 px-2 py-0.5 dark:border-slate-600 dark:bg-slate-800"
      />
      {hasWatchlists && (
        <label className="flex items-center gap-1">
          <input
            type="checkbox"
            checked={withWatchlists}
            onChange={(e) => setWithWatchlists(e.target.checked)}
            data-testid={`jlens-hub-publish-watchlists-${handoffId}`}
          />
          watchlists too
        </label>
      )}
      <button
        type="button"
        disabled={busy}
        onClick={() => void submit()}
        data-testid={`jlens-hub-publish-submit-${handoffId}`}
        className="rounded-control bg-emerald-600 px-2 py-0.5 text-white hover:bg-emerald-700 disabled:opacity-50"
      >
        {busy ? <Loader2 className="inline h-3 w-3 animate-spin" aria-hidden="true" /> : 'Publish'}
      </button>
      <button type="button" onClick={() => setOpen(false)} className="text-slate-500 hover:underline">
        Cancel
      </button>
      {error && (
        <span role="alert" className="text-red-600 dark:text-red-400" data-testid={`jlens-hub-publish-error-${handoffId}`}>
          {error}
        </span>
      )}
    </span>
  );
}
