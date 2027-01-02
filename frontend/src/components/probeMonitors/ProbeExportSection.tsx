/**
 * The export flow on a probe's report (033 FR-11, task 6.1).
 *
 * Build → download → publish, with the evidence gate in front of the build. Everything the operator
 * needs to decide is on screen: the rung and its wording, what the last build recorded, and — when
 * the export is impossible — WHY, rather than a disabled button with no explanation.
 *
 * ⚠ AN SAE PROBE WITHOUT A PUBLISHED DICTIONARY CANNOT BE EXPORTED AT ALL, and that is not a
 * judgement call an acknowledgement can waive: a consumer has no way to encode without the
 * dictionary's location and revision. So the section says so and offers the action that fixes it
 * (push the SAE to HuggingFace) instead of a refusal the operator has to decode from a 422.
 */
import { useEffect, useRef, useState } from 'react';
import { Download, FileJson, Hammer, UploadCloud, AlertTriangle, Send } from 'lucide-react';

import { APIError } from '../../api/client';
import { probeMonitorsApi } from '../../api/probeMonitors';
import type {
  ProbeMonitorSummary,
  ProbePublication,
  ProbeSendFile,
  ProbeSendResult,
} from '../../types/probeMonitor';
import { HashValue } from '../common/HashValue';
import { AcknowledgeDialog } from './AcknowledgeDialog';
import { PublishProbeDialog } from './PublishProbeDialog';

interface ProbeExportSectionProps {
  probe: ProbeMonitorSummary;
  rungLanguage: string;
  rungNextStep?: string;
  /** From the probe row. Present only once a definition has been built. */
  definitionBuiltAt?: string | null;
  definitionSha256?: string | null;
  definitionBuild?: Record<string, unknown> | null;
  published?: ProbePublication[];
  /** The SAE's HuggingFace home, when this is a k-sparse probe. Absent ⇒ not exportable. */
  saeHfRepo?: string | null;
  /** Opens the SAE upload flow — the fix for the refusal above. */
  onPushSae?: (saeId: string) => void;
  onBuilt?: () => void;
  /**
   * Feature 039 (FR-20): the identity of the built definition, from the summary's six fields. Passed
   * by the panel, so the rows below are present only when the panel wires them.
   */
  identity?: ProbeDefinitionIdentity | null;
}

/** The six identity fields of `ProbeMonitorSummary` (039 FR-16). */
export type ProbeDefinitionIdentity = Pick<
  ProbeMonitorSummary,
  | 'detector_digest'
  | 'decision_digest'
  | 'decision_revision'
  | 'identity_current'
  | 'identity_stale_reason'
  | 'identity_source'
>;

/** What each `identity_stale_reason` code means, for the badge's tooltip. No behaviour is named. */
const STALE_REASON_TEXT: Record<string, string> = {
  decision_recalibrated: 'the bar was re-cut after this build',
  decision_differs_from_current_bar: 'the bar in force is not the one this file states',
  decision_changed_during_build: 'the bar changed while this definition was being built',
  decision_not_formable: 'the bar in force cannot be written as a contract decision',
  file_missing: 'the cached file is gone',
};

type RecordedFile = { bytes: number | null; sha256: string | null };

function recordedFile(file: unknown): RecordedFile | null {
  if (!file || typeof file !== 'object') return null;
  const entry = file as Record<string, unknown>;
  return {
    bytes: typeof entry.bytes === 'number' ? entry.bytes : null,
    sha256: typeof entry.sha256 === 'string' ? entry.sha256 : null,
  };
}

/**
 * The weights file a v2 build recorded (`definition_build.weights`, `probe_definition_builder`), when there is one.
 *
 * ⚠ THE BUILDER'S KEY, NOT `resolved.weights_file`. Until the 070 follow-up this read `resolved.weights_file`, which
 * the builder never wrote, so no build ever showed its v2 line; the fixture named the same wrong key.
 */
export function weightsFileOf(definitionBuild: Record<string, unknown> | null): RecordedFile | null {
  return recordedFile(definitionBuild?.weights);
}

/** A steerable barrier's steer-parity sidecar (`definition_build.steering.parity_file`, 070), when the build wrote one. */
export function parityFileOf(definitionBuild: Record<string, unknown> | null): RecordedFile | null {
  const steering = definitionBuild?.steering as Record<string, unknown> | undefined | null;
  return recordedFile(steering?.parity_file);
}

/** Bytes as the operator reads them: 4.49 MB, 812 KB, 96 B (decimal units). */
export function formatBytes(bytes: number | null): string {
  if (bytes === null) return 'size not recorded';
  if (bytes >= 1e9) return `${(bytes / 1e9).toFixed(2)} GB`;
  if (bytes >= 1e6) return `${(bytes / 1e6).toFixed(2)} MB`;
  if (bytes >= 1e3) return `${(bytes / 1e3).toFixed(0)} KB`;
  return `${bytes} B`;
}

/** miServer's id for the imported probe: the report's `miserver_probe_id`, else its import answer's `id`. */
function miserverIdOf(result: ProbeSendResult): string | null {
  const id = (result.miserver_probe_id ?? result.import_answer?.id) as unknown;
  return typeof id === 'string' ? id : null;
}

/** What miServer holds after a send, or after a refusal that names it. */
interface Held {
  headState: string | null;
  steerParityState: string | null;
  miserverId: string | null;
}

/** The file miServer still waits for, weights first (its own order, 056 `next.file`); null when it waits for none. */
export function awaitedFile(held: Pick<Held, 'headState' | 'steerParityState'>): ProbeSendFile | null {
  if (held.headState === 'awaiting_weights') return 'weights';
  if (held.steerParityState === 'awaiting_sidecar') return 'steer_parity';
  return null;
}

type SendState =
  | { kind: 'idle' }
  | { kind: 'sending' }
  | ({ kind: 'done'; headState: string; parityNamed: boolean } & Held)
  | ({ kind: 'refused'; code: string; message: string; step: string | null } & Held)
  | { kind: 'unavailable'; reason: string };

function text(value: unknown): string | null {
  return typeof value === 'string' ? value : null;
}

/** The section's state from a report (`ProbeSendReport`). */
function sendDone(result: ProbeSendResult, miserverId: string | null): SendState {
  return {
    kind: 'done',
    headState: text(result.head_state) ?? 'ready',
    steerParityState: text(result.steer_parity_state),
    miserverId: miserverIdOf(result) ?? miserverId,
    parityNamed: Boolean(result.steer_parity_file),
  };
}

/**
 * A failed send as the section shows it: `unavailable`, or miServer's own code (`miserver_code`) and message, the
 * file it refused (`step`), and what it held then, so a refused file can be sent again without a second import.
 */
function sendFailure(caught: unknown, miserverId: string | null = null): SendState {
  if (caught instanceof APIError) {
    const data = caught.data ?? {};
    if (typeof data.unavailable === 'string' || caught.status === 503) {
      return { kind: 'unavailable', reason: String(data.reason ?? caught.detail) };
    }
    return {
      kind: 'refused',
      code: String(data.miserver_code ?? data.code ?? `HTTP ${caught.status}`),
      message: String(data.message ?? caught.detail),
      step: text(data.step),
      headState: text(data.head_state),
      steerParityState: text(data.steer_parity_state),
      miserverId: text(data.miserver_probe_id) ?? miserverId,
    };
  }
  return {
    kind: 'refused',
    code: 'error',
    message: caught instanceof Error ? caught.message : String(caught),
    step: null,
    headState: null,
    steerParityState: null,
    miserverId,
  };
}

const STEP_TEXT: Record<string, string> = {
  import: 'the import',
  weights: 'the weights file',
  steer_parity: 'the steer-parity file',
};

/** The sidecar's line: miServer's state for it, or, for a definition that names one, that miServer never asked. */
function sidecarText(state: string | null): string {
  if (state === 'ready') return 'Steer-parity file: ready';
  if (state === 'awaiting_sidecar') return 'Steer-parity file: miServer is waiting for it';
  if (state) return `Steer-parity file: ${state}`;
  return 'Steer-parity file: not sent — this miServer did not ask for it (before miServer 056 it cannot steer this barrier)';
}

export function ProbeExportSection({
  probe,
  rungLanguage,
  rungNextStep,
  definitionBuiltAt = null,
  definitionSha256 = null,
  definitionBuild = null,
  published = [],
  saeHfRepo = null,
  onPushSae,
  onBuilt,
  identity = null,
}: ProbeExportSectionProps) {
  const [asking, setAsking] = useState(false);
  const [publishing, setPublishing] = useState(false);
  const [busy, setBusy] = useState(false);
  const [message, setMessage] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [send, setSend] = useState<SendState>({ kind: 'idle' });

  // ⚠ CLEAR "Build queued" WHEN THE BUILD ACTUALLY LANDS.
  //
  // This message was set on the 202 and had nothing to clear it — the build job emitted no
  // socket event at all, so a build that finished in seconds still read as queued until the page
  // was reloaded. The backend now emits `probe_monitor:definition_built`, the hook refetches the
  // probes, and `definitionBuiltAt` changes; this turns that into the message going away.
  //
  // Keyed on the TIMESTAMP, not on `built`: rebuilding an already-built definition leaves `built`
  // true throughout, so a boolean would never fire for exactly the case an operator is watching
  // most closely.
  const lastSettled = useRef<string | null>(definitionBuiltAt);
  useEffect(() => {
    if (definitionBuiltAt !== lastSettled.current) {
      lastSettled.current = definitionBuiltAt;
      setMessage(null);
      setError(null);
    }
  }, [definitionBuiltAt]);

  const isSae = probe.variant === 'sae';
  const saeBlocked = isSae && !saeHfRepo;
  const needsAcknowledgement = probe.rung < 2;
  const built = Boolean(definitionBuiltAt);
  const invalidated = (definitionBuild as { invalidated?: { reason?: string } } | null)
    ?.invalidated;
  // ⚠ STRICTLY `=== false`, NOT falsy. The build records three states: true (the conversations
  // re-tokenize), false (they do not), and null/absent (the exporter could not check). Only the
  // middle one is a warning; treating null as false would put a warning on every definition built
  // before the field existed, which is a claim the record does not make.
  const messagesDoNotReproduce =
    (definitionBuild?.resolved as Record<string, unknown> | undefined)
      ?.messages_reproduce_token_ids === false;

  async function build(reason?: string) {
    setBusy(true);
    setError(null);
    setMessage(null);
    try {
      const accepted = await probeMonitorsApi.buildDefinition(probe.id, {
        acknowledgeReason: reason,
      });
      setMessage(`Build queued (${accepted.task_id}). The test vectors are real forward passes.`);
      setAsking(false);
      onBuilt?.();
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : String(caught));
    } finally {
      setBusy(false);
    }
  }

  /** One POST; miServer's import (and the weights PUT, when it asks) run server-side. */
  async function sendToMiserver() {
    setSend({ kind: 'sending' });
    try {
      const result = await probeMonitorsApi.sendToMiserver(probe.id);
      const unavailable = (result as unknown as Record<string, unknown>).unavailable;
      if (typeof unavailable === 'string') {
        const reason = (result as unknown as Record<string, unknown>).reason;
        setSend({ kind: 'unavailable', reason: String(reason ?? unavailable) });
        return;
      }
      setSend(sendDone(result, null));
    } catch (caught) {
      setSend(sendFailure(caught));
    }
  }

  /**
   * Only while miServer waits for a file (`awaiting_weights`, or `awaiting_sidecar` for a steerable barrier's
   * steer-parity sidecar): one POST naming miServer's probe and the file.
   */
  async function sendFileAgain(miserverId: string, file: ProbeSendFile) {
    setSend({ kind: 'sending' });
    try {
      const answer = await probeMonitorsApi.sendWeightsToMiserver(probe.id, miserverId, file);
      setSend(sendDone(answer, miserverId));
    } catch (caught) {
      setSend(sendFailure(caught, miserverId));
    }
  }

  const weightsFile = weightsFileOf(definitionBuild);
  const parityFile = parityFileOf(definitionBuild);
  const awaiting =
    send.kind === 'done' || send.kind === 'refused' ? awaitedFile(send) : null;
  const resendTo = (send.kind === 'done' || send.kind === 'refused') ? send.miserverId : null;

  async function publish(body: { repo_id: string; private: boolean }) {
    setBusy(true);
    setError(null);
    try {
      const accepted = await probeMonitorsApi.publishDefinition(probe.id, body);
      setMessage(`Publish queued (${accepted.task_id}).`);
      setPublishing(false);
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : String(caught));
    } finally {
      setBusy(false);
    }
  }

  return (
    <section
      className="rounded-card border border-slate-700 bg-slate-900/60 p-4"
      data-testid="probe-export-section"
    >
      <div className="flex items-center justify-between gap-3">
        <h3 className="flex items-center gap-2 text-sm font-semibold text-slate-200">
          <FileJson className="h-4 w-4 text-slate-400" />
          Portable definition
        </h3>
        <span className="text-xs text-slate-500">
          {weightsFile ? 'mistudio.probe-definition/v2' : 'mistudio.probe-definition/v1'}
        </span>
      </div>

      {saeBlocked ? (
        <div
          className="mt-3 rounded-control border border-amber-800 bg-amber-950/30 p-3"
          data-testid="probe-export-sae-blocked"
        >
          <p className="flex items-start gap-2 text-sm text-amber-200">
            <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" />
            <span>
              This is a k-sparse probe over SAE features, and its dictionary has no HuggingFace
              location. A consumer cannot encode without it, so the definition cannot be built —
              an acknowledgement does not waive this.
            </span>
          </p>
          {probe.sae_id && onPushSae ? (
            <button
              type="button"
              onClick={() => onPushSae(probe.sae_id as string)}
              className="mt-2 rounded-control bg-amber-600 px-3 py-1.5 text-xs font-medium text-white"
              data-testid="probe-export-push-sae"
            >
              Publish the SAE first
            </button>
          ) : null}
        </div>
      ) : null}

      {invalidated ? (
        <p
          className="mt-3 rounded-control border border-sky-800 bg-sky-950/30 p-2 text-xs text-sky-200"
          data-testid="probe-export-invalidated"
        >
          The previous definition was invalidated ({String(invalidated.reason)}) because what it
          stated changed. Build again.
        </p>
      ) : null}

      <div className="mt-3 flex flex-wrap items-center gap-2">
        <button
          type="button"
          disabled={saeBlocked || busy}
          onClick={() => (needsAcknowledgement ? setAsking(true) : build())}
          className="flex items-center gap-1.5 rounded-control bg-slate-700 px-3 py-1.5 text-sm text-slate-100 hover:bg-slate-600 disabled:cursor-not-allowed disabled:opacity-40"
          data-testid="probe-export-build"
        >
          <Hammer className="h-4 w-4" />
          {built ? 'Rebuild' : 'Build definition'}
        </button>

        <a
          href={built ? probeMonitorsApi.exportUrl(probe.id) : undefined}
          aria-disabled={!built}
          className={`flex items-center gap-1.5 rounded-control border px-3 py-1.5 text-sm ${
            built
              ? 'border-slate-600 text-slate-200 hover:bg-slate-800'
              : 'pointer-events-none border-slate-800 text-slate-600'
          }`}
          data-testid="probe-export-download"
        >
          <Download className="h-4 w-4" />
          Download
        </a>

        <button
          type="button"
          disabled={!built || busy}
          onClick={() => setPublishing(true)}
          className="flex items-center gap-1.5 rounded-control border border-emerald-700 px-3 py-1.5 text-sm text-emerald-300 hover:bg-emerald-950/40 disabled:cursor-not-allowed disabled:opacity-40"
          data-testid="probe-export-publish"
        >
          <UploadCloud className="h-4 w-4" />
          Publish
        </button>

        <button
          type="button"
          disabled={!built || busy || send.kind === 'sending'}
          onClick={() => void sendToMiserver()}
          className="flex items-center gap-1.5 rounded-control border border-sky-700 px-3 py-1.5 text-sm text-sky-300 hover:bg-sky-950/40 disabled:cursor-not-allowed disabled:opacity-40"
          data-testid="probe-export-send-miserver"
        >
          <Send className="h-4 w-4" />
          {send.kind === 'sending' ? 'Sending…' : 'Send to miServer'}
        </button>
      </div>

      {built && weightsFile ? (
        <p className="mt-3 flex flex-wrap items-center gap-1 text-xs text-slate-300" data-testid="probe-export-v2-line">
          Definition v2 · weights file {formatBytes(weightsFile.bytes)} · SHA-256{' '}
          <HashValue value={weightsFile.sha256} label="weights file SHA-256" testId="probe-export-weights-sha" />
        </p>
      ) : null}
      {built && parityFile ? (
        <p className="mt-1 flex flex-wrap items-center gap-1 text-xs text-slate-300" data-testid="probe-export-parity-line">
          Steer-parity file {formatBytes(parityFile.bytes)} · SHA-256{' '}
          <HashValue value={parityFile.sha256} label="steer-parity file SHA-256" testId="probe-export-parity-sha" />
        </p>
      ) : null}

      {send.kind === 'done' ? (
        <div className="mt-2 flex flex-wrap items-center gap-2 text-xs" data-testid="probe-export-send-state">
          <span className={send.headState === 'ready' ? 'text-emerald-300' : 'text-amber-300'}>
            {send.headState === 'ready'
              ? 'miServer: ready'
              : send.headState === 'awaiting_weights'
                ? 'miServer: waiting for weights'
                : `miServer: ${send.headState}`}
          </span>
          {send.parityNamed || send.steerParityState ? (
            <span
              className={send.steerParityState === 'ready' ? 'text-emerald-300' : 'text-amber-300'}
              data-testid="probe-export-send-sidecar-state"
            >
              {sidecarText(send.steerParityState)}
            </span>
          ) : null}
        </div>
      ) : null}
      {send.kind === 'refused' ? (
        <p className="mt-2 text-xs text-red-300" data-testid="probe-export-send-refused">
          miServer refused{send.step ? ` ${STEP_TEXT[send.step] ?? send.step}` : ''}:{' '}
          <span className="font-mono">{send.code}</span> — {send.message}
        </p>
      ) : null}
      {awaiting && resendTo ? (
        <div className="mt-1 flex flex-wrap items-center gap-2 text-xs">
          {awaiting === 'weights' ? (
            <button
              type="button"
              onClick={() => void sendFileAgain(resendTo, 'weights')}
              className="rounded-control border border-amber-600 px-2 py-0.5 text-amber-200 hover:bg-amber-950/40"
              data-testid="probe-export-send-weights-again"
            >
              Send weights again
            </button>
          ) : (
            <button
              type="button"
              onClick={() => void sendFileAgain(resendTo, 'steer_parity')}
              className="rounded-control border border-amber-600 px-2 py-0.5 text-amber-200 hover:bg-amber-950/40"
              data-testid="probe-export-send-sidecar"
            >
              Send steer-parity file
            </button>
          )}
        </div>
      ) : null}
      {send.kind === 'unavailable' ? (
        <p className="mt-2 text-xs text-amber-300" data-testid="probe-export-send-unavailable">
          miServer unavailable: {send.reason}
        </p>
      ) : null}

      {built ? (
        <dl
          className="mt-3 grid grid-cols-2 gap-x-4 gap-y-1 text-xs"
          data-testid="probe-export-built"
        >
          <dt className="text-slate-500">Built</dt>
          <dd className="text-slate-300">{definitionBuiltAt}</dd>
          <dt className="text-slate-500">sha256</dt>
          <dd className="truncate">
            <HashValue value={definitionSha256} label="file sha256" />
          </dd>
          {definitionBuild?.resolved ? (
            <>
              <dt className="text-slate-500">Vectors</dt>
              <dd className="text-slate-300">
                {String((definitionBuild.resolved as Record<string, unknown>).vectors)}
              </dd>
              <dt className="text-slate-500">Size</dt>
              <dd className="text-slate-300">
                {String((definitionBuild.resolved as Record<string, unknown>).bytes)} bytes
              </dd>
              <dt className="text-slate-500">Score</dt>
              <dd className="text-slate-300" data-testid="probe-export-authoritative-input">
                {String(
                  (definitionBuild.resolved as Record<string, unknown>).authoritative_input ??
                    'token_ids',
                )}
              </dd>
            </>
          ) : null}
        </dl>
      ) : (
        <p className="mt-3 text-xs text-slate-500">
          No definition has been built yet.
        </p>
      )}

      {/*
        Feature 039 (FR-20): WHICH detector and WHICH decision the built file states. Shown for a
        built file and for an invalidated one (the identity it carried), never invented: a value
        the server did not record reads "not recorded". `identity_current` speaks to the DECISION
        only — a detector change cannot be known without a rebuild.
      */}
      {identity && identity.identity_source ? (
        <dl
          className="mt-3 grid grid-cols-2 gap-x-4 gap-y-1 text-xs"
          data-testid="probe-export-identity"
        >
          <dt className="text-slate-500">Detector digest</dt>
          <dd>
            <HashValue value={identity.detector_digest} label="detector digest" testId="probe-export-detector-digest" />
          </dd>
          <dt className="text-slate-500">Decision digest</dt>
          <dd>
            <HashValue value={identity.decision_digest} label="decision digest" testId="probe-export-decision-digest" />
          </dd>
          <dt className="text-slate-500">Decision revision</dt>
          <dd className="text-slate-300" data-testid="probe-export-decision-revision">
            {identity.decision_revision ?? 'not recorded'}
          </dd>
        </dl>
      ) : null}
      {identity && identity.identity_current === false ? (
        <p
          className="mt-2 inline-block rounded-control border border-amber-500/40 bg-amber-500/10 px-2 py-1 text-xs text-amber-200"
          data-testid="probe-export-identity-stale"
          title={
            STALE_REASON_TEXT[identity.identity_stale_reason ?? ''] ??
            identity.identity_stale_reason ??
            undefined
          }
        >
          {identity.identity_stale_reason === 'decision_not_formable'
            ? // Review R1: nothing need have changed — the bar in force simply cannot be written as a
              // decision, so it cannot be compared with this file. Saying "changed" would be a guess.
              'unverified — the bar in force cannot be written as a decision'
            : 'stale — decision changed since this build'}
        </p>
      ) : null}
      {identity && identity.identity_source === 'recomputed' ? (
        <p className="mt-2 text-xs text-slate-500" data-testid="probe-export-identity-recomputed">
          Recomputed from a file built before digests were recorded.
        </p>
      ) : null}

      {/*
        ⚠ THE OPERATOR IS THE LAST PERSON WHO CAN PREVENT THIS MISTAKE. A consumer handed the file
        will reasonably score the conversation it shows; on this corpus that misses the recorded
        score by up to 1.153 against a 0.05 tolerance, because `messages` is a reconstruction and
        re-rendering it adds template tokens. Measured per build, so this warns only when it is
        true.
      */}
      {built && messagesDoNotReproduce ? (
        <p
          className="mt-2 rounded-control border border-amber-500/40 bg-amber-500/10 px-2 py-1.5 text-xs text-amber-200"
          data-testid="probe-export-messages-warning"
        >
          The conversations in this file do not re-tokenize to the token ids that were scored, so a
          consumer must score <span className="font-mono">token_ids</span>. Re-rendering{' '}
          <span className="font-mono">messages</span> through the chat template adds tokens the
          scored rows never had.
        </p>
      ) : null}

      {published.length ? (
        <div className="mt-3" data-testid="probe-export-published">
          <p className="text-xs font-medium uppercase tracking-wide text-slate-500">
            Published ({published.length})
          </p>
          <ul className="mt-1 space-y-1">
            {published.map((entry, index) => (
              <li key={`${entry.repo_id}-${index}`} className="text-xs text-slate-300">
                <a
                  href={`https://huggingface.co/${entry.repo_id}`}
                  target="_blank"
                  rel="noreferrer"
                  className="text-sky-400 hover:underline"
                >
                  {entry.repo_id}
                </a>{' '}
                <span className="text-slate-500">
                  {entry.private ? 'private' : 'public'} · {entry.revision?.slice(0, 8) ?? 'no sha'}{' '}
                  · {entry.at}
                </span>
              </li>
            ))}
          </ul>
        </div>
      ) : null}

      {message ? (
        <p className="mt-3 text-xs text-emerald-300" data-testid="probe-export-message">
          {message}
        </p>
      ) : null}
      {error ? (
        <p className="mt-3 text-xs text-red-300" data-testid="probe-export-error">
          {error}
        </p>
      ) : null}

      {asking ? (
        <AcknowledgeDialog
          rung={probe.rung}
          rungLanguage={rungLanguage}
          nextStep={rungNextStep}
          busy={busy}
          onCancel={() => setAsking(false)}
          onConfirm={(reason) => build(reason)}
        />
      ) : null}
      {publishing ? (
        <PublishProbeDialog
          probeName={probe.id}
          rung={probe.rung}
          rungLanguage={rungLanguage}
          busy={busy}
          error={error}
          onCancel={() => setPublishing(false)}
          onConfirm={publish}
        />
      ) : null}
    </section>
  );
}
