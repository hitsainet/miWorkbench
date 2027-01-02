/**
 * J-lens artifact registry for the selected model.
 *
 * PRESENCE IS NOT VALIDITY, and the strip says which it is showing. An artifact
 * listed here has been found on disk; whether it can be read out is the outcome
 * of running the validation suite, and until that runs the strip reports
 * "not validated" rather than a tick.
 *
 * `passed` vs `serviceable` is surfaced rather than collapsed. Two of the six
 * checks need a live external consumer, so a validation run from the workbench
 * reports them NOT_RUN and `passed` is false — which means "not yet cleared for
 * handover", not "broken". Showing a red cross there would be a lie about a
 * perfectly good artifact.
 */

import { useState } from 'react';
import { CheckCircle2, CircleSlash, Clock, Loader2, XCircle } from 'lucide-react';
import { jlensApi } from '../../api/jlens';
import { LayerCoverage, missingLayers } from './LayerCoverage';
import { RevalidateStaged } from './RevalidateStaged';
import { MergeParts } from './MergeParts';
import { WspExportCard } from './WspExportCard';
import { JLensWspCandidateImport } from './JLensWspCandidateImport';
import { JLensWspExperiments } from './JLensWspExperiments';
import { HelpLink } from '../help/HelpLink';
import { lensesOfModel } from '../../stores/jlensStore';

/** The lens's weights identity against the loaded model (050 FR-050.6 to .9), in words. */
const IDENTITY_LABEL: Record<string, string> = {
  match: 'matches the model it was fitted on',
  stale: 'STALE — the weights differ from the ones the lens was fitted on',
  not_checked: 'not checked (the lens or the model records no identity)',
};
const IDENTITY_TONE: Record<string, string> = {
  match: 'text-emerald-700 dark:text-emerald-400',
  stale: 'text-red-600 dark:text-red-400',
};
import type {
  JLensArtifactSummary,
  JLensValidationResponse,
} from '../../types/jlens';

interface ArtifactsStripProps {
  artifacts: JLensArtifactSummary[];
  /** Pre-fill a fit with exactly the layers this artifact is missing. */
  onFitMissing?: (layers: number[]) => void;
  /** Slug this model's repo id would produce (its DEFAULT lens id); '' when no model is selected. */
  expectedSlug: string;
  /** ENH-016 B5: the lens id the panel reads through (a variant, or the default); defaults to `expectedSlug`. */
  selectedSlug?: string;
  /** ENH-016 B5: pick which of the model's lenses the panel uses (null = its default). */
  onSelectLens?: (lensId: string | null) => void;
  /** Dimensions the envelope bound is derived from — of THIS model. */
  dims: { d_model: number; n_layers: number; n_vocab: number } | null;
  /** The selected model, which a staged re-validation names (ENH-014 A 85). */
  modelId?: string;
  /** Re-list the registry after a restore or a committed re-validation. */
  onChanged?: () => void;
}

const LOCAL_CHECKS = ['structural', 'naming', 'envelope', 'semantic'];

function statusIcon(status: string) {
  if (status === 'pass') {
    return <CheckCircle2 className="h-3.5 w-3.5 text-emerald-500" />;
  }
  if (status === 'fail') {
    return <XCircle className="h-3.5 w-3.5 text-red-500" />;
  }
  if (status === 'deferred') {
    // DISTINCT FROM not_run, WHICH IS THE WHOLE POINT. Deferred means "known
    // to be unrunnable here, and published anyway"; not_run means "we do not
    // know". They used to render identically because `deferred` did not exist
    // as a status at all — the two consumer-interop checks were stamped `pass`,
    // so this row showed a green tick for something nothing had run.
    return (
      <Clock
        className="h-3.5 w-3.5 text-amber-500"
        aria-label="deferred — not run here"
      />
    );
  }
  return <CircleSlash className="h-3.5 w-3.5 text-slate-400" />;
}

export function ArtifactsStrip({
  artifacts,
  expectedSlug,
  dims,
  onFitMissing,
  modelId = '',
  onChanged,
  selectedSlug,
  onSelectLens,
}: ArtifactsStripProps) {
  const [report, setReport] = useState<JLensValidationResponse | null>(null);
  const [running, setRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [restoreNote, setRestoreNote] = useState<string | null>(null);
  const [restoring, setRestoring] = useState(false);

  const [defaulting, setDefaulting] = useState(false);
  // Gap G-M: the "Record identity" form of an acquired lens (its identity check reads not_checked).
  const [identityOpen, setIdentityOpen] = useState(false);
  const [identityReason, setIdentityReason] = useState('');
  const [identityRevision, setIdentityRevision] = useState('');
  const [recordingIdentity, setRecordingIdentity] = useState(false);
  // ENH-016 B5: every lens of this model (default first), and the one the panel reads through.
  const lenses = lensesOfModel(artifacts, expectedSlug);
  const activeSlug = selectedSlug || expectedSlug;
  const mine = expectedSlug
    ? artifacts.find((a) => a.slug === activeSlug) ??
      artifacts.find((a) => a.slug === expectedSlug)
    : undefined;

  /**
   * "Make default" (ENH-016 B5, the twin of `set_default_jlens`). A SWAP of `<model-slug>@<variant>` and
   * `<model-slug>`: the previous default takes the promoted lens's id, so doing it again swaps them back, and nothing
   * is deleted. It changes which lens every default read uses, so it asks.
   */
  const makeDefault = async (lensId: string) => {
    if (
      !window.confirm(
        `Make ${lensId} the default lens of this model? The current default becomes ${lensId}; doing it again swaps them back.`
      )
    ) {
      return;
    }
    setDefaulting(true);
    setError(null);
    setRestoreNote(null);
    try {
      const outcome = await jlensApi.setDefaultLens(lensId);
      setReport(null);
      onSelectLens?.(null);
      setRestoreNote(
        `${outcome.promoted_from} is now the default lens (${outcome.lens_id})` +
          (outcome.displaced_to ? `; the previous default is now ${outcome.displaced_to}.` : '.')
      );
      onChanged?.();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Making the lens default was refused.');
    } finally {
      setDefaulting(false);
    }
  };

  /**
   * "Record identity" (gap G-M, the twin of `record_jlens_identity`). An acquired lens records no weights identity,
   * so it cannot be gated. The operator states the weights it was fitted on: the loaded weights' commit, or the
   * commit its publisher names. The record is marked as stated, with the reason.
   */
  const recordIdentity = async () => {
    if (!mine || !identityReason.trim()) return;
    setRecordingIdentity(true);
    setError(null);
    setRestoreNote(null);
    try {
      const revision = identityRevision.trim();
      const outcome = await jlensApi.recordIdentity({
        slug: mine.slug,
        reason: identityReason.trim(),
        ...(revision ? { revision } : {}),
      });
      setIdentityOpen(false);
      setIdentityReason('');
      setIdentityRevision('');
      setRestoreNote(
        outcome.identity_check === 'match'
          ? `Recorded the weights identity of ${outcome.slug}; it now matches the loaded weights.`
          : `Recorded the weights identity of ${outcome.slug}; it reads ${outcome.identity_check}` +
              (outcome.changed.length ? ` (${outcome.changed.join(', ')} differ).` : '.')
      );
      onChanged?.();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Recording the identity was refused.');
    } finally {
      setRecordingIdentity(false);
    }
  };

  const runValidation = async () => {
    if (!mine || !dims) return;
    setRunning(true);
    setError(null);
    try {
      setReport(await jlensApi.validateArtifact(mine.slug, dims));
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Validation failed.');
    } finally {
      setRunning(false);
    }
  };

  /**
   * "Restore previous" (ENH-014 A 86, the twin of `restore_jlens_artifact`).
   *
   * A SWAP of `<slug>` and `<slug>.superseded`, so restoring again undoes it and
   * nothing is deleted. It still changes which lens every readout uses, so it asks.
   * A validation report on screen described the lens that is no longer serving, so
   * it is cleared.
   */
  const restorePrevious = async () => {
    if (!mine) return;
    if (
      !window.confirm(
        `Swap the archived lens for ${mine.slug} back into service? The lens serving now becomes the archive; restoring again swaps them back.`
      )
    ) {
      return;
    }
    setRestoring(true);
    setError(null);
    setRestoreNote(null);
    try {
      const outcome = await jlensApi.restoreSuperseded(mine.slug);
      setReport(null);
      setRestoreNote(
        `Restored the archived lens for ${outcome.slug}; the one it replaced is now the archive. Validate before reading out.`
      );
      onChanged?.();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'The restore was refused.');
    } finally {
      setRestoring(false);
    }
  };

  const serviceable =
    report != null &&
    LOCAL_CHECKS.every((c) =>
      report.results.some((r) => r.check === c && r.status === 'pass')
    );

  return (
    <section className="rounded-card border border-slate-200 bg-white p-3 dark:border-slate-700 dark:bg-slate-800">
      <div className="mb-2 flex flex-wrap items-center gap-2">
        <span className="text-xs font-medium text-slate-600 dark:text-slate-400">
          J-lens artifact
        </span>
        {!expectedSlug ? (
          <span className="text-[11px] text-slate-500">Select a model.</span>
        ) : mine ? (
          <>
            <span className="rounded-control border border-slate-300 bg-slate-100 px-2 py-0.5 font-mono text-[11px] text-slate-700 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-300">
              {mine.lens_file}
            </span>
            <span className="font-mono text-[10px] text-slate-500">
              {(mine.size_bytes / 1_000_000).toFixed(1)} MB
            </span>
            {!mine.has_config && (
              <span className="text-[10px] text-amber-600 dark:text-amber-400">
                no config.yaml — the construction recipe is missing
              </span>
            )}
            {mine.derived_from && (
              <span
                data-testid="jlens-artifact-derived"
                className="rounded-full bg-violet-100 px-1 text-[10px] text-violet-700 dark:bg-violet-900/40 dark:text-violet-300"
                title="Imported from a weight-space programming candidate (056)"
              >
                derived from {String(mine.derived_from.parent_slug ?? 'a parent lens')}
                {typeof mine.derived_from.patch_sha256 === 'string'
                  ? ` (WSP patch ${mine.derived_from.patch_sha256.slice(0, 8)})`
                  : ''}
              </span>
            )}
            {mine.gate?.identity_check && (
              <span
                data-testid="jlens-artifact-identity"
                className={`text-[10px] ${IDENTITY_TONE[mine.gate.identity_check] ?? 'text-slate-500'}`}
                title={mine.gate.lens_sha256 ? `lens ${mine.gate.lens_sha256.slice(0, 12)}…` : undefined}
              >
                weights identity: {IDENTITY_LABEL[mine.gate.identity_check] ?? mine.gate.identity_check}
              </span>
            )}
            {mine.gate?.identity_check === 'not_checked' && (
              <button
                type="button"
                data-testid="jlens-record-identity"
                onClick={() => setIdentityOpen((v) => !v)}
                title="An acquired lens records no weights identity: state the weights it was fitted on so it can be gated"
                className="rounded-control border border-slate-300 px-2 py-0.5 text-[10px] text-slate-700 hover:bg-slate-100 dark:border-slate-600 dark:text-slate-300 dark:hover:bg-slate-700"
              >
                Record identity
              </button>
            )}
            <HelpLink topic="jlens-gate" label="Gate and identity" />
            <LayerCoverage
              covered={mine.layers ?? []}
              total={dims?.n_layers ?? null}
              targetLayer={mine.target_layer}
            />
            {onFitMissing &&
              dims?.n_layers &&
              (mine.layers?.length ?? 0) > 0 &&
              missingLayers(mine.layers ?? [], dims.n_layers).length > 0 && (
                <button
                  type="button"
                  onClick={() =>
                    onFitMissing(missingLayers(mine.layers ?? [], dims.n_layers))
                  }
                  title="Open the fit form with exactly the unfitted layers filled in"
                  className="rounded-control border border-amber-400 px-2 py-0.5 text-[10px] text-amber-700 hover:bg-amber-50 dark:border-amber-600 dark:text-amber-400 dark:hover:bg-amber-950/40"
                >
                  Fit the missing{' '}
                  {missingLayers(mine.layers ?? [], dims.n_layers).length}
                </button>
              )}
            <button
              type="button"
              onClick={runValidation}
              title={
                dims
                  ? undefined
                  : "This model's dimensions are unknown, and the envelope bound is derived from them — a guessed bound reports a verdict it never computed."
              }
              disabled={running || !dims}
              className="ml-auto rounded-control border border-slate-300 px-2 py-1 text-xs text-slate-700 hover:bg-slate-100 disabled:opacity-50 dark:border-slate-600 dark:text-slate-300 dark:hover:bg-slate-700"
            >
              {running ? (
                <span className="flex items-center gap-1">
                  <Loader2 className="h-3 w-3 animate-spin" /> Validating…
                </span>
              ) : (
                'Validate'
              )}
            </button>
            <button
              type="button"
              onClick={() => void restorePrevious()}
              disabled={restoring}
              title="Swap the archived (superseded) lens back into service"
              className="rounded-control border border-slate-300 px-2 py-1 text-xs text-slate-700 hover:bg-slate-100 disabled:opacity-50 dark:border-slate-600 dark:text-slate-300 dark:hover:bg-slate-700"
            >
              {restoring ? 'Restoring…' : 'Restore previous'}
            </button>
          </>
        ) : (
          <span className="text-[11px] text-slate-500 dark:text-slate-500">
            No artifact for this model. The logit lens needs none; the Jacobian
            lens does — fit one to enable it.
          </span>
        )}
      </div>

      {lenses.length > 1 && (
        <div className="mb-2 flex flex-wrap items-center gap-1.5" data-testid="jlens-lens-picker">
          <span className="text-[11px] text-slate-500">Lenses of this model:</span>
          {lenses.map((l) => {
            const isDefault = l.slug === expectedSlug;
            const active = l.slug === (mine?.slug ?? expectedSlug);
            return (
              <span key={l.slug} className="flex items-center gap-1">
                <button
                  type="button"
                  aria-pressed={active}
                  onClick={() => onSelectLens?.(isDefault ? null : l.slug)}
                  title={`${(l.size_bytes / 1_000_000).toFixed(1)} MB on disk`}
                  className={`rounded-control border px-2 py-0.5 font-mono text-[10px] ${
                    active
                      ? 'border-sky-500 bg-sky-50 text-sky-800 dark:border-sky-400 dark:bg-sky-950/40 dark:text-sky-300'
                      : 'border-slate-300 text-slate-700 hover:bg-slate-100 dark:border-slate-600 dark:text-slate-300 dark:hover:bg-slate-700'
                  }`}
                >
                  {l.slug}
                  {isDefault ? ' (default)' : ''} · {(l.size_bytes / 1_000_000).toFixed(1)} MB
                </button>
                {!isDefault && (
                  <button
                    type="button"
                    onClick={() => void makeDefault(l.slug)}
                    disabled={defaulting}
                    title="Swap this lens with the default lens (doing it again swaps them back)"
                    className="rounded-control border border-slate-300 px-1.5 py-0.5 text-[10px] text-slate-700 hover:bg-slate-100 disabled:opacity-50 dark:border-slate-600 dark:text-slate-300 dark:hover:bg-slate-700"
                  >
                    {defaulting ? 'Swapping…' : 'Make default'}
                  </button>
                )}
              </span>
            );
          })}
        </div>
      )}

      {identityOpen && mine && (
        <div
          data-testid="jlens-record-identity-form"
          className="mb-2 flex flex-wrap items-end gap-2 rounded-control border border-slate-200 p-2 text-[11px] dark:border-slate-700"
        >
          <label className="flex min-w-[16rem] flex-1 flex-col gap-0.5">
            <span className="text-slate-600 dark:text-slate-400">
              Why these are the weights {mine.slug} was fitted on (required)
            </span>
            <input
              aria-label="Identity reason"
              value={identityReason}
              onChange={(e) => setIdentityReason(e.target.value)}
              maxLength={2000}
              className="rounded-control border border-slate-300 px-1 py-0.5 dark:border-slate-600 dark:bg-slate-900"
            />
          </label>
          <label className="flex flex-col gap-0.5">
            <span className="text-slate-600 dark:text-slate-400">Commit (optional; empty = the loaded weights)</span>
            <input
              aria-label="Identity revision"
              value={identityRevision}
              onChange={(e) => setIdentityRevision(e.target.value)}
              placeholder="40 hex"
              className="w-80 rounded-control border border-slate-300 px-1 py-0.5 font-mono dark:border-slate-600 dark:bg-slate-900"
            />
          </label>
          <button
            type="button"
            onClick={recordIdentity}
            disabled={recordingIdentity || !identityReason.trim()}
            className="rounded-control border border-slate-300 px-2 py-1 text-xs text-slate-700 hover:bg-slate-100 disabled:opacity-50 dark:border-slate-600 dark:text-slate-300 dark:hover:bg-slate-700"
          >
            {recordingIdentity ? 'Recording…' : 'Record'}
          </button>
        </div>
      )}

      {error && (
        <p className="text-xs text-red-600 dark:text-red-400" role="alert">
          {error}
        </p>
      )}
      {restoreNote && (
        <p className="text-xs text-emerald-700 dark:text-emerald-400" role="status">
          {restoreNote}
        </p>
      )}

      {report && (
        <div className="space-y-1">
          <div className="flex flex-wrap items-center gap-2 text-[11px]">
            <span
              className={
                serviceable
                  ? 'font-medium text-emerald-700 dark:text-emerald-400'
                  : 'font-medium text-red-600 dark:text-red-400'
              }
            >
              {serviceable ? 'Serviceable — readable here' : 'Not serviceable'}
            </span>
            <span className="text-slate-500 dark:text-slate-500">
              {report.passed
                ? '· cleared for handover to an external consumer'
                : '· not yet cleared for handover: two checks need a live consumer'}
            </span>
          </div>
          <ul className="space-y-0.5">
            {report.results.map((r) => (
              <li
                key={r.check}
                className="flex items-start gap-1.5 font-mono text-[10px] text-slate-600 dark:text-slate-400"
              >
                {statusIcon(r.status)}
                <span className="w-40 shrink-0">{r.check}</span>
                <span className="text-slate-500 dark:text-slate-500">{r.detail}</span>
              </li>
            ))}
          </ul>
        </div>
      )}

      {expectedSlug && modelId && <MergeParts modelId={modelId} onMerged={onChanged} dims={dims} />}
      {expectedSlug && <RevalidateStaged modelId={modelId} onCommitted={onChanged} />}
      {/* 056 task 5.1: the lens (or a watchlist version of it) exported as a miForge WSP bundle. */}
      {mine && <WspExportCard slug={mine.slug} />}
      {/* The lens's WSP experiments: read, evaluate, import the candidate as a new lens (MCP parity, 2026-12-23). */}
      {mine && <JLensWspExperiments key={mine.slug} slug={mine.slug} />}
      {expectedSlug && <JLensWspCandidateImport />}
    </section>
  );
}
