/**
 * J-lens probe (ENH-014 FR-3c.7, A 95; the twin of `jlens_probe`, BR-008).
 *
 * Scores NAMED directions at every layer and position without ranking the vocabulary.
 * Probe and ranked-readout numbers can disagree (ranking applies a data-dependent
 * normalisation the probe does not), so the result says which mode and lens produced
 * it. A probe score is rung 0, the same rung as the readout: a threshold crossing is a
 * readout with a number attached, and a number is not a mechanism.
 *
 * TOKENS ARE ONE PER LINE AND NOT TRIMMED. A leading space is part of a token
 * (" Paris" and "Paris" are different rows of the unembedding).
 */

import { useEffect, useRef, useState } from 'react';
import { Loader2 } from 'lucide-react';
import { jlensApi } from '../../api/jlens';
import { ABSENCE_CAVEAT, READOUT_NOT_CAUSAL } from '../../config/jspaceClaims';
import { AUTO_GPU, GpuRequest, GpuSelect } from '../common/GpuSelect';
import { CancelTaskButton } from './CancelTaskButton';
import { RUNG_LADDER } from './rungLadder';
import { displayToken } from './utils';
import type { JLensProbeResult } from '../../types/jlens';

const POLL_MS = 4000;

interface ProbeCardProps {
  modelId: string;
  /** The prompt the readout describes; pre-fills the probe's prompt. */
  prompt: string;
  /** Pinned tokens pre-fill the directions. */
  pinned: string[];
  /** This model's artifact slug when one exists; offers the Jacobian lens. */
  artifactId: string | null;
}

export function ProbeCard({ modelId, prompt, pinned, artifactId }: ProbeCardProps) {
  const [open, setOpen] = useState(false);
  const [probePrompt, setProbePrompt] = useState(prompt);
  const [tokensRaw, setTokensRaw] = useState(pinned.join('\n'));
  const [layersRaw, setLayersRaw] = useState('');
  const [useLens, setUseLens] = useState(false);
  const [gpu, setGpu] = useState<GpuRequest>(AUTO_GPU);
  const [taskId, setTaskId] = useState<string | null>(null);
  const [result, setResult] = useState<JLensProbeResult | null>(null);
  const [error, setError] = useState<string | null>(null);
  const timer = useRef<ReturnType<typeof setTimeout> | null>(null);

  useEffect(() => () => {
    if (timer.current) clearTimeout(timer.current);
  }, []);

  // Opening the card picks up what is on screen now.
  const toggle = () => {
    if (!open) {
      setProbePrompt(prompt);
      setTokensRaw(pinned.join('\n'));
    }
    setOpen((v) => !v);
  };

  const tokens = tokensRaw.split('\n').map((t) => t.replace(/\r$/, '')).filter((t) => t.trim() !== '');
  const layerParts = layersRaw.trim() === '' ? [] : layersRaw.split(/[,\s]+/).filter(Boolean).map((p) => Number.parseInt(p, 10));
  const layersInvalid = layerParts.some((n) => Number.isNaN(n) || n < 0);
  const blocked = !modelId
    ? 'Select a model first.'
    : probePrompt.trim() === ''
      ? 'Give the prompt to score.'
      : tokens.length === 0
        ? 'Name at least one direction (a token), one per line.'
        : tokens.length > 256
          ? 'At most 256 directions.'
          : layersInvalid
            ? 'Layers must be non-negative integers.'
            : taskId
              ? 'A probe is already running.'
              : null;

  const follow = (id: string) => {
    timer.current = setTimeout(async () => {
      try {
        const answer = await jlensApi.probeResult(id);
        if (answer.status === 'SUCCESS' || answer.status === 'FAILURE' || answer.status === 'REVOKED') {
          if (answer.status === 'SUCCESS') setResult(answer);
          else setError(answer.error ?? 'The probe failed with no reported reason.');
          setTaskId(null);
          return;
        }
        follow(id);
      } catch (err) {
        setError(err instanceof Error ? err.message : 'Lost track of the probe.');
        setTaskId(null);
      }
    }, POLL_MS);
  };

  const submit = async () => {
    if (blocked) return;
    setError(null);
    setResult(null);
    try {
      const accepted = await jlensApi.probe({
        model_id: modelId,
        prompt: probePrompt,
        tokens,
        ...(layerParts.length ? { layers: layerParts } : {}),
        ...(useLens && artifactId ? { artifact_id: artifactId } : {}),
        gpu,
      });
      setTaskId(accepted.task_id);
      follow(accepted.task_id);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'The probe was refused.');
    }
  };

  return (
    <section
      className="rounded-card border border-slate-200 bg-white p-3 dark:border-slate-700 dark:bg-slate-800"
      data-testid="jlens-probe"
    >
      <div className="flex flex-wrap items-center gap-2">
        <span className="text-xs font-medium text-slate-600 dark:text-slate-400">J-lens probe</span>
        <span className="text-[10px] text-slate-500 dark:text-slate-500">
          rung 0 · score named directions without ranking the vocabulary
        </span>
        <button
          type="button"
          onClick={toggle}
          disabled={!modelId}
          className="ml-auto rounded-control border border-slate-300 px-2 py-1 text-xs text-slate-700 hover:bg-slate-100 disabled:opacity-50 dark:border-slate-600 dark:text-slate-300 dark:hover:bg-slate-700"
        >
          {open ? 'Close' : 'Probe…'}
        </button>
      </div>
      {open && (
        <div className="mt-3 space-y-2">
          <div>
            <label htmlFor="jlens-probe-card-prompt" className="mb-1 block text-xs text-slate-600 dark:text-slate-400">
              Prompt
            </label>
            <input
              id="jlens-probe-card-prompt"
              type="text"
              value={probePrompt}
              onChange={(e) => setProbePrompt(e.target.value)}
              maxLength={8000}
              className="w-full rounded-control border border-slate-300 bg-white px-2 py-1.5 text-xs text-slate-900 dark:border-slate-600 dark:bg-slate-900 dark:text-slate-100"
            />
          </div>
          <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
            <div>
              <label htmlFor="jlens-probe-card-tokens" className="mb-1 block text-xs text-slate-600 dark:text-slate-400">
                Directions — one token per line, leading spaces kept
              </label>
              <textarea
                id="jlens-probe-card-tokens"
                rows={3}
                value={tokensRaw}
                onChange={(e) => setTokensRaw(e.target.value)}
                className="w-full rounded-control border border-slate-300 bg-white px-2 py-1.5 font-mono text-xs text-slate-900 dark:border-slate-600 dark:bg-slate-900 dark:text-slate-100"
              />
            </div>
            <div>
              <label htmlFor="jlens-probe-card-layers" className="mb-1 block text-xs text-slate-600 dark:text-slate-400">
                Layers (blank: every layer)
              </label>
              <input
                id="jlens-probe-card-layers"
                type="text"
                value={layersRaw}
                onChange={(e) => setLayersRaw(e.target.value)}
                className="w-full rounded-control border border-slate-300 bg-white px-2 py-1.5 text-xs text-slate-900 dark:border-slate-600 dark:bg-slate-900 dark:text-slate-100"
              />
              <label className="mt-2 flex items-center gap-2 text-[11px] text-slate-600 dark:text-slate-400">
                <input
                  type="checkbox"
                  checked={useLens && Boolean(artifactId)}
                  disabled={!artifactId}
                  onChange={(e) => setUseLens(e.target.checked)}
                />
                {artifactId ? 'Through the fitted J-lens' : 'Logit lens only: no J-lens is fitted for this model'}
              </label>
            </div>
          </div>
          <GpuSelect
            id="jlens-probe-card-gpu"
            label="GPU"
            value={gpu}
            onChange={setGpu}
            disabled={Boolean(taskId)}
            allowSplit
            labelClassName="mb-1 block text-xs text-slate-600 dark:text-slate-400"
            selectClassName="w-full rounded-control border border-slate-300 bg-white px-2 py-1.5 text-xs text-slate-900 disabled:opacity-50 dark:border-slate-600 dark:bg-slate-900 dark:text-slate-100"
          />
          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              onClick={() => void submit()}
              disabled={Boolean(blocked)}
              title={blocked ?? undefined}
              className="rounded-control bg-emerald-600 px-3 py-1.5 text-sm font-medium text-white hover:bg-emerald-700 disabled:cursor-not-allowed disabled:bg-slate-300 dark:disabled:bg-slate-700"
            >
              {taskId ? (
                <span className="flex items-center gap-1">
                  <Loader2 className="h-3 w-3 animate-spin" /> Probing…
                </span>
              ) : (
                'Run probe'
              )}
            </button>
            <CancelTaskButton taskId={taskId} what="probe" />
          </div>
          <p className="text-[10px] leading-snug text-slate-500 dark:text-slate-500" data-testid="jlens-probe-claims">
            {READOUT_NOT_CAUSAL} {RUNG_LADDER}
          </p>
          {error && (
            <p className="text-[11px] text-red-600 dark:text-red-400" role="alert">{error}</p>
          )}
          {result && (
            <div data-testid="jlens-probe-result" className="space-y-1">
              <p className="text-[11px] text-slate-600 dark:text-slate-300">
                Rung 0 · mode {result.mode ?? 'unrecorded'} · {result.lens_type ?? 'lens unrecorded'} ·{' '}
                {(result.scores ?? []).length} scores
              </p>
              <ul className="max-h-48 overflow-y-auto font-mono text-[10px] text-slate-600 dark:text-slate-400">
                {(result.scores ?? []).map((s) => (
                  <li key={`${s.token}:${s.layer}:${s.position}`}>
                    {displayToken(s.token)} · L{s.layer} · pos {s.position} · {s.score.toFixed(3)}
                  </li>
                ))}
              </ul>
              <p className="text-[10px] text-slate-500 dark:text-slate-500">{ABSENCE_CAVEAT}</p>
            </div>
          )}
        </div>
      )}
    </section>
  );
}
