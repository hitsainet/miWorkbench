/**
 * Re-validate a STAGED J-lens artifact without refitting (ENH-014 FR-3c.6, A 85; the twin
 * of `revalidate_jlens_artifact`).
 *
 * When validation refuses a fit, the worker keeps the staging directory "so it can be
 * re-validated without refitting", and until now only an agent could. The usual reason
 * to re-validate is that the refusal was a bad semantic probe, not a bad lens, so the
 * form takes a new probe. Passing commits the staged artifact; that is the route's
 * behaviour, and it is a GPU job (SEMANTIC loads the model).
 */

import { useEffect, useRef, useState } from 'react';
import { RefreshCw } from 'lucide-react';
import { jlensApi } from '../../api/jlens';
import { getTaskStatus } from '../../api/models';
import { AUTO_GPU, GpuRequest, GpuSelect } from '../common/GpuSelect';
import { CancelTaskButton } from './CancelTaskButton';
import { returnedWithoutBuilding } from './taskOutcome';

const POLL_MS = 5000;

interface RevalidateStagedProps {
  modelId: string;
  /** Re-list the registry once a re-validation commits the artifact. */
  onCommitted?: () => void;
}

export function RevalidateStaged({ modelId, onCommitted }: RevalidateStagedProps) {
  const [open, setOpen] = useState(false);
  const [probePrompt, setProbePrompt] = useState('');
  const [probeExpected, setProbeExpected] = useState('');
  const [probeLayer, setProbeLayer] = useState('');
  const [allowCoverageLoss, setAllowCoverageLoss] = useState(false);
  const [allowQualityRegression, setAllowQualityRegression] = useState(false);
  // ENH-016 B5: the lens slot whose staging to re-validate: '' for the default, else the `<model>@<variant>` id a fit,
  // merge or acquisition kept as a new lens answered.
  const [lensSlot, setLensSlot] = useState('');
  const [gpu, setGpu] = useState<GpuRequest>(AUTO_GPU);
  const [taskId, setTaskId] = useState<string | null>(null);
  const [note, setNote] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const timer = useRef<ReturnType<typeof setTimeout> | null>(null);

  useEffect(() => () => {
    if (timer.current) clearTimeout(timer.current);
  }, []);

  // The same refusal the fit form makes: recovering a token already in the prompt
  // proves nothing, so such a probe would pass against a lens encoding nothing.
  const selfEvident =
    probeExpected.trim() !== '' &&
    probePrompt.toLowerCase().includes(probeExpected.trim().toLowerCase());
  const anyProbe = probePrompt.trim() !== '' || probeExpected.trim() !== '';
  const probeComplete = probePrompt.trim() !== '' && probeExpected.trim() !== '';
  const layer = probeLayer.trim() === '' ? null : Number.parseInt(probeLayer, 10);
  const layerInvalid = layer !== null && (Number.isNaN(layer) || layer < 0);
  const blocked = !modelId
    ? 'Select a model first.'
    : anyProbe && !probeComplete
      ? 'A semantic probe needs both a prompt and its expected intermediate.'
      : selfEvident
        ? 'That intermediate already appears in the prompt, so recovering it proves nothing.'
        : layerInvalid
          ? 'The probe layer must be a non-negative integer.'
          : taskId
            ? 'A re-validation is already running.'
            : null;

  const follow = (id: string) => {
    timer.current = setTimeout(async () => {
      try {
        const status = await getTaskStatus(id);
        if (status.state === 'SUCCESS') {
          setTaskId(null);
          const stopped = returnedWithoutBuilding(status.result);
          if (stopped) {
            setError(stopped);
          } else {
            setNote('Re-validation finished. The registry above is re-read.');
            onCommitted?.();
          }
          return;
        }
        if (status.state === 'FAILURE' || status.state === 'REVOKED') {
          setTaskId(null);
          setError(status.error ?? 'The re-validation failed with no reported reason.');
          return;
        }
        follow(id);
      } catch (err) {
        setTaskId(null);
        setError(err instanceof Error ? err.message : 'Lost track of the re-validation.');
      }
    }, POLL_MS);
  };

  const submit = async () => {
    if (blocked) return;
    setNote(null);
    setError(null);
    try {
      const accepted = await jlensApi.revalidate({
        model_id: modelId,
        ...(probeComplete
          ? {
              semantic_probe: {
                prompt: probePrompt,
                expected_intermediate: probeExpected,
                // Omitted, the check SCANS every fitted layer; naming one asserts
                // where the intermediate lives.
                ...(layer !== null ? { layer } : {}),
              },
            }
          : {}),
        allow_coverage_loss: allowCoverageLoss,
        allow_quality_regression: allowQualityRegression,
        gpu,
        ...(lensSlot.trim() ? { lens_id: lensSlot.trim() } : {}),
      });
      setTaskId(accepted.task_id);
      setNote(`Re-validating the staged ${accepted.slug} — queued as ${accepted.task_id.slice(0, 8)}…`);
      follow(accepted.task_id);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'The re-validation was refused.');
    }
  };

  return (
    <div className="mt-2 border-t border-slate-200 pt-2 dark:border-slate-700">
      <div className="flex flex-wrap items-center gap-2">
        <span className="text-[11px] text-slate-600 dark:text-slate-400">
          A fit refused at validation keeps its staged artifact.
        </span>
        <button
          type="button"
          onClick={() => setOpen((v) => !v)}
          disabled={!modelId}
          className="flex items-center gap-1 rounded-control border border-slate-300 px-2 py-1 text-xs text-slate-700 hover:bg-slate-100 disabled:opacity-50 dark:border-slate-600 dark:text-slate-300 dark:hover:bg-slate-700"
        >
          <RefreshCw className="h-3 w-3" />
          {open ? 'Close' : 'Re-validate staged…'}
        </button>
      </div>
      {open && (
        <div className="mt-2 space-y-2">
          <div className="grid grid-cols-1 gap-2 sm:grid-cols-3">
            <div>
              <label htmlFor="jlens-reval-prompt" className="mb-1 block text-[11px] text-slate-600 dark:text-slate-400">
                Semantic probe prompt (optional)
              </label>
              <input
                id="jlens-reval-prompt"
                type="text"
                value={probePrompt}
                onChange={(e) => setProbePrompt(e.target.value)}
                className="w-full rounded-control border border-slate-300 bg-white px-2 py-1 text-xs text-slate-900 dark:border-slate-600 dark:bg-slate-900 dark:text-slate-100"
              />
            </div>
            <div>
              <label htmlFor="jlens-reval-expected" className="mb-1 block text-[11px] text-slate-600 dark:text-slate-400">
                Expected intermediate
              </label>
              <input
                id="jlens-reval-expected"
                type="text"
                value={probeExpected}
                onChange={(e) => setProbeExpected(e.target.value)}
                className="w-full rounded-control border border-slate-300 bg-white px-2 py-1 text-xs text-slate-900 dark:border-slate-600 dark:bg-slate-900 dark:text-slate-100"
              />
            </div>
            <div>
              <label htmlFor="jlens-reval-layer" className="mb-1 block text-[11px] text-slate-600 dark:text-slate-400">
                Probe layer (blank scans every fitted layer)
              </label>
              <input
                id="jlens-reval-layer"
                type="text"
                value={probeLayer}
                onChange={(e) => setProbeLayer(e.target.value)}
                className="w-full rounded-control border border-slate-300 bg-white px-2 py-1 text-xs text-slate-900 dark:border-slate-600 dark:bg-slate-900 dark:text-slate-100"
              />
            </div>
          </div>
          <label className="flex items-center gap-2 text-[11px] text-slate-600 dark:text-slate-400">
            <input
              type="checkbox"
              checked={allowCoverageLoss}
              onChange={(e) => setAllowCoverageLoss(e.target.checked)}
            />
            Allow coverage loss — commit even if it covers fewer layers than the artifact it replaces
          </label>
          <label className="flex items-center gap-2 text-[11px] text-slate-600 dark:text-slate-400">
            <input
              type="checkbox"
              checked={allowQualityRegression}
              onChange={(e) => setAllowQualityRegression(e.target.checked)}
            />
            Allow quality regression — commit even if it fitted worse than the artifact it replaces
          </label>
          <label className="flex flex-col gap-1 text-[11px] text-slate-600 dark:text-slate-400">
            Lens slot (blank: the default lens; else the &lt;model&gt;@&lt;variant&gt; id the fit, merge or acquisition answered)
            <input
              type="text"
              data-testid="jlens-reval-lens-slot"
              value={lensSlot}
              onChange={(e) => setLensSlot(e.target.value)}
              className="rounded-control border border-slate-300 bg-white px-2 py-1 font-mono text-[11px] dark:border-slate-600 dark:bg-slate-900"
            />
          </label>
          <GpuSelect
            id="jlens-reval-gpu"
            label="GPU — the semantic check loads the model"
            value={gpu}
            onChange={setGpu}
            disabled={Boolean(taskId)}
            allowSplit
            labelClassName="mb-1 block text-[11px] text-slate-600 dark:text-slate-400"
            selectClassName="w-full rounded-control border border-slate-300 bg-white px-2 py-1 text-xs text-slate-900 disabled:opacity-50 dark:border-slate-600 dark:bg-slate-900 dark:text-slate-100"
          />
          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              onClick={() => void submit()}
              disabled={Boolean(blocked)}
              title={blocked ?? undefined}
              className="rounded-control bg-emerald-600 px-3 py-1 text-xs font-medium text-white hover:bg-emerald-700 disabled:cursor-not-allowed disabled:bg-slate-300 dark:disabled:bg-slate-700"
            >
              Re-validate
            </button>
            <CancelTaskButton taskId={taskId} what="re-validation" />
          </div>
          {blocked && !taskId && blocked !== 'Select a model first.' && (
            <p className="text-[11px] text-amber-700 dark:text-amber-400">{blocked}</p>
          )}
        </div>
      )}
      {note && <p className="mt-1 text-[11px] text-slate-600 dark:text-slate-300">{note}</p>}
      {error && (
        <p className="mt-1 text-[11px] text-red-600 dark:text-red-400" role="alert">{error}</p>
      )}
    </div>
  );
}
