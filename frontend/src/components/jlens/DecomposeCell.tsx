/**
 * Decompose one readout cell (ENH-014 FR-3c.7, A 90; the twin of `jlens_decompose`).
 *
 * Readout mode (c), BR-008: a sparse NON-NEGATIVE combination of at most `k` lens
 * directions that reconstructs the residual at one (layer, position), by gradient
 * pursuit, scored against a size-matched random-direction control. Mounted under the
 * grid by `ReadoutGrid` for the SELECTED cell, so the layer and the position come from
 * what is on screen rather than being typed again.
 *
 * THE POSITION IS THE READOUT'S OWN. Both the readout and the decomposition tokenize
 * the prompt with the same call (`service.tokenizer(prompt)`), so a cell's `position`
 * names the same token in both. The prompt is the one READ OUT, not the draft.
 *
 * Rung 0: a decomposition says what the residual is made of in the lens's terms, not
 * what the model used.
 */

import { useEffect, useRef, useState } from 'react';
import { Loader2 } from 'lucide-react';
import { jlensApi } from '../../api/jlens';
import { READOUT_NOT_CAUSAL } from '../../config/jspaceClaims';
import { CancelTaskButton } from './CancelTaskButton';
import { PriceLine } from './PriceLine';
import { displayToken } from './utils';
import type { JLensDecomposition } from '../../types/jlens';

const POLL_MS = 4000;

export interface DecomposeContext {
  modelId: string;
  /** The prompt the grid describes. */
  prompt: string;
  /** Set only for a Jacobian read; a logit read decomposes against the unembedding. */
  artifactId?: string;
  gpu: string;
}

interface DecomposeCellProps extends DecomposeContext {
  layer: number;
  position: number;
}

export function DecomposeCell({ modelId, prompt, artifactId, gpu, layer, position }: DecomposeCellProps) {
  const [k, setK] = useState(8);
  const [seed, setSeed] = useState('');
  const [taskId, setTaskId] = useState<string | null>(null);
  const [result, setResult] = useState<JLensDecomposition[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [usedSeed, setUsedSeed] = useState<number | null>(null);
  const timer = useRef<ReturnType<typeof setTimeout> | null>(null);

  useEffect(() => () => {
    if (timer.current) clearTimeout(timer.current);
  }, []);

  // A result belongs to the cell it was computed for.
  useEffect(() => {
    setResult(null);
    setError(null);
  }, [layer, position, prompt, modelId]);

  const seedValue = seed.trim() === '' ? undefined : Number.parseInt(seed, 10);
  const seedInvalid = seedValue !== undefined && Number.isNaN(seedValue);
  const kInvalid = !(k >= 1 && k <= 64);

  const follow = (id: string) => {
    timer.current = setTimeout(async () => {
      try {
        const answer = await jlensApi.decomposeResult(id);
        if (answer.status === 'SUCCESS') {
          setResult(answer.decompositions ?? []);
          setTaskId(null);
          return;
        }
        if (answer.status === 'FAILURE' || answer.status === 'REVOKED') {
          setError(answer.error ?? 'The decomposition failed with no reported reason.');
          setTaskId(null);
          return;
        }
        follow(id);
      } catch (err) {
        setError(err instanceof Error ? err.message : 'Lost track of the decomposition.');
        setTaskId(null);
      }
    }, POLL_MS);
  };

  const submit = async () => {
    if (taskId || seedInvalid || kInvalid || !modelId || !prompt) return;
    setError(null);
    setResult(null);
    try {
      const accepted = await jlensApi.decompose({
        model_id: modelId,
        prompt,
        layers: [layer],
        positions: [position],
        k,
        ...(seedValue !== undefined ? { control_seed: seedValue } : {}),
        ...(artifactId ? { artifact_id: artifactId } : {}),
        gpu,
      });
      // The seed is returned at SUBMIT: the one number that makes the result
      // reproducible exists before the result does (BR-009).
      setUsedSeed(accepted.control_seed);
      setTaskId(accepted.task_id);
      follow(accepted.task_id);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'The decomposition was refused.');
    }
  };

  return (
    <div
      className="mt-2 rounded-control border border-slate-200 p-2 dark:border-slate-700"
      data-testid="jlens-decompose-cell"
    >
      <div className="flex flex-wrap items-end gap-2">
        <span className="text-[11px] font-medium text-slate-600 dark:text-slate-400">
          Decompose L{layer} · pos {position}
        </span>
        <label className="flex items-center gap-1 text-[11px] text-slate-600 dark:text-slate-400">
          Directions (k)
          <input
            type="number"
            min={1}
            max={64}
            value={k}
            onChange={(e) => setK(Number.parseInt(e.target.value, 10))}
            className="w-14 rounded-control border border-slate-300 bg-white px-1 py-0.5 text-xs dark:border-slate-600 dark:bg-slate-900 dark:text-slate-100"
          />
        </label>
        <label className="flex items-center gap-1 text-[11px] text-slate-600 dark:text-slate-400">
          Control seed (blank draws one)
          <input
            type="text"
            value={seed}
            onChange={(e) => setSeed(e.target.value)}
            className="w-24 rounded-control border border-slate-300 bg-white px-1 py-0.5 text-xs dark:border-slate-600 dark:bg-slate-900 dark:text-slate-100"
          />
        </label>
        <button
          type="button"
          onClick={() => void submit()}
          disabled={Boolean(taskId) || seedInvalid || kInvalid || !modelId || !prompt}
          className="rounded-control border border-slate-300 px-2 py-1 text-xs text-slate-700 hover:bg-slate-100 disabled:opacity-50 dark:border-slate-600 dark:text-slate-300 dark:hover:bg-slate-700"
        >
          {taskId ? (
            <span className="flex items-center gap-1">
              <Loader2 className="h-3 w-3 animate-spin" /> Decomposing…
            </span>
          ) : (
            'Decompose this cell'
          )}
        </button>
        <CancelTaskButton taskId={taskId} what="decomposition" />
      </div>
      <PriceLine
        operation="decomposition"
        request={
          kInvalid || !modelId || !prompt
            ? null
            : { model_id: modelId, prompt, layers: [layer], positions: [position], k, ...(artifactId ? { artifact_id: artifactId } : {}) }
        }
      />
      {error && (
        <p className="mt-1 text-[11px] text-red-600 dark:text-red-400" role="alert">{error}</p>
      )}
      {result && (
        <div className="mt-1 space-y-1 text-[11px] text-slate-600 dark:text-slate-300" data-testid="jlens-decompose-result">
          {result.map((d) => (
            <div key={`${d.layer}:${d.position}`}>
              <p className="font-mono">
                {d.active_tokens
                  .map((t, i) => `${displayToken(t)} ${d.coefficients[i]?.toFixed(3) ?? '?'}`)
                  .join(' · ') || 'no active directions'}
              </p>
              <p className="text-slate-500 dark:text-slate-400">
                residual norm {d.residual_norm.toFixed(3)} · {d.provenance.solver}, k {d.provenance.k},{' '}
                {d.provenance.iterations} iterations · control seed {d.provenance.control_seed ?? usedSeed}
              </p>
            </div>
          ))}
          <p className="text-slate-500 dark:text-slate-400">Rung 0. {READOUT_NOT_CAUSAL}</p>
        </div>
      )}
    </div>
  );
}
