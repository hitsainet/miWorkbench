/**
 * Cancel beside a circuit's faithfulness run or strength calibration (ENH-014 FR-3c.2, sweep A 29 / A 32).
 *
 * Both routes existed with MCP tools (`cancel_circuit_faithfulness`, `cancel_circuit_calibration`) and no UI:
 * an operator who started a run against the wrong circuit could only wait while the card stayed held.
 *
 * Shown only while the stage is cancellable (`pending` or `running`); the parent's poll reloads the circuit,
 * so the button disappears with the run's terminal state. The stop is cooperative: the job notices at its
 * next boundary (a prompt for faithfulness, a bisection step for calibration).
 */

import { useState } from 'react';
import { Square } from 'lucide-react';
import { circuitsApi } from '../../api/circuits';

export type CircuitStage = 'faithfulness' | 'calibration';

const LABEL: Record<CircuitStage, string> = {
  faithfulness: 'Cancel faithfulness run',
  calibration: 'Cancel calibration',
};

function isStageCancellable(status: string | null | undefined): boolean {
  return status === 'pending' || status === 'running';
}

export function CircuitStageCancelButton({ circuitId, stage, status, onCancelled }: {
  circuitId: string;
  stage: CircuitStage;
  status: string | null | undefined;
  onCancelled: () => void;
}) {
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  if (!isStageCancellable(status)) return null;

  const cancel = () => {
    setBusy(true);
    setError(null);
    const call = stage === 'faithfulness'
      ? circuitsApi.cancelFaithfulness(circuitId)
      : circuitsApi.cancelCalibration(circuitId);
    call
      .then(() => onCancelled())
      .catch((e) => setError(String(e.detail ?? e.message ?? e)))
      .finally(() => setBusy(false));
  };

  return (
    <span className="inline-flex items-center gap-2">
      <button
        onClick={cancel}
        disabled={busy}
        className="flex items-center gap-1 rounded-control bg-slate-100 dark:bg-slate-700 hover:bg-slate-200 dark:hover:bg-slate-600 px-2.5 py-1 text-[11px] text-slate-900 dark:text-slate-100 disabled:opacity-50"
        title="Stop at the next boundary; a cancelled run records no result"
      >
        <Square className="w-3 h-3" />
        {busy ? 'Cancelling…' : LABEL[stage]}
      </button>
      {error && <span className="text-[11px] text-red-300">{error}</span>}
    </span>
  );
}

export default CircuitStageCancelButton;
