/**
 * Steering recovery (ENH-014 PW3a FR-3a.15, sweep B 108, 116; D7): two operator actions that change live steering,
 * placed in the Steering panel's header (the choice FR-3a.15 left to the build; the System Monitor shows GPU memory
 * but not steering's state).
 *
 *  - "Free steering GPU": `POST /steering/cleanup`, the steering worker unloads its cached models and SAEs (the next
 *    steering request loads them again);
 *  - "Reset steering": `POST /steering/reset`, closes the circuit breaker that opens after repeated failures.
 */
import { useState } from 'react';
import { cleanupGPU, resetSteering } from '../../api/steering';
import { COMPONENTS } from '../../config/brand';

export function SteeringRecoveryControls({ disabled = false }: { disabled?: boolean }) {
  const [busy, setBusy] = useState(false);
  const [message, setMessage] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  async function run(action: () => Promise<{ message: string }>) {
    setBusy(true);
    setMessage(null);
    setError(null);
    try {
      const result = await action();
      setMessage(result.message);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  }

  const freeGpu = () => {
    if (!window.confirm('Free steering GPU? The steering worker unloads its cached models and SAEs; the next steering request loads them again.')) return;
    void run(cleanupGPU);
  };
  const reset = () => {
    if (!window.confirm('Reset steering? This closes the circuit breaker so steering requests flow again; do it after fixing what made them fail.')) return;
    void run(resetSteering);
  };

  return (
    <div className="flex flex-col items-end gap-1" aria-label="Steering recovery">
      <div className="flex items-center gap-2">
        <button type="button" onClick={freeGpu} disabled={busy || disabled} className={`text-xs ${COMPONENTS.button.ghost} disabled:opacity-50`}>
          Free steering GPU
        </button>
        <button type="button" onClick={reset} disabled={busy || disabled} className={`text-xs ${COMPONENTS.button.ghost} disabled:opacity-50`}>
          Reset steering
        </button>
      </div>
      {message ? <p className="text-xs text-emerald-500">{message}</p> : null}
      {error ? <p role="alert" className="text-xs text-red-400">{error}</p> : null}
    </div>
  );
}
