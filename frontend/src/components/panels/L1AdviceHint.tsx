/**
 * L1AdviceHint: the advised λ (l1_alpha) for an L1 SAE training, read from the backend route
 * `GET /api/v1/training/l1-advice` (057 FR-057.1). The same table feeds the framework default, the
 * validator and the MCP tool `get_l1_advice`, so this help can no longer disagree with them (finding N1).
 *
 * When the form holds no λ (a framework whose default depends on the widths, such as Standard (Anthropic)
 * at 5 / d_model), the hint fills in the advised value.
 */
import React, { useEffect, useState } from 'react';
import { fetchL1Advice, type L1Advice } from '../../api/trainings';

interface L1AdviceHintProps {
  architecture: string;
  dModel: number;
  latentDim: number;
  value: number | null | undefined;
  onUse: (value: number) => void;
}

const fmt = (v: number) => Number(v.toPrecision(3)).toString();

export const L1AdviceHint: React.FC<L1AdviceHintProps> = ({ architecture, dModel, latentDim, value, onUse }) => {
  const [advice, setAdvice] = useState<L1Advice | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!architecture || !(dModel > 0) || !(latentDim > 0)) return;
    let live = true;
    setError(null);
    fetchL1Advice(architecture, dModel, latentDim)
      .then((a) => {
        if (!live) return;
        if (a && typeof a.default === 'number' && typeof a.warn_below === 'number' && typeof a.warn_above === 'number') {
          setAdvice(a);
        } else {
          setAdvice(null);
          setError('the server answered without advice');
        }
      })
      .catch((e) => { if (live) { setAdvice(null); setError(e instanceof Error ? e.message : String(e)); } });
    return () => { live = false; };
  }, [architecture, dModel, latentDim]);

  useEffect(() => {
    if (advice && (value === null || value === undefined || Number.isNaN(value))) onUse(advice.default);
  }, [advice, value, onUse]);

  if (error) {
    return <p className="mt-1 text-xs text-slate-500" data-testid="l1-advice-error">λ advice unavailable: {error}</p>;
  }
  if (!advice) return null;
  const outside = value != null && (value < advice.warn_below || value > advice.warn_above);
  return (
    <div className="mt-1 flex items-center gap-2 text-xs text-slate-500" data-testid="l1-advice">
      <span>
        Advised λ: <span className="text-emerald-400">{fmt(advice.default)}</span> ({advice.formula}); warns
        below {fmt(advice.warn_below)} or above {fmt(advice.warn_above)}.
        {outside && <span className="text-cyan-400"> The current value is outside that range.</span>}
      </span>
      {value !== advice.default && (
        <button
          type="button"
          onClick={() => onUse(advice.default)}
          className="px-2 py-0.5 rounded-control border border-slate-300 dark:border-slate-700 hover:text-emerald-400"
        >
          Use
        </button>
      )}
    </div>
  );
};
