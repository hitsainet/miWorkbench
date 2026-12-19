/**
 * The price of a decomposition or template-lens build, shown BEFORE it starts (ENH-016 055 FR-2, FR-5; the twin of
 * `jlens_price_check`).
 *
 * The start route refuses a request priced over its runtime budget (`jlens_over_budget`) before it queues or spends
 * an approval; this line says so first, with the two numbers and the setting that holds the budget. The price is an
 * order-of-magnitude estimate and reads as one.
 */

import { useEffect, useState } from 'react';
import { jlensApi } from '../../api/jlens';
import type { JLensPriceCheck } from '../../types/jlens';

const DEBOUNCE_MS = 400;

const secs = (s: number) => (s >= 120 ? `${Math.round(s / 60).toLocaleString()} min` : `${Math.round(s)} s`);

interface PriceLineProps {
  operation: 'decomposition' | 'template_lens_build';
  /** The body the start button would send; null while the form is incomplete. */
  request: Record<string, unknown> | null;
  api?: Pick<typeof jlensApi, 'priceCheck'>;
  onPrice?: (price: JLensPriceCheck | null) => void;
}

export function PriceLine({ operation, request, api = jlensApi, onPrice }: PriceLineProps) {
  const [price, setPrice] = useState<JLensPriceCheck | null>(null);
  const [error, setError] = useState<string | null>(null);
  const key = request ? JSON.stringify(request) : '';

  useEffect(() => {
    if (!key) {
      setPrice(null);
      setError(null);
      onPrice?.(null);
      return undefined;
    }
    let live = true;
    const timer = setTimeout(() => {
      api.priceCheck(operation, JSON.parse(key))
        .then((answer) => {
          if (!live) return;
          setPrice(answer);
          setError(null);
          onPrice?.(answer);
        })
        .catch((err) => {
          if (!live) return;
          setPrice(null);
          setError(err instanceof Error ? err.message : 'No price could be stated.');
          onPrice?.(null);
        });
    }, DEBOUNCE_MS);
    return () => {
      live = false;
      clearTimeout(timer);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [operation, key]);

  if (error) {
    return (
      <p className="text-[11px] text-amber-700 dark:text-amber-400" data-testid="jlens-price-line" role="status">
        Not priced: {error}
      </p>
    );
  }
  if (!price) return null;
  return (
    <p
      className={`text-[11px] ${price.within_budget ? 'text-slate-500 dark:text-slate-400' : 'text-red-600 dark:text-red-400'}`}
      data-testid="jlens-price-line"
      title={price.basis}
    >
      {price.within_budget
        ? `Priced at about ${secs(price.price_seconds)}, within the ${secs(price.budget_seconds)} budget.`
        : `Priced at about ${secs(price.price_seconds)}, over the ${secs(price.budget_seconds)} budget: it would be ` +
          `refused. The budget is ${price.setting} (Settings → Environment → J-Lens); or narrow the request.`}
    </p>
  );
}
