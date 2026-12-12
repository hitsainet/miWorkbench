/**
 * A governed card (050 FR-050.18, FTASKS 7.2). In a blocking state (none, NO-GO, stale) with no standing override for
 * its use, the card's controls are disabled, the reason is shown, and "Acknowledge ungated…" opens the override dialog
 * for that use. `active` false (no lens in play, e.g. a logit-lens read) leaves the card alone.
 */
import type { ReactNode } from 'react';
import { GATE_STATE_LABEL, PATH_CLASS_LABEL } from './overrideLabels';
import { blocks, gateState, useGate } from './gateState';
import type { JLensPathClass } from '../../types/jlens';

interface GatedCardProps {
  use: JLensPathClass;
  active?: boolean;
  children: ReactNode;
}

export function GatedCard({ use, active = true, children }: GatedCardProps) {
  const view = useGate();
  const blocked = active && blocks(view, use);
  const state = gateState(view.gate);
  // ONE tree shape in every state: a card that went from blocked to open (the gate read landing, an override) must keep
  // its own state, so only the notice and the fieldset's `disabled` change, never the children's position.
  return (
    <div data-testid={`jlens-gated-${use}`} data-blocked={blocked ? 'true' : 'false'}>
      {blocked && (
        <div className="mb-1 flex flex-wrap items-center gap-2 rounded-control border border-red-200 bg-red-50 px-2 py-1 text-[11px] text-red-800 dark:border-red-900 dark:bg-red-950 dark:text-red-300">
          <span>
            {PATH_CLASS_LABEL[use]} blocked: the gate reads {GATE_STATE_LABEL[state] ?? state}.
          </span>
          <button
            type="button"
            onClick={() => view.acknowledge(use)}
            className="ml-auto rounded-control border border-amber-400 px-2 py-0.5 text-amber-800 hover:bg-amber-50 dark:border-amber-700 dark:text-amber-300"
          >
            Acknowledge ungated…
          </button>
        </div>
      )}
      <fieldset disabled={blocked} className={`min-w-0 ${blocked ? 'opacity-60' : ''}`}>
        {children}
      </fieldset>
    </div>
  );
}
