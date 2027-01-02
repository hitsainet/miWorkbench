/**
 * The selected lens's gate, as the J-Lens page last read it (050 FR-050.18, FTASKS 7.1 and 7.2). The banner says it;
 * each governed card reads it through `GatedCard`. The server decides every run: this only keeps the operator from
 * pressing a button the server will refuse, and says why.
 */
import { createContext, useContext } from 'react';
import type { JLensGateBlock, JLensPathClass } from '../../types/jlens';

export type GateForm = 'none' | 'go' | 'no_go' | 'go_at_larger_scale' | 'stale' | 'overridden';

/** The three states that block a governed use (FR-050.16): no decision, NO-GO and stale. */
export const BLOCKING_STATES = new Set(['none', 'no_go', 'stale']);

export interface GateView {
  /** The lens the gate is of; '' when this model has none (then nothing is governed here). */
  slug: string;
  /** The gate block as read; null when no decision is recorded (state none). */
  gate: JLensGateBlock | null;
  /** The uses a standing override covers. */
  standing: JLensPathClass[];
  /** Open the override dialog for one use ("Acknowledge ungated…"). */
  acknowledge: (use: JLensPathClass) => void;
  /** Read the gate and the standing overrides again (after Phase 0 records a gate or an override changes). */
  refresh?: () => void;
}

/** The gate's own state: `none` when nothing is recorded. */
export function gateState(gate: JLensGateBlock | null): string {
  return gate?.state ?? 'none';
}

/** Whether the gate blocks `use` now: a blocking state that no standing override covers, on a lens the gate applies to. */
export function blocks(view: GateView, use: JLensPathClass): boolean {
  if (!view.slug || view.gate?.applies === false) return false;
  return BLOCKING_STATES.has(gateState(view.gate)) && !view.standing.includes(use);
}

/** The banner's form: one of the six (FR-050.18). */
export function gateForm(gate: JLensGateBlock | null, standing: JLensPathClass[]): GateForm {
  const state = gateState(gate) as GateForm;
  if (BLOCKING_STATES.has(state) && standing.length > 0) return 'overridden';
  return state;
}

export const GateContext = createContext<GateView>({ slug: '', gate: null, standing: [], acknowledge: () => {} });

export const useGate = () => useContext(GateContext);
