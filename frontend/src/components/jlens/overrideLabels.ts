/** Labels shared by the override dialog, the standing list and Phase 0 (050 FTASKS 7.4). */
import type { JLensPathClass } from '../../types/jlens';

/** The six BR-104 uses, in the order the manual names them. */
export const PATH_CLASS_LABEL: Record<JLensPathClass, string> = {
  intervention: 'Interventions (ablate, swap, steer)',
  watchlist: 'Watchlists',
  annotation: 'Annotation sweeps',
  decomposition: 'Decomposition',
  export_miserver: 'Export to miServer',
  export_hf: 'Publish to the Hugging Face Hub',
};

/** What the gate's state means, in words (FTDD 4.2). */
export const GATE_STATE_LABEL: Record<string, string> = {
  none: 'no decision recorded',
  go: 'GO',
  go_at_larger_scale: 'GO at larger scale',
  no_go: 'NO-GO',
  stale: 'stale (the lens, its band report or the weights changed since the decision)',
};
