/**
 * The evidence ladder as the J-lens Phase-0 and probe cards state it (ENH-014 FPRD §4;
 * PADR IDL-44 maps J-space evidence onto IDL-35's ladder, `schemas/jspace_claims.py`
 * `_RUNG_BY_KIND`). Causal language starts at rung 2 and nowhere below it.
 */
export const RUNG_LADDER =
  'Evidence rungs: 0 is a readout or a probe crossing (observed, not causal); 1 is attribution; ' +
  '2 is an intervention scored against a matched control, the first rung that may be described as causal.';
