/**
 * The gate banner (050 FR-050.18, FTASKS 7.1): the selected lens's gate in one of six forms, above the cards it governs:
 * none, GO, NO-GO, GO at larger scale (with its note), stale (with the reason), overridden (with the uses covered).
 */
import { GATE_STATE_LABEL, PATH_CLASS_LABEL } from './overrideLabels';
import { gateForm, gateState } from './gateState';
import type { JLensGateBlock, JLensPathClass } from '../../types/jlens';

const STALE_REASON: Record<string, string> = {
  lens_changed: 'the lens file changed since the decision',
  band_report_changed: 'the band report changed since the decision',
  weights_changed: 'the model weights changed since the decision',
};

const TONE: Record<string, string> = {
  go: 'border-emerald-300 bg-emerald-50 text-emerald-900 dark:border-emerald-800 dark:bg-emerald-950 dark:text-emerald-200',
  go_at_larger_scale: 'border-sky-300 bg-sky-50 text-sky-900 dark:border-sky-800 dark:bg-sky-950 dark:text-sky-200',
  overridden: 'border-amber-300 bg-amber-50 text-amber-900 dark:border-amber-800 dark:bg-amber-950 dark:text-amber-200',
};
const BLOCKED_TONE = 'border-red-300 bg-red-50 text-red-900 dark:border-red-800 dark:bg-red-950 dark:text-red-200';

interface GateBannerProps {
  slug: string;
  gate: JLensGateBlock | null;
  standing: JLensPathClass[];
}

export function GateBanner({ slug, gate, standing }: GateBannerProps) {
  if (!slug || gate?.applies === false) return null;
  const form = gateForm(gate, standing);
  const state = gateState(gate);
  let text: string;
  if (form === 'overridden') {
    text =
      `Gate: ${GATE_STATE_LABEL[state] ?? state}, overridden for ${standing.map((u) => PATH_CLASS_LABEL[u] ?? u).join(', ')}. ` +
      'Other uses stay blocked.';
  } else if (form === 'stale') {
    text = `Gate: stale — ${STALE_REASON[gate?.stale_reason ?? ''] ?? 'the decision no longer matches this lens'}. Interventions, watchlists, sweeps, decomposition and exports are blocked until a new decision or an override.`;
  } else if (form === 'none') {
    text = 'Gate: no decision recorded for this lens. Interventions, watchlists, sweeps, decomposition and exports are blocked until Phase 0 records one or an override.';
  } else if (form === 'no_go') {
    text = 'Gate: NO-GO. The claim set did not replicate on this model; governed uses are blocked unless overridden.';
  } else if (form === 'go_at_larger_scale') {
    text = `Gate: GO at larger scale. ${gate?.note ?? ''}`.trim();
  } else {
    text = 'Gate: GO.';
  }
  return (
    <div
      role="status"
      data-testid="jlens-gate-banner"
      data-form={form}
      className={`mb-4 rounded-card border px-3 py-2 text-xs ${TONE[form] ?? BLOCKED_TONE}`}
    >
      {text}
    </div>
  );
}
