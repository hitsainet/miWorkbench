/**
 * A WSP-derived probe's lineage (ENH-010 044 FR-9, FPRD §4; FTASKS 16.4): its parent, the patch's digest, the
 * provider and its version, and the verdict as `derived_from.verdict.value`, with the experiment and miForge run it
 * came from. Nothing on a trained probe.
 */
import type { WspDerivedFrom } from '../../types/wsp';
import { architectureWords, short, VERDICT_WORDS, verdictClass } from './wspText';

interface WspLineageProps {
  derivedFrom: WspDerivedFrom | null | undefined;
  experimentId?: string | null;
  onOpenProbe?: (probeId: string) => void;
  /** 071: the derived probe's architecture (its parent's, copied at import). */
  architecture?: string | null;
}

export function WspLineage({ derivedFrom: d, experimentId, onOpenProbe, architecture = null }: WspLineageProps) {
  if (!d) return null;
  return (
    <div className="mt-3 rounded-control border border-slate-700 bg-slate-900/60 p-2 text-sm" data-testid="wsp-lineage">
      <p className="text-xs uppercase text-slate-400">Derived by weight-space programming</p>
      <p className="mt-1 text-slate-300">
        From probe{' '}
        <button type="button" className="font-mono underline" onClick={() => onOpenProbe?.(d.parent_probe_id)} data-testid="wsp-lineage-parent">
          {d.parent_probe_id}
        </button>{' '}
        by {d.provider} {d.provider_version}; verdict{' '}
        <span className={`rounded-full border px-1 text-xs ${verdictClass(d.verdict?.value)}`} data-testid="wsp-lineage-verdict">
          {VERDICT_WORDS[d.verdict?.value] ?? d.verdict?.value}
        </span>
      </p>
      <p className="mt-1 text-xs text-slate-400">
        patch sha256 <span className="font-mono" title={d.patch_sha256}>{short(d.patch_sha256, 16)}</span>
        {d.miforge_run_id ? ` · miForge run ${d.miforge_run_id}` : ''}
        {d.candidate_id ? ` · candidate ${d.candidate_id}` : ''}
        {experimentId ? ` · experiment ${experimentId}` : ''}
      </p>
      <p className="mt-1 text-xs text-slate-400">
        Architecture{' '}
        <span data-testid="wsp-lineage-architecture" data-architecture={architecture ?? 'linear'}>
          {architectureWords(architecture)}
        </span>
        , its parent&apos;s (an import copies the parent&apos;s architecture and parameters).
      </p>
    </div>
  );
}
