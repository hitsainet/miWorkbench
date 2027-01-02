/**
 * The "computed before" chip (057 FTDD section 7): one component every affected view uses. It reads
 * `GET /math-fixes/stamps` for one artifact and shows "computed before ENH-018 fix 057.<name>" for each fix the
 * artifact was computed without. Nothing is recomputed; the Settings "Re-run list" names how to re-run it.
 */
import { useEffect, useState } from 'react';
import { fetchArtifactStamps, type ArtifactStamps } from '../../api/mathFixes';

export function ComputedBeforeChip({ kind, artifactId }: { kind: string; artifactId: string | null | undefined }) {
  const [stamps, setStamps] = useState<ArtifactStamps | null>(null);

  useEffect(() => {
    let live = true;
    setStamps(null);
    if (!artifactId) return;
    fetchArtifactStamps(kind, artifactId)
      .then((s) => { if (live) setStamps(s); })
      .catch(() => { if (live) setStamps(null); });
    return () => { live = false; };
  }, [kind, artifactId]);

  if (!stamps || stamps.missing.length === 0) return null;
  return (
    <span className="inline-flex flex-wrap gap-1" data-testid="computed-before-chip">
      {stamps.missing.map((m) => (
        <span key={m.id} title={`Findings ${m.findings.join(', ')}. See Settings → Re-run list.`}
              className="rounded-full border border-amber-600 bg-amber-900/30 px-1.5 py-0.5 text-xs text-amber-300">
          {m.label}
        </span>
      ))}
    </span>
  );
}
