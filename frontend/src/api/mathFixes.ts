/**
 * ENH-018 fix registry, re-run list and stamps (057 FR-057.39): `GET /api/v1/math-fixes`, `/math-fixes/rerun-list`
 * and `/math-fixes/stamps`. The MCP tools `list_math_fixes`, `list_math_rerun_items` and `get_math_fix_stamps` read
 * the same routes.
 */
import { fetchAPI, buildQueryString } from './client';

export interface MathFixSummary {
  id: string;
  findings: string[];
  kinds: string[];
  label: string;
  applies_to: string;
  count: number;
  unchecked_kinds: string[];
}

export interface RerunItem {
  kind: string;
  id: string;
  name: string | null;
  created_at: string | null;
  rerun: { tool: string; args: Record<string, unknown> } | null;
}

export interface RerunFix {
  id: string;
  findings: string[];
  label: string;
  count: number;
  items: RerunItem[];
  unchecked_kinds: string[];
}

export interface ArtifactStamps {
  kind: string;
  id: string;
  stamps: string[];
  missing: { id: string; label: string; findings: string[] }[];
}

export async function fetchMathFixes(): Promise<{ fixes: MathFixSummary[]; counted_at: string }> {
  return fetchAPI(`/math-fixes`);
}

export async function fetchRerunList(fixId?: string, limit = 50, offset = 0): Promise<{ fixes: RerunFix[]; counted_at: string }> {
  const qs = buildQueryString({ ...(fixId ? { fix_id: fixId } : {}), limit, offset });
  return fetchAPI(`/math-fixes/rerun-list?${qs}`);
}

export async function fetchArtifactStamps(kind: string, artifactId: string): Promise<ArtifactStamps> {
  const qs = buildQueryString({ kind, artifact_id: artifactId });
  return fetchAPI(`/math-fixes/stamps?${qs}`);
}
