// Types for `ui-call-index.mjs` (read by `src/test/uiCallIndex.test.ts`).
export interface IndexEntry {
  method: string;
  path: string;
  site: string;
  container: string;
  body_keys?: string[] | 'unresolved';
  via?: string;
  chain?: string[];
}
export interface UiCallIndex {
  kind: string;
  entry: string;
  wrappers: string[];
  counts: Record<string, number>;
  entries: IndexEntry[];
  unmounted: IndexEntry[];
  unresolved: { site: string; container: string; reason: string }[];
  external: { site: string; url: string }[];
}
export interface BuildOptions {
  root?: string;
  entry?: string;
  files?: string[];
  wrappers?: Record<string, { prefix: string; pathArg: number; optionsArg: number; kind: string }>;
  constants?: Record<string, string>;
}
export const INDEX_KIND: string;
export const FRONTEND_ROOT: string;
export const INDEX_PATH: string;
export const DEFAULT_WRAPPERS: NonNullable<BuildOptions['wrappers']>;
export function buildIndex(options?: BuildOptions): UiCallIndex;
export function serialise(index: UiCallIndex): string;
