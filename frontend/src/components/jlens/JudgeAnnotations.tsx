/**
 * 054 FR-5 / FTASKS 6.x: judge verdicts beside annotations, and the import of a miDataworks dataset version's labels.
 * Feature names are never overwritten: the existing label and its labeler are shown next to each verdict.
 */
import { useState } from 'react';
import { jlensApi } from '../../api/jlens';
import type { JLensAnnotationQueueRow } from '../../types/jlens';
import { HelpLink } from '../help/HelpLink';

const labelerText = (l: JLensAnnotationQueueRow['existing_labeler']) =>
  typeof l === 'string' ? l : String((l as Record<string, unknown>).kind ?? (l as Record<string, unknown>).name ?? 'recorded');

export function JudgeAnnotations({ saeId }: { saeId: string }) {
  const [rows, setRows] = useState<JLensAnnotationQueueRow[] | null>(null);
  const [versionId, setVersionId] = useState('');
  const [message, setMessage] = useState<string | null>(null);

  const load = async () => {
    if (!saeId) return;
    try {
      setRows((await jlensApi.listAnnotations(saeId)).annotations);
    } catch (err) {
      setMessage(err instanceof Error ? err.message : 'The annotations could not be read.');
    }
  };

  const canImport = !!versionId.trim();
  const runImport = async () => {
    if (!canImport) return;
    setMessage(null);
    try {
      const res = await jlensApi.importAnnotationLabels({
        source: { kind: 'midataworks', version_id: versionId.trim() },
      });
      setMessage(`${res.attached} verdicts attached, ${res.unmatched_count} unmatched; labels written: ${res.labels_written}.`);
      void load();
    } catch (err) {
      setMessage(err instanceof Error ? err.message : 'The import was refused.');
    }
  };

  // Debt B item 1: an imported verdict can be removed (the same route as MCP remove_jlens_annotation_verdicts).
  const removeVerdict = async (r: JLensAnnotationQueueRow, datasetVersion: string) => {
    setMessage(null);
    try {
      const res = await jlensApi.removeAnnotationVerdicts({
        sae_id: saeId, dataset_version: datasetVersion, feature_index: r.feature_index, surface: r.surface,
        lens_type: r.lens_type,
      });
      setMessage(`${res.removed} verdict removed from feature ${r.feature_index}; labels written: ${res.labels_written}.`);
      void load();
    } catch (err) {
      setMessage(err instanceof Error ? err.message : 'The verdict could not be removed.');
    }
  };

  return (
    <div className="mt-3 space-y-2 border-t border-slate-200 pt-2 text-[11px] dark:border-slate-700" data-testid="judge-annotations">
      <div className="flex items-center gap-1 font-medium">
        Judge labels <HelpLink topic="jlens-judge-import" />
      </div>
      <div className="flex flex-wrap items-center gap-2">
        <input aria-label="miDataworks dataset version" placeholder="dataset version id" value={versionId}
          onChange={(e) => setVersionId(e.target.value)} className="rounded-control border px-1" />
        <button type="button" disabled={!canImport} onClick={() => void runImport()}
          className="rounded-control border px-2 disabled:opacity-50">Import labels</button>
        <button type="button" disabled={!saeId} onClick={() => void load()} className="rounded-control border px-2 disabled:opacity-50">
          Show verdicts
        </button>
      </div>
      {message && <p role="status">{message}</p>}
      {rows && (
        <table className="w-full">
          <thead>
            <tr><th>feature</th><th>lens</th><th>label (labeler)</th><th>verdicts</th><th>warnings</th></tr>
          </thead>
          <tbody>
            {rows.map((r) => (
              <tr key={`${r.feature_index}-${r.surface}-${r.lens_type}`}>
                <td>{r.feature_index}</td>
                <td>{r.lens_ref ? `${r.lens_ref.slug} ${r.lens_ref.lens_sha256.slice(0, 8)}` : (r.lens_ref_reason ?? '—')}</td>
                <td>{r.existing_label ?? '—'} ({labelerText(r.existing_labeler)})</td>
                <td>
                  {r.verdicts.length === 0 ? 'none' : r.verdicts.map((v) => (
                    <span key={v.dataset_version} className="mr-2 inline-flex items-center gap-1">
                      <span>{`${v.verdict ?? '—'} @${v.dataset_version}`}</span>
                      <button type="button" onClick={() => void removeVerdict(r, v.dataset_version)}
                        aria-label={`Remove verdict ${v.dataset_version} from feature ${r.feature_index}`}
                        title="Remove this imported verdict (the label is not changed)"
                        className="rounded-control border px-1 text-[10px]">Remove</button>
                    </span>
                  ))}
                </td>
                <td>{r.verdicts.flatMap((v) => v.warnings).map((w) => w.code ?? w.message).join(', ')}</td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
    </div>
  );
}
