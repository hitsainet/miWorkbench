/**
 * A probe's WSP bundles and their data's sensitivity (ENH-010 044 FR-2, FR-4, FR-7, FR-16; FTASKS 16.2).
 *
 * A bundle is what miForge's editor works on: the head, the practice rows and a reference to the held-out sets, which
 * never leave this app. Building one is CPU work on the WSP worker; while it runs, its own task-queue row says which
 * stage it is in. Each bundle shows its status (building, ready, failed and why), its digest, the sensitivity it was
 * sealed with and the five baselines' states. The data's sensitivity is read live below, with the operator's mark.
 */
import type { TaskQueueEntry } from '../../types/taskQueue';
import type { WspBundle } from '../../types/wsp';
import { useWspStore } from '../../stores/wspStore';
import { SensitivityMark } from './SensitivityMark';
import { WspJobLine } from './WspJobLine';
import { short } from './wspText';

const STATUS_CLASS: Record<string, string> = {
  building: 'text-amber-300',
  ready: 'text-emerald-300',
  failed: 'text-red-300',
};

interface WspBundlesProps {
  probeId: string;
  bundles: WspBundle[];
  jobs: TaskQueueEntry[];
  /** Whether a ready held-out capture exists (a bundle needs one). */
  canBuild: boolean;
  /** The probe's source datasets: `{datasetId: label}`, downloaded-dataset ids. */
  sources: { datasetId: string; label: string }[];
}

export function WspBundles({ probeId, bundles, jobs, canBuild, sources }: WspBundlesProps) {
  const { busy, buildBundle } = useWspStore();
  const building = bundles.some((b) => b.status === 'building');

  return (
    <div className="mt-4" data-testid="wsp-bundles">
      <p className="text-xs uppercase text-slate-400">Bundles</p>
      {bundles.length === 0 ? <p className="mt-1 text-sm text-slate-400">No bundle yet.</p> : null}
      <ul className="mt-1 space-y-2">
        {bundles.map((bundle) => (
          <li key={bundle.bundle_id} className="rounded-control border border-slate-800 p-2 text-sm" data-testid="wsp-bundle" data-status={bundle.status}>
            <span className="font-mono text-xs text-slate-400">{bundle.bundle_id}</span>{' '}
            <span className={STATUS_CLASS[bundle.status] ?? 'text-slate-300'}>
              {bundle.status === 'ready' ? 'ready' : bundle.status === 'building' ? 'building' : bundle.status}
            </span>
            {bundle.bundle_sha256 ? (
              <span className="ml-2 font-mono text-xs text-slate-500" title={bundle.bundle_sha256}>
                sha256 {short(bundle.bundle_sha256)}
              </span>
            ) : null}
            {bundle.sensitivity_snapshot?.value ? (
              <span className="block text-xs text-slate-400">
                sealed sensitivity: {bundle.sensitivity_snapshot.value.replace('_', ' ')}
              </span>
            ) : null}
            {bundle.baselines.length ? (
              <span className="block text-xs text-slate-400" data-testid="wsp-bundle-baselines">
                baselines: {bundle.baselines.map((b) => `${b.kind} ${b.state}`).join(', ')}
              </span>
            ) : null}
            {bundle.manifest?.heldout_ref?.sets?.length ? (
              <span className="block text-xs text-slate-400">
                held-out sets: {bundle.manifest.heldout_ref.sets.map((s) => s.name).join(', ')}
              </span>
            ) : null}
            {bundle.error ? <span className="block text-xs text-red-300">{bundle.error}</span> : null}
          </li>
        ))}
      </ul>
      {jobs.map((job) => (
        <WspJobLine key={job.id} task={job} />
      ))}
      <button
        type="button"
        disabled={busy || building || !canBuild}
        onClick={() => void buildBundle(probeId)}
        className="mt-2 rounded-control border border-emerald-700 px-3 py-1 text-xs text-emerald-300 hover:bg-emerald-950/40 disabled:opacity-40"
        data-testid="wsp-bundle-build"
        title={canBuild ? undefined : 'A bundle needs the held-out sets captured with parity passed first'}
      >
        Build a bundle
      </button>

      {sources.length ? (
        <div className="mt-3">
          <p className="text-xs uppercase text-slate-400">Data sensitivity</p>
          <ul className="mt-1 space-y-1">
            {sources.map((s) => (
              <SensitivityMark key={s.datasetId} datasetId={s.datasetId} label={s.label} />
            ))}
          </ul>
        </div>
      ) : null}
    </div>
  );
}
