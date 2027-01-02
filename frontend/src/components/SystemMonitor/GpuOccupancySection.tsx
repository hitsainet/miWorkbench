/**
 * GPU occupancy: who holds each card (2026-12-17).
 *
 * Every pod sees every card, so another app's process (miServer's served model,
 * miForge) sits beside miWorkbench's on the same card. This reads
 * `/operations/gpu-status` (the MCP tool `get_gpu_status`) and shows, per card,
 * whether it is in use, the memory held by processes that are not miWorkbench's,
 * and an OCCUPIED badge when that is a significant share of the card.
 */
import { useEffect, useState } from 'react';
import { getGpuStatus, releaseAnalysisGpu, type AnalysisGpuCleanup, type GpuStatusCard } from '../../api/system';

function cardState(card: GpuStatusCard): { label: string; tone: string } {
  if (card.occupied_by_others) return { label: 'Occupied by another app', tone: 'bg-red-100 text-red-800' };
  if (card.occupied_by_others === null || card.other_processes === null)
    return { label: 'Unknown', tone: 'bg-slate-200 text-slate-800' };
  if (card.in_use) return { label: 'In use', tone: 'bg-amber-100 text-amber-800' };
  return { label: 'Free', tone: 'bg-emerald-100 text-emerald-800' };
}

export function GpuOccupancySection() {
  const [cards, setCards] = useState<GpuStatusCard[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [releasing, setReleasing] = useState(false);
  const [released, setReleased] = useState<AnalysisGpuCleanup | null>(null);
  const [releaseError, setReleaseError] = useState<string | null>(null);

  // The API process keeps a J-lens readout's model and the feature-analysis models resident
  // between calls; this hands that memory back (2026-12-26: 6.3 GB held, nothing could free it).
  const release = () => {
    setReleasing(true);
    setReleaseError(null);
    releaseAnalysisGpu()
      .then((body) => {
        setReleased(body);
        if (body.error) setReleaseError(body.error);
      })
      .catch((exc: unknown) => setReleaseError(exc instanceof Error ? exc.message : String(exc)))
      .finally(() => setReleasing(false));
  };

  useEffect(() => {
    let live = true;
    const load = () =>
      getGpuStatus()
        .then((body) => {
          if (!live) return;
          setCards(body.cards);
          setError(body.reason);
        })
        .catch((exc: unknown) => live && setError(exc instanceof Error ? exc.message : String(exc)));
    load();
    const timer = setInterval(load, 10000);
    return () => {
      live = false;
      clearInterval(timer);
    };
  }, []);

  return (
    <section className="bg-white dark:bg-slate-900 rounded-card border border-slate-200 dark:border-slate-800 p-6 space-y-3">
      <div className="flex items-center justify-between gap-3">
        <h2 className="text-lg font-semibold text-slate-900 dark:text-slate-100">GPU occupancy</h2>
        <button type="button" onClick={release} disabled={releasing}
          title="Free the GPU memory miWorkbench's API keeps in idle model caches (J-lens readout, logit lens, ablation). The next call loads them again."
          className="rounded-control border border-slate-300 dark:border-slate-600 px-3 py-1.5 text-sm disabled:opacity-50 hover:bg-slate-100 dark:hover:bg-slate-800">
          {releasing ? 'Releasing…' : 'Release idle GPU memory'}
        </button>
      </div>
      {released && !released.error && (
        <p className="text-sm text-slate-700 dark:text-slate-300" data-testid="gpu-release-result">
          {released.cleaned
            ? `miWorkbench's API held ${released.vram_before_gb} GB; freed ${released.vram_freed_gb} GB (${released.vram_after_gb} GB still held).`
            : released.message ?? 'Nothing to release.'}
        </p>
      )}
      {releaseError && <p className="text-sm text-red-600">Release failed: {releaseError}</p>}
      {error && <p className="text-sm text-red-600">{error}</p>}
      {cards === null && !error && <p className="text-sm text-slate-500">Reading cards…</p>}
      {cards?.map((card) => {
        const state = cardState(card);
        return (
          <div key={card.uuid} data-testid={`gpu-occupancy-${card.uuid}`} className="space-y-1 text-sm">
            <div className="flex items-center justify-between">
              <span className="font-medium text-slate-900 dark:text-slate-100">
                {card.name} <span className="text-slate-500">{card.uuid}</span>
              </span>
              <span className={`px-2 py-0.5 rounded-full text-xs font-medium ${state.tone}`}>{state.label}</span>
            </div>
            <div className="text-slate-600 dark:text-slate-400">
              Other apps:{' '}
              {card.foreign_memory_mib !== null
                ? `${card.foreign_memory_mib} MiB of ${card.memory.total_mib} MiB`
                : `unknown (${card.foreign_memory_reason ?? 'not reported'})`}
            </div>
            {card.other_processes && card.other_processes.length > 0 && (
              <ul className="list-disc pl-5 text-slate-600 dark:text-slate-400">
                {card.other_processes.map((proc) => (
                  <li key={String(proc.pid)}>
                    pid {proc.pid ?? '?'}: {proc.used_mib ?? '?'} MiB ({proc.owner})
                  </li>
                ))}
              </ul>
            )}
            {card.in_use_by.length > 0 && (
              <ul className="list-disc pl-5 text-slate-500">
                {card.in_use_by.map((reason) => (
                  <li key={reason}>{reason}</li>
                ))}
              </ul>
            )}
          </div>
        );
      })}
    </section>
  );
}
