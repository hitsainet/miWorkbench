/**
 * Apply the newest staged steering setup when the Steering page opens (operator decision 2026-12-05, "Yes,
 * auto-apply"). An MCP agent's `stage_steering_setup` (or this page's "Stage setup") writes the setup on the server;
 * here the page reads it once its persisted state has rehydrated, applies it to the store (keeping the browser's
 * previous setup to restore), marks it applied on the server so it is applied once, and turns steering on when the
 * setup asks. The operator's only step left is Generate.
 *
 * The setup is marked applied only AFTER the store holds it: a failed SAE read leaves it unapplied for the next open.
 */
import { useEffect, useRef } from 'react';
import { getLatestStagedSetup, markStagedSetupApplied } from '../../api/steering';
import { getSAE } from '../../api/saes';
import { useSteeringStore } from '../../stores/steeringStore';

export function useStagedSetupLoader(onSteeringOn: () => Promise<void> | void): void {
  const hydrated = useSteeringStore((s) => s._hasHydrated);
  const started = useRef(false);
  const steeringOn = useRef(onSteeringOn);
  useEffect(() => {
    steeringOn.current = onSteeringOn;
  });

  useEffect(() => {
    if (!hydrated || started.current) return;
    started.current = true;
    void (async () => {
      try {
        const setup = await getLatestStagedSetup();
        if (!setup) return;
        const sae = await getSAE(setup.sae_id);
        useSteeringStore.getState().applyStagedSetup(setup, sae);
        await markStagedSetupApplied(setup.id);
        if (setup.steering_on) await steeringOn.current();
      } catch (error) {
        console.error('[StagedSetup] Could not apply the staged steering setup:', error);
        useSteeringStore.getState().setError(
          `Could not apply the staged steering setup: ${error instanceof Error ? error.message : String(error)}`);
      }
    })();
  }, [hydrated]);
}
