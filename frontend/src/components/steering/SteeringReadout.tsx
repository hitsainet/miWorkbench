/**
 * 057 FR-057.16, .20, .21: the steering page's scope and control-arm settings, and the readouts a run
 * answers with (relative push, the nonunit-decoder flag, the control arms' outputs).
 *
 * The same settings are on the MCP tools `steer_compare`, `steer_sweep` and `steer_combined`
 * (`scope`, `controls`).
 */
import { useSteeringStore } from '../../stores/steeringStore';
import type { ControlArmOutput, RelativePushReport, SteeringScope } from '../../types/steering';

const ARM_TITLES: Record<string, string> = {
  reversed_direction: 'Reversed direction',
  random_direction_same_norm: 'Random direction, same norm',
};

/** The scope selector and the control-arms switches for compare/combined and for a sweep. */
export function SteeringScopeControls() {
  const scope = useSteeringStore((s) => s.steeringScope);
  const setScope = useSteeringStore((s) => s.setSteeringScope);
  const controlArms = useSteeringStore((s) => s.controlArms);
  const setControlArms = useSteeringStore((s) => s.setControlArms);
  const sweepControlArms = useSteeringStore((s) => s.sweepControlArms);
  const setSweepControlArms = useSteeringStore((s) => s.setSweepControlArms);

  return (
    <div className="flex flex-wrap items-center gap-4 text-xs text-slate-600 dark:text-slate-400" data-testid="steering-scope-controls">
      <label className="flex items-center gap-2">
        Steer
        <select
          aria-label="Steering scope"
          value={scope}
          onChange={(e) => setScope(e.target.value as SteeringScope)}
          className="rounded-control border border-slate-300 dark:border-slate-700 bg-transparent px-1 py-0.5"
        >
          <option value="all">every position (prompt and reply)</option>
          <option value="generated">generated tokens only</option>
        </select>
      </label>
      <label className="flex items-center gap-1" title="Runs the vector reversed and two random vectors of the same norm beside the steered output">
        <input type="checkbox" aria-label="Control arms" checked={controlArms} onChange={(e) => setControlArms(e.target.checked)} />
        Control arms
      </label>
      <label className="flex items-center gap-1" title="The same arms at every sweep strength (three more generations per strength)">
        <input type="checkbox" aria-label="Control arms in a sweep" checked={sweepControlArms} onChange={(e) => setSweepControlArms(e.target.checked)} />
        Control arms in a sweep
      </label>
    </div>
  );
}

function pct(x: number | null | undefined): string {
  return x == null ? 'not measured' : `${(x * 100).toFixed(1)}%`;
}

/** Relative push per layer, and the nonunit-decoder flag when a column's norm is off by more than 0.1. */
export function RelativePushLine({ reports }: { reports: RelativePushReport | RelativePushReport[] | null | undefined }) {
  const list = reports == null ? [] : Array.isArray(reports) ? reports : [reports];
  if (list.length === 0) return null;
  return (
    <div className="mt-1 flex flex-wrap gap-3 text-xs text-slate-500" data-testid="relative-push">
      {list.map((r) => {
        const nonunit = r.features.filter((f) => f.nonunit_decoder);
        return (
          <span key={r.layer} title="|sum of coefficient x decoder column| / mean |h| of the unsteered run at this layer">
            L{r.layer} push {pct(r.relative_push)}
            {nonunit.length > 0 && (
              <span className="ml-1 text-amber-500" data-testid="nonunit-decoder">
                nonunit decoder ({nonunit.map((f) => `#${f.feature_idx} |d| ${f.decoder_norm.toFixed(2)}`).join(', ')})
              </span>
            )}
          </span>
        );
      })}
    </div>
  );
}

/** The control arms' outputs, under the steered output they control. */
export function ControlArmsList({ arms }: { arms: ControlArmOutput[] | null | undefined }) {
  if (!arms || arms.length === 0) return null;
  return (
    <div className="mt-2 space-y-1" data-testid="control-arms">
      {arms.map((a, i) => (
        <div key={`${a.arm}-${a.seed ?? 'r'}-${i}`} className="text-xs">
          <span className="font-medium text-slate-600 dark:text-slate-400">
            {ARM_TITLES[a.arm] ?? a.arm}{a.seed != null ? ` (seed ${a.seed})` : ''}:
          </span>{' '}
          <span className="font-mono text-slate-700 dark:text-slate-300 whitespace-pre-wrap">{a.text}</span>
        </div>
      ))}
    </div>
  );
}
