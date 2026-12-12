/**
 * ProfileEditDialog (ENH-014 PW3b, FR-3b.6; sweep rows A 38 to A 41) — edit a stored cluster profile in place:
 * its name, narrative, each member's tuned strength, and the SAE it is bound to.
 *
 * Until now a profile's strengths could only change by saving a new profile, and its SAE was set only at create or
 * import. Save sends ONE `PATCH /cluster-profiles/{id}` carrying exactly the fields the operator changed (an
 * unchanged form sends nothing); the agent's twin is `manage_cluster_profile(action="update")`. A re-bind is checked
 * by the backend (the SAE must exist and every member index must fit it), and its refusal is shown here.
 */

import { useEffect, useMemo, useState } from 'react';
import { Save, X } from 'lucide-react';
import { useClusterProfilesStore } from '../../stores/clusterProfilesStore';
import { useSAEsStore } from '../../stores/saesStore';
import {
  ClusterProfile,
  ClusterProfileUpdate,
  PROFILE_NAME_MAX,
  PROFILE_NARRATIVE_MAX,
} from '../../types/clusterProfile';

const UNBOUND = '';

/** The PATCH body: only what differs from the stored profile. Exported for its unit test. */
export function profileChanges(
  profile: ClusterProfile,
  form: { name: string; narrative: string; strengths: number[]; saeId: string },
): ClusterProfileUpdate {
  const out: ClusterProfileUpdate = {};
  if (form.name.trim() !== profile.name) out.name = form.name.trim();
  if (form.narrative !== (profile.narrative ?? '')) out.narrative = form.narrative === '' ? null : form.narrative;
  if (form.strengths.some((s, i) => s !== profile.members[i]?.strength)) {
    out.members = profile.members.map((m, i) => ({ ...m, strength: form.strengths[i] }));
  }
  if (form.saeId !== (profile.sae_id ?? UNBOUND)) out.sae_id = form.saeId === UNBOUND ? null : form.saeId;
  return out;
}

export function ProfileEditDialog({ profile, onClose }: { profile: ClusterProfile; onClose: () => void }) {
  const { updateProfile, error, clearError } = useClusterProfilesStore();
  const { saes, fetchSAEs } = useSAEsStore();

  const [name, setName] = useState(profile.name);
  const [narrative, setNarrative] = useState(profile.narrative ?? '');
  const [strengths, setStrengths] = useState<number[]>(profile.members.map((m) => m.strength));
  const [saeId, setSaeId] = useState(profile.sae_id ?? UNBOUND);
  const [saving, setSaving] = useState(false);
  const [localError, setLocalError] = useState<string | null>(null);

  useEffect(() => {
    clearError();
    if (saes.length === 0) void fetchSAEs();
  }, [clearError, fetchSAEs, saes.length]);

  const changes = useMemo(
    () => profileChanges(profile, { name, narrative, strengths, saeId }),
    [profile, name, narrative, strengths, saeId],
  );
  const changed = Object.keys(changes).length > 0;

  const handleSave = async () => {
    if (name.trim().length === 0 || name.length > PROFILE_NAME_MAX) {
      setLocalError(`Name is required (max ${PROFILE_NAME_MAX} chars)`);
      return;
    }
    if (narrative.length > PROFILE_NARRATIVE_MAX) {
      setLocalError(`Narrative too long (max ${PROFILE_NARRATIVE_MAX} chars)`);
      return;
    }
    if (strengths.some((s) => !Number.isFinite(s))) {
      setLocalError('Every strength must be a number');
      return;
    }
    if (!changed) return;
    setSaving(true);
    setLocalError(null);
    const saved = await updateProfile(profile.id, changes);
    setSaving(false);
    if (saved) onClose();
  };

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/50" role="dialog" aria-label="Edit cluster profile">
      <div className="w-[28rem] max-h-[85vh] overflow-y-auto rounded-control border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-900 p-4 space-y-3">
        <div className="flex items-center justify-between">
          <h3 className="text-sm font-medium text-slate-800 dark:text-slate-200">Edit cluster profile</h3>
          <button onClick={onClose} aria-label="Close" className="text-slate-500 hover:text-slate-800 dark:hover:text-slate-200">
            <X className="w-4 h-4" />
          </button>
        </div>

        <label className="block text-xs text-slate-600 dark:text-slate-400">
          Name
          <input
            value={name}
            onChange={(e) => setName(e.target.value)}
            maxLength={PROFILE_NAME_MAX}
            className="mt-1 w-full rounded-control border border-slate-300 dark:border-slate-700 bg-transparent px-2 py-1 text-xs"
          />
        </label>

        <label className="block text-xs text-slate-600 dark:text-slate-400">
          Narrative
          <textarea
            value={narrative}
            onChange={(e) => setNarrative(e.target.value)}
            rows={3}
            className="mt-1 w-full rounded-control border border-slate-300 dark:border-slate-700 bg-transparent px-2 py-1 text-xs"
          />
        </label>

        <label className="block text-xs text-slate-600 dark:text-slate-400">
          Bound SAE
          <select
            value={saeId}
            onChange={(e) => setSaeId(e.target.value)}
            className="mt-1 w-full rounded-control border border-slate-300 dark:border-slate-700 bg-transparent px-2 py-1 text-xs"
          >
            <option value={UNBOUND}>Unbound (bound only when loaded)</option>
            {profile.sae_id && !saes.some((s) => s.id === profile.sae_id) && (
              <option value={profile.sae_id}>{profile.sae_id}</option>
            )}
            {saes.map((s) => (
              <option key={s.id} value={s.id}>
                {s.name} ({s.id})
              </option>
            ))}
          </select>
        </label>

        <fieldset className="space-y-1">
          <legend className="text-xs text-slate-600 dark:text-slate-400">Member strengths</legend>
          {profile.members.map((m, i) => (
            <label key={`${m.feature_idx}-${i}`} className="flex items-center gap-2 text-[11px] text-slate-700 dark:text-slate-300">
              <span className="flex-1 truncate">
                #{m.feature_idx}
                {m.label ? ` ${m.label}` : ''}
              </span>
              <input
                type="number"
                step="0.1"
                aria-label={`Strength of feature ${m.feature_idx}`}
                value={Number.isFinite(strengths[i]) ? strengths[i] : ''}
                onChange={(e) => {
                  const next = [...strengths];
                  next[i] = e.target.value === '' ? Number.NaN : Number(e.target.value);
                  setStrengths(next);
                }}
                className="w-20 rounded-control border border-slate-300 dark:border-slate-700 bg-transparent px-1 py-0.5 text-[11px]"
              />
            </label>
          ))}
        </fieldset>

        {(localError || error) && <p className="text-[11px] text-red-400">{localError ?? error}</p>}

        <div className="flex justify-end gap-2">
          <button onClick={onClose} className="px-2 py-1 text-xs text-slate-600 dark:text-slate-400">
            Cancel
          </button>
          <button
            onClick={() => void handleSave()}
            disabled={!changed || saving}
            className="flex items-center gap-1 rounded-control bg-emerald-600 px-2 py-1 text-xs text-white disabled:opacity-50"
          >
            <Save className="w-3 h-3" />
            {saving ? 'Saving…' : 'Save'}
          </button>
        </div>
      </div>
    </div>
  );
}
