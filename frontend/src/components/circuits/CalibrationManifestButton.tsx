/**
 * Opens a circuit's calibration manifest in the ManifestDrawer, where it can be reproduced (ENH-014 FR-3c.2,
 * sweep A 18). Before this the drawer was mounted only on the Validation tab, which lists edge-batch
 * manifests, so no calibration manifest could be opened, and so none could be reproduced, from the UI.
 */

import { useState } from 'react';
import { FileText } from 'lucide-react';
import { ManifestDrawer } from './ManifestDrawer';

export function CalibrationManifestButton({ manifestId }: { manifestId: string }) {
  const [openId, setOpenId] = useState<string | null>(null);
  return (
    <>
      <button
        onClick={() => setOpenId(manifestId)}
        className="flex items-center gap-1 text-[11px] text-slate-600 dark:text-slate-400 hover:text-slate-800 dark:hover:text-slate-200"
        title="Open the calibration manifest (probes, seed, band) to read or reproduce it"
      >
        <FileText className="w-3 h-3" /> Calibration manifest
      </button>
      {openId && (
        <ManifestDrawer manifestId={openId} onClose={() => setOpenId(null)} onNavigate={setOpenId} />
      )}
    </>
  );
}

export default CalibrationManifestButton;
