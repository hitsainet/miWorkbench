/**
 * Import an experiment's candidate as a NEW probe (ENH-010 044 FR-14; FTASKS 16.4).
 *
 * The verdict imported is the one the experiment evaluated. A verdict other than `improved` — or an `improved` no
 * fresh primary held-out set confirms (`improved_unconfirmed`, miForge's FU-7b rule) — needs the operator to name the
 * verdict they accept and why: the probe export's acknowledgement dialog (`AcknowledgeDialog`), with the import's
 * words. The server refuses an import without it (`acknowledgement_required`), so this only asks first.
 *
 * The new probe is created at rung 0 and earns its rung at import, from the held-out evaluations the import runs; the
 * parent is never changed. The import runs on the WSP worker; its progress and end show on the experiment.
 */
import { useWspStore } from '../../stores/wspStore';
import type { WspExperiment } from '../../types/wsp';
import { AcknowledgeDialog } from './AcknowledgeDialog';
import { acknowledgementNeeded, architectureWords, verdictWords } from './wspText';

interface WspImportDialogProps {
  probeId: string;
  experiment: WspExperiment;
  onClose: () => void;
  /** 071 (FR-071.8): the parent's architecture; the new probe keeps it and its parameters. */
  architecture?: string | null;
}

export function WspImportDialog({ probeId, experiment, onClose, architecture = null }: WspImportDialogProps) {
  const { busy, importExperiment } = useWspStore();
  const needed = acknowledgementNeeded(experiment);
  const word = verdictWords(needed ?? 'improved');
  const keeps = (
    <span className="block text-xs text-slate-400" data-testid="wsp-import-architecture" data-architecture={architecture ?? 'linear'}>
      The new probe keeps this probe&apos;s architecture ({architectureWords(architecture)}) and its parameters.
    </span>
  );

  if (needed) {
    return (
      <AcknowledgeDialog
        rung={0}
        rungLanguage=""
        busy={busy}
        title={`Import a candidate whose verdict is ${word}`}
        claim={
          <p className="mt-1 text-sm text-slate-300" data-testid="wsp-import-claim">
            Experiment {experiment.id}&apos;s verdict is <span className="text-amber-300">{word}</span>
            {needed === 'improved_unconfirmed'
              ? ': every primary held-out set that read improved had been scored before, so the gain may be fitted to it.'
              : needed === 'out_of_scope'
                ? ': the candidate moved something outside the authorised scope, so it cannot read improved.'
                : needed?.startsWith('mixed')
                  ? ': the primary comparison won, but a guard failed.'
                  : ': it was not shown to beat the parent and the baselines on the held-out rows.'}{' '}
            The import makes a new probe that earns its rung at import; the parent is unchanged.
            {keeps}
          </p>
        }
        recordedAs={
          <>
            Recorded with the import as the acknowledgement naming <span className="font-mono">{needed}</span>.
          </>
        }
        confirmLabel="Acknowledge and import"
        placeholder="e.g. a starting point for a further repair; not served"
        onCancel={onClose}
        onConfirm={async (reason) => {
          if (await importExperiment(probeId, experiment.id, { verdict: needed, reason })) onClose();
        }}
      />
    );
  }
  return (
    <div className="mt-2 rounded-control border border-emerald-800 p-2 text-sm" data-testid="wsp-import-confirm">
      <p className="text-slate-300">
        Import experiment {experiment.id}&apos;s candidate (verdict <span className="text-emerald-300">improved</span>)
        as a new probe that earns its rung at import, from its evaluations on the held-out captures; the parent is
        unchanged.
        {keeps}
      </p>
      <div className="mt-2 flex gap-2">
        <button
          type="button"
          disabled={busy}
          onClick={async () => {
            if (await importExperiment(probeId, experiment.id)) onClose();
          }}
          className="rounded-control bg-emerald-600 px-3 py-1 text-xs font-medium text-white disabled:opacity-40"
          data-testid="wsp-import-go"
        >
          Import
        </button>
        <button type="button" onClick={onClose} className="rounded-control border border-slate-700 px-3 py-1 text-xs text-slate-300">
          Cancel
        </button>
      </div>
    </div>
  );
}
