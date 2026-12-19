/**
 * "Record steering samples" on a circuit (ENH-014 FR-3c.3, sweep A 20 / A 21): record (dial, prompt,
 * unsteered, steered) transcripts on the GPU, with Cancel while the recording is queued or running, and the
 * recorded transcripts below.
 *
 * Same routes and body as the MCP tools `record_steering_samples` / `cancel_steering_samples`; the transcripts
 * are read as `get_steering_samples` reads them (this circuit's `steering_samples` manifests). This path is
 * judge-free: it records what steering produced, it does not grade it.
 *
 * Run state is read from GET /operations/active-jobs (kind `steering_record`), which lists a recording while it
 * is pending or running. The row exists before the 202 answers, so a recording that is no longer listed has
 * ended: Cancel disappears and the transcripts reload. A poll whose answer says the source could not be read
 * keeps the last state ("could not ask" is not "finished").
 */

import { useCallback, useEffect, useState } from 'react';
import { MessageSquareText, Square } from 'lucide-react';
import { circuitsApi } from '../../api/circuits';
import { AUTO_GPU, GpuRequest, GpuSelect } from '../common/GpuSelect';
import type { ValidationManifest } from '../../types/circuits';

export const RECORDING_POLL_MS = 3000;
// The server's caps (services/steering_recorder_service.py), checked here so a bad request is never sent.
const MAX_DIALS = 8;
const MAX_PROMPTS = 8;
const MAX_TOKENS = 200;
const MAX_GENERATIONS = 64;
const MAX_DIAL = 2.0;
// 057 FR-057.22: with control arms on, each prompt adds one generation per arm (reversed, random seeds 0 and 1).
export const CONTROL_ARMS = 3;

const INPUT =
  'rounded-control bg-white dark:bg-slate-800 border border-slate-300 dark:border-slate-600 px-2 py-1 text-xs text-slate-900 dark:text-slate-100';
const LABEL = 'block text-[11px] text-slate-600 dark:text-slate-400 mb-0.5';

interface Transcript {
  prompt_index: number;
  prompt: string;
  unsteered_output: string;
  samples: { dial: number; steered_output: string }[];
}

interface Run { id: string; status: string; progress?: number | null }

export function SteeringSamplesCard({ circuitId }: { circuitId: string }) {
  const [open, setOpen] = useState(false);
  const [dials, setDials] = useState('0.4, 0.6, 1.0');
  const [prompts, setPrompts] = useState('');
  const [maxTokens, setMaxTokens] = useState('80');
  const [seed, setSeed] = useState('0');
  const [gpu, setGpu] = useState<GpuRequest>(AUTO_GPU);
  // 057 FR-057.22 / Q12: control arms on by default; turning them off is recorded in the manifest.
  const [controls, setControls] = useState(true);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [run, setRun] = useState<Run | null>(null);
  const [manifests, setManifests] = useState<ValidationManifest[]>([]);

  const loadManifests = useCallback(() => {
    circuitsApi.listManifests({ circuit_id: circuitId })
      .then((r) => setManifests(
        r.manifests
          .filter((m) => m.kind === 'steering_samples')
          .sort((a, b) => (b.created_at ?? '').localeCompare(a.created_at ?? ''))))
      .catch((e) => setError(String(e.detail ?? e.message ?? e)));
  }, [circuitId]);

  useEffect(() => { if (open) loadManifests(); }, [open, loadManifests]);

  const runId = run?.id;
  useEffect(() => {
    if (!runId) return undefined;
    let live = true;
    const tick = () => {
      circuitsApi.listActiveSteeringRecordings()
        .then((r) => {
          if (!live) return;
          if ((r.errors ?? []).some((e) => e.kind === 'steering_record')) return;
          const job = r.jobs.find((j) => j.id === runId);
          if (job) {
            setRun({ id: runId, status: job.status, progress: job.progress });
          } else {
            setRun(null);
            setNotice('The recording has ended.');
            loadManifests();
          }
        })
        .catch(() => { /* keep the last state: a failed poll is not a finished run */ });
    };
    tick();
    const t = window.setInterval(tick, RECORDING_POLL_MS);
    return () => { live = false; window.clearInterval(t); };
  }, [runId, loadManifests]);

  const record = () => {
    setError(null);
    setNotice(null);
    const dialList = dials.split(/[\s,]+/).filter(Boolean).map(Number);
    if (dialList.length === 0 || dialList.some((d) => !Number.isFinite(d) || d < 0 || d > MAX_DIAL)) {
      setError(`Dials are numbers in [0, ${MAX_DIAL}], separated by commas.`); return;
    }
    if (dialList.length > MAX_DIALS) { setError(`At most ${MAX_DIALS} dials.`); return; }
    const promptList = prompts.split('\n').map((p) => p.trim()).filter(Boolean);
    if (promptList.length === 0) { setError('Enter at least one prompt, one per line.'); return; }
    if (promptList.length > MAX_PROMPTS) { setError(`At most ${MAX_PROMPTS} prompts.`); return; }
    const tokens = Number(maxTokens);
    if (!Number.isInteger(tokens) || tokens < 1 || tokens > MAX_TOKENS) {
      setError(`Max tokens is a whole number in [1, ${MAX_TOKENS}].`); return;
    }
    const seedNum = Number(seed);
    if (!Number.isInteger(seedNum)) { setError('The seed is a whole number.'); return; }
    // Dial 0 is the unsteered baseline, which is always recorded once per prompt.
    const steered = dialList.filter((d) => d !== 0).length;
    const arms = controls ? CONTROL_ARMS : 0;
    if (promptList.length * (1 + steered + arms) > MAX_GENERATIONS) {
      setError(`prompts × (1 + dials${controls ? ` + ${CONTROL_ARMS} control arms` : ''}) must be at most ${MAX_GENERATIONS}.`
        + (controls ? ' Turn the control arms off, or use fewer dials or prompts.' : ''));
      return;
    }

    setBusy(true);
    circuitsApi.recordSteeringSamples({
      artifact: { kind: 'circuit', circuit_id: circuitId },
      dials: dialList,
      prompts: promptList,
      max_tokens: tokens,
      seed: seedNum,
      controls,
      gpu,
    })
      .then((r) => setRun({ id: r.record_run_id, status: r.status }))
      .catch((e) => setError(String(e.detail ?? e.message ?? e)))
      .finally(() => setBusy(false));
  };

  const cancel = () => {
    if (!run) return;
    setError(null);
    circuitsApi.cancelSteeringSamples(run.id)
      .then(() => { setRun(null); setNotice('Recording cancelled.'); loadManifests(); })
      .catch((e) => setError(String(e.detail ?? e.message ?? e)));
  };

  return (
    <div className="border-t border-slate-200 dark:border-slate-700/60 pt-3 space-y-2" data-testid="steering-samples-card">
      <div className="flex items-center gap-2 flex-wrap">
        <h4 className="text-xs font-medium text-slate-600 dark:text-slate-400 flex items-center gap-1">
          <MessageSquareText className="w-3.5 h-3.5 text-sky-300" />
          Steering samples
        </h4>
        <button
          onClick={() => setOpen((o) => !o)}
          aria-expanded={open}
          className="text-[11px] text-slate-600 dark:text-slate-400 hover:text-slate-800 dark:hover:text-slate-200"
        >
          {open ? 'Hide' : 'Show'}
        </button>
        {run && (
          <>
            <span className="text-[11px] text-slate-500">
              Recording {run.status}{run.progress != null ? ` (${Math.round(run.progress)}%)` : ''}
            </span>
            <button
              onClick={cancel}
              className="flex items-center gap-1 rounded-control bg-slate-100 dark:bg-slate-700 hover:bg-slate-200 dark:hover:bg-slate-600 px-2.5 py-1 text-[11px] text-slate-900 dark:text-slate-100"
            >
              <Square className="w-3 h-3" /> Cancel recording
            </button>
          </>
        )}
      </div>

      {open && (
        <div className="space-y-2">
          <p className="text-[11px] text-slate-500">
            Generates each prompt unsteered and at each dial, so you can read what steering this circuit does.
            Nothing grades the output; read the transcripts yourself or hand them to a strong model.
          </p>
          <div className="flex flex-wrap gap-3">
            <div>
              <label htmlFor={`samples-dials-${circuitId}`} className={LABEL}>Dials</label>
              <input id={`samples-dials-${circuitId}`} className={`${INPUT} w-40`} value={dials}
                disabled={!!run} onChange={(e) => setDials(e.target.value)} />
            </div>
            <div>
              <label htmlFor={`samples-tokens-${circuitId}`} className={LABEL}>Max tokens</label>
              <input id={`samples-tokens-${circuitId}`} type="number" min={1} max={MAX_TOKENS} className={`${INPUT} w-20`}
                value={maxTokens} disabled={!!run} onChange={(e) => setMaxTokens(e.target.value)} />
            </div>
            <div>
              <label htmlFor={`samples-seed-${circuitId}`} className={LABEL}>Seed</label>
              <input id={`samples-seed-${circuitId}`} type="number" className={`${INPUT} w-20`}
                value={seed} disabled={!!run} onChange={(e) => setSeed(e.target.value)} />
            </div>
            <div className="flex items-end">
              <label className="flex items-center gap-1 text-[11px] text-slate-600 dark:text-slate-400"
                title="Also generate each prompt at the strongest dial under reversed_direction and random_direction_same_norm (seeds 0 and 1): 3 more generations per prompt">
                <input type="checkbox" checked={controls} disabled={!!run}
                  onChange={(e) => setControls(e.target.checked)} aria-label="Control arms" />
                Control arms (+{CONTROL_ARMS} per prompt)
              </label>
            </div>
            <div className="max-w-xs">
              <GpuSelect
                id={`samples-gpu-${circuitId}`}
                label="GPU — recording"
                value={gpu}
                onChange={setGpu}
                allowSplit
                disabled={!!run}
                labelClassName={LABEL}
                selectClassName={INPUT}
              />
            </div>
          </div>
          <div>
            <label htmlFor={`samples-prompts-${circuitId}`} className={LABEL}>Prompts (one per line, at most {MAX_PROMPTS})</label>
            <textarea id={`samples-prompts-${circuitId}`} className={`${INPUT} w-full`} rows={3}
              value={prompts} disabled={!!run} onChange={(e) => setPrompts(e.target.value)} />
          </div>
          <button
            onClick={record}
            disabled={busy || !!run}
            className="flex items-center gap-1.5 rounded-control bg-slate-100 dark:bg-slate-700 hover:bg-slate-200 dark:hover:bg-slate-600 px-2.5 py-1 text-[11px] text-slate-900 dark:text-slate-100 disabled:opacity-50"
          >
            <MessageSquareText className="w-3 h-3" />
            {busy ? 'Starting…' : 'Record steering samples'}
          </button>

          {manifests.length === 0 ? (
            <p className="text-[11px] text-slate-500">No recordings for this circuit yet.</p>
          ) : (
            <div className="space-y-1">
              {manifests.map((m) => {
                const transcripts = (m.payload.transcripts ?? []) as Transcript[];
                const recordedDials = (m.payload.dials ?? []) as number[];
                return (
                  <details key={m.id} className="rounded-control border border-slate-200 dark:border-slate-700 px-2 py-1">
                    <summary className="text-[11px] text-slate-600 dark:text-slate-400 cursor-pointer">
                      {m.created_at || m.id} · dials {recordedDials.join(', ')} · {transcripts.length} prompt
                      {transcripts.length !== 1 ? 's' : ''}
                    </summary>
                    <div className="space-y-2 mt-1">
                      {transcripts.map((t) => (
                        <div key={t.prompt_index} className="text-[11px] space-y-0.5">
                          <p className="font-medium text-slate-700 dark:text-slate-300">{t.prompt}</p>
                          <p className="whitespace-pre-wrap text-slate-600 dark:text-slate-400">
                            <span className="text-slate-500">unsteered: </span>{t.unsteered_output}
                          </p>
                          {t.samples.map((s) => (
                            <p key={s.dial} className="whitespace-pre-wrap text-slate-600 dark:text-slate-400">
                              <span className="text-slate-500">dial {s.dial}: </span>{s.steered_output}
                            </p>
                          ))}
                        </div>
                      ))}
                    </div>
                  </details>
                );
              })}
            </div>
          )}

          {notice && <p className="text-[11px] text-slate-500">{notice}</p>}
        </div>
      )}
      {error && <p className="text-[11px] text-red-300">{error}</p>}
    </div>
  );
}

export default SteeringSamplesCard;
