/**
 * J-Lens — position x layer readout viewer (Feature 023).
 *
 * Ported from the interaction specification at `0xcc/brds/JSpacePanel.jsx`
 * (BR-010). Four things changed in the port and each was a correctness issue,
 * not a style one:
 *
 *   1. The mock's `LAYERS` constant (21 layers at 0,5,...,100) is GONE. The
 *      axis is `meta.layers_by_type[type]`; real models here have 16 or 26.
 *   2. The mock's `BAND = { workspaceStart: 40, motorStart: 90 }` is GONE and
 *      has no replacement. Those are the source paper's Sonnet-4.5 boundaries;
 *      BR-002 forbids porting them and requires that porting be impossible by
 *      construction, so bands render only from a BandReport.
 *   3. The mock's `TOP_N = 8` is GONE. The colour ramp and the chart domain use
 *      `meta.top_n`, because the server decides how deep the readout goes.
 *   4. `FIXTURES` / `buildFixture` / `scoreAt` / `NOISE` are GONE. Everything
 *      here comes from a live readout; a synthetic one is indistinguishable
 *      from a real one once rendered.
 */

import { useCallback, useEffect, useMemo, useState } from 'react';
import { Check, ChevronRight, Eraser, Layers, Link2, Pin, PinOff } from 'lucide-react';
import { AcquireLensCard } from '../jlens/AcquireLensCard';
import { ArtifactsStrip } from '../jlens/ArtifactsStrip';
import { ByLayerRail } from '../jlens/ByLayerRail';
import { EvidenceRungCard } from '../jlens/EvidenceRungCard';
import { FitLensCard } from '../jlens/FitLensCard';
import { InterventionCard } from '../jlens/InterventionCard';
import { WatchlistCard } from '../jlens/WatchlistCard';
import { SwapDemoCard } from '../jlens/SwapDemoCard';
import { AnnotationSweepCard } from '../jlens/AnnotationSweepCard';
import { LensCompareCard } from '../jlens/LensCompareCard';
import { LensDocumentCard } from '../jlens/LensDocumentCard';
import { AttentionReadoutCard } from '../jlens/AttentionReadoutCard';
import { PhaseZeroCard } from '../jlens/PhaseZeroCard';
import { ReplicationCard } from '../jlens/ReplicationCard';
import { PassAtKCard } from '../jlens/PassAtKCard';
import { HandoffExportCard } from '../jlens/HandoffExportCard';
import { ConsumerChecksCard } from '../jlens/ConsumerChecksCard';
import { FitMeasurements } from '../jlens/FitMeasurements';
import { CorpusBandCard } from '../jlens/CorpusBandCard';
import { SteeringComparisonView } from '../jlens/SteeringComparisonView';
import { GateBanner } from '../jlens/GateBanner';
import { GatedCard } from '../jlens/GatedCard';
import { GateContext, blocks, gateState, type GateView } from '../jlens/gateState';
import { GATE_STATE_LABEL } from '../jlens/overrideLabels';
import { OverrideDialog } from '../jlens/OverrideDialog';
import type { JLensGateBlock, JLensPathClass } from '../../types/jlens';
import { ProbeCard } from '../jlens/ProbeCard';
import { LensModeTabs } from '../jlens/LensModeTabs';
import { ProvenanceStrip } from '../jlens/ProvenanceStrip';
import { ReadoutGrid } from '../jlens/ReadoutGrid';
import { getTaskStatus } from '../../api/models';
import { jlensApi } from '../../api/jlens';
import { LayerRangePicker } from '../jlens/LayerRangePicker';
import { SwapComposer } from '../jlens/SwapComposer';
import { RankedReadouts } from '../jlens/RankedReadouts';
import { RunningWork } from '../jlens/RunningWork';
import { TrajectoryChart } from '../jlens/TrajectoryChart';
import { PIN_COLORS, displayToken } from '../jlens/utils';
import {
  MAX_PROMPT_CHARS,
  artifactSlugFor,
  activeLensSlug,
  axisFor,
  readTypeFor,
  decodePermalink,
  encodePermalink,
  sliceFor,
  tokenAtPosition,
  useJLensStore,
} from '../../stores/jlensStore';
import { useModelsStore } from '../../stores/modelsStore';
import { GpuSelect } from '../common/GpuSelect';


/** "3/24 = 12.5%" or "—" when the arm reported nothing. Absent is not zero. */
function fmtRate(arm?: { hits?: number; n?: number; rate?: number }): string {
  if (!arm || typeof arm.hits !== 'number' || typeof arm.n !== 'number') return '—';
  return `${arm.hits}/${arm.n}`;
}

export function JLensPanel() {
  const {
    modelId,
    prompt,
    meta,
    tokens,
    bandReport,
    provenance,
    lensMode,
    selPos,
    selLayerIdx,
    pinned,
    hover,
    isLoading,
    error,
    artifacts,
    modelRepoId,
    readoutPrompt,
    layerRange,
    setLayerRange,
    fullSpan,
    restored,
    setModelId,
    setPrompt,
    setLensMode,
    setSelPos,
    setSelLayerIdx,
    setHover,
    togglePin,
    fetchReadout,
    clearConfig,
    gpu,
    setGpu,
    unloadAfterReadout,
    setUnloadAfterReadout,
  } = useJLensStore();

  // Selector-scoped: the models store ticks on every download-progress frame,
  // and subscribing to the whole store re-rendered the entire readout grid on
  // each tick even though only the dropdown depends on it.
  const models = useModelsStore((s) => s.models);
  const [promptDraft, setPromptDraft] = useState(prompt);
  const [fitPrefill, setFitPrefill] = useState<number[] | null>(null);
  const [copied, setCopied] = useState(false);

  // MOUNT ONCE, and deliberately not keyed on the action identities. Zustand
  // actions are stable in production, so `[fetchModels, fetchArtifacts]` looks
  // equivalent — but it makes a one-shot fetch depend on a reference staying
  // stable, and the moment one does not, the effect re-runs, sets state,
  // re-renders and re-runs. Reading the actions off the store here removes the
  // dependency instead of assuming it holds.
  useEffect(() => {
    useModelsStore.getState().fetchModels();
    void useJLensStore.getState().fetchArtifacts();
  }, []);

  // A permalink WINS over the persisted setup, and only on arrival. Someone
  // following a link is asking for that link's readout, not for whatever they
  // were last looking at — and re-applying it on every render would make the
  // form unusable, since every edit would be reverted.
  useEffect(() => {
    const link = decodePermalink(window.location.hash);
    if (!link) return;
    const store = useJLensStore.getState();
    if (link.prompt) {
      store.setPrompt(link.prompt);
      setPromptDraft(link.prompt);
    }
    store.setLensMode(link.mode);
    store.clearPins();
    for (const pin of link.pins) store.togglePin(pin);
    if (link.repo) {
      // The model is resolved by REPO ID: `m_xxxxxxxx` is local to one
      // installation, so a link built from it means nothing anywhere else.
      const match = useModelsStore
        .getState()
        .models.find((m) => m.repo_id === link.repo);
      if (match) store.setModelId(match.id, link.repo);
    }
  }, [models]);

  const readyModels = useMemo(
    () => models.filter((m) => m.status === 'ready'),
    [models]
  );

  // Real dimensions or nothing. The envelope check derives its bound from
  // these; a guessed value passes on one model while missing a real
  // materialisation on another, which is why the API requires them.
  const artifactDims = useMemo(() => {
    const chosen = readyModels.find((m) => m.id === modelId);
    const cfg = chosen?.architecture_config;
    if (!cfg?.hidden_size || !cfg?.num_hidden_layers || !cfg?.vocab_size) {
      return null;
    }
    return {
      d_model: cfg.hidden_size,
      n_layers: cfg.num_hidden_layers,
      n_vocab: cfg.vocab_size,
    };
  }, [readyModels, modelId]);

  const readType = readTypeFor(lensMode);
  const axis = useMemo(() => axisFor(meta, readType), [meta, readType]);
  const topN = meta?.top_n ?? 0;

  // By POSITION, not by array index: the wire format allows a readout over a
  // subset of positions, where the two differ.
  const selToken = tokenAtPosition(tokens, selPos);
  const selSlice = sliceFor(selToken, readType);
  const overLimit = promptDraft.length > MAX_PROMPT_CHARS;

  // The readout detail follows the pointer when there is one and the SELECTION
  // otherwise, so the top-k list — and therefore pinning — stays reachable
  // without a mouse.
  const detail = useMemo(() => {
    const source = hover ?? { pos: selPos, layerIdx: selLayerIdx };
    const token = tokenAtPosition(tokens, source.pos);
    const row = sliceFor(token, readType)?.top_tokens[source.layerIdx];
    if (!token || !row) return null;
    return { ...source, tokens: row };
  }, [hover, selPos, selLayerIdx, tokens, readType]);

  const submit = () => {
    setPrompt(promptDraft);
    // setPrompt lands before fetchReadout reads it: zustand's set is synchronous.
    void fetchReadout();
  };

  // ENH-016 B5: the lens the panel reads through: the picked lens of this model, else its default lens.
  const selectedLensId = useJLensStore((s) => s.selectedLensId);
  const activeSlug = activeLensSlug({ modelRepoId, selectedLensId, artifacts });
  const hasArtifact = artifacts.some(
    (a) => a.slug === activeSlug,
  );
  const [hideNonWords, setHideNonWords] = useState(true);
  // ENH-014 PW3c: the attention mode (A 88) and the artifact the new cards name.
  const [attentionOpen, setAttentionOpen] = useState(false);
  const mySlug =
    artifacts.find((a) => a.slug === activeSlug)?.slug ?? null;
  // The lenses of the selected model: its default (`<model-slug>`) and its variants (`<model-slug>@<variant>`).
  const lensBase = activeSlug?.split('@')[0];
  const modelLensIds = lensBase
    ? artifacts.map((a) => a.slug).filter((slug) => slug === lensBase || slug.startsWith(`${lensBase}@`))
    : [];
  const [interventionNote, setInterventionNote] = useState<string | null>(null);
  const [interventionBusy, setInterventionBusy] = useState(false);
  /**
   * The row whose swap is being composed, or null.
   *
   * A swap used to fire on the click and take its partner from PIN ORDER. The
   * partner is half the experiment and the token whose rank is scored, so it is
   * now typed against the row that was picked rather than configured elsewhere
   * and hoped for.
   */
  const [swapFor, setSwapFor] = useState<
    { token: string; layers: number[]; type: string } | null
  >(null);
  // CLEARED WITH THE MODEL. `setModelId` deliberately drops `pinned`, `meta`
  // and `tokens` because a token belongs to ONE model's vocabulary — and
  // `swapFor` holds exactly such a token plus that model's layer numbers. It
  // survived the switch, so after changing model and re-reading, the composer
  // reappeared pre-filled with the previous model's token and layers.
  // ...AND ON A RE-READ. A new readout replaces the prompt the grid describes,
  // and the composer holds a token and layers from the OLD one. Left open, it
  // would submit the previous readout's coordinates against the new
  // `readoutPrompt` — scoring a forward pass nobody is looking at, which is the
  // same class of mistake as intervening on the draft instead of the read.
  useEffect(() => {
    setSwapFor(null);
  }, [modelId, readoutPrompt]);

  /**
   * Launch an intervention from the token the reader is looking at.
   *
   * EVERYTHING COMES FROM WHAT IS ON SCREEN. The standalone card sent an EMPTY
   * prompt and the ENTIRE layer axis, so its result described an intervention
   * on a prompt nobody chose, at every layer at once — while the token, the
   * layers and the prompt were all sitting in front of the user.
   */
  /**
   * Poll a queued intervention to a terminal state and report what it found.
   *
   * The FINDING is the separation from the matched control, never the
   * intervened rate — so that is what is surfaced, with the caveat when the
   * intervals overlap.
   */
  const pollIntervention = async (taskId: string, label: string) => {
    for (let i = 0; i < 120; i += 1) {
      await new Promise((r) => setTimeout(r, 4000));
      let status;
      try {
        status = await getTaskStatus(taskId);
      } catch {
        continue; // a failed poll is not a failed run
      }
      if (status.state === 'FAILURE' || status.state === 'ORPHANED') {
        setInterventionNote(
          `${label} failed: ${status.error ?? 'no reason reported'}`,
        );
        return;
      }
      if (status.state === 'SUCCESS') {
        const r = status.result ?? {};
        const sep = r.separated_from_control;
        setInterventionNote(
          `${label} done over ${r.n_trials ?? '?'} trial(s): intervened ` +
            `${fmtRate(r.intervened_top1)} vs control ${fmtRate(r.control_top1)}` +
            ` (baseline ${fmtRate(r.baseline_top1)}). ` +
            // THREE STATES, NOT TWO. `separation_attainable` is false when no
            // outcome at this trial count could have separated the intervals
            // — below four trials a perfect intervened arm against a perfect
            // null control still overlaps. Rendering that as "no effect was
            // demonstrated" reported a fact about the sample size as a finding
            // about the direction, and since both UI paths send ONE prompt it
            // was the only verdict either could ever produce.
            (r.separation_attainable === false
              ? `Only ${r.n_trials ?? 1} trial — separation is not attainable ` +
                `below ${r.min_trials_for_separation ?? 4}. This says nothing ` +
                'about the direction yet; open Intervene… and add trial ' +
                'prompts, one per line.'
              : sep
                ? 'The intervals are disjoint.'
                : 'The intervals OVERLAP — no effect was demonstrated here, ' +
                  'which is not the same as none existing.'),
        );
        return;
      }
    }
    setInterventionNote(`${label} is still running; check Active Operations.`);
  };

  /**
   * Who a swap would exchange `token` with.
   *
   * ONE DEFINITION, used by both the request and the button that offers it.
   * When the two disagreed the tooltip described one experiment and the run
   * performed another.
   */
  const swapPartnerFor = (token: string) => pinned.find((t) => t !== token);

  /**
   * How many of a token's layers to actually hook.
   *
   * A RANKED-LIST CLICK PASSES EVERY LAYER THE TOKEN APPEARED AT. On gemma-2-2b
   * a common token like ' the' is in the top-k at all 26, so one click hooked
   * the whole stack at strength 1 — guaranteed oversteering, and precisely what
   * BR-017 v0.2 warns about for small models ("swaps oversteer easily and
   * require selecting FEWER layers"). `default_swap_layers` derives the budget
   * as a quarter of the stack; it existed with no production caller until now.
   *
   * The layers kept are the DEEPEST in the token's set: shallow hits are mostly
   * the junk bands the non-word filter is there to declutter, and the readout
   * that motivated the click is the one nearer the output.
   */
  const layerBudget = () => {
    const stack = fullSpan
      ? fullSpan[1] - fullSpan[0] + 1
      : new Set(Object.values(meta?.layers_by_type ?? {}).flat()).size;
    return Math.max(1, Math.floor((stack || 1) / 4));
  };

  const interventionLayers = (layers: number[]) => {
    // DISTINCT LAYER NUMBERS ACROSS LENS TYPES. `Object.values(...).flat()`
    // concatenates every type's axis, so with both JACOBIAN and LOGIT present
    // it counted a 26-layer model as 52 and doubled the budget — reachable on
    // any reload from storage written before `fullSpan` was persisted, since
    // there is no migration for it.
    const stack = fullSpan
      ? fullSpan[1] - fullSpan[0] + 1
      : new Set(Object.values(meta?.layers_by_type ?? {}).flat()).size;
    const budget = Math.max(1, Math.floor((stack || layers.length) / 4));
    if (layers.length <= budget) return layers;
    return [...layers].sort((a, b) => a - b).slice(-budget);
  };

  const runIntervention = async (
    primitive: 'additive' | 'coordinate_swap',
    token: string,
    layers: number[],
    /**
     * Which column the token was clicked in.
     *
     * ONLY A JACOBIAN CLICK CREDITS THE JACOBIAN ARTIFACT. The perturbation is
     * the same either way — it happens in activation space, inside the model —
     * so `artifact_id` is provenance, not measurement. Sending it for a
     * logit-lens token filed an `evidence_rung: 2` record under
     * `lens_type: JACOBIAN_LENS` into the artifact's `interventions.json`, the
     * file that travels to HuggingFace and into a serving runtime, describing
     * a finding the Jacobian played no part in.
     */
    lensType?: string,
    /**
     * The partner the reader typed, and layers they chose.
     *
     * When present the layers are USED AS GIVEN: the deepest-quarter trim exists
     * to stop a one-click swap hooking the whole stack, and silently overriding
     * an explicit choice would be a different experiment than the one on screen.
     * The server still records `over_layer_budget`, and the composer says so
     * before the click.
     */
    explicitTarget?: string,
  ) => {
    // ONE AT A TIME. Every click is a GPU job on a single-GPU queue, and there
    // is one status line for all of them: eight clicks down the ranked list
    // queued eight jobs whose notes then overwrote each other, so a failure
    // could be replaced by a later success and the panel would report a
    // completed run that had been refused.
    if (interventionBusy) return;
    setInterventionBusy(true);
    setInterventionNote(null);
    try {
      const targeted = explicitTarget ? layers : interventionLayers(layers);
      const accepted = await jlensApi.intervene({
        model_id: modelId,
        // THE PROMPT THAT WAS READ OUT, not the draft in the box: the readout on
        // screen describes `readoutPrompt`, and intervening on anything else
        // scores a different forward pass than the one being looked at.
        prompt: readoutPrompt || prompt,
        primitive,
        layers: targeted,
        direction_token: token,
        // The same card the readout it acts on was placed by.
        gpu,
        // A swap EXCHANGES two coordinates, so a partner is required and must
        // differ. The first pinned token that is not this one supplies it.
        target_token:
          primitive === 'coordinate_swap'
            ? (explicitTarget ?? swapPartnerFor(token))
            : undefined,
        strength: 1,
        k: 4,
        control_seed: 20260809,
        artifact_id:
          hasArtifact && lensType === 'JACOBIAN_LENS'
            ? activeSlug
            : undefined,
      });
      const label = primitive === 'coordinate_swap' ? 'Swap' : 'Steer';
      setInterventionNote(`${label} queued as ${accepted.task_id.slice(0, 8)}…`);
      // POLLED TO A TERMINAL STATE. Announcing "queued" and stopping there made
      // success and failure indistinguishable: the row appears in Running Work
      // and then vanishes, and a refusal on the GPU looked exactly like a
      // finished run.
      void pollIntervention(accepted.task_id, label).finally(() =>
        setInterventionBusy(false),
      );
    } catch (err) {
      setInterventionNote(
        err instanceof Error ? err.message : 'The intervention was refused.',
      );
      setInterventionBusy(false);
    }
  };

  // 050 FR-050.18 (FTASKS 7.1, 7.2): the selected lens's gate and the uses a standing override covers. Read when the lens
  // changes and after an override; the server still decides every run.
  // Unread is not "no decision": until the first read lands nothing is governed here (the server still decides).
  const [gateBlock, setGateBlock] = useState<JLensGateBlock | null>({ applies: false });
  const [standingUses, setStandingUses] = useState<JLensPathClass[]>([]);
  const [ackUse, setAckUse] = useState<JLensPathClass | null>(null);
  const readGate = useCallback(async () => {
    if (!mySlug) {
      setGateBlock({ applies: false });
      setStandingUses([]);
      return;
    }
    try {
      const [stored, list] = await Promise.all([jlensApi.getGate(mySlug), jlensApi.listOverrides(mySlug)]);
      setGateBlock(stored?.gate ?? null);
      setStandingUses(
        list.overrides
          .filter((o) => !o.revoked_at && o.standing !== false)
          .map((o) => o.path_class as JLensPathClass),
      );
    } catch {
      // Unread is not "no decision": leave the cards to the server's refusal rather than invent a state.
      setGateBlock({ applies: false });
      setStandingUses([]);
    }
  }, [mySlug]);
  useEffect(() => {
    void readGate();
  }, [readGate]);
  const gateView = useMemo<GateView>(
    () => ({
      slug: mySlug ?? '',
      gate: gateBlock,
      standing: standingUses,
      acknowledge: setAckUse,
      refresh: () => void readGate(),
    }),
    [mySlug, gateBlock, standingUses, readGate],
  );

  // A TWO-REGION PANEL. The request block stays put while the readout
  // scrolls under it: the grid is tall, and losing the model selector and
  // the prompt off the top of the page meant scrolling back up to change
  // either. Height is the viewport minus the app header, which is `h-14`
  // and `sticky` — taking 100dvh here would push the request block off the
  // bottom by exactly that much.
  return (
    <GateContext.Provider value={gateView}>
    <div className="flex h-[calc(100dvh-3.5rem)] flex-col px-6 pt-8">
      <header className="mb-4 flex shrink-0 flex-wrap items-center gap-3">
        <div className="flex items-center gap-2">
          <Layers className="h-5 w-5 text-emerald-500 dark:text-emerald-400" />
          <h1 className="text-lg font-semibold tracking-tight text-slate-900 dark:text-slate-100">
            J-Lens Readout
          </h1>
        </div>
        {meta && (
          <span className="rounded-full border border-slate-300 bg-slate-100 px-2 py-0.5 font-mono text-xs text-slate-700 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-300">
            {meta.model}
          </span>
        )}
        {/* A RESTORED GRID THAT NO LONGER MATCHES THE PROMPT BOX.
            Keeping the readout across a refresh is worth a model load and a
            minute of GPU; the cost is that editing the prompt afterwards
            leaves a grid that looks current and is not. Say which prompt it
            describes rather than clearing it or letting it pass as fresh. */}
        {meta && readoutPrompt && readoutPrompt !== promptDraft && (
          <span
            className="rounded-full border border-amber-400 px-2 py-0.5 text-[11px] text-amber-700 dark:border-amber-600 dark:text-amber-400"
            title={readoutPrompt}
          >
            showing the readout for “{readoutPrompt.slice(0, 40)}
            {readoutPrompt.length > 40 ? '…' : ''}” — read out again to update
          </span>
        )}
        {meta && restored && readoutPrompt === promptDraft && (
          <span className="text-[11px] text-slate-500 dark:text-slate-500">
            restored from your last session
          </span>
        )}
        <div className="ml-auto">
          <LensModeTabs
            meta={meta}
            mode={lensMode}
            onChange={setLensMode}
            // The readout on screen lacks the lens this model now has: read the
            // SAME prompt again with it (the one on screen, not an edited draft).
            onReread={(mode) => {
              if (readoutPrompt) setPrompt(readoutPrompt);
              void fetchReadout(mode);
            }}
            // Derived from the SAME registry the readout resolves against, so
            // the tab's reason cannot claim an artifact the readout will not
            // find (or deny one it will).
            hasArtifact={artifacts.some(
              (a) => a.slug === activeSlug
            )}
            attention={{
              open: attentionOpen,
              enabled: Boolean(modelId),
              onToggle: () => setAttentionOpen((v) => !v),
            }}
          />
        </div>
      </header>

      {/* Above the scroller: work in flight must stay visible while the user
          reads the grid, and it is the answer to "why is the GPU busy". */}
      <RunningWork modelId={modelId} />

      {/* ------------------------------------------------------------ request */}
      <section className="mb-4 shrink-0 rounded-card border border-slate-200 bg-white p-3 dark:border-slate-700 dark:bg-slate-800">
        <div className="flex flex-wrap items-end gap-2">
          <label className="flex flex-col gap-1">
            <span className="text-xs font-medium text-slate-600 dark:text-slate-400">
              Model
            </span>
            <select
              value={modelId}
              onChange={(e) => {
                // The repo id travels with the selection: the artifact slug is
                // derived from it, and that derivation is how a lens fitted for
                // a base model is kept off its instruction-tuned variant.
                const chosen = readyModels.find((m) => m.id === e.target.value);
                setModelId(e.target.value, chosen?.repo_id ?? '');
              }}
              className="rounded-control border border-slate-300 bg-white px-2 py-1.5 text-sm text-slate-900 dark:border-slate-600 dark:bg-slate-900 dark:text-slate-100"
            >
              <option value="">Select a model…</option>
              {readyModels.map((m) => (
                <option key={m.id} value={m.id}>
                  {m.name}
                </option>
              ))}
            </select>
          </label>
          <GpuSelect
            id="jlens-readout-gpu"
            label="GPU"
            value={gpu}
            onChange={setGpu}
            disabled={isLoading}
            allowSplit
            className="flex flex-col gap-1"
            labelClassName="text-xs font-medium text-slate-600 dark:text-slate-400"
            selectClassName="rounded-control border border-slate-300 bg-white px-2 py-1.5 text-sm text-slate-900 disabled:opacity-50 dark:border-slate-600 dark:bg-slate-900 dark:text-slate-100"
          />
          <label
            htmlFor="jlens-unload-after-readout"
            className="flex items-center gap-2 self-end pb-2 text-xs font-medium text-slate-600 dark:text-slate-400"
            title="Loaded is faster for the next readout of this model; unloading frees the GPU for miServer or another job. A failed readout always frees it."
          >
            <input
              id="jlens-unload-after-readout"
              type="checkbox"
              checked={unloadAfterReadout}
              onChange={(e) => setUnloadAfterReadout(e.target.checked)}
              disabled={isLoading}
              className="h-4 w-4 rounded-control border-slate-300 dark:border-slate-600"
            />
            Unload model after each readout
          </label>
          <label className="flex min-w-[18rem] flex-1 flex-col gap-1">
            <span className="text-xs font-medium text-slate-600 dark:text-slate-400">
              Prompt
            </span>
            <input
              value={promptDraft}
              onChange={(e) => setPromptDraft(e.target.value)}
              onKeyDown={(e) => e.key === 'Enter' && submit()}
              placeholder="The capital of France is"
              maxLength={MAX_PROMPT_CHARS}
              className="rounded-control border border-slate-300 bg-white px-2 py-1.5 text-sm text-slate-900 dark:border-slate-600 dark:bg-slate-900 dark:text-slate-100"
            />
          </label>
          <button
            type="button"
            onClick={submit}
            disabled={isLoading || !modelId || !promptDraft.trim() || overLimit}
            className="rounded-control bg-emerald-600 px-3 py-1.5 text-sm font-medium text-white transition-colors hover:bg-emerald-700 disabled:cursor-not-allowed disabled:bg-slate-300 dark:disabled:bg-slate-700"
          >
            {isLoading ? 'Reading…' : 'Read out'}
          </button>
          <button
            type="button"
            onClick={() => {
              clearConfig();
              // The draft is component state, so clearing the store alone
              // leaves the old text sitting in the box — visibly contradicting
              // the "cleared" state and re-submittable with one click.
              setPromptDraft('');
            }}
            disabled={isLoading || (!modelId && !promptDraft && !prompt)}
            title="Forget the saved model, prompt, lens mode and pins"
            className="flex items-center gap-1 rounded-control border border-slate-300 px-2.5 py-1.5 text-sm text-slate-600 transition-colors hover:bg-slate-100 disabled:cursor-not-allowed disabled:opacity-40 dark:border-slate-600 dark:text-slate-400 dark:hover:bg-slate-700"
          >
            <Eraser className="h-3.5 w-3.5" />
            Clear
          </button>
          <button
            type="button"
            onClick={async () => {
              const link =
                window.location.origin +
                window.location.pathname +
                encodePermalink({
                  repo: modelRepoId,
                  prompt: promptDraft,
                  mode: lensMode,
                  pins: pinned,
                });
              try {
                await navigator.clipboard.writeText(link);
                setCopied(true);
                window.setTimeout(() => setCopied(false), 1800);
              } catch {
                // Clipboard access is denied outside a secure context. Say so
                // rather than showing a tick for something that did not happen.
                setCopied(false);
              }
            }}
            disabled={!modelRepoId && !promptDraft}
            title="Copy a link to this model, prompt, lens and pins. Setup only — the readout is recomputed by whoever opens it."
            className="flex items-center gap-1 rounded-control border border-slate-300 px-2.5 py-1.5 text-sm text-slate-600 transition-colors hover:bg-slate-100 disabled:cursor-not-allowed disabled:opacity-40 dark:border-slate-600 dark:text-slate-400 dark:hover:bg-slate-700"
          >
            {copied ? (
              <Check className="h-3.5 w-3.5 text-emerald-500" />
            ) : (
              <Link2 className="h-3.5 w-3.5" />
            )}
            {copied ? 'Copied' : 'Link'}
          </button>
        </div>
        {promptDraft.length > MAX_PROMPT_CHARS * 0.9 && (
          <p className="mt-2 text-xs text-slate-500 dark:text-slate-500">
            {promptDraft.length} / {MAX_PROMPT_CHARS} characters. Readout cost
            grows with position count, so longer prompts are refused rather than
            truncated.
          </p>
        )}
        {error && (
          <p className="mt-2 text-xs text-red-600 dark:text-red-400" role="alert">
            {error}
          </p>
        )}
      </section>

      {/* Everything below scrolls as ONE region, so the artifact strip, the
          cards and the grid move together rather than the grid scrolling
          inside a box inside a scrolling page. `min-h-0` is load-bearing: a
          flex child defaults to min-height:auto and would refuse to shrink,
          which makes the container grow instead of scrolling.
          `relative` is load-bearing too: an absolutely positioned child with no
          positioned ancestor (every ManualLink's sr-only "(opens in a new tab)")
          escaped this box, grew the DOCUMENT past the viewport, and scrolling it
          showed a white band below the dark app surface (2026-12-15). */}
      <div data-testid="jlens-scroll" className="relative min-h-0 flex-1 overflow-y-auto pb-8">
      {attentionOpen && modelId && (
        <div className="mb-4">
          <AttentionReadoutCard
            modelId={modelId}
            nLayers={artifactDims?.n_layers ?? null}
          />
        </div>
      )}
      <div className="mb-4">
        <ArtifactsStrip
          artifacts={artifacts}
          expectedSlug={artifactSlugFor(modelRepoId)}
          selectedSlug={activeSlug}
          onSelectLens={(lensId) => useJLensStore.getState().setSelectedLensId(lensId)}
          modelId={modelId}
          onChanged={() => void useJLensStore.getState().fetchArtifacts()}
          // NULL when the model's real dimensions are unknown, which disables
          // the Validate button. The envelope bound is derived from these, so
          // sending placeholders would produce a bound derived from nothing —
          // a check that reports a verdict it never computed.
          dims={artifactDims}
          // THE UNION, not the complement. Fitting only the missing layers
          // would produce an artifact holding only those — the server refuses
          // it now, and offering it here would be offering a coverage loss.
          onFitMissing={(missing) =>
            setFitPrefill(
              Array.from(
                new Set([
                  ...(artifacts.find(
                    (a) => a.slug === activeSlug
                  )?.layers ?? []),
                  ...missing,
                ])
              ).sort((a, b) => a - b)
            )
          }
        />
      </div>

      {/* MOUNTED BESIDE THE FITTER, because they are two routes to the same
          thing and the cheaper one should not be hidden. A published lens costs
          a download; fitting costs a GPU hour. */}
      <div className="mb-4">
        <AcquireLensCard
          modelId={modelId}
          modelRepoId={modelRepoId}
          // A lens is unusable without its weights — validating one MEANS
          // reading out through it — so the prerequisite is shown before the
          // fetch rather than discovered after it.
          // MATCHES WHAT THE SERVER CHECKS, as closely as the row allows. The
          // endpoint refuses via `locate_weights`: a `file_path` that is set
          // AND present on disk. `status === ready` alone reports a model whose
          // files were pruned as available, so the card would imply a fetch
          // that the endpoint then 409s.
          weightsPresent={Boolean(
            (() => {
              const m = models.find((x) => x.id === modelId);
              return m?.status === 'ready' && Boolean(m?.file_path);
            })(),
          )}
          hasArtifact={artifacts.some(
            (a) => a.slug === activeSlug,
          )}
          lensId={activeSlug}
          // NOT `interventionNote`. That line is owned by `runIntervention`,
          // which blanks it on every click — and it holds the ONLY copy of a
          // completed rung-2 verdict ("intervened 6/6 vs control 0/6 … the
          // intervals are disjoint"). Writing an acquire acknowledgement over it
          // destroyed the product's headline result, and clicking Steer
          // afterwards erased the acquire's only acknowledgement in return. The
          // card shows its own note; nothing needs to be echoed here.
          onQueued={undefined}
        />
      </div>

      <div className="mb-4">
        <FitLensCard
          modelId={modelId}
          prefillLayers={fitPrefill}
          // Re-list the registry rather than optimistically inserting a row:
          // the filesystem IS the registry (PADR IDL-46), and a row this client
          // invented would be a second registry that can disagree with the one
          // the readout path actually reads.
          onFitted={() => void useJLensStore.getState().fetchArtifacts()}
        />
      </div>

      <GateBanner slug={mySlug ?? ''} gate={gateBlock} standing={standingUses} />
      <div className="mb-4 grid grid-cols-1 gap-4 lg:grid-cols-2">
        <GatedCard use="intervention" active={readType === 'JACOBIAN_LENS'}>
        <InterventionCard
              prompt={readoutPrompt || prompt}
          modelId={modelId}
          // Pinned tokens ARE the available directions: the server resolves a
          // token's unembedding row, which is what makes this reachable at all.
          pinned={pinned}
          layers={axis}
          // ONLY A JACOBIAN READ CREDITS THE JACOBIAN ARTIFACT — the same rule
          // `runIntervention` has applied since the ranked-list path existed,
          // and this card never did. In LOGIT_LENS mode `axis` is the whole
          // stack and the artifact may be a partial fit (gemma-4-12b-it is
          // L42-45 of 48), so this was filing `evidence_rung: 2` records under
          // `lens_type: JACOBIAN_LENS` for findings the Jacobian played no part
          // in, at layers it was never fitted at.
          //
          // The worker's coverage refusal turned that silent mis-filing into a
          // visible failure on every run. Gating here fixes the cause rather
          // than the symptom.
          artifactId={
            readType === 'JACOBIAN_LENS'
              ? (artifacts.find((a) => a.slug === activeSlug)
                  ?.slug ?? null)
              : null
          }
        />
        </GatedCard>
        <GatedCard use="watchlist">
        <WatchlistCard
          artifactId={
            artifacts.find((a) => a.slug === activeSlug)?.slug ??
            null
          }
        />
        </GatedCard>
        {/* 054: the card reads the gate itself (its Run disables while the gate blocks interventions); the server
            refuses a blocked run too. Not a second GatedCard: one intervention notice per panel. */}
        <SwapDemoCard modelId={modelId} artifactId={mySlug ?? null} />
      </div>

      {/* Part C gap 5: compare two lenses of this model (`compare_jlens_lenses`); gap 4: a lens's document. */}
      <div className="mb-4 grid grid-cols-1 gap-4 lg:grid-cols-2">
        <LensCompareCard modelId={modelId} lensIds={modelLensIds} />
        <LensDocumentCard lensIds={modelLensIds} />
      </div>

      {/* ENH-014 PW3c: the probe (A 95), Phase 0 (A 89, A 93) and the annotation
          sweep (A 84). */}
      <div className="mb-4 grid grid-cols-1 gap-4 lg:grid-cols-2">
        <ProbeCard
          modelId={modelId}
          prompt={readoutPrompt || prompt}
          pinned={pinned}
          artifactId={mySlug}
        />
        <PhaseZeroCard modelId={modelId} artifactSlug={mySlug ?? ''} />
        <PassAtKCard modelId={modelId} slug={mySlug ?? ''} />
        <ConsumerChecksCard slug={mySlug ?? ''} />
        <ReplicationCard modelId={modelId} slug={mySlug ?? ''} />
        <FitMeasurements modelId={modelId} />
        {/* ENH-016 055: the fit-corpus character band (FR-1). */}
        <CorpusBandCard modelId={modelId} repoId={modelRepoId ?? ''} models={readyModels.map((m) => ({ id: m.id, name: m.name }))} />
      </div>
      {/* ENH-016 055: J-lens against SAE steering on one model (FR-4). Always gated: its J-lens arm uses the Jacobian
          lens whatever lens the grid shows, so no `active` from the lens mode. */}
      <div className="mb-4" data-testid="jlens-steering-comparison-slot">
        <GatedCard use="intervention">
          <SteeringComparisonView modelId={modelId} lensId={mySlug ?? ''} />
        </GatedCard>
      </div>
      <div className="mb-4">
        <GatedCard use="annotation">
          <AnnotationSweepCard modelId={modelId} lensId={mySlug ?? ''} />
        </GatedCard>
      </div>
      {/* ENH-016 051-B: the handoff to miServer (export_miserver is a gated use). */}
      <div className="mb-4">
        <GatedCard use="export_miserver">
          <HandoffExportCard modelId={modelId} slug={mySlug ?? ''} />
        </GatedCard>
      </div>

      {!meta ? (
        <section className="rounded-card border border-slate-200 bg-white p-6 text-center dark:border-slate-700 dark:bg-slate-800">
          <p className="text-sm text-slate-600 dark:text-slate-400">
            Enter a prompt to read out what the model is poised to say at every
            layer and position.
          </p>
          <p className="mt-1 text-xs text-slate-500 dark:text-slate-500">
            The logit lens needs no fitted artifact and works on any model.
          </p>
        </section>
      ) : (
        <>
        {(() => {
          // THE SPAN THE MODEL OFFERS, across every lens the readout carries —
          // not one axis, because a partial Jacobian artifact covers fewer
          // layers than the logit lens beside it and either alone would bound
          // the picker wrongly.
          // FROM THE FULL SPAN, not the response. A narrowed re-read returns
          // only the layers it asked for, so bounding the picker by `meta`
          // ratchets it down: after reading L10-L15 the model appears to offer
          // only those and the clamp refuses anything wider, leaving no way to
          // widen from the control that narrowed it.
          const all = fullSpan ?? Object.values(meta.layers_by_type).flat();
          return all.length ? (
            <div className="mb-3">
              <LayerRangePicker
                min={Math.min(...all)}
                max={Math.max(...all)}
                value={layerRange}
                onChange={setLayerRange}
                // submit() flushes the prompt draft first; calling
                // fetchReadout() directly re-reads the STORE's prompt, so
                // editing the box and hitting Re-read silently re-read the old
                // one. Disabled while a readout is in flight — the request
                // sequence guard discards stale responses but does not stop the
                // server doing the work, and each click is a GPU-bound job.
                onApply={submit}
                busy={isLoading}
              />
            </div>
          ) : null;
        })()}
        <RankedReadouts
          tokens={tokens}
          axes={meta.layers_by_type}
          types={meta.types}
          topN={meta.top_n}
          range={layerRange}
          hideNonWords={hideNonWords}
          onToggleNonWords={setHideNonWords}
          onSteer={(t, l, ty) => void runIntervention('additive', t, l, ty)}
          // OPENS THE COMPOSER, does not fire. The partner is typed against
          // the row that was picked; it used to be taken from pin order, so
          // re-pinning in a different order ran a different experiment under
          // an identical-looking click.
          onSwap={(t, l, ty) => {
            setInterventionNote(null);
            setSwapFor({ token: t, layers: l, type: ty });
          }}
          // NO PARTNER IS NAMED UP FRONT ANY MORE. The button no longer promises
          // a specific exchange, because the reader chooses it next.
          swapDisabledFor={() => undefined}
          // 050 FR-050.18 (D-050-7): a Jacobian column's Steer and Swap run on the lens, so its gate governs them as
          // it governs the intervention card; the logit-lens column needs no lens and is never gated.
          interventionBlockedFor={(ty) =>
            ty === 'JACOBIAN_LENS' && blocks(gateView, 'intervention')
              ? `Interventions on this lens are blocked: its gate reads ${GATE_STATE_LABEL[gateState(gateView.gate)] ?? gateState(gateView.gate)}. Use "Acknowledge ungated…" on the intervention card.`
              : undefined
          }
        />
        {swapFor && (
          <SwapComposer
            modelId={modelId}
            from={swapFor.token}
            fromLayers={swapFor.layers}
            // THE CLICKED COLUMN'S OWN AXIS, not the union across lens types.
            // `fullSpan` spans every lens, so on a partial Jacobian fit — 
            // gemma-4-12b-it is fitted at L42-45 of 48 — it would offer the
            // whole stack as though the lens covered it.
            lensLayers={meta.layers_by_type[swapFor.type] ?? []}
            budget={layerBudget()}
            busy={interventionBusy}
            onCancel={() => setSwapFor(null)}
            onSubmit={(target, layers) => {
              setSwapFor(null);
              void runIntervention(
                'coordinate_swap',
                swapFor.token,
                layers,
                swapFor.type,
                target,
              );
            }}
          />
        )}
        {interventionNote && (
          <p
            className="mb-3 text-[11px] text-slate-600 dark:text-slate-300"
            role="status"
            data-testid="jlens-intervention-note"
          >
            {interventionNote}
          </p>
        )}
        <div className="grid grid-cols-1 gap-4 lg:grid-cols-[1fr_320px]">
          <div className="min-w-0 space-y-4">
            {/* prompt strip */}
            <section className="rounded-card border border-slate-200 bg-white p-3 dark:border-slate-700 dark:bg-slate-800">
              <div className="mb-2 flex items-center gap-2 text-xs font-medium text-slate-600 dark:text-slate-400">
                Prompt
                <span className="text-slate-400 dark:text-slate-600">·</span>
                <span className="font-normal text-slate-500 dark:text-slate-500">
                  click a token to inspect its position
                </span>
              </div>
              <div className="flex flex-wrap gap-1">
                {tokens.map((t) => (
                  <button
                    key={t.position}
                    type="button"
                    onClick={() => setSelPos(t.position)}
                    className={`rounded-control border px-1.5 py-1 font-mono text-xs transition ${
                      selPos === t.position
                        ? 'border-emerald-500 bg-emerald-50 text-emerald-800 dark:bg-emerald-900 dark:text-emerald-100'
                        : 'border-slate-200 bg-slate-50 text-slate-700 hover:border-slate-400 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-300 dark:hover:border-slate-500'
                    }`}
                  >
                    {displayToken(t.token)}
                  </button>
                ))}
                {tokens.some((t) => t.is_generated) && (
                  <span className="ml-2 flex items-center gap-1 font-mono text-xs text-slate-500">
                    <ChevronRight className="h-3 w-3" />
                    generated
                  </span>
                )}
              </div>
            </section>

            {/* grid */}
            <section className="rounded-card border border-slate-200 bg-white p-3 dark:border-slate-700 dark:bg-slate-800">
              <ReadoutGrid
                axis={axis}
                tokens={tokens}
                topN={topN}
                mode={lensMode}
                sliceOf={(t) => sliceFor(t, readType)}
                logitSliceOf={(t) => sliceFor(t, 'LOGIT_LENS')}
                // The logit lens's OWN axis. Diff aligns by absolute layer,
                // and the two axes are independent now that a partial artifact
                // reports only the layers it was fitted for.
                logitAxis={axisFor(meta, 'LOGIT_LENS')}
                // Where J is the identity, Diff is empty by construction. The
                // grid says so rather than letting an empty top row read as a
                // measurement.
                degenerateLayers={
                  artifacts.find((a) => a.slug === activeSlug)
                    ?.degenerate_layers ?? []
                }
                pinned={pinned}
                selPos={selPos}
                selLayerIdx={selLayerIdx}
                bandReport={bandReport}
                onSelect={(pos, layerIdx) => {
                  setSelPos(pos);
                  setSelLayerIdx(layerIdx);
                }}
                onHover={setHover}
                // Decompose the selected cell (ENH-014 A 90). The Jacobian artifact
                // only for a Jacobian read, the rule every intervention path follows.
                decompose={{
                  modelId,
                  prompt: readoutPrompt || prompt,
                  artifactId:
                    readType === 'JACOBIAN_LENS' && mySlug ? mySlug : undefined,
                  gpu,
                }}
              />

              {/* Readout detail. Falls back to the SELECTED cell when nothing
                  is hovered, because hover is pointer-only: with a placeholder
                  here instead, pinning — the panel's core interaction — had no
                  keyboard path at all. The prompt strip and the by-layer rail
                  are buttons, so selecting a cell is reachable; this makes the
                  top-k of that cell reachable too. */}
              <div
                data-testid="jlens-hover-detail"
                className="mt-2 min-h-[54px] rounded-control border border-slate-200 bg-slate-50 p-2 dark:border-slate-700 dark:bg-slate-900"
              >
                {detail ? (
                  <>
                    <div className="mb-1 font-mono text-[10px] text-slate-500">
                      L{axis[detail.layerIdx]} · pos {detail.pos}
                      {!hover && <span className="ml-1">(selected)</span>}
                    </div>
                    <div className="flex flex-wrap gap-1">
                      {detail.tokens.map((t, k) => (
                        <button
                          key={k}
                          type="button"
                          onClick={() => togglePin(t)}
                          className={`rounded-control px-1.5 py-0.5 font-mono text-[10px] ${
                            pinned.includes(t)
                              ? 'bg-emerald-100 text-emerald-800 dark:bg-emerald-800 dark:text-emerald-100'
                              : 'bg-slate-200 text-slate-700 hover:bg-slate-300 dark:bg-slate-800 dark:text-slate-300 dark:hover:bg-slate-700'
                          }`}
                        >
                          {displayToken(t)}
                        </button>
                      ))}
                    </div>
                    <p className="mt-1 text-[10px] text-slate-500 dark:text-slate-600">
                      Full top-{topN} readout. Click a token to pin it.
                    </p>
                  </>
                ) : (
                  <p className="text-[11px] text-slate-500 dark:text-slate-600">
                    Hover or select a cell for its full top-{topN} readout.
                  </p>
                )}
              </div>
            </section>

            {pinned.length > 0 && (
              <section className="rounded-card border border-slate-200 bg-white p-3 dark:border-slate-700 dark:bg-slate-800">
                <TrajectoryChart
                  // Overlay the OTHER lens whenever the readout carries both,
                  // so "the Jacobian leads the logit lens" is something you can
                  // see rather than something the docs assert.
                  compareSlice={
                    readType === 'JACOBIAN_LENS'
                      ? sliceFor(selToken, 'LOGIT_LENS')
                      : undefined
                  }
                  compareAxis={
                    readType === 'JACOBIAN_LENS'
                      ? axisFor(meta, 'LOGIT_LENS')
                      : undefined
                  }
                  axis={axis}
                  slice={selSlice}
                  pinned={pinned}
                  topN={topN}
                  selPos={selPos}
                  bandReport={bandReport}
                />
              </section>
            )}
          </div>

          {/* ------------------------------------------------------ right rail */}
          <div className="space-y-4">
            <section className="rounded-card border border-slate-200 bg-white p-3 dark:border-slate-700 dark:bg-slate-800">
              <div className="mb-2 flex items-center gap-1.5 text-xs font-medium text-slate-600 dark:text-slate-400">
                <Pin className="h-3.5 w-3.5" /> Pinned tokens
              </div>
              {pinned.length === 0 ? (
                <p className="text-[11px] text-slate-500 dark:text-slate-600">
                  Nothing pinned. Pin a token to turn the grid into a rank
                  heatmap.
                </p>
              ) : (
                <div className="flex flex-wrap gap-1.5">
                  {pinned.map((p, i) => (
                    <button
                      key={p}
                      type="button"
                      onClick={() => togglePin(p)}
                      className="group flex items-center gap-1 rounded-control border border-slate-300 bg-slate-50 px-2 py-1 font-mono text-[11px] text-slate-800 hover:border-slate-400 dark:border-slate-600 dark:bg-slate-900 dark:text-slate-200 dark:hover:border-slate-500"
                    >
                      <span
                        className="inline-block h-2 w-2 rounded-control"
                        style={{ background: PIN_COLORS[i % PIN_COLORS.length] }}
                      />
                      {p}
                      <PinOff className="h-3 w-3 text-slate-400 group-hover:text-slate-600 dark:text-slate-600 dark:group-hover:text-slate-300" />
                    </button>
                  ))}
                </div>
              )}
            </section>

            <section className="rounded-card border border-slate-200 bg-white p-3 dark:border-slate-700 dark:bg-slate-800">
              <ByLayerRail
                axis={axis}
                slice={selSlice}
                pinned={pinned}
                selLayerIdx={selLayerIdx}
                selPos={selPos}
                positionToken={selToken?.token ?? ''}
                onSelectLayer={setSelLayerIdx}
              />
            </section>

            <section className="rounded-card border border-slate-200 bg-white p-3 dark:border-slate-700 dark:bg-slate-800">
              <EvidenceRungCard />
            </section>
          </div>
        </div>
        </>
      )}

      <ProvenanceStrip provenance={provenance} bandsAvailable={bandReport != null} />
      </div>
    </div>
    {ackUse && mySlug && (
      <OverrideDialog
        slug={mySlug}
        gate={gateBlock}
        initialUse={ackUse}
        onClose={() => setAckUse(null)}
        onDone={() => void readGate()}
      />
    )}
    </GateContext.Provider>
  );
}
