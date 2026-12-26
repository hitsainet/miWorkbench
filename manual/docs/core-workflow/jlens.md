---
sidebar_position: 11
title: "J-Lens"
description: "Read what the model is poised to say at every layer and token position — the readout view, and what it does and does not prove"
---

# J-Lens — Reading What the Model Is Poised to Say

**J-Lens** answers one question by looking rather than by writing code: *at this point in
the prompt, at this depth in the model, what is the model poised to say?*

It sits immediately before **Steering** in the sidebar, under the microscope icon, because reading
comes before intervening. The same icon marks the **Jacobian** lens tab in the panel and **Annotate
in J-space** on a feature.

## What a readout is

At every (token position, layer) pair, J-Lens projects the residual stream through the
model's own final normalisation and unembedding, and reports the top-ranked tokens. That
projection is the **logit lens**, and it needs no fitted artifact — it works on any model
you have loaded, from the moment you load it.

A second lens, the **Jacobian lens**, replaces the identity projection with a fitted
per-layer matrix. It recovers content earlier in the stack than the logit lens does. It
requires an artifact fitted for that specific model, and until one exists the Jacobian and
Diff modes are **visibly disabled with the reason stated**. J-Lens will never show you
logit-lens data under a Jacobian label.

## Using it

1. Pick a model and enter a prompt, then **Read out**. **GPU** picks the card (Auto takes
   the one with the most free memory), and **Unload model after each readout** frees that
   card when the readout ends — leave it off to keep the model loaded, so the next readout
   skips the load.
2. The grid is **layer (rows) × token position (columns)**. The top cell of each column is
   the output end of the stack.
3. **Hover** any cell for its full top-k readout. **Click** a token in that list to **pin**
   it.
4. With tokens pinned, the grid becomes a **rank heatmap** over those tokens — stronger
   colour is a better rank — and a **rank-vs-layer chart** appears for the selected
   position. Lower is stronger, and gaps are layers where the token left the top-k
   entirely.
5. The **by-layer rail** on the right lists the readout at every layer for the selected
   position. Clicking a layer there selects it, so the whole panel is usable without a
   mouse.

Pins are dropped when you change model — they are token strings from a different
vocabulary, and carrying them across would draw empty lines that look like a measured
absence.

## What a readout does *not* prove

This is the part worth reading twice.

A readout is **evidence rung 0**. A concept appearing in one is **not a causal claim**: it
says the direction was present, not that the model used it. To raise the rung, run a
coordinate swap with a matched control — see the [evidence ladder](/concepts/evidence-ladder).

Three further limits are stated in the panel itself, because each is easy to get wrong:

- **Readouts are limited to concepts with single-token names.** A concept the vocabulary
  has no single token for cannot appear, however strongly the model represents it.
- **A readout that resists interpretation is not a null result.** It may be averaging
  noise, a multi-token concept, or genuine content nobody has named yet. Readouts in the
  earliest layers are *expected* to be uninterpretable and are marked **diffuse** rather
  than presented as content.
- **Absence of a signal is not evidence of absence.** Not finding a concept in a readout
  does not mean the underlying computation did not occur.

## Bands

Published work on this technique divides the stack into sensory / workspace / motor bands.
**miWorkbench draws no bands unless a band report has been computed for the model you are
looking at**, and says so when there is none.

This is deliberate and it is a product rule, not an oversight. The boundaries in the
literature were measured on a specific model. Applying them to a different model —
different depth, different architecture — would produce authoritative-looking shading that
means nothing. There is no default band value anywhere in the product for this reason.

A band report carries **two labelled sets of boundaries**: one from every layer analysed, and one from the
paper's 25 evenly spaced points through the stack (depth 0–100). On a model with 25 layers or fewer the two are the
same set and the report says so. Phase 0 shows both, with where the profiling prompts came from and whether they are
disjoint from the lens's fit corpus (record both when you compute the report).

## Provenance

The footer states what produced the readout. For the logit lens it states plainly that **no
artifact is involved** — the readout comes from the model's own unembedding and final norm.
When a Jacobian artifact is in use, the strip carries its identity and the full construction
recipe: target layer, attention-gradient treatment, position scope, aggregation, corpus,
prompt count, sequence length and dtype.

## Fitting a lens

The Jacobian lens needs an artifact fitted for **the exact weights you are reading**. Most
models have no pre-fitted lens, so fitting is the normal path rather than a fallback.

The **J-lens artifact** strip above the readout shows whether one exists for the selected
model, and lets you run the validation suite against it. Fitting itself is a GPU job —
queue it from an agent with `fit_jlens_artifact`, or via `POST /api/v1/jlens/fit`. It
refuses a corpus below **100 prompts**, because an under-fitted lens is indistinguishable
from a good one by inspection.

The fit form's **Target block** is `final` by default (the reference fitter's target; operator
decision 2026-12-13): a blank layer list then fits every layer, and the last layer's map is the
identity by construction. Choose `penultimate` to leave the last block out. The **Stop rule** either
stops once the running mean settles or fits every prompt of the corpus, as the reference recipe does.
Agents pass the same choices as `target_layer` and `stop_rule` to `fit_jlens_artifact`.

### Fitting in layer groups

A model whose full-layer fit needs more memory than one card has (a 32-layer fit of an 8B model
peaks around 33 GB) is fitted as several **layer groups** and merged afterwards.

**Automatically (the default).** When the plan answers *layer groups*, the one fit you start runs every group as
its own GPU task, each pinned to the one-pass batch widths, and the last group to finish merges the parts (only one
group can claim the merge). The fit form lists the plan's groups before you start and each group's progress while
it runs; the fit's own row shows the groups' average. Cancelling the fit cancels every group. If a group fails, its
part or checkpoint is kept and the fit fails naming the group: re-run that group with its part label (it resumes
from its checkpoint), then merge the parts by hand. The merged lens is **staged**, as below. Agents get the parent
task id and each group's task id from `fit_jlens_artifact` (`grouped`, `groups`).

**In steps (by hand)**, for fitting one group at a time:

1. Price it: `jlens_cost_estimate` with `group_layers` (for example 8). The peak is then one
   group's; the time is the sum of the groups'.
2. Fit each group with the same corpus and recipe, its layers, and its own **part label**
   (`fit_jlens_artifact` with `layers` and `part_label`, or the fit form's *Keep as part* field). A
   part is kept beside the model's lens and is never served. A part fit never touches the model's
   staging directory, so a staged fit or merge waiting there is kept. A label already in use is
   refused before the fit is queued (`jlens_part_exists`); pass *replace part* to refit it.
   **Do not deploy miWorkbench between the group fits**: the recorded library versions include the
   miWorkbench build, and the merge refuses parts whose versions differ.
3. Merge: **Merge parts** in the J-lens artifact strip, or `merge_jlens_parts`. It runs on the CPU.
   It refuses parts that differ in weights identity, `d_model`, target layer, frozen Q/K, frozen
   norms, library versions, corpus or convergence threshold, or that overlap in layers, and names
   the field. The merged lens records each part's SHA-256, corpus and write time (`merged_from` in
   its `config.yaml`), has a new SHA-256, and passes the naming, structural and envelope checks.
4. The merged lens is **staged**, not served. Publish it with **Re-validate staged** (it runs the
   acceptance check below), then record its own gate: the parts' gates do not carry over, so it starts at
   `none`.

### The capacity plan, measuring, and cancelling

Before a fit is queued miWorkbench plans it against the cards and host memory it detects **now**. A fit needs two
kinds of memory: the card holds the weights and the backward pass's workspace, and the host holds the fitter's
running sums, which grow with the number of layers. The fit form shows the plan under the estimate (`jlens_cost_estimate`
with `model_id` answers the same `plan`):

- **one pass**: a detected card and the host hold the whole fit;
- **layer groups**: they do not, but groups of the size named do. The fit runs every group and merges them itself
  (or fit each group with a part label and merge by hand);
- **does not fit**: not even one layer does. The fit is refused (`jlens_fit_does_not_fit`) before anything is queued,
  with the figures;
- **unknown**: no card was detected, so the worker's own placement decides.

For a layer-group part, *One-pass layer count* (`chunk_n_inputs`) makes each group run the batch widths of the
one-pass fit, so the merged parts equal a one-pass fit bit for bit. `stop_rule: fixed_count` fits every prompt of the
corpus (or `max_prompts`) instead of stopping at convergence.

**Measure only** (`measure_only`) runs the fit exactly as asked, under the same approval, and publishes nothing. It
records the wall time, seconds per prompt, card peak and host peak beside what the plan quoted. Every fit that
finishes records the same row. Read them in **Fit measurements** on the panel, or with `list_jlens_fit_measurements`.

**Cancel** stops a fit, a pass@k run or a replication run at its next prompt or evaluation item, and frees the card.
A cancelled task stays cancelled: a run that finishes its last item after you cancel does not overwrite it.

### Two verdicts, and they are not the same

Validation reports six checks and two verdicts:

- **Serviceable** — the four checks that bear on local correctness passed, so miWorkbench can
  read out with this artifact.
- **Cleared for handover** — all six passed, including the two that compare against a live
  external consumer. Those two cannot run without that consumer, so a freshly fitted
  artifact is normally *serviceable but not yet cleared*. That is not a fault.

The two consumer checks run against miServer. Mount the lens in miServer first, then use **Consumer checks** on the
panel (or `run_jlens_consumer_checks`). **CROSS_IMPLEMENTATION** reads each case out here and in miServer through the
same lens file and compares the top 5 tokens per layer in both modes; any difference fails it. **ROUND_TRIP** checks
what miServer served. Both results are written into the lens's `validation.json`. When miServer is absent, does not
hold this lens file or has not mounted it, nothing is queued: the answer is *not run*, says why and names the next
step, and both checks stay deferred. Otherwise it is a GPU job that waits for your approval when an agent starts it.

### The acceptance check (pass@k)

The semantic check that decides whether a lens is accepted, when a fit publishes, a staged lens is re-validated or a
lens is downloaded, is **multihop pass@10 against the logit lens**. The six evaluation sets of the reference
implementation (`anthropics/jacobian-lens`) ship with miWorkbench, pinned at one commit
(`docs/schemas/jlens-eval-sets`). For each multihop prompt the lens is read at the token before the answer, at
every fitted layer. An expected hidden concept counts as found when its best rank over those layers is 10 or better.
pass@10 is the share found per prompt, averaged over the prompts. The lens is accepted only when its pass@10 is
**strictly higher** than the plain logit lens's over the same layers. A tie is not accepted. Both numbers are stored
in the lens's `validation.json`.

The old single prompt ("the animal that spins webs", expected *spider*) is still run and recorded, but only as
information. One prompt turned down good lenses: no lens for Llama-3.1-8B-Instruct surfaces *spider*, while both
lenses we measured find the hidden step of the reference's own multihop prompts.

A refit does not replace a published lens with a **lower** multihop pass@10 unless you pass
`allow_quality_regression`. Whether the fit "converged" no longer matters here.

The **pass@k** card (or `start_jlens_pass_at_k`, then `get_jlens_pass_at_k`) measures pass@1, pass@5, pass@10 and the
area under the pass@k curve on all six sets, for the lens and for the logit lens. Each set is read at its own
position: the last newline for poetry, the last prompt token for the others. Like a replication run, it is a GPU job
that waits for your approval when an agent starts it.

An artifact fitted for a different model is **refused**, not adapted. A base model and its
instruction-tuned variant have different weights, and a lens from one applied to the other
produces a fluent, wrong readout — so the check is on identity, not on name similarity.

## The gate

A fitted lens is not trusted for work that acts on its answers until a person has weighed it. That decision is the
lens's **gate** (also called the Phase 0 decision), recorded on the **Phase 0** card:

- **GO**: the claims the method makes replicated on this model, so the lens may be used.
- **GO at larger scale**: the claims did not replicate at this scale and a larger model is indicated; the lens may
  still be used, and every result says so.
- **NO-GO**: the lens may not be used for the governed work below. NO-GO is a complete outcome and is kept exactly like
  GO.

A gate is **bound** to what it was decided on: the lens file's and the band report's SHA-256 (Secure Hash Algorithm,
256-bit) digests, the cited replication report, and the lens's **weights identity**. Recording one is refused when
there is nothing to bind it to: no band report (`jlens_band_report_missing`), a band report without its control seed
(`jlens_band_report_seed_missing`), a lens whose weights identity is not recorded (`jlens_identity_unrecorded`) or
stale (`jlens_stale_lens`), and a GO or GO at larger scale that cites no replication report measured on this lens file
(`jlens_gate_replication_unbound`, `jlens_gate_replication_unknown`). There is deliberately no numeric criterion: you
pick a stored report from the card's picker and write your rationale.

The gate has five **states**: `none` (never recorded), `go`, `go_at_larger_scale`, `no_go`, and `stale` (the lens
file, its band report or the weights changed since the gate was recorded). The banner above the J-Lens panel says which
one applies. Reading a lens (a readout, a probe) is never gated. **Governed** work is: interventions, watchlists,
annotation sweeps, decomposition, and the two exports (to miServer and to the Hugging Face Hub). It is refused
`jlens_ungated` while the gate is `none`, `stale` or `no_go`, or while the identity check is anything but `match`; the
cards for that work are disabled with the reason stated. Every governed result carries the gate it ran under.

An agent records a gate with `record_jlens_gate`, which sends it to `POST /api/v1/jlens/gate-requests`: the first call
waits for your approval in the **Approvals** banner, and the approved re-call records it. `POST /api/v1/jlens/gate` is
the operator's own route and refuses agents (`jlens_gate_record_needs_approval`). Read a gate with `get_jlens_gate` or
`GET /api/v1/jlens/artifacts/{slug}/gate`.

### Recording an acquired lens's weights identity

A lens fitted here records the weights it was fitted on. A lens **acquired** from the Hub (for example
`llama-3.1-8b-instruct@neuronpedia`) records none, so its identity check reads **not checked** and it cannot be gated
or exported. On the artifact strip choose **Record identity**, say why these are its weights (its publisher's model
card, a readout that agrees) and, if the publisher names one, the commit it was fitted on; leave the commit empty to
state the commit of the weights loaded here. The identity is written beside the lens and marked as **stated by the
operator** with your reason; the check then reads **match**, or **stale** naming `revision` when the stated commit is
not the loaded one. An identity a fit measured is never overwritten (`jlens_identity_recorded`). MCP:
`record_jlens_identity` (`POST /api/v1/jlens/identity-records`), which waits for your approval in the **Approvals**
banner.

## Overrides

When the gate blocks a use you still need, ask for an **override** with **Acknowledge ungated…** on the disabled card
(or `request_jlens_override`, `POST /api/v1/jlens/overrides`). An override names one lens file and one use
(`intervention`, `watchlist`, `annotation`, `decomposition`, `export_miserver`, `export_hf`) and needs a reason
(`jlens_override_reason_required` without one). From the app it is granted at once; an agent's request waits for your
approval. Once granted it **stands**: later runs of that use on that lens file need no new approval, and every result
made under it carries the approval id and the reason. An override for one use does not open another.

- An override ends by itself when the lens file changes; the standing list keeps it, marked as such.
- A lens refitted after the request is refused `jlens_override_lens_changed`: request it again, so you decide on the
  lens that will actually run.
- An export needs a checked weights identity. No override covers an unrecorded identity for an export.
- **Revoke** on the standing list (or `revoke_jlens_override`, `POST /api/v1/jlens/overrides/{approval_id}/revoke`)
  stops new runs only; results already made keep their record. Revoked rows stay visible. List them with
  `list_jlens_overrides` or `GET /api/v1/jlens/overrides`.

## Replication

A **replication run** measures the lens on the reference implementation's six evaluation sets (multihop,
multilingual, order of operations, poetry, typo, association), so the gate can cite evidence from this model rather
than from the paper's. Start it from the **Replication** card (or `start_jlens_replication_run`,
`POST /api/v1/jlens/replication-runs`). It is a graphics processing unit (GPU) job, so the card shows the cost first
and an agent's run waits for your approval. The six sets ship with miWorkbench at the reference's pinned commit, so a
run needs only the lens: leave a set's dataset empty (the card's **vendored** choice) to use the shipped copy, and
leave the reference commit empty to use that commit. A set may instead name a dataset downloaded with a recorded
commit. One downloaded without one is refused before the run queues (`jlens_replication_set_unpinned`, naming the
set). A set that is not one of the six, or is named twice, is refused `jlens_replication_set_unknown`.

The report is stored whether its figures are favourable or not, and a set that failed is recorded, not dropped. Read
the reports with `list_jlens_replication_reports` (`GET /api/v1/jlens/artifacts/{slug}/replication-reports`, newest
first) or one with `get_jlens_replication_report` (`GET /api/v1/jlens/reports/replication`). A report from before
reports were bound to a lens file is listed as `legacy-unbound` and cannot be cited by a gate.

## J-Lens data from miDataworks

When miWorkbench is connected to miDataworks (`MIDATAWORKS_API_URL` is set), a fit and a replication run can read a
published miDataworks **version** instead of a pasted corpus or a plain dataset. Without miDataworks nothing on this
page changes: the version choices stay visible but disabled, with the reason ("miDataworks is not connected").

- **Fit from a version.** On the **Fit a lens** card choose **Corpus source → miDataworks version** and pick a
  `fit_corpus` version for this model (`fit_jlens_artifact` with `dataset_version_id`). The card shows what the fit
  will read: rows, character band, `n`, seed, the publish commit and the caveats the publish carries. The version is
  read whole at its publish commit; asking for fewer prompts is recorded as a subsample. Download its `fit` split at
  the publish commit first (`download_dataset`); until then the fit is refused `jlens_version_not_downloaded` with
  that download as its next step. Every other refusal also comes before any download or GPU work: an unpublished
  version, a sensitive one (or one that states no sensitivity), one that is not a fitting corpus, one under the
  100-row floor, a request that narrows the version's corpus, or a downloaded split whose rows differ from the
  manifest.
- **Plain datasets.** A registered dataset with several splits or no `text` column now needs its **split** and
  **column** named; the fit used to take the first of each silently.
- **Fitting rows are recorded.** Every fit, whatever its source, stores `fit-corpus-hashes.json` beside the lens: one
  hash per fitting row after normalisation (Unicode NFKC, case folded, whitespace collapsed), never the text.
- **Replication sets from versions.** On the **Replication** card each set can name a miDataworks
  `replication_eval` version. While miDataworks is connected, a plain dataset for a set is refused
  `jlens_eval_set_needs_version`; the vendored copy always works.

### The overlap check

An evaluation row that was also a fitting row inflates the figure measured on it. **Check overlap** on the
Replication card (`run_jlens_overlap_check`, `POST /api/v1/jlens/overlap-checks`) compares the lens's fitting-row
hashes with each set's rows and stores a report (CPU only, no approval): per set, how many rows overlap and up to ten
row ids. `list_jlens_overlap_checks` lists the stored reports. A replication run makes the same check before it
queues, and refuses `jlens_eval_overlap` on any overlap, or when the lens was fitted before fitting rows were recorded
(`not_checked`). To run anyway, give a reason (**Acknowledge and run**, or `acknowledge_overlap` with
`overlap_reason`); the report records who acknowledged it and why. When the lens was fitted from a miDataworks
version, miDataworks' own overlap counts are recorded beside the report; they never refuse a run here.

## A stale lens

Every lens records the **weights identity** it was fitted on: the repository, revision, data type, quantization and
origin of the weights. The **identity check** compares it with the weights the model loads now and reads `match`,
`stale` (they differ, and the strip names the fields) or `not_checked` (the lens records too little to compare).
A stale lens is refused `jlens_stale_lens` for governed work, and its gate reads `stale` with the reason. The fix is
to fit the lens again on the weights loaded now (`fit_jlens_artifact`); a new fit records the identity it was fitted
on. A lens fitted before identities were recorded is refused `jlens_identity_unrecorded` for a gate record or an
export, for the same reason.

## Swapping a value

A readout is rung 0; a **coordinate swap** is how a J-Lens finding reaches rung 2. In the ranked list for a cell,
pick the token the model is poised to say and use **Swap**: that row supplies the token to swap *from* and seeds the
layers where it reached the top of the readout, and you type the token to swap *to* (any single token, including one
the readout never showed). The swap runs beside a norm-matched random control, and the result is the excess over that
control with Wilson intervals, not the intervened rate alone. **Swap** and **Steer** follow the gate like the other
governed cards. From an agent it is `run_jlens_intervention` with `primitive` `coordinate_swap`; the
[Agent Operator Guide](/advanced/agent-operator-guide) has the full recipe.

The swap follows the published method ('Verbalizable Representations Form a Global Workspace'): with a lens named, each token's
direction is its lens vector `v = J_lᵀu / ‖J_lᵀu‖` at every intervened layer (`u` is the mean unembedding row over the
token's pieces; `direction_basis` `jacobian_pullback`, the default with `artifact_id`, or `unembedding` for `u/‖u‖`,
the default without one). A swap is the **pseudoinverse exchange**: `V = [v_from v_to]`, `c = V⁺h`,
`h' = h + V(σ(c) − c)` with σ exchanging the two coordinates. It is exact for non-orthogonal pairs and leaves every
direction orthogonal to the pair untouched; near-parallel pairs are refused. The recipe records
`swap_formula: "pseudoinverse"`. By default the swap acts at **all** token positions (`positions`: `"all"`, `"prompt"`
for the caller's text without special tokens, `"last"`, or explicit indices); the scored position is always the last.
With `layers` omitted it acts across the lens's **workspace band** from its band report; without a band, name the
layers. The control moves the residual along a seeded random unit direction by exactly the distance the intervention
moved it at each layer and position, so the two arms are norm-matched under every primitive.

Two traps produce a null that says nothing about the direction: swapping at layers that carry none of the concept,
and swapping *from* a token the model does not prefer (a swap exchanges, so it pushes that token down).

## Interventions

An intervention moves the residual stream along a concept's direction at chosen layers and records what the model then
says. Pick the **direction basis**: *unembedding* uses the token's output row; *Jacobian pullback* maps that row back
through the fitted lens and so needs a Jacobian lens. The basis and a digest of the raw direction are part of the
recorded recipe, so runs that differ only in basis are separate evidence. MCP: `run_jlens_intervention`
(`direction_basis`).

**Each prompt's result, and running again on the same prompts.** A run credited to a lens keeps its prompts and one row
per prompt (each arm's rank of the target, 0 = top-1, and its top-1 token, with the top-1 and top-5 hit flags the totals
count) beside the lens, in its unpublished `intervention_prompts/` folder: never in the published `interventions.json`
(which records only a digest of the prompts), never in a log or a live update. On the **Handoff to miServer** card,
**Prompts** beside a record shows them; **Run again on these prompts** starts the same experiment on them, with any
prompts you add appended (512 in all); **Delete kept prompts** removes them (the record and its figures stay). A run made
before prompts were kept answers `jlens_intervention_prompts_unknown`. MCP: `get_jlens_intervention_prompts`,
`run_jlens_intervention(prompts_from_record_key=...)`, `delete_jlens_intervention_prompts` (`acknowledge_permanent`).
**Record** beside a record shows that one record whole (its recipe, every arm's intervals, the per-seed controls and the
gate block), with its key (`ir_…`). MCP: `get_jlens_interventions(slug)` lists the records compactly, one row each by
`record_key` (paged with `offset` and `limit`); `get_jlens_intervention_record(record_key)` reads one whole.

## Swap demonstration

The swap demonstration replaces one concept with its pair (for example one person's name with another's) and checks
the model's answer follows the swap. The recipe records: the swap formula (pseudoinverse), the measured positions, the
band layers and where they came from, alpha, and a **displacement-matched random control** with its seed. Each pair
group runs in both directions and for each basis.

Each rate carries a 95% Wilson interval. A dispatch is *separated* only when the intervened and control intervals do not
overlap. With fewer than four trials separation cannot be reached and the run is refused (`jlens_swap_too_few_trials`).
A demo without a control seed, or on a lens the gate blocks for interventions, cannot run.

**An answer must be one token.** The swap scores the rank of an answer's first piece, so an answer the model's
vocabulary splits (`" Juniper"` in two pieces on some models) is weaker evidence. Saving or running such a demo is
refused (`jlens_swap_multi_token_answer`, naming each answer and its pieces) unless you tick **Accept answers that are
more than one token** (MCP: `acknowledge_multi_token`); the run records the split answers in its method. Each finished
dispatch's figures are kept on the run, so they stay readable after the task queue forgets them.

UI: the Swap demonstration card. MCP: `save_jlens_swap_demo`, `list_jlens_swap_demos`, `run_jlens_swap_demo`.

## Watchlists

Saving a watchlist keeps **version 1**, bound to the digest (`lens_sha256`) of the lens it was made on, never to a model
name. A change makes a new version; versions are append-only. A version reads **stale** when its lens was refitted
(`lens_refitted`) or removed (`lens_missing`), and a stale version cannot be exported until you make a new version on
the current lens. "Validate only" checks a definition without saving it.

MCP: `create_jlens_watchlist`, `list_jlens_watchlists`, `get_jlens_watchlist`, `new_jlens_watchlist_version`.

## Watchlist calibration

Calibration sets each concept's threshold from negative rows at a false-positive-rate target you must state. Rows that
chose the concepts (`concept_selection.row_ids`) and session rows are refused, so the threshold is never fitted on the
rows it is judged on. Scores are aggregated over the window by `mean` or `max`.

**Check 4** reports the rate on each real split. A split absent from the rows reads *not measured* (`split_absent`),
never a number. Warnings, such as a judge that is also the subject model, stay on the calibration record and on the new
version it writes. MCP: `calibrate_jlens_watchlist` (GPU; gated, and it waits for the operator's approval).

## Judge annotation

Judge verdicts from a miDataworks dataset version can be imported onto annotations, keyed by SAE, feature, surface,
lens type and dataset version. Feature names are never overwritten (`labels_written` is always 0); the existing
labeler is shown beside the verdict. Each annotation records the lens it was read through (`lens_slug`,
`lens_sha256`). MCP: `import_jlens_annotation_labels`; the verdicts appear in `list_jlens_disagreements`.

To take a verdict off again, choose **Remove** beside it under **Show verdicts**: that feature's verdict from that dataset
version is removed, and the annotation and the feature's label stay as they were. MCP:
`remove_jlens_annotation_verdicts` (one feature's verdict, or, without `feature_index`, every verdict a dataset version
attached on the SAE).

## Prices and budgets {#prices-and-budgets}

A decomposition and a template-lens build are priced before they start. A decomposition is two pursuits over the
whole vocabulary per cell, and a Jacobian lens first normalises its directions (about the vocabulary times the hidden
size squared per layer), so on a large-vocabulary model a few cells can cost many minutes of processor time. The
price shows beside the start button; it is an order-of-magnitude estimate.

A request priced over its budget is refused (`jlens_over_budget`) before it is queued, and no approval is spent. The
budgets are runtime settings under **Settings → Environment → J-Lens**: **J-Lens decomposition budget (seconds)**
(`jlens_decomposition_budget_seconds`) and **J-Lens template-lens budget (seconds)**
(`jlens_template_lens_budget_seconds`), each 3,600 by default. A model whose hidden size, vocabulary or layer count
cannot be read is refused `jlens_unpriced`. Agents read the price with `jlens_price_check`.

## The fit-corpus character band {#corpus-band}

A fit chooses documents by length in characters, and the same characters are more tokens for one tokenizer than for
another. The **Fit-corpus character band** card measures characters per token for a reference model, whose band is
known (by default the fit's own minimum and maximum characters), and for this model on the same texts, then scales
the band by the ratio. It runs on the processor and needs no approval. Both tokenizers' revisions, the texts' source
and digest, and both ratios are stored. miDataworks reads the latest band for a model from
`GET /jlens/corpus-bands?target_model=<repository id>` when it builds that model's fit corpus. Agents use
`measure_jlens_corpus_band` and `list_jlens_corpus_bands`.

## J-lens against SAE steering {#steering-comparison}

The comparison asks, on one model, whether the lens direction for a token or an SAE feature moves the model more
cheaply. For each concept (a token and an SAE feature), three directions are added at the SAE's layer, at every
position, over one grid of strengths given as multiples of the mean residual norm there:

- the J-lens direction for the token (the lens's pullback of the token's unembedding row);
- the SAE feature's decoder row;
- the token's unembedding row, the logit-lens reference.

Each arm runs beside a random direction of the same size (its control). The effect is how often the token comes out
top-1 and top-5, with 95% Wilson intervals; the cost is the rise in cross-entropy on a set of neutral texts. The
first strength at which an arm's interval clears its control's is how hard it must push to reach the concept. When an
arm cannot run (no lens, or the feature is outside the SAE), the record says which and states no comparison.

The run holds the model on a graphics card and waits for your approval when an agent starts it; the lens's gate
applies as for an intervention. Concepts can be proposed from the SAE's stored annotations of its decoder surface
through the lens (run an annotation sweep first). Agents use `run_jlens_steering_comparison`,
`get_jlens_steering_comparison`, `list_jlens_steering_comparisons` and `propose_jlens_steering_concepts`.

## Serving a lens in miServer

miServer serves a lens fitted here. With miServer configured, an agent reaches it through the `miserver_*` J-Lens
relays: import the lens (`miserver_import_jlens_lens`, from the Hugging Face Hub after `publish_jlens_artifact`, or
from a handoff document), mount it on the served model (`miserver_mount_jlens_lens`, which waits for the operator in
miServer), then arm a watchlist (`miserver_import_watchlist`, `miserver_arm_watchlist`) or activate an intervention
profile (`miserver_import_jlens_profile`, `miserver_activate_jlens_profile`, which always waits for the operator in
miServer). miServer re-checks the lens's gate and its weights identity itself. `list_jlens_publications` lists each
publication of a lens with the shipped and local SHA-256 digests that miServer verifies a mounted lens against.

The handoff document's contract (`miworkbench.jlens-handoff/v1` and `miworkbench.jlens-intervention-profile/v1`) is
published in `docs/schemas/miworkbench-jlens-handoff-v1.json`.

## Handing a lens to miServer

The **Handoff to miServer** card (below the annotation sweep) writes one handoff document: the lens, by its Hub
publication and both SHA-256 digests, the chosen saved watchlists with their scoring blocks and test vectors, and the
chosen intervention records as profiles. It follows the gate like the other governed cards (`export_miserver`).

1. **Publish the lens first.** A handoff names the bytes miServer fetches from the Hub, so a lens never published, or
   published as another file, is refused (`jlens_not_published`, `jlens_publication_stale`). The card says which.
2. **Choose what to carry.** Each intervention record is listed as a profile candidate. A record below rung 2, or not
   separated from its control, needs an acknowledgement with a reason, which the profile carries. A watchlist must
   have a complete scoring block; a missing field is refused with its name (`jlens_watchlist_incomplete`).
3. **Export.** The export loads the model on a card (directions and test vectors are computed there), so an agent's
   an agent calling the REST route directly waits for the operator; the miWorkbench MCP server's
   `export_jlens_handoff` queues it at once (the MCP server is exempt from the REST GPU approvals, as for a fit). The document is checked against the contract's rules R1 to R7 before it is
   written; a breach writes nothing (`jlens_handoff_invalid`, naming the rule).
4. **Import it in miServer** with `miserver_import_jlens_lens` (`handoff`). A stored handoff is re-checked each time it
   is read. One marked **stale** (the lens file changed, or was published again since) must not be imported as
   current: export again.

Agents use `list_jlens_handoffs` (stored handoffs and readiness), `export_jlens_handoff` and `get_jlens_handoff`.

**Naming the profiles.** Each chosen record takes an optional **name in miServer** (`export_jlens_handoff`
`profile_names`, record key to name, 1 to 128 characters). The names are kept beside the stored handoff, not in its
document, and **Send to miServer** renames each imported profile with them (`rename` in the send report says whether
miServer took the name). An imported profile can be renamed later from the card's **Rename** (MCP:
`rename_sent_jlens_profile`, or `miserver_rename_jlens_profile` against miServer directly). `miserver_load_model`
takes `gpu_uuid` (a `GPU-…` UUID, never an index) to load on a named card; `miserver_get_jlens_profile` answers
miServer's profile whole, its intervention counters included.

## Weight-space programming: a lens for miForge {#wsp}

miForge's weight-space editor can read and repair a lens (feature 056). miWorkbench cuts the lens into a bundle,
scores miForge's candidates on held-out rows miForge never sees, and takes a repair back as a **new** lens; the parent
lens never changes. Open the lens on the **Artifacts** strip and expand **Export for miForge WSP**.

**Two bundle kinds.**

- **Lens layers** (`jlens_layers`): name the layers. Each layer's matrix goes in exactly as stored (editable), beside
  the model's unembedding and its measured final norm (read-only). Practice rows are the vendored J-Lens evaluation
  sets; multihop (the gate set), multilingual and poetry_heldout (120 public-domain Gutenberg
  couplets, CC0) stay held out.
- **Watchlist** (`jlens_watchlist`): name a calibrated watchlist version and its **calibration rows** (a miDataworks
  version id, or the source as JSON, as the calibration named them). miForge scores a watchlist in its own units — a
  token's score for a concept is the largest, over the bundled layers, of the concept's direction dotted with the
  residual, and a row fires when any token reaches the bar — so the export **re-cuts each threshold in those units**
  on the version's own calibration rows (their `threshold_fit` negatives) at the concept's recorded false-positive
  target. The version's own thresholds are named in the bundle's description. Rows that are not the calibration
  record's are refused (`watchlist_calibration_rows_mismatch`). The calibration rows become the bundle's labelled set
  (residuals only, never text).

**Capture, then baseline.** **Capture held-out** records the held-out rows' residuals and the model's own next-token
top-k beside the bundle (never served). For a lens-layers bundle, **Fit refit baseline** runs a fresh fit of the
bundle's layers on the same corpus budget (by default as many prompts as the lens was fitted on, from the default
fit corpus) with the bundle's directory as its output: it is never staged, published or kept as a part. It is a fit,
so it is gated by the same approval class a fit is (`fit_jlens_artifact`). The bundle list shows `held-out` and
`refit` states. Every one of these loads the model on a card. Started here or from the MCP server they queue at once;
an agent calling the REST routes directly files an approval and waits for you.

**Scoring.** miForge sends each candidate to miWorkbench's scorer. For lens layers the answer gives, per edited
layer, KL to the model's own next token, top-1 and top-k agreement (described, never the lens's quality), the
structural and envelope checks and the band rows, for the parent, the candidate, the random controls, the refit and
the logit lens (no lens at all). Until the refit baseline has run, a score is refused `baseline_not_available`. For a
watchlist the answer gives each head's thresholds, firing rates and per-row scores on the held-out sets and, with
labels, on the calibration set, beside the parent, the controls, `threshold_recut` (the parent's directions with its
bars re-cut on the practice rows) and `diff_of_means` (directions fitted on the calibration `threshold_fit` rows; its
scores on those rows are not held out).

**Import and partial re-gate.** **Import a repaired lens** takes miForge's candidate as a new lens
`<parent>--wsp-<8 hex>`, marked *derived*. When the parent recorded a weights identity, the repair names the same
identity and every unedited layer is bit-identical, only the edited layers are re-checked and the parent's gate is
carried (`decided_in: wsp_partial_regate`, the carried layers listed); otherwise the full gate runs and the answer
says why.

MCP: `build_jlens_wsp_bundle`, `capture_jlens_wsp_heldout`, `fit_jlens_wsp_baseline`, `list_jlens_wsp_bundles`,
`import_jlens_wsp_candidate`; `miworkbench_howto("wsp")` walks it.

## Limits today

- Band shading appears only for a model with a computed band report.
- **The first readout for a model takes about a minute.** A J-space readout needs the whole
  model resident for a forward pass, so the first request loads it; the panel shows
  "loading the model" while that happens. Subsequent readouts on the same model are fast.
- One model stays resident at a time. Switching models evicts the previous one, because a
  readout needs the whole model loaded and this workbench shares a GPU with serving.
- Readout cost grows with the number of positions, so very long prompts are refused rather
  than trickled in.
