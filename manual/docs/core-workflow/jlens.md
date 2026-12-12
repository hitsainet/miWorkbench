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

### Fitting in layer groups

A model whose full-layer fit needs more memory than one card has (a 32-layer fit of an 8B model
peaks around 33 GB) is fitted as several **layer groups** and merged afterwards:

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
4. The merged lens is **staged**, not served. Publish it with **Re-validate staged** (it needs a
   semantic probe), then record its own gate: the parts' gates do not carry over, so it starts at
   `none`.

### Two verdicts, and they are not the same

Validation reports six checks and two verdicts:

- **Serviceable** — the four checks that bear on local correctness passed, so miWorkbench can
  read out with this artifact.
- **Cleared for handover** — all six passed, including the two that compare against a live
  external consumer. Those two cannot run without that consumer, so a freshly fitted
  artifact is normally *serviceable but not yet cleared*. That is not a fault.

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
and an agent's run waits for your approval. Each set must name a dataset downloaded with a recorded commit; otherwise
the run is refused before it queues (`jlens_replication_set_unpinned`, naming the set), and a set that is not one of
the six, or is named twice, is refused `jlens_replication_set_unknown`.

The report is stored whether its figures are favourable or not, and a set that failed is recorded, not dropped. Read
the reports with `list_jlens_replication_reports` (`GET /api/v1/jlens/artifacts/{slug}/replication-reports`, newest
first) or one with `get_jlens_replication_report` (`GET /api/v1/jlens/reports/replication`). A report from before
reports were bound to a lens file is listed as `legacy-unbound` and cannot be cited by a gate.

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

Two traps produce a null that says nothing about the direction: swapping at layers that carry none of the concept,
and swapping *from* a token the model does not prefer (a swap exchanges, so it pushes that token down).

## Serving a lens in miServer

miServer serves a lens fitted here. With miServer configured, an agent reaches it through the `miserver_*` J-Lens
relays: import the lens (`miserver_import_jlens_lens`, from the Hugging Face Hub after `publish_jlens_artifact`, or
from a handoff document), mount it on the served model (`miserver_mount_jlens_lens`, which waits for the operator in
miServer), then arm a watchlist (`miserver_import_watchlist`, `miserver_arm_watchlist`) or activate an intervention
profile (`miserver_import_jlens_profile`, `miserver_activate_jlens_profile`, which always waits for the operator in
miServer). miServer re-checks the lens's gate and its weights identity itself. `list_jlens_publications` lists each
publication of a lens with the shipped and local SHA-256 digests that miServer verifies a mounted lens against.

The handoff document's contract (`miworkbench.jlens-handoff/v1` and `miworkbench.jlens-intervention-profile/v1`) is
published in `docs/schemas/miworkbench-jlens-handoff-v1.json`. The miWorkbench export that writes one is not built
yet, so today a watchlist or profile reaches miServer only from a handoff document produced elsewhere.

## Limits today

- Band shading appears only for a model with a computed band report.
- **The first readout for a model takes about a minute.** A J-space readout needs the whole
  model resident for a forward pass, so the first request loads it; the panel shows
  "loading the model" while that happens. Subsequent readouts on the same model are fast.
- One model stays resident at a time. Switching models evicts the previous one, because a
  readout needs the whole model loaded and this workbench shares a GPU with serving.
- Readout cost grows with the number of positions, so very long prompts are refused rather
  than trickled in.
