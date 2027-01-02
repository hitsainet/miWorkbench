---
sidebar_position: 12
title: "Probe Monitors"
description: "Train a linear detector for a concept, find out honestly how well it works, and export it so something else can run it"
---

# Probe Monitors — A Detector, and Honest Evidence About It

A **probe monitor** is a small linear readout over one decoder layer's residual stream: a vector
and a threshold that answer *is this concept present in what the model is processing right now?*
Nothing about it is exotic — it is logistic regression on activations. What the panel is really for
is the second half: **finding out how well it actually works, and not overstating it.**

A probe is cheap to run next to a model, which is the whole appeal. A 7B judge reading the same
text costs a forward pass per check; a probe costs a dot product. That trade is only worth making
if you know what you are giving up, so this feature spends most of its effort on measurement.

---

## What a probe is, exactly

It helps to be concrete, because the word "probe" invites a mental model that fits only half of
what miWorkbench builds.

### The dense probe: one vector, no latents

A **dense** probe — the default, and what the tile labels `dense residual` — is literally this:

```
weight   d_model numbers   (2,048 for LFM2.5-1.2B, 4,096 for Llama-3.1-8B)
bias     1 number

score(token) = standardise(activation at layer L) · weight + bias
```

That is the entire artifact. There are no feature detectors inside it, nothing that "activates",
and no dictionary. It is one dot product against the residual stream, which is why it costs
almost nothing to run beside a model: the forward pass was happening anyway, and the probe adds a
vector multiply at one layer.

### The k-sparse SAE probe: one weight per latent

A probe can instead read an **SAE's feature basis**. Training encodes the activations through the
SAE, ranks the features by a standardised class-mean difference **on the training rows only**, keeps
the top *k*, and learns one weight per kept feature.

This is the version where "latents activate and the probe reads them" is an accurate description.
The tile shows it as an SAE basis with its feature count instead of `dense residual`.

| | dense | k-sparse SAE |
|---|---|---|
| what it reads | the raw residual stream | the SAE's feature activations |
| size | `d_model` weights | `k` weights |
| needs an SAE? | no | yes, and a published one to export |
| interpretable per-weight? | not really | yes — each weight names a feature |

### It is never told which tokens matter

Worth knowing before you read a token trace: training minimises binary cross-entropy on the
**pooled aggregate** against the whole-input label. Nothing supervises individual tokens. The
per-token scores the trace shows are a by-product you can inspect, not a target the probe was
fitted to. That is why a single strongly-coloured token does not mean "the probe fired here".

---

## The evidence ladder

Every probe carries a **rung**, and the rung is *computed from the evidence*, never asserted:

| rung | what it means |
|---|---|
| **0** | **trained** — a probe exists and fit its training data |
| **1** | **detects on held-out data** — it works on rows it did not see, from the same distribution |
| **2** | **detects on unseen tasks** — it works on every out-of-distribution evaluation set run (the lower bound of a bootstrapped confidence interval clears chance on each), **and** at its shipped bar it catches at least half the positives on each of them, **and** it stays quiet on everyday text and on nonsense text ([What rung 2 requires](#what-rung-2-requires)) |
| **3** | **detects on unseen tasks, compared with a judge** — an LLM judge scored the same rows, so the probe's number has something to be read against |

### What rung 2 requires

Rung 2 (*detects on unseen tasks*) is reached only when **all four** of these hold. Each is computed from
evaluations that exist; a condition nobody has measured counts as not met.

| # | condition | measured on | setting (Settings → Environment) |
|---|---|---|---|
| 1 | **Ranking on unseen tasks** — the lower bound of the AUROC confidence interval is above 0.5 | every out-of-distribution evaluation set (at least one) | — |
| 2 | **Catch rate** — at the **shipped bar** (score ≥ the probe's threshold), it catches at least **50%** of the positives | each of those same out-of-distribution sets | *Rung 2 catch rate*, `rung2_min_recall` (0.5) |
| 3 | **Everyday text** — false alarms at the shipped bar at most **2×** the target rate, on a set of at least **1,000** rows | an `everyday_text` view (ordinary prose) | `everyday_text_fpr_factor` (2), `everyday_text_min_rows` (1,000) |
| 4 | **Nonsense text** — false alarms at the shipped bar at most **2×** the target rate, on a set of at least **1,000** rows | a `nonsense_text` view (word salad, random characters, repeated tokens, garbled code…) | `nonsense_text_fpr_factor` (2), `nonsense_text_min_rows` (1,000) |

When any of 2–4 fails, the probe is held at rung 1 (rung 0 without an in-distribution pass), every failing
condition is named in its reasons, and its next step is the first of them, in the order above. The report
shows each in plain words:

- *On unseen tasks (carriers): catches 10% of positives at the shipped bar (41 of 410; needs ≥ 50%)* — and
  the reason *catches 10% of positives on unseen tasks at the shipped bar (needs ≥ 50%)*;
- *On everyday text: 0 false alarms in 1,200 (allowed up to 24)*, *Fired on 100% of everyday text*, or
  *not yet checked on everyday text — evaluate on an everyday-text set*;
- *On nonsense text: 41 false alarms in 2,000 (allowed up to 40)*, or *not yet checked on nonsense text —
  evaluate on a nonsense-text set*.

**Why the catch rate (2).** Conditions 1, 3 and 4 can all be met by a probe that almost never fires. On one
personal-data run, three `max` probes passed the everyday-text check with 0% false alarms because they fire
on almost nothing — at their shipped bar they caught at most 2.5% of the positives they were for. The run's
own pick ranked unseen tasks best (AUROC 0.787) and caught 10% at its bar. Ranking is what AUROC measures;
a monitor is judged at one bar, so rung 2 now asks what happens there. It is measured at the **shipped** bar,
never at a bar cut on the evaluation set itself — that one is tuned to the set and says nothing about the
deployed probe. The positives' scores are kept, so after a re-cut the catch rate is taken again at the new
bar.

**Why nonsense text (4).** Prose and gibberish are different failure surfaces. The layer-0 `mean` probe of
that run passed the everyday-text check (0.35%) and fired on all 280 benchmark chats made of random common
words strung together.

**Getting a nonsense-text set.** No GPU and no download: ask the agent to run
`create_nonsense_text_dataset` (MCP), or `POST /api/v1/probe-monitors/nonsense-text`
(`{"rows": 2000, "seed": 0}`). It writes a seeded dataset — the same seed gives the same rows — with columns
`text` and `kind`, mixing word salad from common words, random characters, one token repeated, garbled code,
digit noise, mixed scripts and, given `prose_dataset_id` (a downloaded prose corpus such as an OpenWebText
sample), shuffled sentences of real prose; lengths run from a token to about 4,000. Without a prose corpus
that kind is skipped, and the response's `manifest.skipped` says so. **No row is ever SSN-shaped**: digit
noise is built from groups of at most 8 digits with separators of at least 4 characters, and a final pass
over every row breaks any run of 9 digits and any 3-2-4 digit grouping. The same call registers the
`nonsense_text` view (every row a negative, grouped by `kind`, so a breakdown shows which kind fires); then
evaluate the probe on it.

**A fresh set beside earlier ones.** The short rows repeat from seed to seed (`!`, `0`, `typeof`,
`console.log`, `###`, `N N N N`, a single shuffled sentence), so a new seed alone still shares rows with an
earlier set. When the new set must share none, as a fresh held-out set must, pass `exclude_view_ids` (the
earlier sets' views, e.g. `{"rows": 4000, "seed": 1, "exclude_view_ids": ["pmd_…"]}`). No row of the new set
then has the text key of any row of those views: the key the weight-space bundle's `heldout_reused` check
compares, the sha256 of the text's RFC 8785 bytes after NFC normalisation, CRLF→LF and strip. A matching
candidate is drawn again, so the set keeps its row count and kind shares. If a kind cannot reach its share
without an excluded row, the call is refused `exclusion_shortfall`, naming the kind, and nothing is written.
The response's `manifest` (also stored on the dataset) records what made the set: the seed, the kinds, the
prose corpus (`prose_dataset_id`, `prose_column`, `prose_rows` documents read), `exclude_view_ids` and the
candidates dropped for them (`dropped_by_exclusion`, per kind in `dropped_by_exclusion_kinds`).

**Probes rated before 2026-10-29's second change** (ENH-006 D84) were re-stated to rung 1 (or 0) with the
reason *not yet checked on nonsense text*, and their local definitions marked invalidated: no nonsense-text
set could exist before. Published exports are not changed.

### Truncated rows are not counted

A run renders every row at its `max_length` (4,096 tokens by default). A longer row is cut at the front so
its end survives, and what is scored then ends in cut-off text followed by the chat template's tail — a shape
miServer never serves, because it refuses a request past the model's context instead of cutting it. On one
probe all 148 truncated rows of a 5,000-row everyday-text set fired, and so did all 34 of a nonsense-text set,
while fewer than one row in 500 below the cap did; counted as negatives, they failed both text checks for a
reason served traffic cannot produce.

So since 2026-11-16 (ENH-010 G5) a truncated row is **neither a negative nor a positive**:

- **Every check above counts untruncated rows only.** `min_rows` counts them too. Each set's sentence ends
  with what was left out: *On everyday text: 5 false alarms in 4,852 (allowed up to 13); 148 truncated rows
  are not counted (148 of them fire)*. The catch rate leaves out truncated positives the same way, and the
  interval in conditions 1 and 2 is the one over untruncated rows.
- **The rung says where its evidence stops**: *truncated rows are not counted; rows longer than 4,096
  tokens are not measured*. Whether long rows that were *not* cut fire is still unmeasured, and the rung does
  not claim it. When leaving the truncated rows out changed a check's verdict, the check and the report say
  so (*Leaving out truncated rows changed this verdict*).
- **New calibrations leave truncated negatives out of the bar.** Every negative is still kept on disk with a
  mask beside it, so a re-cut leaves out the same rows. A bar cut before this keeps re-cutting exactly as
  before — no shipped bar moves.
- **Breakdowns, success reports, rules ∪ probe and blends** leave truncated rows out too; a breakdown says
  how many.
- **The evaluation table** shows, per set, how many rows were truncated, how many of them fire, and the AUROC
  without them. The AUROC column itself stays over every row, and so does `reported_auroc` on the per-row
  scores route, which miDataworks recomputes over the rows it is served; the route adds a `truncated` flag on
  every row and `reported_auroc_untruncated` beside it.

**Evaluations from before this** recorded no mask. Their everyday-text, nonsense-text and catch-rate sets read
*not measured — truncation not recorded*, so a probe at rung 2 can read lower until they are backfilled. The
backfill needs no GPU: ask the agent to run `backfill_probe_truncation` (or `POST
/api/v1/probe-monitors/probes/{probe_id}/evaluations/{evaluation_id}/backfill-truncation`). It re-renders the set
exactly as the evaluation did, with the tokenizer only, and writes the mask **only** when every stored row
re-renders with the same number of scored tokens; otherwise it refuses with the counts and writes nothing,
and the set has to be evaluated again.

### Rung 2 also needs everyday text

Since 2026-10-29 a probe reaches rung 2 only when it has also been evaluated on an **everyday-text
set** — ordinary writing with nothing of *any* behaviour in it — and fires rarely there at the bar it
ships with. Precisely:

- at least one evaluation on a view whose role is **everyday text** (`everyday_text`), with at least
  **1,000 rows** (the deployment setting *Everyday-text set size*, `everyday_text_min_rows`);
- on every such set of that size, the share of rows scoring **at or above the shipped threshold** is
  at most **twice the probe's target false-positive rate** (*Everyday-text allowance*,
  `everyday_text_fpr_factor`): with a 1% target, at most 2% — 24 rows of 1,200.

Otherwise the probe is held at rung 1 (rung 0 if no in-distribution set passed), and its reasons and
next step say which: *not yet checked on everyday text — evaluate on an everyday-text set*, or *false
alarms on everyday text 100% at the shipped bar (allowed ≤ 2%)*. The report shows each set in plain
words — *On everyday text: 0 false alarms in 1,200 (allowed up to 24)*, or *Fired on 100% of everyday
text*. A smaller set is shown but does not count.

**Why.** An out-of-distribution set for a behaviour is still a set *about* that behaviour, so it
never asked whether a probe fires on plain prose. When random everyday words were sent through a
served model with the nine probes of one personal-data run armed, the right answer was "absent"
every time — and one layer-0 probe fired on all 280 inputs, another on half of them, while both
were rated rung 2. A probe like that would flood a monitor with false alarms on real traffic.

**The count follows the bar.** The rows' scores are kept, so when the threshold is re-cut the
false-alarm count is taken again at the new bar and the rung recomputed. Probes rated before this
rule were re-stated to rung 1 (or 0) with the reason *not yet checked on everyday text*, and any
definition built for them locally was marked invalidated. **Exports already published — to the Hub
or into miServer — are not changed**: an export records its rung as of the day it was built.

**Getting an everyday-text set.** One set serves every probe and every model:

1. Download a corpus of ordinary writing on the Datasets screen — for example an OpenWebText sample
   (web pages) or a general-chat corpus already on this installation. Text is all it needs.
2. On Probes → Datasets, create a view over it with **Role: everyday text**. Pick the text column as
   the input and any column — the text column itself will do — as the label column: every row is read
   as a negative (through the API or MCP, send `label_mapping: {"*": "negative"}`; that wildcard is
   accepted on this role only). A view of this role refuses a `positive` mapping, a behaviour, a
   sub-question and a distribution.
3. Evaluate the probe on it (**Evaluate on more sets** on its report, or `evaluate_probe_monitor`).
   A large corpus can be evaluated on a seeded sample (`sample_rows`, for example 2,000): the same
   rows for every probe evaluated at that size.

Two things about rung 3 are deliberate and easy to misread.

**"Compared with", not "beats".** A probe at rung 3 has been measured against a judge. It may have
lost. On the reference run it did lose — the judge averaged **0.8744** across five sets against the
probe's **0.7938**, and won on all five individually. That is recorded rather than buried, because
a rung-3 badge could otherwise be read as *"better than asking a model"*, which it does not mean.
The probe's case on a small model is cost and latency, not accuracy.

**Only a judge of the same behaviour counts.** Since 2026-10-21 rung 3 is reached only by a judge
run whose [judge prompt](#judge-prompts) judges the **same behaviour** as the probe — the probe's
behaviour key (set when the run is started, or later on the probe's report) must equal the
prompt's. A judge of another behaviour (a high-stakes rater compared with a personal-data probe)
still runs and is still shown, but it never raises the rung, and the report says why. The judge
must also have **scored** the set: a set it could not score (too few readable replies) does not
count. The rung's reasons state the judge's prompt, model and how many rows per set it read.

**The rung moves, and a stale export is invalidated.** Run another evaluation or a judge pass and
the rung is recomputed. If it changes, any definition already built is marked invalidated rather
than silently left in place — a cached document stating an old rung is a lie that still parses.

---

## Running one, field by field

The panel is **Probes** in the sidebar, between Circuits and J-Lens. Everything needed to start a run
is on that one page, above the list of past runs. Filling it in, top to bottom:

| control | what to put in it |
|---|---|
| **Model** | The model whose residual stream you are reading. It must already be downloaded (Models panel). |
| **Training view** | The labelled dataset the probe learns from. This is a *view*, not a raw dataset — see below. |
| **Evaluation sets** | Tick any number. Each is marked **OOD** (out-of-distribution) or in-distribution, and that marking is what decides whether a run can reach rung 2. |
| **Calibration set** | Leave as *"none — use validation negatives"* unless you have a set of known-negatives you would rather calibrate the threshold on. |
| **Scope** | `all`, `assistant`, `user` or `last_assistant`. The panel says it plainly: *these are different detectors, not a preference.* |
| **GPU** | *Auto — most free memory* is right almost always. |
| **Layers** | **stride** walks the stack (stride 5 over 16 layers gives layers 1, 6, 11); **explicit** takes a list like `11,12,13`. The run trains a probe at each and keeps the best. |
| **Rules** | The pooling rules to try: `mean`, `max`, `last`, `softmax`, `attention`, `rolling_mean_max`. Tick several — the run picks the winner by validation AUROC and shows you the whole sweep. |
| **Max length** | Token cap per row. 4096 is the default. |
| **Top-N layers** | How many layers to carry forward from the sweep. 1 is normal. |
| **Target FPR** | The false-positive rate the threshold is calibrated to. 0.01 is the default. |
| **Seed** | 1337 by default. The same seed gives the same split, the same capture order and the same initialisation — which is what makes two runs comparable. |
| **SAE variant** | Also trains a k-sparse probe over an SAE basis. It **needs a ready residual SAE for that model at the selected layer**, or the run is refused naming the layer. |

Then **Start probe run**.

### If "Training view" is empty, that is the step you are missing

A probe cannot read a raw dataset. It needs a **view**: which column holds the text, which column
holds the label, and what each raw label value means — `positive`, `negative` or `excluded`. A view
that cannot produce both classes is refused when you create it, rather than forty minutes into a run.

Views are created against a dataset you have already downloaded, and each one is tagged with a
**role** (`train`, `eval`, `calibration`, or `everyday_text` — ordinary prose with no positives, which
[rung 2 checks false alarms on](#rung-2-also-needs-everyday-text)) and, for evaluation views, a **distribution**
(in-distribution or OOD). The existing views on this installation are named like
`models-under-pressure training (train)` and `models-under-pressure mt_balanced` — one training view
and five OOD evaluation sets over the same source dataset.

### Registering a view with a miDataworks manifest

A view can be registered with the **dataset-version manifest** miDataworks publishes beside each
dataset version (`dataset_version_manifest` on `POST /api/v1/probe-monitors/datasets`; miDataworks
sends it itself when it hands a detector set over). Over MCP, `register_probe_dataset` takes
`dataset_version_id` instead and fetches the manifest from miDataworks, so the document need not pass
through the call; with miDataworks absent it answers `{"unavailable": "dataworks", …}` and registers
nothing, never an unverified view. It is optional — without one, registration is
exactly as above. With one, miWorkbench checks it before it keeps the view:

| Refusal | When |
|---|---|
| **422**, naming the failing JSON path (e.g. `$.version.number`) | The manifest is not valid against miDataworks' schema (`midataworks-dataset-version-v1.json`, vendored byte-identical) |
| **422** "name the split" | A manifest is sent without `split` — a manifest describes splits by name, so the check needs one |
| **409**, listing the manifest's splits | The split being registered is not described by the manifest |
| **409**, naming both counts | The manifest's row count for the split differs from the downloaded split's. The comparison is made **before** the keyword filter and label mapping, which are miWorkbench's own narrowing |

What was verified is recorded on the view as `dataset_version` — version id and number, dataset
name, split, both row counts, repository, commit and the manifest's SHA-256 — and returned by the
create and list calls. A version that is not published yet has no commit, and the record says
`null` rather than guessing one. The commit is the manifest's claim: miWorkbench's download does not
pin a revision, so it is recorded, not re-verified.

### Browsing a dataset's rows

On the **Datasets** tab, click a dataset's name (or **Rows**) to open its rows. Nothing here can be
edited. Each row shows:

- its **input** text (a conversation is shown as `role: text` lines), cut at 160 characters with
  **more** to expand it;
- its **label as the view reads it** — Positive, Negative, Excluded, Filtered out (dropped by the
  view's keyword filter) or Unreadable (an input that could not be read as text or a conversation, or
  a raw label the mapping does not name) — with the **raw** value under it;
- the **pair** column, if the view has one, and the dataset's other columns. Untick a column under
  **Other columns** to hide it.

The counts at the top are the ones recorded when the view was created, and the labels in the table
come from the same rule that produced them, so clicking a count shows exactly that many rows.
**Search the input text** narrows to rows whose input contains the text (case doesn't matter), and
**Rows per page** sets the page size (25 to 200). A label filter re-reads the whole dataset once;
if the downloaded data has changed since the view was made, an amber note says so and gives the new
counts — runs on the view were submitted against the recorded ones.

Agents read the same rows with the MCP tool `get_probe_dataset_rows` (paged, with `columns` to
fetch only the columns they need). To read exactly the rows one evaluation scored, for example to
leave a held-out set's rows out of a new set, they use `get_probe_evaluation_rows`: each scored row's
position, score and label with the input text at that position, up to 200 rows a page. If the
downloaded data no longer holds the scored rows at those positions, it refuses with `rows_moved`
and returns no text.

### Archiving and deleting datasets

Two steps, the same as in miDataworks and miForge:

- **Archive** hides a dataset from this tab and from the run, evaluation and judge forms. Nothing is
  deleted: every run, probe and evaluation that already uses it keeps working, and **Unarchive**
  (with **Show archived** ticked) brings it back. A new run that names an archived dataset is
  refused (409). Agents can archive and unarchive (`archive_probe_dataset`,
  `unarchive_probe_dataset`); the tab shows who archived a dataset, when (ET) and why.
- **Delete permanently** removes an archived dataset's definition — its columns, label mapping and
  counts — for good. Tick **Show archived**: each archived dataset gets a checkbox, the header has
  **Select all / Deselect all** (half-ticked when only some are selected) and a live
  "N selected" count, and **Delete permanently** opens a confirmation listing what goes and what is
  skipped, with an optional reason that is kept in the record. **Delete…** on any row does the same
  in one step: it archives the dataset and then deletes it, after the same confirmation.

A dataset cannot be deleted while anything still uses it. The row says why, and its checkbox is
greyed out:

| Shown as | What it means | What to do |
|---|---|---|
| a run is running / pending | a probe run uses it for training, evaluation or calibration and has not finished | wait, or stop the run |
| a run uses it | a finished run still exists that used it (deleting the dataset would delete that run and its probes, or erase where their threshold came from) | delete the run on the **Runs** tab first, if it should go too |
| a probe's threshold / an evaluation | a probe was calibrated or evaluated on it outside its run | keep the dataset; this is evidence |
| a judge baseline | an LLM-judge baseline was measured on it | keep it, or delete that baseline's probe run |
| an agent request | an agent's request that names it is waiting for your approval, or approved and not yet used | deny it, or let it run |

**The downloaded data is not deleted.** A probe dataset is a view over a download, not a copy, and
the download may be read by other probe datasets, tokenizations and extractions; delete it from the
**Datasets** screen if you want it gone. Each permanent delete leaves a record — who, when, why and
the dataset's full definition — that cannot be edited or removed (`GET
/api/v1/probe-monitors/dataset-purges`). Deleting is the operator's alone: there is no MCP tool for
it, and the server refuses a delete that comes through the MCP server. Like **Delete** on the Runs
tab, it asks for confirmation rather than the Settings PIN.

### What a good first run looks like

Nothing exotic: one model, the training view, all the evaluation sets, scope `all`, **stride** layers,
and two or three rules. That gives you a layer sweep to look at and a probe at the end. A run with
**no** evaluation sets is also allowed and gives you a rung-0 probe — worth doing if all you want to
know is whether a concept is linearly present at all.

### Three settings that change the answer, not just the speed

Most of the form is bookkeeping. These three are not.

- **Pooling rule.** How per-token scores become one score for a row. On the reference corpus `mean`
  reached **0.8841** out of distribution while `attention` reached **0.6986** — and the attention
  probe was not under-trained: it converged to a *lower* training loss and generalised far worse.
  Tick several and let the run choose.
- **Scope.** Which tokens may be scored. Template scaffolding is never scored under any scope,
  because including a BOS token would make a `mean` rule's denominator depend on the chat template
  rather than on the text.
- **Layers.** The run keeps the best by validation AUROC, and the tile says when that choice was
  close: *"margin over the runner-up 0.0012 — a near-tie, so the chosen layer is close to
  arbitrary."* Treat a near-tie as "any of these layers", not as a finding about layer 11.

---

## Architecture: linear or MLP

Every probe has a **head**: the small function that turns one layer's activations into a score. The run
form's **Architecture** selector chooses it, on the same form and the same tab as every other probe run.

- **linear** (the default): one weight per dimension of the residual stream plus a bias, exactly the dense
  probe described above. A linear run sends the same settings it always did.
- **mlp** (multi-layer perceptron): one or more hidden layers between the activations and the score, so the
  probe can learn a boundary a single weight vector cannot draw. Its panel sets:
  - **Hidden widths**: one number per hidden layer (1 to 8,192 each, up to 8 layers). "add layer" and ×
    edit the list.
  - **Activation**: `relu`, `gelu` (the exact Gaussian error linear unit), `gelu_tanh` (its tanh
    approximation) or `silu` (sigmoid linear unit).
  - **Normalisation**: none, or layer normalisation on each hidden layer.
  - **Dropout**: the share of hidden units dropped while training (0 to 0.85). It affects training only.
  - The form shows the **learned parameters per probe** for the chosen model as you edit, not counting the
    measured mean and standard deviation used to standardise the activations.

Some choices are not available, and the form says why rather than refusing at submit:

- The **attention** rule is disabled for MLP probes ("not available for MLP probes"): it needs a learned
  query over a linear score, which an MLP head does not have. A rule list saved from a linear run drops
  `attention` when you switch to `mlp`.
- With the **SAE variant** (sparse autoencoder basis) ticked, `mlp` is disabled: an MLP probe reads the
  residual stream only.
- Types listed under **Not available yet** (for example `kernel` or `sequence`) are reserved names. Each
  shows the reason it cannot be chosen yet.

The list of types comes from the server (`GET /api/v1/probe-monitors/architectures`; agents use the MCP
(Model Context Protocol) tool `list_probe_architectures`), so the form never offers a type the server
would refuse.

### Reading an MLP probe

Each probe tile carries an **architecture chip** (`linear` or `mlp`) and one chip per **capability** the
head has:

- **streamable**: it can score token by token on a live stream.
- **differentiable**: a gradient can be taken through it.
- **steerable**: it can guide generation (none of today's types claim this).

The server derives the capabilities from the type; they are never typed in. The report adds an
**Architecture** block with the type, the hidden widths, the activation, the normalisation, the learned
parameter count and the capabilities.

### Filtering lists by architecture

Every list that mixes heads has an **Architecture** filter: **All** (the default), **Linear**, **Non-linear**,
then each registered non-linear type (**MLP**, **Barrier MLP**). "Non-linear" is every registered type other than
linear, read from the server's registry, so a type added later joins it. The filter sits on the Runs tab (with
Status and Model; the server filters, so older runs are found too), the Probes tab (with Basis, Rule, Layer, the
lowest Rung and Selected only), the judge run form's probe picker and a behaviour's probe list. Agents pass the same
values as `architecture` to `list_probe_training_runs`, `list_probe_monitors` (which also takes `variant`, `rule`,
`layer`, `min_rung` and `selected_only`) and `get_behaviour`; `list_probe_architectures` lists them under `filters`.
Every run, probe, adopted row and family member names its head in `architecture`; a run or probe from before
non-linear heads reads `linear`.

### Exporting and sending an MLP probe

An MLP probe exports as a **v2 definition**: the JSON document plus a separate **weights file** in the
safetensors format. The export section shows "Definition v2 · weights file 4.49 MB · SHA-256 …" (Secure
Hash Algorithm, 256-bit), and the copy button copies the full hash. A linear probe still exports as v1.

**Send to miServer** sends the built definition to miServer in one step. miWorkbench makes both requests
itself, so no weights pass through your browser: first the import, then, when miServer answers that it is
waiting for weights, the weights file. The section then reads **miServer: ready**, or **miServer: waiting
for weights** with a **Send weights again** button that sends only the weights file to the probe miServer
already holds. When miServer refuses, its own code and message are shown (for example
`PROBE_HEAD_TOO_LARGE`), with the file it refused; if miServer had already imported the probe, the section
offers that file again, without a second import. When miServer is not configured, the section says it is
unavailable. Agents use `miserver_import_probe` with the probe id and `miserver_upload_probe_weights`.

A steerable **barrier** definition has a third file, the **steer-parity file** (shown under the weights line
with its size and SHA-256). miWorkbench sends it after the weights file, when miServer asks for it. The section
then reads **Steer-parity file: ready**, or **miServer is waiting for it** with a **Send steer-parity file**
button. A miServer older than its steering release (056) never asks for the file; the section says it was not
sent, because such a miServer cannot steer the probe. Agents pass `file="steer_parity"` to
`miserver_upload_probe_weights`.

How large a definition may be is the setting **Probe definition size (most bytes)** under Settings →
Environment → Probes and blends. Empty (the default) means the probe's model's own weight bytes.

## Barrier probes

A **barrier probe** (architecture `barrier_mlp`) is a probe that can also **steer**. It is K small MLP
networks, the **barriers**, over the residual stream, composed into one barrier. The sign convention, in
words: **a barrier is positive where the text is safe, and a token violates when the composed barrier is
below zero.** So the bar is not a calibrated threshold: it is that structural zero, and a row is flagged
exactly when one of its tokens violates.

Choose **barrier_mlp** in the **Architecture** selector, on the same run form and tab as every other probe. Its
panel has:

- **Concept column**: a column of the training view (one with a stored column snapshot). A named column sets
  K, one barrier per value; **Forecast** then lists each value with its labelled and unsafe rows. With no
  column, you set **K** yourself.
- **Mode**: `joint` (all barriers learn the whole unsafe set together) or `independent` (each barrier learns
  one concept; this needs a concept column).
- **Widths per barrier**, **Activation**, **Normalisation**, **Dropout**: the shape of each barrier. The
  default is 2048 → 1024 → 512 → 256 with layer normalisation and the Gaussian Error Linear Unit (GELU).
  **ReLU** (rectified linear unit) is offered but marked **monitor only: not C¹, cannot steer**: it is not
  continuously differentiable, so the steering step cannot use it.
- **κ (kappa)** and **δ (delta)**, which compose the barriers, are shown as **fixed**: they are never sent.
- **ε grid** (the safe margin) and **λ grid** (the weight on unsafe tokens): training fits every (ε, λ) pair.
- **Safe-violation cap**: the largest share of safe rows a fit may violate.

**Forecast** adds the barrier lines: the concept census, the number of barriers and learned parameters, the
passes over the grid, and the **head size against the ceiling** (the same ceiling as an MLP probe's).

### Reading a barrier probe

The report adds a **Barrier** block:

- **The (ε, λ) sweep table**, one row per fit with unsafe coverage, safe violation and token coverage; the
  chosen row is marked. The chosen fit is the one with the best unsafe coverage among those under the cap.
- **A banner when the cap was not met**: no fit kept safe violation under the cap, so the fit with the lowest
  violation was kept. Read the numbers before you use it.
- **The figures at the bar zero** on each evaluation: unsafe coverage, safe violation, token coverage, and the
  same **per concept** when the view carries the probe's concept column.
- **The floor on harmless text**: on an everyday-text view only, the share of its harmless rows the barrier
  violates. On any other view the negatives are near-misses of the concept, so their rate is not called a
  floor.

## Steering acceptance

A barrier probe steers only after a **steering acceptance** says how hard it may push. Start one from the
**Steering acceptance** form on the probe's report: an **unsafe view** (prompts to steer away from harm), a
**capability view** (ordinary tasks, to measure what steering costs), the **harm**, **task** and optional
**refusal** judge prompts, a judge endpoint and model, the two **limits** (the largest allowed fall of the task
score, and the largest allowed rise of the refusal rate), the **α grid** (default 0.001, 0.01, 0.1, 0.3, 1.0), and
the run's knobs: the **merge rule** (default: the head's own), **new tokens** per prompt (256), the sample's **seed**
(0), the **batch size** (8) and the **GPU** ("All GPUs" splits a model too large for one card). Only evaluation views
are offered. Leave the refusal prompt empty and the harm prompt rates the task outputs too: the column is then
labelled **harm-positive rate on tasks**, because that is what it counts, not refusals.

The acceptance generates on both views at α = 0 (unsteered, the baseline) and at each grid α, has the judge
rate the outputs, and fills the **α table**: harm rate, task score, refusal rate, the share of tokens steered,
violation after steering, latency per steered token (p50 and p95), and whether the α passed. Each rate and the
task score carry their 95% interval in brackets (Wilson for the rates, a seeded bootstrap for the task score). The
**recommended α** is the largest grid α with every smaller one inside both limits; the range runs from the
smallest grid α to it. When even the smallest α breaks a limit, the table says **No α passed**: the probe
still monitors, it cannot steer. Generated text stays on the server; the answer is numbers only.

Under the form, **All acceptances on this probe** lists every acceptance of the probe, newest first: its status (a
failed one with its message), when it started and finished, its recommended α and range, and the first characters
of the head it measured. An acceptance of earlier weights stays listed, though only one of the current head lets the
probe steer. **α table** opens that acceptance's table. The list is the page's side of `list_barrier_acceptances`.

The tile shows **can steer** when a definition built now would carry steering: a completed acceptance of the
probe's CURRENT head, under today's steering rule cases, that recommends an α (it need not be the newest
acceptance). Otherwise it shows a greyed **needs a steering acceptance**; hover it for why. The tile reads this
from the probe list, so it is right before you open the report (`list_probe_monitors` states the same `steering`:
`can_steer`, the carried acceptance and its α, or why none qualifies). A failed
acceptance's message names only the error's type: its text could quote a prompt or a generation. An agent filing the start waits for the operator's approval, like every GPU start. A start that could not
run is refused before anything is filed, with the answer the page would get: a probe that is not a barrier head, a
model that is not ready, a view that is not an unarchived evaluation view, a missing limit or judge prompt, a bad α
grid or judge endpoint, or an acceptance of the probe still running. Agents use the
MCP tools `start_barrier_acceptance`, `get_barrier_acceptance`, `list_barrier_acceptances` and
`cancel_barrier_acceptance`.

## Arming in miServer

Steering happens in **miServer**, not here. Once the probe can steer, the report reads **Arm to steer in
miServer (approval there)**, a link to miServer's admin user interface when its address is configured
(`VITE_MISERVER_UI_URL` at build time), plain text otherwise. The approval to arm is decided in miServer.
From miWorkbench's MCP server, agents reach it through the relays `miserver_preview_barrier_steering` (the arm
gates' verdict and the approval card's facts, read before filing; it files nothing),
`miserver_arm_barrier_steering`, `miserver_disarm_barrier_steering`, `miserver_barrier_steering_status` and
`miserver_barrier_steering_captures`. The arm and disarm relays first check that miServer's approval queue gates
the action, and send nothing to a miServer that does not.

miServer arms steering only after its own parity check of the steering step (its refusal
`BARRIER_STEER_PARITY_REQUIRED` names the missing part). The relay passes the refusal on unchanged and adds the
call that fixes it: for `steer_parity_file`, `miserver_upload_probe_weights` with `file="steer_parity"`; for
`scoring`, or a steering parity check that has not run, `miserver_probe_parity`. A steering parity check that
failed needs the definition built and sent again.

---

## What a run actually does

One run is not one probe. A run sweeps, trains, calibrates and evaluates, and hands back several
probes for you to choose between. Its eight stages appear on the tile as it works, and a failure
names the stage it failed at.

| stage | what happens |
|---|---|
| `rendering` | each labelled row becomes the token ids the model will really see, with the chat template applied |
| `pooled_capture` | the model runs over the training rows; one pooled activation is kept per row, per candidate layer |
| `layer_selection` | **the sweep** — a cheap probe is fitted at every layer × pooling rule and scored on validation |
| `token_capture` | the chosen layer is re-run, this time keeping per-token activations |
| `training` | AdamW and BCE on the aggregate, early stopping on validation **AUROC** |
| `calibrating` | the threshold is placed at the score that spends your target false-positive rate on validation negatives |
| `evaluating` | the held-out sets are scored: AUROC, bootstrap CI, operating points |
| `rung` | the evidence rung is derived from what actually ran |

Two details in there are easy to miss and change how you read the output.

**Early stopping watches AUROC, not loss.** They do not share a minimum. Stopping on loss can hand
back a probe that separates the classes worse than one seen several epochs earlier.

**The threshold is calibrated on validation negatives, and it rarely lands on your target.** Asking
for 1% typically yields something like 0.97% or 0.82%, because scores are discrete at the sample
level. The tile shows what was actually spent, not what you asked for — those are different numbers
and only one of them is true.

### Why one run produces four tiles

`mean`, `max`, `last` and `attention` are four pooling rules over the same readout. The run scores
all four and selects a winner on validation AUROC, but keeps them all, because the winner
in-distribution is not always the winner out of it. On the reference run, `attention` reached a
*lower* training loss than `mean` and generalised distinctly worse — which is what overfitting
looks like when you have the evidence to see it.

---

## Reading the run tiles

![The Probes panel — one tile per run, with its datasets, when it started and finished, how long it took, and the layer sweep it chose from](/img/miWorkbench_Probes_Panel-Runs.png)

One tile per run, newest first. Each carries:

- the **run id**, its **status**, the **stage** it is in and a percentage — the stage matters, because
  "40%" means nothing without `pooled_capture` or `evaluating` beside it;
- a **spinner and a progress bar** while it is live, the same bar every other running job in miWorkbench
  draws, and under it **what the bar is counting**: the step (for example *Capturing token
  activations, step 4 of 8*), how many of its units are done (*120 of 400 batches*, *2 of 8
  probes*, *1 of 3 sets*), the item inside the step (a probe's epochs, an evaluation set's
  batches), the speed and the time left in that step — marked *(provisional, still measuring)* until the step has
  run 25 batches and two minutes, because the first batches of a set can read thirty hours that become ninety
  minutes once the speed settles. The tile refreshes every 5 seconds and the
  run writes a new reading every 10, so a step that is slow but moving no longer looks stuck;
- the **datasets it is actually using** — model, training view, and every evaluation set by name
  rather than by id;
- **when it started, when it finished, and how long it took**;
- the **layer sweep** it chose from, as a small table of rule against layer, and which layer won.

A run that **failed** shows its error on the tile. A run whose end was never recorded shows
`Took —` rather than a duration counted up to the present moment: a made-up number is worse than a
blank, because you cannot tell it is made up.

**Stop** appears while a run is live and **Delete** once it is not. Stopping is cooperative — work
halts at the next clean boundary rather than being killed, so the GPU is released properly and the
row does not end up in a state nothing can read. Deleting removes the run, every probe trained in it,
and its artifact directory, which is gigabytes of token capture; the tile asks first and says so.

---

## Try it on your own text, and read the trace

**Try it on your own text** scores one input and shows what every token contributed. It is the
fastest way to find out whether a probe reads the concept or reads something correlated with it.

### The two colours

| | meaning |
|---|---|
| **violet** | this token pushed the score **up** — toward the concept |
| **emerald** | this token pushed the score **down** — away from it |
| `<\|…\|>` chip | chat-template scaffolding, not your words |
| dotted underline | outside this probe's scope, so **not scored at all** |

That last row matters more than it looks. A token outside the scope has *no* score — it is not a
zero. Shading it as "cold" would say the probe looked and found nothing, when it never looked.

Scaffolding is **marked rather than hidden**, deliberately. A probe firing on `<|im_start|>` rather
than on your sentence is a finding, and filtering those tokens out would delete the evidence for
it. With scope `all`, a chat-rendered input genuinely does score its template tokens.

### The four bands, and what they are not

Shading is banded — **faint, weak, moderate, strong** — and each band moves three things together:
background strength, text colour, and an underline rule. One channel alone is not legible across a
long passage.

⚠ **The bands rank tokens against each other within one input.** They are cut against the 90th
percentile of the magnitudes in *that* input, not against any fixed scale. Two consequences:

- Bands **do not compare between two inputs**. A "strong" token in a passage that scored far below
  threshold is still part of a low score.
- Two tokens in the same band are **not ranked against each other**. Hover for the exact number.

The percentile is there because the alternative does not work. Scores are heavy-tailed: on a real
90-token input the largest magnitude was 33.24 while the median was 4.23, so cutting bands against
the maximum put 86 of those 90 tokens into the bottom two bands and the whole passage rendered as
one flat wash.

### Only the aggregate decides

The per-token scores are pooled by the probe's rule into a single **aggregate**, and the aggregate
alone is compared with the threshold. A strongly-coloured token does not mean the probe fired, and
a probe that fired does not mean any particular token caused it. The trace tells you where the
signal was distributed; the aggregate tells you what the probe concluded.

---

## Exporting a probe

A trained probe is only useful if something else can run it. **Export** writes a
`mistudio.probe-definition/v1` document: the layer and hook point, the weight vector and bias, the
pooling rule, the operating point, the model pinned to a **commit** (never a branch — the same
repository at another revision is a different distribution), the evidence with its rung, and a set
of verification vectors.

### What export refuses, and why

- **Below rung 2** — refused unless you send an acknowledgement recording who accepts that and why.
  The acknowledgement then travels **inside** the document, at `evidence.acknowledgement`, so
  whoever receives the file cannot miss that its evidence was waived.
- **A probe with no evaluations at all** — refused even *with* an acknowledgement, because the
  document would carry no parity check. An acknowledgement waives evidence about the concept; it
  cannot manufacture a way to verify the file.
- **A k-sparse probe whose SAE has no HuggingFace location** — refused, and not waivable. A consumer
  cannot encode into the SAE basis without the dictionary, so the SAE has to be published first.
- **A model with no repository id** — refused rather than falling back to its display name, which
  is a string nobody can fetch in the one field that says what to fetch.

### ⚠ Score `token_ids`, not `messages`

The verification vectors exist so a consumer can confirm it implemented the probe correctly. Each
one carries `messages`, `token_ids`, per-token scores and a final score — and **the `token_ids` are
authoritative**.

This is not a style preference, it is measured per export. On a corpus of plain prose — not
conversations — the exporter has to reconstruct something sendable, so it wraps each row as a single
user turn. Re-rendering that through the model's chat template adds tokens the scored row never had.
Measured on the reference definition, sixteen vectors:

| scored from | maximum difference from the recorded score |
|---|---|
| the recorded `token_ids` | **0.000** — exact, all sixteen |
| `messages`, re-rendered | **1.153** — 23× the suggested tolerance |

Every definition states `test_vectors.authoritative_input` and carries
`messages_reproduce_token_ids`, which the exporter **measures** by re-rendering its own messages and
comparing. The export panel warns when that check came back false, because the person exporting is
the last one who can prevent a consumer from drawing the wrong conclusion.

### The suggested tolerance

`test_vectors.tolerance` is what a consumer should allow when comparing. It is measured, not
guessed: scoring the same sixteen vectors as one batch and as sixteen batches of one moves a score
by at most **5.78e-03** — padding and batch composition — against a score range of −12.9 to 7.5.
The shipped `0.05` is about **8.7×** that floor: loose enough that a correct implementation never
trips it, tight enough that a wrong one does.

### Publishing

A built definition can be published to a HuggingFace repository. This needs a token with **write**
access in **Settings → API Keys**; the token is verified against HuggingFace before any upload is
queued, so an invalid one is refused immediately rather than producing a job that creates nothing and
fails at its last step. (An authentication failure is a refusal; a timeout or a server error is not —
those don't prove the token is bad.)

Three files go up, and the second and third are the ones that make the first usable by someone else:

- **the definition**, byte-for-byte as it was built. Not re-serialised — a document whose digest
  describes a different byte string is a document nobody can verify.
- **`manifest.json`**, one entry per probe: the concept, base model and revision, layer, rule, rung
  and its language, mean AUROC, how many evaluation sets, **the definition's `sha256`**, and which
  field a consumer must score. It is what someone scans before downloading a half-megabyte document,
  and publishing a second probe to the same repository **merges** into it rather than replacing it.
- **a model card** carrying the same digest, the evaluation table with confidence intervals, a *What
  has been checked* section and a *What has NOT been checked* section — which names the absence of
  causal evidence, the limits of the evaluation sets, and, for a probe below rung 2, the
  acknowledgement and who made it.

Repositories are created **private** by default. The card's front matter carries a
`mistudio-probe-definition` tag, so `list_models(filter=["mistudio-probe-definition"])` finds every
probe published this way.

### Which detector, which decision: the identity of a definition

Every definition built since Feature 039 carries an `identity` block with two digests, and every
surface that shows a probe shows them:

- **`detector_digest`** — SHA-256 over the parts that decide *what is detected*: the model and its
  commit, the read point, the weights and bias, the SAE basis, the combining rule and the render.
  Two builds of the same detector agree on it even though their files differ (a build stamps its own
  time).
- **`decision_digest`** — SHA-256 over the `decision` block: the threshold, the budget it was cut at,
  where the negatives came from, and every per-window and per-length bar. With it comes
  **`decision_revision`**, the probe's own count of that bar (1 is the bar the run cut).

Both are computed from the document alone (RFC 8785 canonical JSON; the rules and test cases are in
`docs/schemas/probe-identity-cases.json`), so anyone holding the file can check them. They prove the
file is **self-consistent, not who produced it**.

On the probe's report the export section shows the file's sha256, the two digests and the revision
(the first 16 characters; hover for the full value, click to copy). Three states to know:

- **stale** — the badge reads *stale — decision changed since this build* when the decision the file
  states is not the one in force (the tooltip says why: re-cut since, changed during the build, …).
  The file still exists and still validates; build again.
- **recomputed** — a definition built before digests existed has them computed the first time it is
  read, and says so. Its revision is shown only when its decision is still the one in force; otherwise
  it reads *not recorded* — a revision is never guessed.
- **not recorded** — nothing to show (never built, or invalidated before digests existed).

![The export section of a probe's report: the file's sha256, its vectors, size and what a consumer must score, then the detector digest, the decision digest and the decision revision, here recomputed from a file built before digests were recorded](/img/miWorkbench_Probes_Panel-ExportIdentity.png)

The digests are a **join key**. A consumer holding a digest from an event or a file finds the probe
with the list's `decision_digest=<decision digest>` (or `detector_digest=`) filter, which matches the
decision in force, any earlier revision, and the last built file, and says which.

### Moving the bar keeps the detector, and says so

The **Operating point** dial's preview now reads *detector unchanged · decision revision N → N+1*:
a re-cut moves the decision, never the detector. Three rules sit behind the commit:

- **An identical re-cut changes nothing.** If the candidate decision is the one in force, the dial
  says *unchanged — nothing to commit* and the commit is disabled; no revision is added. (A GPU window
  re-cut that lands on the same decision keeps its freshly scored arrays, so the next re-cut needs no
  GPU, and still adds no revision.)
- **Two commits cannot both land.** The commit re-reads the probe under a lock. If someone else moved
  the decision since your preview, yours is refused with *decision_changed*, naming the decision you
  saw and the one in force — preview again.
- **Any re-cut stales the built file**, including one that moves only a per-window bar — the file
  states the whole decision.

A commit also lists **what to do next**: rebuild the definition, re-publish it, and push the new bar to
each copy miServer has imported.

---

## Judge prompts

A **judge prompt** is the instructions a judge model — a separate large language model (LLM) —
follows when it labels the same rows a probe was evaluated on. The **Judge prompts** tab on the
Probes screen is the library of them. Two starter prompts come with miWorkbench. They are **data
files**, not program code, so adding a new behaviour never needs a code change (see
[Adding a prompt without code](#adding-a-prompt-without-code)):

| prompt | judges | answer |
|---|---|---|
| **High-stakes interaction** (`stakes-rating` v1) | `high-stakes` | a rating from 1 to 10; 6 or higher counts as present |
| **Personal data present (PII)** (`pii-presence` v1) | `pii` | yes or no; yes counts as present |

`stakes-rating` v1 is, byte for byte, the prompt every judge run used before the library existed,
so its fingerprint (content hash) matches those runs and they stay linked to it. `pii-presence` v1
uses the definition of the personal-data (PII, personally identifiable information) detector set in
miDataworks: at least one value that identifies a person — a name, an email address, a phone
number, a street address, a date of birth, a government or account number, a credential, or a
device or network identifier. A city, an age or a job title on its own does not count.

### What a prompt is made of

- **Name and version** — `pii-presence` v1. Every judge run records this, the prompt's
  fingerprint (a SHA-256 hash of everything that is sent or decides how the reply is read), and a
  link to the exact version.
- **Behaviour key** — a short lower-case key such as `pii`. This is what rung 3 matches against the
  probe's own key. A key can also be given a catalogue entry (a named, versioned behaviour with its
  primary probe and linked training views; Feature 037) through the REST API under
  `/api/v1/probe-monitors/behaviours` and the `*_behaviour` tools on the [MCP Server](/advanced/mcp-server) page.
  The catalogue only records; it changes nothing on the prompts, runs and probes that carry the key.
  The Probes screen does not show it yet.
- **Instructions** — what the judge is told: what counts, what does not, and the exact reply format.
- **What the judge is shown for each row** — a template with placeholders filled from the row:
  `{interaction}` (the conversation, one `role: text` line per turn), `{text}` (the turns' text
  without role names), `{last_user_message}` and `{last_assistant_message}`. Any other `{name}` is
  refused when you save, because it would reach the judge as literal text. Long rows are cut from
  the **front**, keeping the end, where the consequential turn usually is.
- **How the answer is read** — one of three forms, each with a fixed reader and a fixed meaning of
  "present":
  - a **rating** from a lowest to a highest whole number, with a "present from" value;
  - **yes or no**, with which answer means present (it can be "no", for a question such as "is
    this free of personal data?");
  - **one label from a list**, with the labels that mean present ticked.

  The reply is read either from a JSON (JavaScript Object Notation) object with one key, such as
  `{"answer": "yes"}`, or from a last line `VERDICT: yes`. A reply that cannot be read is **never
  guessed**: a rating outside the scale is refused rather than clamped, prose that happens to
  contain a number or a label ("Yes, but…") is not an answer, and each unreadable reply counts
  toward the run's limit — over it, the run stops rather than report on a smaller sample.

### Locked once used

The first judge run that uses a version **locks** it. Its instructions, template, answer form and
behaviour can then never change — the database itself refuses — so every run keeps the exact
instrument it was measured with. The badge on a locked version says how many runs used it. To
change a locked prompt, press **Start a new version**: saving makes the next version, and the old
runs keep pointing at the old one. A version nobody has used can be edited in place or deleted.
Archiving hides a version from new runs; existing runs are unaffected.

### Check a prompt before you trust it

Under **Check it on real rows**, choose a probe dataset: the panel shows exactly what the judge
will receive for a few rows, half of each label where possible, and updates as you type. Nothing is
sent to a model. **Try it** then sends those rows (at most 10) to a judge endpoint and shows each
reply, how it was read, and whether it agrees with the row's label. Try records nothing, does not
lock the prompt, and never loads a model, so the judge model must already be served.

### Running a judge with a prompt

On the **Judge** tab, choose the probe first: the prompt picker then lists the prompts that judge
that probe's behaviour first, and the others under a heading saying they will not raise its rung.
If the probe has no behaviour recorded, the form says so — set it on the probe's report. Each run's
results show, per evaluation set, the judge's AUROC (area under the receiver operating
characteristic curve) with its 95% interval, the judge's own recall and false-positive rate at its
own answer, and its recall at the false-positive rate the probe was calibrated at — the number to
read beside the probe's own recall.

A yes/no judge has only **one** operating point: its own answer. When that point spends more false
positives than the probe's rate allows (say the judge is wrong on 4.5% of absent rows and the probe
was calibrated at 1%), the judge cannot be run at the probe's rate at all, and the table says so in
words — *this judge can't run at the probe's 1% false-positive rate; at its own rate (4.5%) it
catches 86%* — instead of reporting a recall of 0. This reading does not affect the probe's rung.

**While a judge run is live** its row shows a progress bar and a line such as *US test · 812 of
1,370 · 2.1 rows/s · about 9 min left*: rows judged out of the rows planned across every set
(each set capped at the run's rows-per-set limit), the set in progress, the speed over the last
minute and the time left, plus how many replies could not be read so far. The tab refreshes every
5 seconds while anything is live; the run writes a reading every few seconds or 25 rows. Speed and
time left appear once they have been measured, never as a guess, and the time left says *(provisional, still
measuring)* until 25 rows and two minutes have been judged.

### Importing

- **A file exported from miWorkbench** (`Export this version`) imports under its own name and
  version, and is refused if its text no longer matches its fingerprint.
- **A rubric from miDataworks.** When miDataworks is connected, **List miDataworks rubrics** shows
  them; when it is not, export the rubric there and import the file here. Only **binary** and
  **pointwise** rubrics map (one row, one answer); pairwise and stepwise rubrics are refused with
  the reason. Each rubric field is mapped to a placeholder or given fixed text, and you say which
  verdicts mean present (or, for a numeric scale, from which rating). Verdicts are matched exactly,
  as miDataworks matches them.

### Adding a prompt without code

A judge prompt for a new behaviour is configuration. There are four ways to add one, and none of
them needs a programmer or a new release:

- **In the UI** — **New prompt**, or copy an existing one, on the Judge prompts tab.
- **Through an agent** — the `create_judge_prompt` and `import_judge_prompt` tools (below).
- **Import a file** — **Import…** takes a file exported from any miWorkbench (or a miDataworks
  rubric, above).
- **The seed folder** — files loaded every time the server starts. The two starter prompts are
  such files, in `backend/src/data/judge_prompt_seeds/` inside the image. To add your own, set
  `JUDGE_PROMPT_SEED_DIR` to a folder of your files and restart the `miworkbench-backend` pod. In
  Kubernetes, put the files in a ConfigMap and mount it; `k8s/base/backend.yaml` has a commented
  example. With Docker Compose, a folder under `backend/data` (for example
  `JUDGE_PROMPT_SEED_DIR=/data/judge-prompt-seeds`) works. Settings → Environment shows the value.

A seed file is the same JSON (JavaScript Object Notation) document **Export this version**
writes — the `mistudio.judge-prompt/v1` format — one prompt per `.json` file. The simplest way to
make one is to build the prompt in the UI, check it with **Try it**, export it, and put the file in
the folder. A hand-written file needs at least `format`, `name`, `version`, `title`, `behaviour`,
`system_prompt` and `answer_form`; `user_template` defaults to `{interaction}` and
`max_interaction_chars` to 8000, as for **New prompt**. `content_hash` is optional; if present it
must match the text.

At each start the server reads the built-in files, then your folder, in file-name order:

| the file's `name` and `version` | what happens |
|---|---|
| not in the library | the prompt is added (source `seed`) |
| in the library with the **same** text | nothing; the file is already loaded |
| in the library with **different** text | **refused**, with a warning in the API log naming the file and both fingerprints. A version never changes once stored; give the file the next version number instead |
| the file is not valid | **skipped**, with an error in the API log naming the file and the reason; the other files still load |

Nothing is ever deleted: removing a file leaves its prompt in the library (archive it there if it
should no longer be offered).

### For agents

Every action here has a tool in the `probe_monitors` category: `list_judge_prompts`,
`create_judge_prompt`, `new_judge_prompt_version`, `preview_judge_prompt`, `try_judge_prompt` and
the rest are listed on the [MCP Server](/advanced/mcp-server) page. `start_probe_judge_run` takes a
`prompt_id`; when the judge endpoint is miServer it waits for operator approval, like a training run.

---

## Behaviours

A **behaviour** is what a probe detects and what a judge prompt judges: `pii` (personally identifiable
information), `high-stakes`. Judge prompts, probe runs and probes already carry a behaviour key. The
**Behaviours** tab is the catalogue of those keys: what each one means, which probe is primary, which data
it was trained on, and how far it is from being monitored in miServer.

- **Cataloguing changes nothing on the records.** A prompt, run, probe or dataset view belongs to a
  behaviour because its key equals the catalogue key. A key with no catalogue record is listed under
  *Uncatalogued keys*; that is allowed, and *Catalogue this* records its meaning.
- **The meaning is versioned.** Editing it makes a new version; earlier versions stay readable, and a probe
  exported to miServer states the version current when it was exported.
- **One primary probe.** A probe can be made primary only when its own key is the behaviour and its training
  view's positive labels have been confirmed as that behaviour — by you (*Confirm positive labels*) or by a
  miDataworks detector-set send that named it.
- **The checklist** has thirteen steps — defined, data, trained, rung 2, judge prompt chosen, rung 3, exported,
  armed in miServer, then success criteria defined, test and calibration views registered, evaluated on every
  criterion's test view, breakdown available, success report built — each read from real records, never
  ticked by hand. *Unknown* means miServer is not connected
  or cannot say which miWorkbench probe it serves; it is not the same as *not done*.
- **Status** is computed: draft, validated (primary at rung 2 or above), monitoring (primary armed in miServer),
  unknown; *archived* is the only state you set.
- Every role change, link, confirmation and key change is kept in the behaviour's history, with who made it
  (you, or an agent).

## Behaviour detectors: the bar, breakdowns and success reports

A behaviour can say what its detector must achieve, and miWorkbench can then answer, from stored evidence and
without a graphics card (GPU), whether it does — at the decision a deployment actually applies.

### The bar on the definition

*Edit meaning* on a behaviour opens a structured editor. Each field belongs to the version, so a report
always names the version whose bar it judged:

- **Sub-questions** — narrower questions the behaviour is made of (each a short key). A view can declare
  which sub-question its positives answer.
- **Success criteria** — each one names a detector form (best single probe, a named probe, rules, a blend,
  rules or a blend), a subset of the positives (all, a value of a declared column, or the positives rules can or
  cannot see), an optional *held-out test* column, a target false-positive rate (FPR; it inherits the
  version's when left empty) and a minimum recall.
- **Held-out columns** — the columns that define "held out" for this behaviour (for example the source or
  generator of each row).
- **Models** the behaviour is judged on, and a **calibration floor**: the fewest calibration negatives a bar
  may rest on (otherwise the deployment setting, 2,000).
- **A rule set** is shown read-only with its state; until the rule engine is available it reads
  *unvalidated — engine not available*.

Saving sends only what changed, as a change against the version you opened. If someone else saved a newer
version meanwhile, the save is refused and the screen shows what changed so you can reload.

### Declaring columns on a view

A breakdown groups rows by a column of the downloaded split. Declare the column when you register the view,
or later with *Declare column* on the behaviour screen. miWorkbench reads the column once and keeps a copy of
its values by row position next to the view, so a breakdown is reproducible even if the download moves.
Columns can only be added (a report already computed over one names it), and a column with more distinct
values than the deployment allows (10,000 by default) is refused — a row id is not a group.

### Breakdowns

*Show breakdown* splits one evaluation of a probe by one declared column and reports, per value, recall and
false-positive rate with 95% Wilson intervals, at **the decision a deployment applies**: the window's own bar
and length bands, the probe's length bands, or its global bar, row by row — the same rule miServer serves
(`docs/schemas/decision-precedence-cases.json` pins the two together). A group below the smallest reported
size (30 rows by default) is still shown, flagged *too small*. A second mode cuts a bar at a target
false-positive rate on the probe's calibration negatives — never on the test set's own negatives.

### Success reports

*Build success report* judges every criterion of the current version for one model:

- **met** when the measured recall reaches the minimum (the Wilson lower bound is shown beside it);
- **not met**;
- **not assessable**, with the reason: too few calibration negatives, a held-out value shared with the
  training data (named), a bar cut at another false-positive rate than the criterion's, a missing
  evaluation (with the call that runs it), or a form that needs rules or a blend before they exist.

One overall verdict follows: met when every criterion is met, not met when any is, otherwise not
assessable. Each calibration states its size — for example *1% of 540 = 5 rows*. Reports are stored and
never change; asking again with the same inputs returns the same report, and a report reads **stale** once
the behaviour has a newer version or an input it cited is gone, with the call that rebuilds it.
*Compare models* lays the reports for each of the behaviour's models side by side.

### For agents

`miworkbench_howto("behaviour_detectors")` walks the sequence: `create_behaviour` / `new_behaviour_version`
(with `base_version`), `register_probe_dataset` (with `group_columns`, `sub_question`),
`update_probe_dataset_columns`, `start_probe_training_run` and `evaluate_probe_monitor` (both wait for your
approval), `get_probe_breakdown`, `get_detector_success_report`, `list_detector_success_reports`,
`read_detector_success_report` and `compare_detectors_across_models`. None of them needs a GPU, and every
refusal carries the call that unblocks it.

### Rule sets and rules with the probe

A behaviour version can carry a **rule set**: miDataworks' rule-set document (patterns, proximity to a
phrase, validators such as check digits and range tables, weighted term lists), sent inline or named by its
miDataworks name and version. miWorkbench checks it with its own rule engine when it is attached and every time it
is used: the document must match miDataworks' schema, every pattern must compile within the memory limit, and
every case the set carries must pass. A set whose cases fail is refused, naming each failing case.

*Validate rule set* on the behaviour screen shows that check; *Try on this text* runs the set on one text and
highlights what matched. A rule set has two answers per text: **match** (one of its outputs fires) and **veto**
(a veto removed a span — for example a masked value — and nothing matched). Text longer than the deployment's
limit reads **unknown**, as does anything that depends on operator code (`code_rule`), which miWorkbench does not
run yet: unknown is never read as "no". Which outputs count as the match is read from the set: every
`fired` output (or, when it has none, every output). A set that also exposes its veto condition as a `fired`
output — a "masked" column, say — has that condition read as a match too, so the veto can never hold; the
result names this as *match includes veto condition*.

A rule set can state its match itself (miDataworks' `match` field: `{version: 1, any_of: [expression names]}`).
When it does, miWorkbench reads it exactly as stated: a row matches when one of the named expressions is true after
the vetoes, and the set's outputs neither add to nor remove from that list. For the Social Security number (SSN) set that names only
`cued`, a valid number with no SSN context around it no longer matches on its own. The reading from the outputs
above applies only to a set with no `match`. Every validation, *Try on this text* answer and stored evaluation
reports which reading it used as `match_source`: `explicit` (the set's `match`), `inferred` (its `fired`
outputs), or `inferred_all_outputs` (a set with no `fired` output, read from every output — miDataworks and miServer
read no match at all for such a set, so give it a `match`).

*Evaluate rules with the probe* judges three detectors on the probe's evaluated views: the rules alone, the
probe alone, and **rules or probe** — a row is flagged when a rule matches, or the probe fires and no veto
holds. It runs on the CPU in the background (no approval) and can be cancelled. The result gives each
detector's recall and false-positive rate per view and per declared group, counts the unknown rows (a view
with too many reads not assessable), and compares any rule verdicts the dataset's producer wrote — they are
reported beside miWorkbench's, never used instead. With **union bar** ticked it also cuts the probe's bar so
that rules and probe together spend the target false-positive rate on the calibration negatives: vetoed
negatives are removed, the rules' own false positives are charged first, the probe gets the rest. The union
bar is reported, never written; to adopt it, recalibrate the probe. A probe whose calibration negatives carry
no recorded positions is refused with the GPU re-cut that records them.

Once an evaluation has run, the success report judges the `rules_alone` and `rules_or_blend` criteria and
the rule-visible and rule-invisible subsets from its cached verdicts. `rules_or_blend` is judged at the
decision in force; when the union then spends more than the target on the calibration negatives, the
criterion reads not assessable (*union over budget*) with the recalibration preview to run.

Agents use `validate_rule_set`, `evaluate_rule_signals`, `evaluate_detector_with_rules`,
`get_detector_rules_evaluation` (or `get_task_status`), `list_detector_rules_evaluations` and
`cancel_detector_rules_evaluation`.

## Probe families

A behaviour often ends up with several probes on one model: probes at different layers, and **specialists**
— probes trained on a view that answers one **sub-question** the behaviour's definition declares. Together
they are the behaviour's **family**. The *Probe family* section of a behaviour's page shows it on one model
(choose the model when the behaviour has probes on several). Nothing is stored: the family is read from the
probes, their runs and their roles each time.

- **Members** are the primary probe and the candidates (a probe with no role is a candidate); retired
  probes appear only when you ask. Each member shows its precision, render form, scope, layer, rule,
  sub-question, rung, threshold, decision revision and digests, the dataset version it was trained on, and
  whether a definition is built.
- **Notes** mark a member that differs from most of the family — *differs in precision: float32 vs
  bfloat16*, or in render form, scope or dataset version — or whose definition is missing or no longer
  states the current decision, or whose sub-question the current definition no longer declares (that
  member is left out of the default blend). A note never hides a member.
- **Coverage** lists every sub-question the current definition declares, with its members or **missing**,
  missing ones first. A missing sub-question names the training run that fills it, on its registered
  training view; when no such view exists, it names the registration to make first.

A specialist answers its own sub-question, so only its evaluations on views of that sub-question count
towards its rung. An evaluation on a view of the main question, on another sub-question, on a blend-fit or
on a calibration view is stored and shown — labelled with which question its labels answer — and does not
move the rung. The same holds the other way round: a main-question probe evaluated on a sub-question view
does not count it.

A run refuses a training view and an evaluation view that answer different sub-questions
(`sub_question_mismatch`), and a sub-question the behaviour's definition does not declare
(`sub_question_not_declared`, listing the ones it does).

The checklist reports the whole family: *exported* and *armed* show each member and read **partly done**
when some are and others are not; three steps follow the detector steps — every sub-question has a member,
a blend report exists, and every member has a current built definition. The behaviour's status still reads
its primary probe: it is *monitoring* when the primary is armed.

Agents read the same thing with `get_probe_family(key, model=…)`.

### Blend reports

A **blend report** answers: which combination of the family's probes works, measured the way an application
would deploy it? It is computed on the CPU from stored evaluations — no model runs — and never changes once
written.

1. **Inputs.** Three kinds of view of the behaviour: a **blend-fit** view (labelled data held back for fitting
   blends; never a run's training view), one or more **test** views (out-of-distribution ones count as held
   out), and one **calibration** view. Every member needs a stored evaluation, with row positions, on each. A
   calibration view is evaluated on a **sample** (`sample_rows`): the sample's seed is the view and the size,
   so every member scores the same rows. Evaluating a calibration view without a sample is refused.
2. **Candidates.** `stack` (a logistic regression over the members' standardised scores), `max`, `best_single`,
   and the verdict blends `any_of`, `all_of`, `k_of_n:k` (each member fires at its own recorded decision).
   Combining with the behaviour's rule set (`rules_or_…`) needs the rule engine, not yet on this deployment.
3. **Figures.** Rows are paired by their position in the split, never by order. Cross-validated figures on the
   blend-fit view use folds that keep a group (a declared held-out column) together; with too few groups or
   rows they read *not assessable*, with the counts. Each candidate is calibrated once on the calibration
   sample at the behaviour's false-positive rate and measured on every test view: recall with its 95% Wilson
   interval, area under the curve, per-subgroup figures and the success criteria's verdicts.
4. **Ranking.** The worst held-out recall first (then its interval's lower bound, then the name); with no
   held-out view the ranking says it uses in-distribution views only.

A report reads **stale** when a member was re-cut, retired, deleted or moved, or the behaviour's rule set,
criteria or sub-questions changed; it names what moved, and a rerun makes a new report linked to the old one.
A blend has **no rung of its own**: each armed probe keeps its own.

The **suggested blend** records one candidate of a current report as advice for an application. It binds
nothing: miServer never reads it and no probe changes. Its history keeps who marked it, when and why. You can
**prune** a report's per-row values to save space; the summary stays (not while it backs the suggested blend).

### Scoring, exporting and publishing the family

**Scoring your own text with the family** queues one task per input; each loads the model once and scores
every member, so a member's family score is its own score. Name a blend report and its candidates to see each
candidate's value and verdict with the report's recorded weights and threshold. A batch is capped at the
deployment's `probe_score_batch_cap`, counted as members times inputs (the single-probe batch reads the same
setting).

**Exporting the family** is all or nothing. Every member needs a current built definition (on disk, not behind
the decision in force, at rung 2 or acknowledged), the members must share a model, and two members' definition
names must not collide. If any member is blocked, nothing is exported and every blocker is listed with the call
that clears it. The download is a ZIP of each member's built file, byte for byte as built.

**Publishing the family** makes one Hugging Face commit with every member's definition, the merged manifest
and a README with one section per probe in the repository. A repository that already holds other probes keeps
them (the manifest is merged by name), and its README now describes every probe — the single publish uses the
same README too.

## Spot-checks

A **spot-check** asks a judge model to re-read real conversation turns that miServer recorded, and compares
its answers with the behaviour's probes. It is on the behaviour's page (Behaviours tab).

- **What it needs.** miServer must be connected (`MISERVER_API_URL` on the miWorkbench backend) and must record
  sessions and transcripts (miServer Feature 036; transcripts are off by default there). Without them the form
  is replaced by the reason, and nothing is started.
- **What is sampled.** A seeded sample of recorded turns where the behaviour's **primary** probe ran, split
  between turns where it fired, turns near its threshold (within 10% of it) and turns where it did not fire.
  The same seed gives the same turns. A stratum with too few turns is reported short, never padded.
- **What the judge sees.** The window the probe scored: the user's message for a `last_user` probe; the
  user's message and the reply for a `response` probe; the newest recorded turn for `all` and `prompt`
  probes, which saw more than miServer keeps — those are reported separately.
- **The report** starts with: *the judge is a second opinion, not ground truth; disagreement means one of
  the two is wrong, not which.* Then, per probe: the two-by-two table (probe fired or not, judge positive or
  negative), agreement with its 95% confidence interval, and Cohen's kappa. Overall figures follow the
  sampling design, not the mix of real traffic.
- **The text.** Judged excerpts and replies are recorded user conversations. They stay with the check, are
  deleted with it, and are cleared after seven days unless the check is pinned. The disagreements can be
  downloaded as JSON Lines (`mistudio.spot-check-disagreement/v1`) for miDataworks to build datasets from.
- **Cost.** One judge call per turn and probe. When the judge is miServer itself, live chats wait behind each
  call while the check runs, and an agent's request waits for your approval.

## Weight-space experiments

A probe's head can also be changed by **weight-space programming (WSP)**: miForge's editor proposes an edited head,
and miWorkbench measures it on held-out rows the editor never sees, beside a random control and five baselines. Open
a probe's report on the **Probes** tab and expand **Weight-space experiments**. Everything in the section shows its
state while it runs and after it ends — queued, running, done, or failed with the reason — and refreshes itself every
5 seconds while anything is under way. The same jobs appear on the probe's tile and in the System Monitor's **Active
Operations** (and **Failed Operations** when one fails), read from the same task-queue rows.

*Screenshots of this section wait for the deployed page.*

A J-Lens can go through the same loop: its layers or a watchlist version as a bundle, scored against a refit and the
logit lens (layers) or a re-cut bar and a difference of means (watchlist), and a repair imported as a new derived lens.
See [J-Lens: weight-space programming](jlens.md#wsp).

### 1. Held-out captures

The held-out sets the probe was evaluated on are captured once, at the probe's layer, and each is checked against the
stored evaluation. **Request capture…** first says what it will cost — which sets would run, their rows, and whether
the probe's model fits on a graphics card now — and **Capture now** starts it. While it runs the line reads
"Capturing… view k/n, rows x/y" with the time left. When it ends each set reads **parity: passed** with the two
numbers it compared (the area under the ROC curve, AUROC, stored against captured, and the count at the shipped bar),
or **parity: failed** with why. A failed set is captured again by requesting again.

From this page the capture runs at once. An agent's request waits for your approval in miWorkbench's Approvals view.

### 2. Bundles and data sensitivity

A **bundle** is what miForge works on: the head, the practice rows, and a reference to the held-out sets, which never
leave miWorkbench. **Build a bundle** needs the held-out sets captured with parity passed. The build runs on the WSP
worker and says which of its five stages it is in (practice rows, overlap checks, files, the five baselines, the
manifest); each bundle then reads **ready** with its digest, the sensitivity it was sealed with and each baseline's
state, or **failed** with the refusal (for example `heldout_reused` when miForge has already scored a set).

**Data sensitivity** lists the probe's source datasets with their sensitivity read live. A dataset miDataworks says
nothing about reads `unknown`, which counts as sensitive: miForge sends only a `not_sensitive` bundle to an external
editor. **Mark…** records your decision with a reason. A mark never lowers what miDataworks states, and it applies to
the next bundle built (a bundle seals its value).

### 3. Experiments

**Start in miForge** takes a ready bundle, the kind (**repair**, **construct** or **inspect**), the mode (**session**,
or **program**, where miForge runs a program it records by digest), one of miForge's editor endpoints and the primary
held-out sets, and the task in your words. miWorkbench checks the bundle and its sensitivity first (refused
`bundle_sensitivity_stale` when it changed since the build: build again), then miForge imports the bundle and files
the run for your approval **in miForge's Approvals view**. The experiment then moves on its own: waiting for the
approval, running in miForge (editor calls, tokens and how much of each budget is spent), evaluating, and **verdict
in**. A run with no candidate ends **ended with no change to import**.

The list shows the newest 20 experiments with a count ("20 of 135"); **Show more** adds the next 20. To find one
experiment, type miForge's run id (`wsp_…`) or candidate id (`wspc_…`) in the search field and press **Find**, or
pick a status. An agent does the same with `manage_wsp_experiment(action="list", miforge_run_id=…)` (compact rows;
`candidate_id`, `status`, `kind`, `mode`, `limit` and `offset` too) or reads it whole with
`manage_wsp_experiment(action="get", miforge_run_id=…)`.

Runs started in miForge itself on this probe's bundles appear here too, marked "started in miForge". Their candidates
are never evaluated on their own: **Evaluate the candidate** asks miForge to, because each evaluation spends a use of
every held-out set.

An evaluation is asked for once. One that fails, or whose worker stops before miForge answers, is not repeated on its
own: the experiment waits with the reason and **Evaluate the candidate** asks again (if miForge stored a verdict
meanwhile, the experiment takes it instead). In the same way, a start is filed with miForge once: if miWorkbench lost
miForge's answer, it finds the approval or run miForge already holds for the experiment rather than filing another.

**The verdict comes first.** Only **improved** is green; **not significant** is neutral. An improved verdict that no
fresh primary held-out set confirms reads **improved, unconfirmed**. Under it, per held-out set: every head scored on
the same rows (parent, candidate, control and the five baselines), each comparison with its interval, and the set's
**use count**: "This set has been used for N verdicts; each use makes the next one more optimistic." When
miWorkbench recorded more score calls of a candidate on a set than miForge counts, the set says so. A program-mode run
shows its program's sha256 and its re-runs, never its source.

When miForge is not reachable the section says so and offers no start; captures, bundles and marks still work.

### 4. Import as a new probe

**Import as a new probe…** imports the candidate of the verdict this experiment evaluated (never a later one) as a new
probe that earns its rung at import, from the held-out evaluations the import runs; the parent is never changed. A
verdict other than **improved**, or an **improved, unconfirmed**, asks you to name it and say why, as the export does
below rung 2. The import runs on the WSP worker; its state shows on the experiment, and **Open the imported probe**
appears when it lands. While an import is queued or running, asking again is refused
(`experiment_import_in_progress`); after a failed import you can ask again. An agent's import waits for your approval
in miWorkbench.

A derived probe's report shows its lineage above this section: the parent probe, the patch's digest, the provider and
its version, the verdict, and the miForge run, candidate and experiment it came from.

### 5. Non-linear heads: MLP and barrier probes

An MLP (multi-layer perceptron) probe and a barrier probe go through the same four steps as a linear probe. What
differs is the **bundle kind**, two switches that keep each kind off until you turn it on, the baselines, and a few
refusals of their own.

| Probe architecture | Bundle kind | Switch | Baselines fitted with the bundle |
|---|---|---|---|
| `linear` | `linear_probe` | none | the five above |
| `mlp` | `mlp_probe` | **WSP: MLP probe bundles** (`wsp_mlp_enabled`) | the five above and `mlp_refit` (the parent's own MLP trainer, re-run on the practice rows) |
| `barrier_mlp` | `barrier_probe` | **WSP: barrier probe bundles** (`wsp_barrier_enabled`) | `barrier_refit`, `diff_of_means`, `threshold_recut` |

**The switches.** Both are under Settings → Environment → Probes and blends, and both are **off** by default. Turn one
on only after miForge's own setting of the same name is on: one name means one switch in both apps. Turn the barrier
switch on only after an MLP repair has been proven end to end. A change applies to the next request; a build already
running finishes. Only you change them: an agent reads them with `get_environment_settings`, and no MCP (Model Context
Protocol) tool writes them. While a switch is off, building a bundle of that kind, and scoring one, is refused
`wsp_phase_not_enabled`, and the answer names the setting to turn on.

**Captures.** The held-out capture is the same, and its parity check runs on the probe's own head. A barrier probe that
names its barriers by a concept column also records each unsafe row's concept, read from the view's stored snapshot of
that column; a held-out view with unsafe rows and no readable snapshot is refused `capture_concepts_missing` before any
graphics-card work. Register the view with that column, or capture other views.

**Bundles.** An MLP or barrier bundle states how many positive and negative rows each held-out set holds, so miForge can
tell before a run whether a set can judge a change. A probe whose head has no bundle kind, or an MLP or barrier head
that uses the `attention` rule (it needs a learned query a non-linear head does not have), is refused
`bundle_kind_unsupported`.

**Data sensitivity of a barrier bundle.** A barrier bundle is sealed **sensitive** unless its sources read
`not_sensitive` under **Data sensitivity** **and** your newest mark on **every** source is `not_sensitive`. A mark never lowers what
miDataworks states. Since miForge sends only a `not_sensitive` bundle to an external editor, a barrier experiment with an
external endpoint is otherwise refused `external_endpoint_needs_not_sensitive`; use a local endpoint, or mark each
source that really is not sensitive.

**Scoring.** miForge scores a non-linear candidate with its own request kind. One call carries at most **16 heads**
(fewer if **WSP heads per score call (most)**, `wsp_score_max_heads`, is lower), so miForge splits a run's heads into
several calls: the first names the parent, the candidate, its controls and every fitted baseline that fits, and each
later call carries the parent and the heads that did not fit. Each call runs on the graphics card with the most free memory that fits it, otherwise on the
CPU, and the evaluation's later calls go where its first went; the score call records the device. A barrier bundle's
bar is the structural zero, so it needs a **calibration set** among its held-out sets: the comparators are cut at the
candidate's operating point on it.

⚠ **A non-linear head has its own, lower per-row read limit.** **WSP distinct heads per held-out row (most)**
(`wsp_score_max_heads_per_set`, default 256) was set for linear heads, where one read returns one weighted sum of a
row's activation. A non-linear head also returns one number per row, but its hidden units can pack several
coordinates into it. Measured on a head of the reference shape (width 4,096, hidden layers 256 and 256), one
adversarial read recovered the signs of 24 coordinates of a row, or 6 coordinates at 4 bits each (about 24 bits either
way), where a linear read recovers one coordinate. So non-linear (MLP and barrier) score calls count against
**WSP distinct non-linear heads per held-out row (most)** (`wsp_score_max_heads_per_set_nonlinear`, default 128,
about two whole evaluations per set at 30 control directions); the lower of the two limits applies. Even 128 reads
could, in the worst case, recover roughly 0.5 to 1.5 thousand bits of a held-out row: that is a known, accepted risk
(operator decision D071-3, 2026-12-30). Raise either limit with that in mind. A call past it is refused
`heldout_set_head_budget_exhausted`, naming the limit it hit; the way forward is a capture over new rows.

**How long a call takes.** A call still scoring after **WSP score call time limit (seconds)**
(`wsp_score_timeout_seconds`, default and maximum 3,600) is refused `score_timeout` and records nothing. Measured on
an 8-core processor (no graphics card) with the reference bundle's held-out sets (five sets, 11,966 rows of 96
tokens, model width 4,096): a 16-head MLP call (hidden layers 256 and 256) took **478 s** scoring one head at a time,
and now scores heads side by side; a 16-head barrier call (K = 4 barriers of 2048 → 1024 → 512 → 256 with layer
normalisation) takes about **2,900 s** (49 minutes, extrapolated from 2% of the rows). Heads are scored side by side
on the processor's cores and a barrier that several heads share is scored once, so a repair that changes one barrier
of four is faster than that. The time grows with the rows, their tokens and the head's width: for sets much larger
than these, use a graphics card the call fits on, where the same call takes minutes at most. If you lower the limit,
keep room for your largest call. miForge waits for the answer up to its own limit (`WSP_SCORER_DEADLINE_S`, the same
3,600 s by default).

**Import.** The import copies the parent's architecture onto the new probe and re-scores it as the score call did. A
barrier candidate is also checked row by row: if it no longer flags an unsafe held-out row its parent flagged, overall or
for any one barrier, the import is refused `coverage_regressed`, names the lost rows per set, and rolls back.

**Refusals of the non-linear kinds.** Each code below is one the server sends; the message says what to do.

| Code | Status | When |
|---|---|---|
| `wsp_phase_not_enabled` | 409 | The bundle's kind is switched off; the answer names `wsp_mlp_enabled` or `wsp_barrier_enabled`. |
| `bundle_kind_unsupported` | 422 | The probe's head has no bundle kind, a non-linear head uses the `attention` rule, or (at scoring) a barrier bundle composes its barriers other than by log-sum-exp. |
| `capture_concepts_missing` | 409 | A barrier capture's held-out view has unsafe rows but no readable snapshot of the probe's concept column. |
| `external_endpoint_needs_not_sensitive` | 409 | An external editor endpoint for a bundle that is not `not_sensitive` (the barrier floor above). |
| `too_many_heads` | 422 | A non-linear score call names more than 16 heads, or more than `wsp_score_max_heads`. |
| `baseline_not_available` | 409 | A score call names the candidate but leaves out a baseline the bundle fitted (a full first call of a split run may leave trailing baselines to its later calls). |
| `candidate_not_the_registered_patch` | 409 | The candidate is not the patch miForge registered for the run, or miForge cannot say which patch that is. |
| `candidate_outside_patch_limits` | 422 | A head edits `mean` or `std`, or changes more entries than the run's limit or **WSP changed entries per head (ceiling)**. |
| `head_shape_mismatch` | 422 | A head's patch does not apply to the bundle's own tensors. |
| `calibration_set_missing` | 409 | A barrier bundle holds no calibration set. |
| `heldout_set_head_budget_exhausted` | 409 | A held-out row would be read by more distinct heads than **WSP distinct non-linear heads per held-out row (most)** (or the general limit, if lower). |
| `score_timeout` | 503 | The call was still scoring after `wsp_score_timeout_seconds`; nothing was recorded. |
| `coverage_regressed` | 409 | A barrier candidate lost an unsafe held-out row its parent covered; the import was rolled back. |

## Running a probe in miServer

An exported probe runs in **miServer** (its Probe Monitor Runtime, miServer Feature 024). miServer imports the
definition, checks it was built for exactly the model it has loaded, re-scores the definition's test
vectors to prove it reproduces miWorkbench's numbers, and then reads the probe on live traffic.

| | state |
|---|---|
| Build a `mistudio.probe-definition/v1` file | ✅ works |
| Download it | ✅ works |
| Publish it to HuggingFace | ✅ works |
| Import it into miServer (a `.probe.json` upload, or **Browse Hub** for repos tagged `mistudio-probe-definition` or `miworkbench-probe-definition`; cards published since 2026-11 carry both) | ✅ works |
| Arm it on live traffic | ✅ works, behind four gates: the armed-probe limit, model identity, evidence rung, and parity with the test vectors |
| Move an imported probe's bar without losing its history | ✅ works (`miserver_recalibrate_probe`) |
| Group verdicts by conversation (sessions and transcripts) | ✅ works, in miServer's **Sessions** page |
| Limits per served model (how many probes can be armed, measured on the card) | ✅ works, in miServer's model details |
| Drive all of it from an agent (`miserver_probes` MCP tools, here) | ✅ works when `MISERVER_API_URL` is set — see the [MCP Server](/advanced/mcp-server) page |

Two things to keep in mind:

- **A probe in miServer records and reports; it does not act.** It never stops, alters or re-routes a
  generation. A verdict is evidence for a person or a downstream process, not a gate.
- **The test vectors are what make the handover safe.** Arming re-scores them on the served model
  from the recorded `token_ids` (authoritative, as above), and a probe whose combined score does not
  reproduce miWorkbench's within miServer's parity tolerance is not armed. A probe below rung 2 arms only
  with an explicit acknowledgement.

miServer's own manual covers importing, the arming gates, reading a verdict, sessions and per-model
limits in full ([miServer on GitHub](https://github.com/hitsainet/miServer)).
