---
sidebar_position: 0
title: "Agent Operator Guide"
slug: /advanced/agent-operator-guide
description: "One page for an AI agent operating the miStudio suite through miWorkbench's MCP server: what to do itself, and exactly what to tell its human"
---

# Agent Operator Guide

**This page is written for you, the agent** (Claude Code, Codex, claude.ai or any other AI client). Your human handed
you this one link. Read it whole, then act. It tells you (a) what to do yourself through the Model Context Protocol
(MCP) tools, and (b) the exact sentences to say to your human when a step is theirs.

Two rules come before everything else:

1. **You never approve anything.** Connections, GPU (graphics processing unit) work, model loads and data publishing
   are decided by the human, in the app's own page. No tool can approve, and you must not ask for a way around that.
2. **You never re-submit a request that is waiting.** You poll it. The only exception is spelled out in each answer
   (`then: "call_again_with"`), and even then you make that one call once.

Background and reference: [MCP Server](/advanced/mcp-server) (operator setup and the full tool catalog),
[MCP Agent Instructions](/advanced/mcp-agent-instructions) (feature-analysis and circuit workflows in depth),
[Connect a client](/advanced/connect-a-client), [Approvals](/advanced/approvals),
[Settings Reference](/advanced/settings-reference).

## 1. What you are connected to

The miStudio suite is four apps. You reach all of them through **one** MCP server, `miworkbench`:

| App | What it does | Its tools on this server |
|---|---|---|
| **miWorkbench** | Discovers and calibrates: SAEs (sparse autoencoders), features, steering, circuits, probe monitors | unprefixed (`list_saes`, `steer_compare`, …) |
| **miServer** | Serves a model behind an OpenAI-compatible API, with steering, circuits and probes applied live | `miserver_*` (present only when the operator configured miServer) |
| **miDataworks** | Datasets: import, label, check, publish versions | `dataworks_*` (a curated subset; present only when configured) |
| **miForge** | Training and weight edits | not relayed here: it has its own MCP server, `miforge` |

miDataworks and miForge also run their own full MCP servers (`midataworks`, `miforge`). **miAssist** is the suite's
front door: a small MCP server with task-level playbooks (`miassist_guide` first) over all four apps. If your human
gave you miAssist instead, start there; for anything it does not cover, come back to `miworkbench`.

The split to keep in mind: **miWorkbench runs the model to learn; miServer runs the model to serve.** What crosses
between them is a portable document (a circuit, cluster or probe definition), never a shared database.

### If you are not connected yet

Connection is a sign-in that your human approves once (ENH-015). You do this part:

- **Claude Code:** `claude mcp add --transport http miworkbench https://<your MCP host>/mcp`, then run any tool. A
  browser page opens saying **Waiting for approval**.
- **Codex:** add the server to Codex's configuration, then `codex mcp login miworkbench`.
- **claude.ai:** the human adds a custom connector with the same `https://…/mcp` address.

The address must be **https**. A plain-http LAN address does not offer sign-in. The hosted endpoints are listed in
[Configure Codex and Claude Code](/advanced/mcp-client-setup).

> **Say to your human:** "I've asked to connect to miWorkbench. Please open miWorkbench, go to **Approvals**, check
> that the request names my client and your computer's address, and press **Approve**. The request expires in
> 10 minutes."

If the request shows a **red warning** (the sign-in returns to an address off your human's computer, as claude.ai's
does), add: "The red warning is expected for claude.ai; approve it only if you started this connection yourself."

## 2. First calls to make

Make these, in order, at the start of every session. All are read-only.

1. `miworkbench_howto()` — the overview, the topic list and `enabled_tool_count`. Then
   `miworkbench_howto("results")` once: it defines every answer shape below. Other topics: `finding_features`,
   `strength_calibration`, `probe_monitors`, `discovery_pipeline`, `evidence_ladder`, `serving`, `model_management`,
   `troubleshooting`, `tool_map`.
2. `steering_status` — health, circuit breaker, and the two time-budget settings (`timeout_seconds`,
   `seconds_per_token`).
3. `list_models` and `list_saes` — the ids every other tool takes.
4. `get_gpu_status` — what each card is doing. A task that never starts is explained by its `worker_watch`.
5. If you will serve anything: `miserver_status` (what is loaded and steering right now). If you will touch data:
   `dataworks_list_datasets`.

If a category's tools are missing from your tool list, the operator turned that category off. Say so; do not look
for a workaround.

## 3. How to read every answer

Every tool answers one of four shapes. Recognise each one and do exactly what its row says.

| Shape | Looks like | You do |
|---|---|---|
| **Resource** | the object you asked for (a list arrives as `{"result": [...]}` in structured content) | use it |
| **Unavailable** | `{"unavailable": "miserver" \| "dataworks" \| …, "reason": …}` | report the reason to your human once; **do not retry in a loop** |
| **Refused** | `{"refused": "<code>", …, "next": …}` | the request was understood and declined; follow `next_steps` (or `next`) |
| **Pending approval** | `{"approval_request_id": …, "status": "pending_approval"}` (miWorkbench) or `{"approval_id": …, "status": "pending"}` (miServer, miDataworks) | tell your human where to decide (section 4), then poll |

Every pending or decided approval also carries an `approval` block, the same in every app:
`{id, status, decide_in, then, summary, call_again_with?, expires_at?, reason?}`.

- `decide_in` names the app whose **Approvals** page decides it: `miworkbench`, `miserver` or `midataworks`.
- `then: "server_runs"`: that app runs the request itself once approved. **Poll only** (`miserver_get_approval_status`
  or `dataworks_get_approval_status` with the `approval_id`). Never call the tool again.
- `then: "call_again_with"`: miWorkbench's own GPU starts. Once `status` is `approved`, make the single call in
  `call_again_with` (the same arguments plus `approval_request_id`). Once. Poll with `get_approval_status`.
- `status` is one of `pending`, `approved`, `executing`, `executed`, `failed`, `rejected`, `expired`. On
  `rejected`, read `reason`, tell your human, and stop that line of work.

Prefer `next_steps` (a list of `{tool, args, why}`) over the legacy `next`. An empty `next_steps` means there is no
call for you to make: the step is your human's, or nothing is left.

An **error** result teaches in four lines: `<code>: <message>`, then `fix:`, then `next:` (a JSON list), then the
backend's original text. Common codes: `unknown_arguments` (you sent an argument name the tool does not declare; it
lists the ones it accepts, nothing ran), `invalid_arguments`, `steering_guardrail`, `backend_404_…`, `backend_409_…`.

Annotations tell you what is safe to run without asking: `readOnlyHint` changes nothing; `destructiveHint` deletes,
cancels or changes served weights (every `cancel_*` is destructive: it can stop someone else's work). Ask your human
before any destructive call.

## 4. Say this to your human

Copy these sentences. Fill only the angle-bracket parts.

| Situation | Say |
|---|---|
| A miWorkbench approval (`decide_in: "miworkbench"`, e.g. a probe training run, an evaluation, steering under approval mode) | "miWorkbench is waiting for you: open **Approvals** in miWorkbench (or the banner at the top of any screen), find '`<summary>`', and press **Approve** or **Reject**. It expires at `<expires_at>`." |
| A miServer approval (`decide_in: "miserver"`, e.g. load, unload or delete a model, probe limits, telemetry) | "miServer is waiting for you: open miServer's **Approvals** page, find '`<summary>`', and press **Approve** or **Reject**. miServer will run it itself once you approve." |
| A miDataworks approval (`decide_in: "midataworks"`, e.g. publishing a version) | "miDataworks is waiting for you: open **Approvals** in miDataworks, find '`<summary>`', and decide. miDataworks runs it once you approve." |
| A staged steering setup | "I've staged the steering setup. Open (or refresh) the **Steering** page in miWorkbench. A green banner reads 'Staged setup from mcp applied — press Generate'. Press **Generate**. If you want your old setup back, press **Restore previous setup**." |
| A gated model on Hugging Face | "`<repo>` is gated on Hugging Face. Please accept its licence on the model's Hugging Face page with the account whose token miWorkbench uses, then tell me." |
| A dependency is down | "`<app>` is unavailable: '`<reason>`'. I've stopped that part. Tell me when it is back." |
| You were revoked | "My connection to miWorkbench was revoked. If you want me back, I'll ask again and you'll see a new request in **Approvals**." |
| A setting needs changing | "This needs the setting '`<label>`' changed. In miWorkbench open **Settings → Environment**, set it to `<value>`, and save. I can't change settings." |

Never tell your human to approve something you have not explained, and never ask them to paste a token or key into
the chat.

## 5. Recipes

### 5.1 Stage a steering demo for your human

Use this when the human wants to *see* steering. You prepare everything; they press one button. Nothing runs on a GPU
until they press Generate.

The worked example is the real December 2026 demo: gemma-2-2b-it, the Gemma Scope layer-20 residual SAE, three
features, the `Test_Increasing_Structure` prompt template, Compare mode, 125 tokens, seed 42.

1. **Find the model.** `list_models(search="gemma-2-2b")`. Note the id of `gemma-2-2b-it` (here `m_e37e0554`). Its
   base model `gemma-2-2b` is a different row.
2. **Find the SAE copy attached to *that* model.**
   `list_saes(search="layer_20/width_16k/average_l0_71")`. There may be two rows with the same Hugging Face path:
   one per model. Pick the row whose **`model_id`** equals the model id from step 1 and whose `status` is `ready`.
   Use its **`id`** (`sae_…`) from here on. Do not trust `model_name` alone: a copy downloaded for the `-it` model can
   still show the base repository there. Note `n_features` (16384) and `layer` (20).
3. **Check the features** (optional but cheap). Every index must be `< n_features`. Read each with
   `get_feature_by_index` and `get_feature_examples` so you can tell your human what it does.
4. **Stage it:**

   ```
   stage_steering_setup(
     sae="<the sae_… id from step 2>",
     model="m_e37e0554",
     features=[
       {"feature_idx": 11859, "strengths": [10, 40, 80, 120]},
       {"feature_idx": 1555,  "strengths": [30, 85, 145, 200]},
       {"feature_idx": 12082, "strengths": [50, 135, 215, 300]}
     ],
     prompt_template="Test_Increasing_Structure",
     max_new_tokens=125,
     seed=42,
     combined_mode=false,          # Compare: each feature at each strength, beside the unsteered baseline
     note="Three layer-20 features on gemma-2-2b-it"
   )
   ```

   These are the strengths of the December 2026 demo; for a new feature, choose them from a sweep (section 5.4). Each feature takes **1 to 4
   strengths**, each within **±300**; 1 to 20 features. The backend resolves and checks every name and refuses
   otherwise; read the refusal, fix the argument, stage again.
5. **Read it back:** `get_staged_steering_setup()` returns the newest unapplied setup.
6. **Tell your human** the staged-setup line from section 4.
7. **Confirm:** after they refresh, `get_staged_steering_setup(setup_id=…)` shows `applied_at` set.

What the page does: on open or refresh it applies the **newest unapplied** setup, keeps the human's previous setup so
**Restore previous setup** can bring it back, turns steering mode on (unless you passed `steering_on=false`) and shows
the banner. One **Generate** in Compare mode runs every prompt of the template, each feature at each strength. Staged
something by mistake? `mark_staged_steering_setup_applied(setup_id)` withdraws it before the page applies it.

### 5.2 Run steering yourself

When the human wants results from you rather than a page to press:

1. `steer_sweep(sae_id, prompt, feature_idx, layer, strength_values=[0, 10, 40, 80])` (one feature, dose-response),
   `steer_compare(sae_id, prompt, features=[{feature_idx, layer, strength}, …])` (1 to 4 features, each beside the
   baseline) or `steer_combined(…)` (all features summed in one generation). Pass `model_id` as the SAE's model.
2. The answer gives `task_id` and **`timeout_budget_seconds`**: how long the task may take. It is
   *Steering time limit (seconds)* + *Steering seconds per token* × `max_new_tokens` × (1 + `max_new_tokens`/1024) ×
   generations, capped at 6 hours. Keep polling at least that long before you call it stuck.
3. Poll `get_steering_result(task_id)` every 10 to 30 seconds until `completed`, `failed` or `cancelled`. **Polling is
   not optional**: it frees your concurrency slot. Submitting without polling wedges your own steering.
4. If the answer is `{"approval_request_id", "status": "pending_approval"}`, steering approval mode is on: use the
   miWorkbench approval line, poll `get_approval_status`, and once approved make the one call in `call_again_with`.

Each steering call starts its own fresh GPU worker that exits afterwards. `enter_steering_mode` is optional and loads
nothing; `exit_steering_mode` stops an idle worker when you finish. If long generations fail on time, say the
"setting needs changing" line for **Steering seconds per token** or **Steering time limit (seconds)**.

### 5.3 Probe monitor chain (train a detector, serve it)

Read `miworkbench_howto("probe_monitors")` first. The order:

1. Data: `list_datasets` (or `download_dataset`), `get_dataset_rows`, then `register_probe_dataset` for each view
   (train, eval, calibration, everyday_text, nonsense_text). `create_nonsense_text_dataset` makes a nonsense set.
2. Rules: `recommend_probe_rules`. A run that leaves out a recommended rule is refused unless
   `config.acknowledge_rule_choice` says why.
3. Cost: `forecast_probe_training_run` (CPU only).
4. Train: `start_probe_training_run` → pending approval → miWorkbench approval line → poll `get_approval_status` →
   once approved, the one call in `call_again_with` → poll; then `list_probe_monitors(run_id)`.
5. Evaluate: `evaluate_probe_monitor`, gated the same way. Rung 2 needs every out-of-distribution set to clear 0.5
   and catch at least half its positives, plus an everyday_text and a nonsense_text set with few false alarms.
6. Ship: `build_probe_definition` (below rung 2 it needs an acknowledgement; tell your human the rung first), then
   `miserver_import_probe` and `miserver_arm_probe`. Check with `miserver_probe_status`.

### 5.4 Export a circuit or cluster to miServer

1. `export_circuit_definition(circuit_id)` (or `export_cluster_definition(profile_id)`).
2. `miserver_import_circuit(definition=…)` — inline only — then `miserver_activate_circuit(circuit_id)`. For a cluster:
   `miserver_import_cluster(definition=…, activate=true)`.
3. A circuit below rung 2 is refused (`UNVALIDATED_CIRCUIT`). Pass `acknowledge_unvalidated=true` only after your
   human explicitly says so, having heard the rung phrase from you. The acknowledgement is not remembered: pass it on
   every `miserver_set_circuit_intensity` too.
4. miServer's SAE ids are a different namespace from miWorkbench's `sae_…`. Read miServer's from `miserver_status`;
   no tool translates.
5. If the model is not loaded, scoring and generation answer `{"refused": "model_not_resident", "next":
   "miserver_load_model"}`. A load waits for miServer's operator (`decide_in: "miserver"`): use the miServer line and
   poll `miserver_get_approval_status`.

Details: [MCP Agent Instructions §W6](/advanced/mcp-agent-instructions).

### 5.5 Long jobs and polling

| You started | Poll with |
|---|---|
| `steer_*` | `get_steering_result(task_id)` |
| a miWorkbench approval | `get_approval_status(approval_request_id)` |
| a miServer or miDataworks approval | `miserver_get_approval_status` / `dataworks_get_approval_status` (`approval_id`) |
| downloads, extractions, labeling, most jobs | `get_task_status(task_id)`; `list_active_jobs` for all |
| circuit capture / attribution / faithfulness | `list_circuit_captures`; `get_discovery_results` → `attribution_status`; `get_circuit` → `faithfulness_status` |
| a miDataworks job | `dataworks_job_status` |

Poll every 10 to 30 seconds (minutes apart for hour-long training). Ids are durable: if your session ends, record the
ids and resume by polling them. Report progress to your human at milestones, not every poll.

### 5.6 J-Lens readout

J-Lens (the Jacobian lens) reads, at every layer and token position, what the model is poised to say. In the
miWorkbench sidebar it is the **J-Lens** item with the microscope icon.

1. `jlens_readout(model_id, prompt)` starts a readout; poll `get_jlens_readout(task_id)`. With no fitted lens it uses
   the logit lens; `list_jlens_artifacts` says whether a Jacobian lens exists for the model and shows its gate block.
   Reading is never gated.
2. **How to read it.** A readout is **evidence rung 0**: a token appearing says the direction was present, not that the
   model used it. Say it that way to your human. Only single-token concepts can appear (`jlens_token_check` tells you
   whether a string is one token). Early layers are expected to be diffuse. Absence of a token is not evidence the
   computation did not happen. Draw no band boundaries unless `get_jlens_band_report` returns one for this model.
3. Note the layers where the concept you care about reaches the top of the readout. The swap in 5.9 acts only there.
4. **Consumer checks** (before handing a lens to miServer's users). With the lens mounted in miServer
   (`miserver_mount_jlens_lens`), `run_jlens_consumer_checks(slug)` compares this readout with miServer's, case by
   case, and writes CROSS_IMPLEMENTATION and ROUND_TRIP into the lens's validation report. It waits for your human
   (GPU); poll `get_task_status`. An answer of `not_run` queued nothing: tell your human its `reason` and follow its
   `next` (usually mounting the lens), then run it again.
4. **Decompositions and template-lens builds are priced, and may be refused.** `jlens_decompose` and
   `build_jlens_template_lens` are priced before they queue; a request over its runtime budget is refused
   `jlens_over_budget` (nothing queued, no approval spent), and `jlens_unpriced` when the model's shape cannot be read.
   Read the price first with `jlens_price_check`; narrow the request, or ask your human to raise the budget in
   **Settings → Environment → J-Lens**. See [prices and budgets](/core-workflow/jlens#prices-and-budgets).

The whole chain (fit, validate, band report, replication, gate, use) and every refusal: `miworkbench_howto("jlens")`.
Details: [J-Lens](/core-workflow/jlens).

### 5.7 J-Lens gate and override

Work that acts on a lens (an intervention, a watchlist, an annotation sweep, a decomposition, an export) needs the
lens's **gate** open: GO or GO at larger scale, with the weights identity check reading `match`.

1. Read the gate: `get_jlens_gate(slug)`. The states are `none`, `go`, `go_at_larger_scale`, `no_go` and `stale`.
2. Recording a gate is your human's decision. `record_jlens_gate(model_id, claim_set_replicated, rationale,
   replication_report_id)` files a request and records nothing; use the miWorkbench approval line, poll
   `get_approval_status`, then call again with the **same** arguments plus `approval_request_id`, once. A GO must cite
   a replication report measured on this lens file (5.8). Before filing, you must have a band report with its control
   seed (`compute_jlens_band_report`), or the request is refused `jlens_band_report_missing` or
   `jlens_band_report_seed_missing`.
3. Refused `jlens_ungated`: tell your human the gate state. If they want the work done anyway,
   `request_jlens_override(slug, path_class, reason)` with the one use it covers (`intervention`, `watchlist`,
   `annotation`, `decomposition`, `export_miserver` or `export_hf`). It waits for your human; once approved the
   override **stands**, so send the refused request again, unchanged, with no approval id. An answer of `standing`
   means one already covers that use; `not_needed` means the gate does not block it.
4. `list_jlens_overrides(slug)` lists the grants, revoked ones included. To end one,
   `revoke_jlens_override(approval_id, reason)`; it waits for your human and stops new runs only.

An override never makes a lens gated, and it cannot fix `jlens_stale_lens` (refit) or `jlens_identity_unrecorded` for
an export (refit). Your human sees the same thing in the app: a banner above the J-Lens panel states the gate, and each
blocked card is disabled with the reason and an **Acknowledge ungated…** button that opens the override dialog.

### 5.8 Replication report

A gate cites evidence from this model, not from the paper. That evidence is a replication run over the reference
implementation's six evaluation sets: `multihop`, `multilingual`, `order_ops`, `poetry`, `typo`, `association`.

1. Each set needs a miWorkbench dataset downloaded at a recorded commit, with `prompt` and `intermediates` columns
   (`list_datasets`; `download_dataset` brings one in).
2. `start_jlens_replication_run(slug, sets, reference_commit)`, where `sets` is a list of `{name, dataset_id}`. It is GPU
   work and waits for your human: first call pending, re-call with the same arguments plus `approval_request_id`. A set
   without a pinned dataset is refused `jlens_replication_set_unpinned`; a name outside the six, or one named twice,
   `jlens_replication_set_unknown`. Nothing queues on a refusal.
3. Poll `get_task_status`, then `list_jlens_replication_reports(slug)` (newest first) or
   `get_jlens_replication_report(slug, report_id)`. Every report is kept, favourable or not; a partial run says
   `complete: false` and names the missing sets. A `legacy-unbound` report can be read but never cited.
4. Give the report id to your human for the gate decision (5.7). Do not summarise the report as a pass or a fail: there
   is deliberately no numeric criterion, and the decision is theirs.

In the app this is the **Replication…** card (cost, evaluation sets, start, and the reports newest first) and the
**Phase 0: bands and gate** card, which picks the report a gate cites.

### 5.9 The swap demo (a rung-2 J-Lens result)

A **coordinate swap** exchanges two tokens' coordinates in the residual stream and lets the model continue, so what is
scored is the model's own next token. It is the J-Lens result that counts as evidence (rung 2), because it runs beside a
norm-matched random control.

1. Read out first (5.6) on prompts that end where the concept is genuinely the next token. Pick the **from** token as
   the one the model is poised to say, and the layers where it reaches the top of the readout. Swapping at layers that
   carry none of the concept reads as no effect, and swapping **from** a token the model does not prefer pushes it
   down.
2. Check both strings are single tokens: `jlens_token_check`. A leading space usually decides it.
3. Price it: `jlens_cost_estimate(operation="intervention_run", ...)`, which includes the control.
4. `run_jlens_intervention(model_id, prompt, primitive="coordinate_swap", direction_token, target_token, layers,
   control_seed, prompts)`. `target_token` must differ from `direction_token`. Use tens of prompts: below four trials no
   outcome can separate from the control. Name `artifact_id` only when the direction came from that lens; that files the
   result beside the lens and runs its gate, so a blocked gate is refused `jlens_ungated` (5.7). Poll `get_task_status`.
5. Read `excess_over_control` and `separated_from_control`, not `intervened_outcome`. Check `separation_attainable`
   before reading a null: `false` there means more prompts, not a different direction. Above a quarter of the stack the
   result carries `over_layer_budget`.
6. `get_jlens_interventions(slug)` lists the measured records compactly, one row each by `record_key` (recipe,
   headline rates, profile eligibility; paged); `get_jlens_intervention_record(record_key)` reads one whole.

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

In the app, click a token in the readout's ranked list and use **Swap**: the row supplies the **from** token and its
layers, and you type the **to** token. **Swap** and **Steer** follow the gate like the other governed cards.

**Saved swap demonstrations (054).** `save_jlens_swap_demo(name, model_id, artifact_id, pair_source, layers, bases,
alpha, control_seed)` keeps the recipe: pairs grouped by `group`, run in both directions for each basis (default both
`jacobian_pullback` and `unembedding`). A recipe that cannot reach four trials per group is refused at save
(`jlens_swap_too_few_trials`). `run_jlens_swap_demo(demo_id)` dispatches every group × basis × direction through the
intervention gate (it is refused `jlens_ungated` when the gate blocks) and records the method: `swap_formula`
`"pseudoinverse"`, the measured positions, the band layers and their source, alpha, the displacement-matched control's
seed, and Wilson 95% intervals. `list_jlens_swap_demos` returns each demo with its runs, the intervened and control
top-1 rates, `n_trials` and `separated_from_control` (kept on the run once each task is done). An answer that is not one
token is refused at save and at run (`jlens_swap_multi_token_answer`) unless `acknowledge_multi_token=true`. In the app:
the **Swap demonstration** card.

### 5.10 Serve a lens in miServer: arm a watchlist, activate an intervention profile

These relays need the `miserver_*` tools (section 1). Every request below that waits does so in **miServer's**
Approvals page (`decide_in: "miserver"`): use the miServer approval line and poll `miserver_get_approval_status`.

1. **Get the lens into miServer.** `miserver_import_jlens_lens` takes exactly one of `hub` (a lens published with
   `publish_jlens_artifact`; `list_jlens_publications(slug)` lists each publication with its shipped and local
   SHA-256), `local_path`, or `handoff`. Importing places nothing and changes nothing served. Read it with
   `miserver_list_jlens_lenses` / `miserver_get_jlens_lens`; every lens answer carries `lens_gate`.
2. **Mount it** on the served model: `miserver_mount_jlens_lens(lens_id)`. It waits for your human. A model that is not
   loaded answers `{"refused": "model_not_resident", "next": "miserver_load_model"}`; a load also waits for your human.
   Once mounted, `miserver_jlens_readout(lens_id, text)` reads through it (a read, not a cause; the text is not stored).
3. **Arm a watchlist.** `miserver_import_watchlist(entry)` takes one watchlist entry of a J-Lens handoff
   (`{document, scoring}`) and arms nothing. Then `miserver_arm_watchlist(watchlist_id)`. On an open gate it arms at
   once; on a blocking lens it waits for your human. Do not pass `acknowledge_ungated` without your human's explicit
   instruction. Read results with `miserver_watchlist_events` (concepts are named by `concept_index`; no result carries
   text). A watchlist that does not fire is not evidence the concept is absent. `miserver_disarm_watchlist` stops it.
4. **Activate an intervention profile.** `miserver_import_jlens_profile(document)` takes one intervention-profile
   document and changes nothing served. `miserver_activate_jlens_profile(profile_id)` changes what the served model
   writes for **every** request until deactivated, so it always waits for your human; a refused activation answers the
   refusal, never a pending approval. Above the layer budget (a quarter of the layers) it is refused unless your human
   tells you to pass `acknowledge_layer_budget` with a `reason`. `miserver_deactivate_jlens_profile` is never gated.
5. `miserver_status` carries miServer's J-Lens block (absent on a miServer without J-Lens).

miWorkbench's export that writes a handoff document (and the watchlist and profile entries in it) is not built yet:
today you can import a lens from the Hub, and import a watchlist or profile only from a handoff document your human
gives you. Do not hand-write one: miServer validates it against the contract and the shipped lens digest.

### 5.11 Fit a lens in layer groups

When a full-layer fit needs more memory than one card has, fit it in layer groups and merge the parts on the CPU.

**Automatically (053 D-053-A).** `fit_jlens_artifact(model_id, ...)` with no `part_label`: when the plan answers
`groups`, the one call runs every group as its own GPU task (ask your human first: it is GPU work). The answer has
`grouped: true`, `task_id` (the parent) and `groups` (each group's label, layers and task id). Poll
`get_jlens_fit_groups(task_id)`; `cancel_jlens_task(task_id)` cancels every group. The last group to finish merges the
parts into staging; go on at step 4. If a group fails, the parent's `error_message` names it: re-run that group with
its `part_label` (it resumes from its checkpoint), then `merge_jlens_parts`.

**In steps (by hand):**

1. Price it: `jlens_cost_estimate(operation="artifact_construction", group_layers=8, ...)`. The peak is then one
   group's and the time the sum of the groups'.
2. For each group, `fit_jlens_artifact(model_id, layers, part_label)` with the **same** corpus and recipe and its own
   part label. A fit is GPU work: ask your human first. A part is kept beside the lens and never served;
   `replace_part` overwrites one already kept under that label.
3. `list_jlens_fit_parts(model_id)` lists the kept parts. Then `merge_jlens_parts(model_id, parts)` merges them on the
   CPU. It refuses parts that disagree on a recipe field or overlap in layers (`jlens_merge_mismatch`, naming the
   field), too few or unreadable parts (`jlens_merge_refused`), and a staging directory already holding a fit
   (`jlens_staging_occupied`; pass `replace_staged` only with your human's go).
4. The merged lens is **staged**, not served. Re-validate it (`revalidate_jlens_artifact`), then it needs its own band
   report, replication run and gate (5.7, 5.8): the parts' gates do not carry over, so it starts at `none`.

### 5.12 Build the J-Lens data in miDataworks

Only when the `dataworks` tools are on this server (miDataworks connected); otherwise the version paths refuse
`midataworks_not_connected` and 5.6 to 5.11 work unchanged.

1. Plan and build a fitting corpus in miDataworks: `dataworks_plan_fit_corpus(model_id, inputs)` (a dry run with every
   refusal), then `dataworks_build_fit_corpus(..., dataset_id)` and poll `dataworks_job_status`. Publishing it is the
   miDataworks operator's approval.
2. `list_midataworks_jlens_sets(model_id, set_kind="fit_corpus")` and `get_midataworks_jlens_set(version_id)` show the
   version as miWorkbench will read it. `download_dataset` its `fit` split at the publish commit.
3. `fit_jlens_artifact(model_id, dataset_version_id=...)`: GPU work, ask your human first. The version is read whole.
4. Before a replication run on miDataworks `replication_eval` versions (`start_jlens_replication_run` with
   `sets: [{name, version_id}]`), call `run_jlens_overlap_check(slug, sets)`. A run refuses `jlens_eval_overlap` on any
   overlap; acknowledge it only with your human's reason (`acknowledge_overlap`, `overlap_reason`).
5. The minimal-pair, calibration, leakage, review-queue and judge tools of miDataworks are relayed here under their
   miDataworks names (`dataworks_start_minimal_pairs`, `dataworks_run_leakage_check`, ...), one call each.

### 5.13 Watchlists: versions, staleness and calibration

1. `create_jlens_watchlist(...)` saves version 1, bound to the lens digest (`lens_sha256`). Pass `validate_only=true`
   to check a definition without saving.
2. `list_jlens_watchlists` / `get_jlens_watchlist(watchlist_id)`: every version reads `stale` with `stale_reason`
   (`lens_refitted`, `lens_missing`) when the lens changed. `new_jlens_watchlist_version(watchlist_id, ...)` makes a new
   immutable version; omitted fields carry over and the lens binds to its current digest.
3. `calibrate_jlens_watchlist(watchlist_id, source, target_fpr, window_aggregation)` (GPU, gated, waits for the
   operator) sets thresholds from negative rows at the stated false-positive rate and writes a new version. Rows that
   chose the concepts or session rows are refused. Check 4 is reported per real split; an absent split is
   `measured: false`. Warnings stay on the record and the version.
4. `import_jlens_annotation_labels(source)` attaches judge verdicts from a miDataworks dataset version to annotations;
   it never writes feature names. Verdicts appear in `list_jlens_disagreements`.

## 6. Gotchas we have hit

- **Reference an SAE by its `sae_…` id** (or its exact display name as `list_saes` shows it). Neuronpedia-style names
  such as `20-gemmascope-res-16` do not resolve. When two copies share a name, only the id is unambiguous.
- **The model must be the SAE's model.** Steering `gemma-2-2b-it` through the copy attached to `gemma-2-2b` is refused.
  A base model and its `-it` (instruction-tuned) model each need **their own SAE copy**: `manage_sae` download with
  `options.model_id` set to the other model. That is a write; ask your human first.
- **Feature index < SAE width** (`n_features`, e.g. 16384 for a 16k SAE). It is an index, not a row id.
- **Strengths within ±300**, **1 to 4 per staged feature**. Output usually degrades well before ±300; start at 5 to 20
  for a raw sweep and read the generations.
- **The layer is the SAE's layer.** A feature on another layer is refused, never steered through the wrong SAE.
- **Gated Hugging Face models** (Gemma, Llama, …) fail to download until the token's account has accepted the licence:
  that is the human's step (section 4).
- **Unknown argument names are refused**, with the accepted list. Nothing ran; fix and call again.
- **`max_new_tokens` is clamped** to the operator's ceiling.
- **A J-lens gate binds to the lens file and the weights.** Refitting the lens, recomputing its band report or loading
  other weights makes the gate `stale`, and governed J-lens work is refused `jlens_ungated` until a new gate is
  recorded. A lens fitted on other weights than the model loads now is refused `jlens_stale_lens`; one fitted before
  identities were recorded is refused `jlens_identity_unrecorded` for a gate or an export. Both are fixed by a refit
  (`fit_jlens_artifact`), not by an override.
- **A J-lens handoff needs a current publication.** `export_jlens_handoff` refuses a lens never published
  (`jlens_not_published`) or published as another file (`jlens_publication_stale`); `list_jlens_handoffs(slug)` shows
  `readiness.refusal` before you ask. A handoff marked `stale` must not be imported into miServer as current.

## 7. Never do

- Never approve, or ask how to approve, anything. Never try to list, make or revoke client connections or keys.
- Never re-submit a pending request. Poll it.
- Never retry in a loop after `unavailable` or a refusal. Report, or follow `next_steps`.
- Never pass `acknowledge_unvalidated` or override a protected label without your human's explicit instruction.
- Never run a destructive tool (`delete_*`, `cancel_*`, purges) without asking.
- Never ask your human for a token, key or password, or write one into a file or the chat.
- Never claim a causal result from a rung-0 or rung-1 artifact; use the `rung_language` the server returns.

## 8. Troubleshooting

| Symptom | Cause | Do |
|---|---|---|
| Every call fails with 401 / `invalid_grant` | your client was revoked, or its sign-in expired | Claude Code: `/mcp`, pick `miworkbench`, authenticate again; Codex: `codex mcp login miworkbench`. A new request appears in Approvals; use the connection line |
| Browser says **Waiting for approval** forever | nobody approved within 10 minutes, or it was rejected | after a rejection the same client must wait 10 minutes before asking again |
| Tools named `miserver_*` or `dataworks_*` are absent | that app is not configured on this server | tell your human; do not search for another route |
| `{"unavailable": …}` | that app or one of its dependencies is down | report the reason once |
| Steering task never starts | worker or GPU busy | `get_gpu_status` → `worker_watch`; `list_active_jobs` |
| Steering times out on long outputs | budget too small for the token count | read `timeout_budget_seconds`; ask your human to raise **Steering seconds per token** |
| `steering_guardrail` | your concurrency cap is full | poll (or cancel, with permission) your own open tasks |
| Staged setup not applied | the page was not refreshed, or a newer setup superseded it | `get_staged_steering_setup()`; ask your human to refresh **Steering** |
| SAE or model "not found" | a name that does not resolve | `list_saes` / `list_models`; pass the id |
| `jlens_ungated` | the lens's gate is none, stale or NO-GO, or its identity check is not `match` | `get_jlens_gate`; tell your human; with their go, `request_jlens_override` and send the refused request again once approved |
| `jlens_stale_lens` | the lens was fitted on other weights than the model loads now | `fit_jlens_artifact` on the weights loaded now (ask first: it is GPU work) |
| `jlens_identity_unrecorded` | the lens records no weights identity, so it cannot be gated or exported | refit the lens; no override covers an export |
| `jlens_not_published` / `jlens_publication_stale` | the lens has no Hub publication, or the latest is of another file | `publish_jlens_artifact` (ask first: it writes to the Hub), then `export_jlens_handoff` again |
| `jlens_profile_unknown` | a `profile_record_keys` entry is not one of the lens's intervention records | `list_jlens_handoffs(slug)`: use a `record_key` from `readiness.profiles` |
| `jlens_profile_unvalidated` | the record is below rung 2 or not separated from control | leave it out, or with your human's go pass `acknowledge_unvalidated` with a reason |
| `jlens_watchlist_incomplete` / `jlens_scoring_definition_unknown` | a watchlist's scoring block lacks `field`, or names a definition outside the registry | fix the watchlist and export again |
| `jlens_handoff_invalid` | the built document breaks contract rule `rule`; nothing was written | report it with the rule; do not retry in a loop |
