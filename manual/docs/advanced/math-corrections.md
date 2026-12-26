---
sidebar_position: 13
title: "Math Corrections"
description: "The ENH-018 math corrections, the computed-before label, and the Settings Re-run list"
---

# Math Corrections and the Re-run List

A suite audit (enhancement ENH-018, feature 057) found places in sparse autoencoder (SAE) training, circuits, steering, J-Lens and probes where miWorkbench's numbers did not compute what their
method names. Each correction has a **fix id** of the form `057.<name>`. Every new result records a stamp for each fix
it was computed with. **A result stored before a fix keeps its numbers**: nothing is recomputed or deleted. Instead,
every view that shows such a result shows the label **`computed before ENH-018 fix 057.<name>`**.

## The Re-run List

**Settings → Re-run list** shows every fix, the results it applies to, and how many stored results were computed
before it. **Show** lists those results, each with the Model Context Protocol (MCP) tool and arguments that re-run it,
or "label only" where there is nothing to re-run (for example, TopK loss curves). Reading the list starts nothing;
re-running is your decision. Agents read the same list with `list_math_fixes`, `list_math_rerun_items` and
`get_math_fix_stamps`, and the guide topic `miworkbench_howto("math_fixes")`.

| Fix | What changed | Re-run with |
|-----|--------------|-------------|
| `057.l1_default` | Default λ for `standard_anthropic` | Train again (`manage_sae_training`) |
| `057.topk_loss` | TopK main loss in normalised space | Label only |
| `057.topk_encode` | TopK encode includes the pre-encoder bias `b_pre` | Run again (extraction, capture, probe run, `steer_compare`) |
| `057.faithfulness` | Faithfulness method 2 | Circuit page **Faithfulness** (`run_circuit_faithfulness`) |
| `057.suppression_scale` | Suppression in the SAE's normalised space | `validate_circuit_edges`, `reproduce_validation`, `run_attribution_pass` |
| `057.rung2` | Rung 2 by sign test under Holm | `validate_circuit_edges` |
| `057.steering_sign` | One sign rule | Save the profile or circuit again |
| `057.steering_range` | Range refused past 300 | Reduce in the profile or circuit editor |
| `057.cluster_alloc` | Sourced allocation constants | `compute_cluster_allocation` |
| `057.jlens_document` | `target_layer` required in lens documents | `publish_jlens_artifact`, `export_jlens_handoff` |
| `057.jlens_gate` | Gate by paired interval | `start_jlens_pass_at_k`, `record_jlens_gate` |
| `057.jlens_control` | Random-subspace controls | `run_jlens_intervention` |
| `057.watchlist_family` | Family false-positive rate | `calibrate_jlens_watchlist` |
| `057.probe_groups` | Group-split audit and group bootstrap | `start_probe_training_run` |
| `057.template_hash` | Template hash reads the model's processor template | `start_probe_training_run` |
| `057.sensing_missing_max` | A missing probe maximum is refused, not floored | `start_circuit_capture` |

## SAE Training: λ Advice, AuxK and TopK Export

- **λ advice.** A training that leaves `l1_alpha` empty uses the advised default, which the Training panel's hint,
  the validator and `get_l1_advice` all read from one table. For `standard_anthropic` it is **λ = 5 / d_model**
  (the paper's 5 is on the summed squared error; miWorkbench's loss is the element mean). For `standard_saelens`,
  `skip` and `transcoder` it is **λ = 5e-4 · √(16384 / latent_dim)**. TopK, BatchTopK and JumpReLU have no λ.
- **TopK and BatchTopK** compute their main loss in the SAE's normalised space. A latent counts as dead for the
  auxiliary loss (AuxK) after **10,000,000 input vectors** without firing, and AuxK's `aux_k` defaults to a power of
  two near d_model / 2 (capped at the latent count).
- **TopK export.** An exported TopK SAE carries its k in `activation_fn_kwargs.k`, and miWorkbench reloads its own
  export. An export made before this fix lacks k: export it again.

## Circuits: Faithfulness Method 2 and Rung 2

- **Faithfulness method 2** (`faithfulness/2`) follows Eq. 1 of the Mechanistic Interpretability Benchmark (MIB):
  necessity = (B_clean − B_ablate_members) / (B_clean − B_ablate_all). The output layer is never ablated, and the
  complement is every latent at each upstream layer, ablated in one product (a top-N cap, when set, is recorded as
  `top_n`). Each member's own necessity is reported. A single-layer circuit answers "not measurable".
- **Rung 2** (`057.rung2`) is earned when an edge has at least the required number of prompts, its effect size beats
  the shuffled-non-edge null, **and** its exact two-sided sign test passes Holm's correction over the run's edges at
  α = 0.05. The prompts needed grow with the number of edges: n ≥ log₂(2K / α), at least 8; at K = 20 edges that is
  10 prompts per edge. Null prompts are matched to the edge prompts. A manifest written before the fix replays under
  its recorded rule in **Reproduce**.

## Steering: Scope, Range, Sign, Controls and Relative Push

- **Sign.** One rule, `mistudio.steering-sign/1`: a negative strength already is the direction; a sign field applies
  only to a non-negative strength. A version-2 document whose sign disagrees with its strength is refused.
- **Scope.** `all` steers every position (as before); `generated` steers only positions at or after the end of the
  prompt. `image_token` is reserved and refused. A version-1 document can only say `all`.
- **Range.** A member whose |strength| × the top of its intensity range exceeds **300** is **refused**
  (`steering_strength_out_of_range`) at create, update, import, export and apply. It is never clamped, because
  clamping one member turns a cluster's direction. Exactly 300 passes. The bound is marked "to be measured".
- **Controls.** Compare and combined runs add control arms by default: the **reversed direction** and a **random
  direction of the same norm** (seeds 0 and 1), with the same prompt, scope and strength. Sweeps have them off. A
  run with controls off records that.
- **Relative push.** Results report |coefficient| × |decoder column| over the mean hidden-state norm at the hook, and
  flag a decoder column whose norm is off unit by more than 0.1 (`nonunit_decoder`). A hidden state the hooks cannot
  steer is refused (`layout_not_supported`) instead of returning unsteered text.
- **New document versions.** `cluster-definition` 2, `circuit-definition` 2 and `steering-definition` 1 carry scope,
  range and sign. They are written only when the setting `steering_v2_export_enabled` is on; until miServer reads
  them, exports stay version 1.

## J-Lens and Watchlists

- A lens config must state `target_layer` and its position fields, or it is refused (`recipe_field_missing`).
- **The gate** passes a lens only when the lower bound of the 95% paired bootstrap interval of the per-item multihop
  pass@10 difference (lens minus logit lens; 2,000 resamples, seed 0) is above 0. The old rule passed two equal
  lenses almost half the time.
- Interventions add random-subspace controls with two seeds.
- **Watchlist family rate.** Calibration reports the family false-positive rate (any concept firing on a negative).
  Set a family target and each concept's target is derived from it by Šidák's rule.

## Probes: The Split Audit

Before training, the **group-split audit** checks each evaluation and calibration view against the training rows: a
view sharing a group (the group column, else `pair_id`) or an exact text (after whitespace and Unicode normalisation)
with training is refused (`group_leak`, naming the views and counts, never the text). Area under the receiver operating characteristic curve (AUROC)
intervals use a group bootstrap where rows are grouped, recorded as `interval_method`.
