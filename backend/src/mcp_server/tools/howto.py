"""Self-describing workflow guidance for agents (`miworkbench_howto`).

WHY THIS EXISTS
---------------
An agent (me, 2026-07-21) ran the full circuit refinement loop — find labelled
features, author a definition, sweep strengths, serve it through miServer — and
spent most of that session REDISCOVERING things this server already knew:

  * `kind` is ``mistudio.circuit-definition``, with NO ``/v1`` suffix. Guessed
    wrong on the first attempt; only a schema validator caught it.
  * Circuit members nest under ``member.feature.strength``. Read flat, the
    strength silently reads as ``None`` — which looks like missing data, not a
    shape error.
  * Features key on ``external_sae_id``, not ``training_id``. Querying by
    training returned "0 labelled features" for a corpus where every single
    feature is labelled.
  * A hand-authored circuit is rung 0, and miServer REFUSES to activate it
    without ``acknowledge_unvalidated=true``.
  * Steering strength must be a fraction of a REAL ``max_activation``. A
    fixture with placeholder ``max_activation: 10.0`` on every member shipped
    at ~50x the usable ceiling and emitted pure token soup in production.

None of that is discoverable from tool signatures. Individually each tool is
well documented; what was missing is the ORDER, the SHAPES that cross tool
boundaries, and the failure modes that look like something else. This tool
carries that, so the next agent reads instead of excavating.

CONTENT RULES
-------------
Every claim here is either verified against the code or carries its evidence.
Numbers cite where they were measured. Nothing is aspirational: if a workflow
is not implemented, this says so rather than describing the intent.
"""

from typing import Annotated, Any, Optional

from mcp.server.mcpserver import MCPServer
from pydantic import Field

from ..client import MiWorkbenchClient
from ..config import MCPSettings

# ── Topic content ──────────────────────────────────────────────────────────
#
# Kept as data rather than prose in a docstring so `topics` can be enumerated
# and each entry returned whole. An agent reading one topic gets everything it
# needs for that task without paging through the rest.

_OVERVIEW = """\
miWorkbench and miServer are two planes of one system.

  miWorkbench  DISCOVERS and CALIBRATES. It mines candidate circuits, runs real
            causal interventions to grade them, and sweeps steering strengths
            against generated text. It runs the model to LEARN.

  miServer     SERVES. It imports a finished definition and applies it to live
            traffic behind an OpenAI-compatible API, so any client that speaks
            that protocol gets the steered model with no special support. It
            runs the model to SERVE.

The boundary is a document, not a code dependency: "mistudio.circuit-definition"
(and "mistudio.cluster-definition" for the single-layer case). Neither repo
imports the other. miWorkbench emits; miServer consumes and re-exports losslessly —
miServer never authors or re-grades.

WHAT CROSSES: a map (which layers, which features, what strength) PLUS an
evidence grade (the rung) for each edge.

Pick your topic:
  tool_map            the surface grouped by what you are trying to do
  tools               EVERY registered tool, derived live (complete index)
  discovery_pipeline  the REAL way to produce a circuit — mine, attribute,
                      validate, promote. Every stage is an MCP tool.
  circuit_authoring   write a definition by hand, correct field shapes
  finding_features    locate real labelled features to build from
  strength_calibration  choose strengths that steer without destroying output
  evidence_ladder     what the rungs mean and where they gate
  model_management    get weights and get them served; the GGUF picker,
                      name:tag, and the context you actually get
  serving             import, activate, verify through the OpenAI API
  troubleshooting     symptom -> cause, for the failures that mislead
"""

_CIRCUIT_AUTHORING = """\
AUTHORING A CIRCUIT DEFINITION BY HAND

Required top-level fields: `name`, `saes`, `members`. Everything else optional.

THE FOUR THINGS THAT BITE (all cost real debugging time):

1. `kind` is "mistudio.circuit-definition" — NO "/v1" suffix, even though the
   schema file is named circuit-definition-v1.json and the docs say "v1".

2. Members NEST. Strength lives at `member.feature.strength`, not
   `member.strength`. Read flat and you get None, which looks like absent data
   rather than a wrong shape.

3. `edges` carry NO strength and do NOT affect steering. They are evidence
   metadata only. ALL steering comes from `members`. An edge list is how you
   record what connects to what and how well-founded that claim is.

4. Set `rung: 0` on hand-authored edges. Rung >= 2 asserts a causal validation
   you have not run, and the copy audit forbids the word "causal" below rung 2.

MINIMAL VALID DOCUMENT:

{
  "schema_version": "1",
  "kind": "mistudio.circuit-definition",
  "name": "example-l12-l13",
  "saes": [
    {"layer": 12, "mistudio_sae_id": "<sae id as miServer knows it>"},
    {"layer": 13, "mistudio_sae_id": "<sae id as miServer knows it>"}
  ],
  "members": [
    {"layer": 12, "member_kind": "feature_ref",
     "feature": {"feature_idx": 3121, "strength": 1.02,
                 "label": "casual_gaming", "max_activation": 6.81}},
    {"layer": 13, "member_kind": "feature_ref",
     "feature": {"feature_idx": 8154, "strength": 1.53,
                 "label": "casino_game", "max_activation": 10.2}}
  ],
  "edges": [
    {"up":   {"kind": "feature", "layer": 12, "feature_idx": 3121},
     "down": {"kind": "feature", "layer": 13, "feature_idx": 8154},
     "type": "computed", "rung": 0}
  ],
  "budget": {"intensity": 1.0, "intensity_range": [0.0, 2.0]}
}

The `mistudio_sae_id` must be the id miServer uses (list them with
`miserver_status` or miServer's /api/saes), not miWorkbench's internal `sae_xxxx` row
id. They are different namespaces for the same SAE.

`max_activation` MUST be the real measured value for that feature — see the
strength_calibration topic for why a placeholder here is dangerous.
"""

_FINDING_FEATURES = """\
FINDING REAL LABELLED FEATURES

A circuit is only meaningful if its feature indices point at features you have
actually inspected. Arbitrary indices produce arbitrary steering.

THE KEY FACT that costs time otherwise: features key on the SAE, not the
training. `search_features` / `get_feature` are the tools; if you go to the
database directly, features join on `external_sae_id`. Querying by
`training_id` can return zero rows for a corpus where every feature is
labelled — the trainings that produced these SAEs are not the join key.

WORKFLOW:
  1. `list_extractions`      — which analyses exist
  2. `search_features`       — by token or label text
  3. `get_feature`           — label, description, max_activation,
                               activation_frequency, activation_consistency
                               (a SHAPE-similarity score, not interpretability)
  4. `get_feature_examples`  — what actually makes it fire. DO THIS. A label
                               is a summary; the examples are the evidence.

WHAT TO SELECT FOR:
  * A real `max_activation` — you need it to set strength (see calibration).
  * `activation_frequency` — RELATIVE TO THE SAE, not an absolute band.
    MEASURED on this deployment (2026-07-21, LFM2.5 residual SAEs): medians
    run 0.35-0.73 and the 5th percentile is still ~0.20-0.50. This field is
    NOT per-token sparsity; it is computed over evaluation samples, so a
    "0.7" feature is TYPICAL here, not near-ubiquitous.
    An earlier version of this guidance said to prefer ~0.001-0.05, which
    would reject essentially every feature in this deployment. Compare a
    candidate against its own SAE's distribution instead of a fixed number.
  * A layer where an SAE is ATTACHED in miServer, or the circuit cannot serve
    fully and will degrade to a per-layer slice.

CHECK WHAT THE CAPTURE CORPUS IS before mining for a THEME. This deployment's
captures run over OpenWebText-2M — general web text. Features for a specific
theme (humor, legal register, code) exist and are labelled, but they fire
SPARSELY there, so themed edges can fail `s_min` support for a reason that has
nothing to do with whether the circuit is real. A null result on a themed
search is evidence about the CORPUS at least as much as about the model.

For a multi-layer circuit, pick features whose meanings plausibly relate
across layers (upstream earlier, downstream later). If you want that relation
ESTABLISHED rather than assumed, that is what discovery + validation are for —
this manual path asserts nothing, which is why it is rung 0.
"""

_STRENGTH_CALIBRATION = """\
CHOOSING STRENGTHS — the failure mode that looks like a broken model

Steering is ADDITIVE on the residual stream:

    modified = original + SUM(strength * W_dec[feature_idx])

Every member on every layer adds to the same sum. Overdrive it and the
residual is dominated by decoder vectors; the model emits whatever tokens sit
nearest that direction — high-norm multilingual fragments, not degraded
English. It looks like the model is broken. It is not.

MEASURED ENVELOPE (2026-07-21, LFM2.5-1.2B-Instruct, 2 layers, 1 edge; see
0xcc/docs/Archive/circuit-strength-calibration.md for the raw data):

    total 0.34 .. 3.07   fluent
    total 4.25           COLLAPSED to repeated determiners ("The. An. In.")
    total 8.50           12 characters of output
    total 17+            empty output

The cliff is SHARP — one step past it, output is unusable with no warning.

RULE OF THUMB: start at <= 0.15 * max_activation per member, on 2 layers, and
sweep upward while reading the generated text.

THE PER-MEMBER RULE DOES NOT BOUND THE SUM. Measured 2026-07-21 on a 4-member
3-layer circuit (crc_124fd83d1f2a): compute_cluster_allocation proposed total
3.50, EVERY member satisfied <= 0.15 x max_activation (1.1-5.9% in fact), and
3.50 collapsed generation outright — perplexity 695.9 vs 7.6 baseline. The
usable ceiling for that circuit was total ~1.4, roughly 0.4x the ~3 that a
2-layer measurement suggested. More layers means a tighter total budget, not a
looser one.

TRUST THE SWEEP OVER THE FORMULA. compute_cluster_allocation gives a principled
STARTING POINT and surfaces hazards (it flagged 'cancellation' on that circuit,
which was consistent with the tight envelope) — but it does not predict the
collapse point. Sweep and read the text; then set `intensity_range` so the dial
CANNOT reach the degradation point you observed.

WHY `max_activation` MUST BE REAL: expressing strength as a fraction of it is
what keeps members comparable. A fixture with a placeholder
`max_activation: 10.0` on every member shipped at 5 layers x 40/35/30/25/20 =
150 total — about 50x the measured ceiling — and produced pure token soup for
every caller until it was deactivated.

CAVEAT ON THE NUMBERS: one model, one prompt, one feature pair. Indicative,
not a law. Re-measure for your model. The METHOD generalises; the constant
may not.

HOW TO SWEEP: `steer_sweep` runs multiple strengths in miWorkbench and returns
generations to compare. If you sweep by hand through miServer instead, deactivate
and delete each trial circuit — leaving them active contends for layers.

JUDGING OUTPUT: do not score coherence by character set. An ASCII-word-ratio
metric rated "The.InIn. An. The." at 1.00 — perfect — because the failure mode
is REPETITION, not foreign characters. Type-token ratio (unique words / total
words) separates the cases; below ~0.4 with short output means collapse.
"""

_EVIDENCE_LADDER = """\
THE EVIDENCE LADDER — what a rung means and where it bites

  0 MINED                  "associated"                    statistics only
  1 ATTRIBUTION_SUPPORTED  "suggested (attribution-supported)"  gradients agree
  2 CAUSALLY_VALIDATED     "causally validated (edge)"     real intervention
  3 FAITHFULNESS_TESTED    "faithfulness-tested (circuit)" circuit-level

A CIRCUIT's rung is the MINIMUM over its edges — one unvalidated edge caps the
whole circuit. Failures are recorded in `tested_and_failed` WITHOUT demotion: a
failed rung-2 test does not erase a real rung-0 association.

RUNG 3 IS NOT AN EDGE RUNG. Faithfulness ablates the whole member set at once,
so it is a CIRCUIT-level result carried in `circuit.faithfulness` +
`faithfulness_status`, shown separately. A faithfulness-tested circuit still
DISPLAYS at most rung 2. This is intentional, not a gap.

WHERE IT GATES — the two planes differ, and this surprises people:

  miWorkbench: BADGE, NOT GATE. Promotion, export and steering never require any
            rung. You can promote and export a rung-0 circuit. Honesty is
            enforced by LANGUAGE instead — the word "causal" is forbidden below
            rung 2 by a build-failing copy audit.

  miServer:    GATE. Activating a circuit below rung 2 is REFUSED as
            UNVALIDATED_CIRCUIT unless you pass
            `acknowledge_unvalidated=true`. The acknowledgement does NOT
            persist — the intensity dial re-applies the same gate.

So: the discovery plane records evidence and refuses to gate; the serving
plane forces a decision. A hand-authored circuit is rung 0 by construction and
WILL be refused on first activation. That is the system working.

CLIMBING THE LADDER requires an INTERVENTION, and interventions only happen in
miWorkbench. miServer's edge sensing observes members co-firing on live traffic, but
that is explicitly never evidence about a rung — observing an edge fire says
two features fired in order, not that one caused the other.
"""

_SERVING = """\
SERVING A CIRCUIT THROUGH miServer

Once steering is active it is an AMBIENT property of the model: any client
that speaks the OpenAI API gets the steered model with no special parameters.
That is the point of the split.

SEQUENCE:
  1. `miserver_import_circuit(definition=<the document>)`
        Import does NOT activate. Returns the assigned circuit id, the
        computed rung, and `serveable`.
  2. `miserver_activate_circuit(circuit_id=..., acknowledge_unvalidated=true)`
        Required for any rung-0/1 circuit (see evidence_ladder). Check
        `serving_mode` in the response:
          "full"           = every referenced SAE bound. The whole circuit.
          "slice_fallback" = NOT the whole circuit — a per-layer projection,
                             because some SAE was unavailable. The rung header
                             is suppressed and the intensity dial is recorded
                             but NOT applied.
  3. Generate normally against the OpenAI endpoint.
  4. `miserver_set_circuit_intensity` to dial without re-importing. Range is the
     circuit's authored `intensity_range`, not a fixed 0-2.
  5. `miserver_deactivate_circuit` when done. `miserver_delete_circuit` refuses on a
     serving circuit unless `acknowledge_serving=true`.

THE HONESTY HEADER: responses carry
    x-millm-circuit-rung: 2; language="causally validated (edge)"
It is SUPPRESSED in four cases — no circuit genuinely steering, a layer
composed by two circuits, slice_fallback, or a mid-generation apply failure.
Absence means "no single rung describes what you got", never "rung 0".

SERVING A CLUSTER ON ANOTHER SAE (the same SAE shape, other weights):
  1. `miserver_list_saes` — miServer's ids (they are NOT miWorkbench's `sae_…`).
  2. `miserver_attach_sae(sae_id=..., layer=..., acknowledge_live_change=true)`
        the SAE to serve through (refused without the flag: an attach
        changes what EVERY client is served, decision D14b).
  3. `miserver_update_profile(profile_id=<cluster id>, sae_id=..., layer=...)`
        re-points the row; nothing changes on live traffic yet.
  4. `miserver_activate_cluster` — JUDGED against the weights hash the
        cluster's DEFINITION records (LATE-BIND-SWAP-READING): a known,
        different hash is refused VALIDATION_ERROR (both hashes and
        `import_sae_id` in details; null when bound by an edit); a matching
        hash serves; an unknown hash is not compared. A layer that names no
        attached SAE is SAE_NOT_ATTACHED: re-point `layer` with `sae_id`.
  5. Clean up: `miserver_deactivate_cluster`, `miserver_delete_cluster(
        acknowledge_permanent=true)`, `miserver_detach_sae(
        acknowledge_live_change=true)`.
  None of these waits for an approval: miServer runs each at once.

GLOBAL STEERING AND MONITORING (miServer's own pages; ENH-014 PW1):
  `miserver_steering(action=...)` sets the values EVERY client is steered
  by (get, set, remove, clear, enable, disable; every write needs
  acknowledge_live_change=true). Prefer a profile, cluster or circuit for
  anything you want to keep, and miserver_generate's `steering` for one
  request. `miserver_monitoring(action=...)` reads and configures feature
  monitoring (configure changes only the fields named).

CONTENTION: the unit is the LAYER, not the feature, because steering is
additive on the residual stream. Two circuits on layer 12 are writing to the
same place regardless of which features they name.
  * CONTENTION (same layer, different features) is overridable with
    `allow_layer_overlap=true` — IF `CIRCUIT_ALLOW_CONCURRENT` is enabled in
    the deployment, which is checked FIRST and cannot be overridden.
  * COLLISION (same layer AND same feature) is NEVER overridable. Retrying
    with the override will be refused again.
  * Composition has a measured cost: two steered layers at strength 5
    destroyed generation on LFM2.5-1.2B-Instruct. One model, one fixture —
    indicative, not exhaustive.
"""

_TROUBLESHOOTING = """\
TROUBLESHOOTING — symptoms that mislead

"The model outputs token soup / foreign fragments / repeated determiners."
    Almost certainly steering strength, not a broken model. PROVE IT: deactivate
    the circuit and generate again. If output is fluent, strength is the cause.
    See strength_calibration. This exact symptom traced to a circuit running
    ~50x the usable ceiling.

"Activation was refused with UNVALIDATED_CIRCUIT."
    Working as designed. The circuit is below rung 2. Pass
    `acknowledge_unvalidated=true` if you accept steering on unvalidated
    evidence. You will need it again for the intensity dial.

"Activation was refused with VALIDATION_ERROR naming two weights hashes."
    The SAE it would steer is not the one the definition was built on (same
    shape, other weights), and nothing compared them: the layer or cluster was
    bound late, or the SAE its import compared has since been replaced. It is
    judged against the DEFINITION's hash (miServer LATE-BIND-SWAP-READING). A
    circuit lists layers in `details.late_bind_weights_mismatch`; a cluster's
    `details` hold the hashes, and `import_sae_id` (null for a cluster bound by
    an edit). No flag overrides it: attach the SAE it was built on.

"The intensity dial returns AMBIGUOUS_ACTIVE_CIRCUIT."
    More than one circuit is serving, so "the active circuit" is not one thing.
    Name the circuit explicitly.

"serving_mode came back slice_fallback."
    Some referenced SAE was not bound. You are serving a PER-LAYER PROJECTION,
    not the circuit. The dial is recorded but not applied, and the rung header
    is suppressed. Check which SAEs are attached in miServer.

"The rung header is missing."
    Four causes: a composed layer, slice_fallback, no intervention ran, or a
    mid-generation apply failure. It is suppressed rather than wrong.

"Sensing is enabled but there are no events."
    Expected for arbitrary feature indices — the edges must actually co-fire on
    your traffic. `miserver_circuit_sensing_status` reports how many edges are
    sensable. If `requests_sensed == 0`, no request reached sensing at all —
    that is a wiring fault, not quiet traffic.

"A feature query returned zero labelled features."
    Check the join key. Features key on the SAE (`external_sae_id`), not the
    training. Querying by training_id can return nothing for a fully-labelled
    corpus.

"A miserver_* tool returned {"unavailable": "miserver", ...}."
    The serving runtime is unreachable. Report the reason; do not retry in a
    loop. Distinguish this from {"error": ...}, which means YOUR call was
    malformed, and from a coded refusal, which means the operation was
    declined on its merits. Three different responses are required.
"""

_DISCOVERY_PIPELINE = """\
THE REAL DISCOVERY PIPELINE — fully available over MCP

This is the intended way to produce a circuit. Hand-authoring (see
circuit_authoring) asserts nothing and stays at rung 0; this pipeline EARNS
each rung. Every stage below is an MCP tool.

  1. `start_circuit_capture`      GPU. Two-phase: runs a probe and stops at a
                                  cost estimate; call again to confirm. Writes
                                  a sparse per-layer firing store plus a
                                  train/heldout document split.
     `list_circuit_captures`      progress / status

  2. `run_circuit_discovery`      NO GPU — pure statistics over the store.
                                  PMI/lift over a within-document circular-
                                  shift null, Benjamini-Hochberg FDR, then
                                  held-out replication on the excluded docs.
                                  -> RUNG 0 (mined)
     `get_discovery_results`      candidates + the statistical report

  3. `run_attribution_pass`       GPU. Gradient attribution through the SAE
                                  codes; checks sign agreement and magnitude.
                                  -> RUNG 1 (attribution-supported)

  4. `validate_circuit_edges`     GPU. REAL INTERVENTION: ablates the upstream
                                  feature and measures the downstream effect
                                  vs a support-matched non-edge null.
                                  -> RUNG 2 (causally validated)
     `list_validation_manifests` / `get_validation_manifest` / `reproduce_validation`
                                  the audit trail, and re-running it

  5. `create_circuit`             build the circuit from selected candidates.
                                  Circuit rung = MIN over its edges.

  6. `run_circuit_faithfulness`   GPU. Circuit-level necessity/sufficiency by
                                  ablating the whole member set.
                                  -> recorded in `faithfulness`, NOT as an
                                     edge rung (see evidence_ladder)

  7. `promote_circuit`            a badge, not a gate — never required
     `export_circuit_definition`  the portable document for miServer
     `export_circuit_slices`      per-layer cluster projections for
                                  single-SAE consumers

SEQUENCING: the stages gate each other. Attribution-ordered validation is
refused unless attribution completed; faithfulness needs a discovery run id
because its prompts come from the capture store. GPU stages take a single-GPU
advisory lock — one at a time.

WHEN TO HAND-AUTHOR INSTEAD: quick experiments, reproducing a known circuit,
or when you already know which features you want and only need to tune
strengths. Be honest about the rung — a hand-authored circuit is rung 0 and
miServer will require `acknowledge_unvalidated=true`.
"""

_TOOL_MAP = """\
THE SURFACE BY INTENT — what you are trying to do

Grouped for orientation. This is PROSE and may lag the code; for the
COMPLETE list derived from the live registry, use topic='tools'.

Written because a coverage audit found the server instructions named 17 of 92
tools, with FOUR ENTIRE CATEGORIES unmentioned. Every tool below has a good
docstring; what was missing was knowing they exist.

FEATURE ANALYSIS (`read`, `labeling`)
  list_extractions, list_trainings, get_extraction_summary
  search_features, get_feature, get_feature_examples
  get_feature_token_analysis    which tokens drive it
  get_feature_logit_lens        what it pushes toward in output space
  get_feature_correlations      features that co-vary with it
  get_feature_nlp_analysis      linguistic summary (only if precomputed)
  get_feature_ablation      statistical impact estimate — NO model inference,
                            NOT a causal claim
  update_feature_label      writes carry label_source='mcp_agent'
  run_enhanced_labeling     two-pass LLM labeling (background job)
  get_enhanced_label

GROUPING — features that fire together (`groups`)
  compute_feature_groups    background precompute; get_grouping_status polls it
  get_feature_groups        groups sharing a top token with similar context
  get_feature_group_members
  find_features_by_token    exact | normalized matching
  find_related_features     via shared tokens, context overlap, correlations
  This is the SINGLE-LAYER cousin of circuit discovery. Groups become cluster
  profiles; circuits span layers.

CLUSTER PROFILES — tuned single-layer artifacts (`profiles`)
  list_cluster_profiles, get_cluster_profile, save_cluster_profile
  export_cluster_definition   portable `mistudio.cluster-definition/v1`
  compute_cluster_allocation  budget/strength allocation across members

STEERING — try it, measure it (`steering`)
  enter_steering_mode        OPTIONAL and loads nothing: it starts an idle
                             worker, which the next steer_* submit REPLACES
                             (one fresh worker per task, by design).
  exit_steering_mode         Stops any idle worker. Not a VRAM leak guard: a
                             worker exits by itself after each generation task
                             and its model goes with it.
  get_steering_mode, steering_status, get_approval_status
  steer_sweep         SAME feature at MULTIPLE strengths — the calibration
                      workhorse (see strength_calibration)
  steer_compare       steered vs unsteered, side by side
  steer_combined      multiple features at once
  cancel_steering_task, get_steering_result
  stage_steering_setup  SET UP the Steering page for the operator (runs
                        nothing): SAE, features with 1-4 strengths each, a
                        prompt template by name, generation params. Their
                        next page refresh applies it; they press Generate.
  get_staged_steering_setup, mark_staged_steering_setup_applied (withdraw)

EXPERIMENTS — keep what you found (`experiments`)
  save_experiment, list_experiments, get_experiment

CIRCUITS — multi-layer, evidence-graded (`circuits`, 19 tools)
  See the discovery_pipeline topic. Also: get_circuit, list_circuits,
  update_circuit, import_circuit_definition, export_circuit_slices,
  get_validation_manifest / list_validation_manifests / reproduce_validation.

miServer SERVING (`miserver_*`; present only when MISERVER_API_URL is set)
  miserver_status                    what is steering RIGHT NOW, one call

  circuits   miserver_list_circuits, miserver_circuit_status, miserver_import_circuit,
             miserver_activate_circuit, miserver_deactivate_circuit,
             miserver_set_circuit_intensity, miserver_export_circuit,
             miserver_delete_circuit
  claims     miserver_circuit_claims, miserver_release_circuit_claims
             (layer ownership; the recovery path for a stuck claim)
  circuit    miserver_circuit_sensing_status, miserver_circuit_sensing_events,
   sensing   miserver_circuit_sensing_event, miserver_circuit_sensing_enable,
             miserver_circuit_sensing_disable, miserver_circuit_sensing_clear
             (edge co-firing on LIVE traffic; _clear is irreversible and
             requires an explicit scope)
  clusters   miserver_list_clusters, miserver_import_cluster,
             miserver_activate_cluster, miserver_deactivate_cluster,
             miserver_export_cluster, miserver_hub_search,
             miserver_delete_cluster   (acknowledge_permanent=true)
  profiles   miserver_list_profiles, miserver_activate_profile,
             miserver_deactivate_profile, miserver_update_profile,
             miserver_delete_profile   (acknowledge_permanent=true)
             (activate REPLACES live steering — check miserver_status first;
             miserver_update_profile edits a cluster too: name, description,
             SAE, layer)
  SAEs       miserver_list_saes, miserver_attach_sae, miserver_detach_sae
             (miServer's own SAE ids; attach and detach change what EVERY
             client is served, and a detach deactivates what steered
             through that SAE; both need acknowledge_live_change=true)
  ENH-014 PW1 (family tools take `action`; acknowledge_* where marked):
    miserver_sae          download, preview, cancel a download, delete
                          (delete: acknowledge_permanent; no token taken;
                          the exact `action` values are in its schema)
    miserver_steering     global steering: get, set, remove, clear,
                          enable, disable (writes: acknowledge_live_change)
    miserver_monitoring   get, configure, enable, disable, top_features,
                          clear_history, reset_statistics (acknowledged)
    miserver_profile      create, save the current steering, import,
                          export (a new profile is inactive; a cluster
                          names its tool)
    miserver_model_lock   lock, unlock (acknowledge_live_change; NOT a lease)
    miserver_set_environment  non-telemetry runtime settings
                          (acknowledge_live_change; some keys are the
                          operator's alone and miServer refuses them)
    miserver_reset_breaker, miserver_test_hf_token (no token in or out)
    miserver_delete_probe_session  waits for the operator in miServer
    miserver_delete_batch_file     acknowledge_permanent; an OUTPUT file
                          waits for the operator in miServer
  cluster    miserver_sensing_status, miserver_sensing_events,
   sensing   miserver_sensing_enable, miserver_sensing_disable,
             miserver_sensing_config   (config WRITES a quorum; status reads)
  dial       miserver_set_intensity   (the active cluster's, or any
             cluster's with cluster_id)
  probe      miserver_probe_capacity, miserver_get_probe_limit_recommendation,
   limits    miserver_request_probe_limits (a slowdown budget: N% of the
             model's own time per token, default 5%; unit pct or ms; no
             behaviour count; waits for the operator in miServer)
  settings   miserver_get_environment, miserver_get_environment_history,
             miserver_set_telemetry   (TELEMETRY_* keys only; waits for the
             operator in miServer's Approvals page, decide_in: "miserver")
  context    miserver_set_model_context_ceiling (a GGUF model's stored
   ceiling   ceiling: tokens, "max" or null; waits for the operator in
             miServer) — see topic='model_management'
  J-Lens     miserver_list_jlens_lenses, miserver_get_jlens_lens,
   lenses    miserver_import_jlens_lens (exactly one of hub, local_path or
             a miWorkbench handoff), miserver_mount_jlens_lens (waits for
             the operator in miServer; MODEL_NOT_RESIDENT -> next
             miserver_load_model), miserver_unmount_jlens_lens,
             miserver_jlens_readout (a read, not a cause; JLENS_NOT_MOUNTED
             -> next miserver_mount_jlens_lens),
             miserver_request_jlens_ungated_override and
             miserver_revoke_jlens_ungated_override (both wait in miServer),
             miserver_delete_jlens_lens   (acknowledge_permanent=true)

SAE LIFECYCLE (`saes`; ENH-014 PW3a) — family tools: one `action` per call,
the actions listed in each tool's `action` enum
  manage_feature_extraction   start one SAE's or a batch's (GPU: waits), or cancel
  manage_sae                  download and preview (anonymous Hub reads), import from
                              a file or a training, upload (a publish: waits), delete
                              (waits)
  manage_sae_training         start, control (resume waits), evaluate, finalize
                              (force needs acknowledge_permanent), delete (waits)
  manage_training_checkpoints prune one training's, prune every training's, delete
                              one (each waits for approval)
  manage_neuronpedia          export, cancel or delete an export, push to the local
                              Neuronpedia, compute dashboard data
  A gated action's first call answers pending_approval and runs nothing; call
  again with the SAME arguments and approval_request_id once approved.

MODELS, JOBS AND CLEANUP (ENH-014 PW3a)
  manage_activation_extraction (`models`)  estimate, start, retry, cancel, delete
  manage_model (`models`)                  rename, redownload
  manage_labeling_job, manage_nlp_analysis, manage_enhanced_labeling_job (`labeling`)
  delete_circuit_run (`circuits`)          kind capture or discovery; waits
  delete_probe_spot_check, delete_behaviour (`probe_monitors`)
  manage_steering_recovery (`steering`)    free the GPU or reset (acknowledge_live_change)
  manage_failed_tasks, release_analysis_gpu (`jobs`)
  An argument the action does not use is refused before anything is sent.

WEIGHT-SPACE PROGRAMMING (`wsp`; ENH-010) — see topic='wsp'
  capture_wsp_heldout       held-out activations on one GPU card; ALWAYS waits for
                            the operator; refuses up front when no card has the
                            memory the model needs (gpu_memory_insufficient)
  import_wsp_candidate      a verdicted miForge candidate (by `wspc_…` id or its
                            documents) as a NEW probe that earns its rung at import;
                            ALWAYS waits for the operator
  build_wsp_bundle          a probe's bundle on the CPU (the input of a miForge
                            experiment); spends no held-out use (PW3a)
  manage_wsp_experiment     action= start (miForge's operator decides) | list |
                            get | evaluate (waits for the operator); then
                            import_wsp_candidate(experiment_id) imports its verdict

PRESETS AND SETTINGS (`presets`, `settings`; ENH-014 PW3b)
  list_presets(kind)              extraction, prompt or training templates (labeling
                                  prompt templates: list_labeling_templates)
  manage_extraction_template, manage_prompt_template, manage_training_template,
  manage_labeling_prompt_template action= create | update | delete | favorite |
                                  import | export (+ duplicate, clone, set_default);
                                  delete needs acknowledge_permanent=true;
                                  set_default changes what every labeling run asks
  manage_setting                  action= set | delete, non-secret keys only; the
                                  checkpoint-pruning keys WAIT for the operator
                                  (re-call with approval_request_id)

CURATION (ENH-014 PW3b)
  set_feature_star                yellow | purple | aqua | none (aqua protects a label)
  manage_cluster_profile          action= update (incl. sae_id re-bind) | delete
                                  (WAITS for the operator) | import
  manage_dataset                  action= update (rename, junk-filter defaults) | delete
  manage_tokenization             action= create | preview | cancel | delete
  list_judge_endpoint_models      the models a judge endpoint serves (no key sent)
  refine_cluster_edge             which member pairs carry a cluster edge (CPU,
                                  association only: rung 1 at best)

Family tools (`manage_*`): one tool per resource, a required `action`; an
argument the action does not use is refused with nothing sent.

JOBS
  get_task_status                 poll ANY background job

UNRECOVERABLE DELETES — ALWAYS wait for the operator (no setting turns it off)
  delete_extraction  (read)       an extraction AND every feature, label and
                                  activation example from it
  delete_experiment  (experiments) a saved steering experiment
  The first call files an approval and deletes nothing; poll
  get_approval_status, then re-call with the same arguments plus
  approval_request_id (spent once, for exactly that id).

CATEGORIES ARE GATED. `MCP_TOOL_CATEGORIES` decides what is registered; the
miserver_* ones need MISERVER_API_URL. If a tool you expect is absent, it was not
enabled — that is configuration, not a missing feature.
"""


_MODEL_MANAGEMENT = """\
MODEL MANAGEMENT — getting weights, and getting them served

TWO CATALOGUES, and they are not the same thing.

  miWorkbench (`list_models`, `download_model`, …)
      The weights miWorkbench RUNS ON: extraction, SAE training, steering, J-lens
      fitting. It needs a PyTorch module tree to hook, so it loads a model for
      the duration of a task and releases it. There is no residency and nothing
      to unload.

  miServer (`miserver_list_models`, `miserver_load_model`, …)
      The weights miServer SERVES, behind the OpenAI API. It holds exactly ONE
      model resident. Loading evicts whatever is there, along with any SAE
      attached to it.

The same repo present in both is TWO downloads on disk. Copying an id between
them finds nothing.

THE ORDINARY SEQUENCE (miServer)

  miserver_list_models            what is here, what is serving, what went wrong
  miserver_preview_model_repo     what is IN a repo, without downloading it
  miserver_download_model         one quantization; poll miserver_get_model
  miserver_load_model             make it the served model: waits for the operator
                               in miServer's Approvals page (decide_in: "miserver");
                               poll miserver_get_approval_status, then until `loaded`;
                               `context_ceiling` (GGUF) sets the window for that load
  …use it through /v1/chat/completions…
  miserver_unload_model           free the card

GGUF: PREVIEW BEFORE YOU DOWNLOAD

A GGUF repository holds many MUTUALLY EXCLUSIVE quantizations. Downloading the
repo downloads all of them: 121 GB, where the one you want is 2.78 GB. Both
figures are measured, not illustrative.

`miserver_preview_model_repo` returns `gguf_quants`, each with a MEASURED size.
Pass the chosen entry's `label` as `gguf_label` and its files' `path`s as
`gguf_files` — they are exactly what `miserver_download_model` expects, so no
filename is ever guessed.

Two traps the preview already handles, and you should not re-derive:

  * A quantization may be SPLIT across numbered parts (`is_split`). EVERY part
    is required. A subset produces a directory that looks complete and a model
    that cannot load.
  * `gguf_companions` are projectors, not quantizations. `mmproj-f16.gguf` on a
    31B repo is a 1.2 GB vision projector — it reads like a bargain and serves
    nothing.

NAMES CARRY THE QUANTIZATION

A GGUF model is named `repo:QUANT` — `…-GGUF:Q4_K_M`, `…-GGUF:IQ4_XS`. Two
quantizations of one repository are DIFFERENT MODELS with different sizes and
different quality, and both are separately selectable in any OpenAI client.

Name one EXACTLY when calling /v1/*. A bare repo name resolves while only one
quantization exists and otherwise returns a 400 listing the tags — it will not
silently pick one, because that would make the served model depend on which was
downloaded first.

THE CONTEXT YOU GET IS NOT THE CONTEXT YOU ASKED FOR

A GGUF model loads at the largest context that FITS in VRAM, up to its ceiling.
On the 24 GB card here, 8192 was once requested and 4096 obtained — on BOTH
quantizations tried, including the smaller one. `miserver_list_models` reports
the ACTUAL figure for the resident model, and `miserver_get_model` says why
(`kv_cache_type`, `supports_embeddings`, `gguf_load`: the ceiling and its source,
the declared length, the predicted fit, every construction tried).

Read it before sending long prompts. A 4703-token labeling prompt against a
4096 window fails, and nothing else on the system explains why.

SETTING THE CEILING (GGUF; miServer contract v1.30)

The ceiling is the most context a GGUF load may use: a number of tokens (at
least 2048), or "max" for as large a window as fits on the card(s) the model is
placed on, up to the length the model declares. Three sources, the first set wins:

  miserver_load_model(model_id, context_ceiling=65536 | "max")
                               for THAT load only; on the operator's card and in
                               the request_digest; the load still waits for them
  miserver_set_model_context_ceiling(model_id, context_ceiling)
                               the model's own setting, for every later load
                               (auto-loads included); waits for the operator
                               (model_context_write); null clears it; the loaded
                               window changes only at the next load
  miServer's GGUF_CONTEXT_LENGTH  the default when neither is set

"max" reserves most of the card, which miWorkbench's own GPU work shares: put it
back (load again without a ceiling, or set null) when the long window is no
longer needed. A record reports max as `context_ceiling: 0`.

Refused before anything is sent: a value below 2048, 0, or anything that is not a
number or "max" (`invalid_context_ceiling`); a ceiling on a load against a
miServer older than v1.30 (`miserver_context_ceiling_unsupported` — it would
IGNORE the field and load at its own default; the `fix` says what to do).
miServer itself refuses (422, `millm_refused`, nothing filed) a ceiling above the
model's declared length or on a transformers model.

DELETES ARE GATED, AND THE GATE IS THE USEFUL PART

`delete_model` and `miserver_delete_model` refuse unless
`acknowledge_permanent=true`, and the refusal names the model, its
quantization and its size. That is how you tell a stale id from the right one
BEFORE destroying tens of gigabytes. Read the refusal; do not reflexively
re-send with the flag.

Already enforced server-side, so you do not need to check first:
  * miServer refuses to delete a LOADED model outright — unload it first.
  * miWorkbench refuses (409) when a TRAINING references the model.

Not enforced anywhere: extractions, SAEs and J-lens artifacts fitted from a
miWorkbench model SURVIVE its deletion, and then name a model that is gone.

WHEN A DOWNLOAD LOOKS STUCK

`download_progress` is tracked in-process and reads null from another worker.
Null means progress is UNKNOWN, not zero. Watch `status`, not the percentage —
`miserver_list_models` and `miserver_get_model` say which case you are in.
"""

_BEHAVIOUR_DETECTORS = """\
BEHAVIOUR DETECTORS — does a behaviour's detector meet its own bar? (any behaviour; keys below are
placeholders like `<behaviour-key>`)

1. Define the bar on the behaviour (`create_behaviour`, or `new_behaviour_version` with `base_version`):
   success_criteria [{id, detector, subset, held_out_test?, target_fpr?, min_recall}], held_out_columns,
   sub_questions, models, calibration_floor. A refusal names the field and the rule; things not there
   yet come back as warnings with a `next`. `get_behaviour_checklist` shows what is missing.
2. Bring the data in if it is not in miWorkbench yet (`download_dataset`: repo, optional config, split and
   revision; no GPU, no approval; returns the new row at once, poll `get_dataset` until it reads ready).
   Register views (`register_probe_dataset`) with `behaviour`, `group_columns` (columns to break down by
   and held-out columns), `sub_question`; add columns later with `update_probe_dataset_columns`. For a
   miDataworks version, name it with `dataset_version_id` and the split: miWorkbench fetches the version's
   manifest and refuses the view (409) when the split's row count differs from the download. With
   miDataworks absent that answers {"unavailable": "dataworks", ...} and registers nothing.
   A view sent by miDataworks from a rule set with a span output carries a span_column (the evidence's
   character offsets per row); by hand, name the column. Without one nothing below recommends a rule.
3. Choose the pooling rules (`recommend_probe_rules`, with a model_id to size the window in its tokens):
   from the span column it reads the evidence's share of the row, its position, the length spread and the
   negatives that carry the same surface form. A local pattern (an identifier in a long text) gets max
   and rolling_mean_max with rolling_windows near the evidence's width; a whole-text behaviour gets
   mean. A run that omits a recommended rule is refused (rule_choice_omits_recommendation) unless
   config.acknowledge_rule_choice gives the reason, which the run records. After training the run's
   environment.rule_diagnostics reports the evidence's dilution over the scored tokens and each probe's
   constant floor (the share of rows sitting at its minimum score).
   Size the run on the CPU if it is large (`forecast_probe_training_run`: host memory needed against
   what is usable now, and the figures per number of chosen layers; `start_probe_training_run` also does this on its
   first call and refuses a run that will not fit).
   Train and evaluate (`start_probe_training_run`, `evaluate_probe_monitor` — both wait for the
   operator's approval; a run ranks its probes by recall at the calibrated decision). Rung 2 needs four
   things (ENH-006 D82, D84): every out-of-distribution set clears 0.5 (AUROC interval); on each of them
   the probe catches at least half the positives AT ITS SHIPPED BAR (setting rung2_min_recall); and on an
   everyday-text view (role everyday_text: ordinary prose, no positives) and a nonsense-text view (role
   nonsense_text — `create_nonsense_text_dataset` makes one, seeded, no GPU), each at least 1,000 rows by
   default, its false alarms at the shipped bar are at most 2x its target rate. Evaluate one of each.
   TRUNCATED ROWS DO NOT COUNT (ENH-010 G5): a row longer than the run's max_length is cut before scoring —
   a shape miServer never serves — so it is left out of every rung check, calibration and breakdown and
   reported with how many fire ("148 truncated rows are not counted (148 of them fire)"). The rung states
   "rows longer than <max_length> tokens are not measured". An evaluation recorded before this has no mask
   and reads "truncation not recorded" until `backfill_probe_truncation` (CPU) proves it.
4. Break an evaluation down (`get_probe_breakdown`): recall and false positives per value of a declared
   column at the decision a deployment applies; small groups are flagged, never dropped.
5. Judge the criteria (`get_detector_success_report`): met / not_met / not_assessable with reasons and
   `next`; stored and deduplicated — read again with `read_detector_success_report`, list with
   `list_detector_success_reports`; `stale` names what moved since.
6. Compare models (`compare_detectors_across_models`).
7. See the family on one model (`get_probe_family` with model): the primary and candidate probes, each
   member's facts, flags where a member differs from the family's majority, and coverage of every declared
   sub-question — a missing one carries the `next` call that trains it (`start_probe_training_run`, each
   approved separately) or registers its training view first (`register_probe_dataset` with
   `sub_question`). `get_behaviour_checklist` shows the family steps (family trained, blend report,
   family exported); the behaviour's status still reads its primary probe.
8. Evaluate blends of the family (`evaluate_probe_blends` with the dataset version, or the views named):
   CPU only; it returns a report id at once — poll `get_blend_report`. If a member lacks stored scores the
   call is refused with the exact `evaluate_probe_monitor` calls to run (a calibration view needs a
   sample size, so every member scores the same rows). Read the ranked candidates, the in-fold figures,
   each test view's recall with its interval, the per-subgroup figures and the criterion verdicts; a stale
   report names what moved — `rerun_blend_report`. Per-row values: `get_blend_report_scores`.
   With a rule set on the version, `rules_or_<name>` candidates (rules OR the blend, its bar cut as a union)
   read the rule verdicts a completed `evaluate_detector_with_rules` cached on every view; without them the
   call is refused naming that call (probe-only candidates still run).
9. Record the advice (`set_suggested_blend`, read back with `get_suggested_blend`): it binds nothing — the
   application blends; `get_detector_success_report` judges blend criteria on it. To have miServer SERVE one
   behaviour verdict beside the member results (G19), export a candidate with `export_behaviour_verdict`
   (the default to serve is rules_or_any_of; give evaluate_probe_blends a veto_scope first when the rule veto
   should suppress only some members). It is refused for a stale report, for members without a built
   definition, and when the union is over the target unless acknowledge_over_budget says why; then attach the
   returned definition with `miserver_set_behaviour_verdict` (read back with `miserver_get_behaviour_verdict`).
10. Rules (a behaviour's rule set, attached as `rule_set` on the version: a miDataworks reference or inline):
   check it with `validate_rule_set` (schema, patterns, its own cases — failing cases are named); try it on
   one text or conversation with `evaluate_rule_signals` (match, veto, unknown with its reason, spans).
   Operator code (`code_rule`) is accepted and reads PENDING (`runner_unavailable`), never false, until this
   miWorkbench has its isolated runner switched on. Then send each code document inline (code_rules) and file
   `request_code_rule_approval` with its own cases (run twice in the runner first); the OPERATOR approves the
   hash in miWorkbench — you cannot. A fired code rule has a count and `spans: null`; a failed one makes its row
   unknown with the runner's reason (a timeout, a resource limit, …), never "did not fire".
11. Judge rules and the probe together (`evaluate_detector_with_rules` with the probe and its evaluated
   views): rules alone, probe alone and rules or probe per view and group, unknown rows counted, producer
   rule columns compared (declare them with `update_probe_dataset_columns`: `text_column`, `rule_columns`),
   and the union bar on the calibration negatives. CPU, no approval: poll `get_detector_rules_evaluation`
   (or `get_task_status`), list with `list_detector_rules_evaluations`, stop with
   `cancel_detector_rules_evaluation`. Its cached verdicts let `get_detector_success_report` judge the
   `rules_alone` and `rules_or_blend` criteria and the rule subsets. Without recorded calibration positions
   the answer names the GPU re-cut that writes them (`recalibrate_probe_monitor` with `recut_windows`).
12. Move a rule set into miServer (`miserver_validate_rule_set`, then `miserver_import_rule_set`). A declarative set
   imports in one call. A set that names operator code (a `code_rule` signal, or miServer's envelope
   {rule_set, code_modules} carrying the code documents) waits for the OPERATOR in miServer's Approvals page:
   the call returns miServer's pending answer (approval_id, request_digest, decide_in: "miserver") and miServer imports
   it once, by itself, when approved. Poll miserver_get_approval_status; never re-submit. You cannot approve it.
13. Size what miServer will run (`miserver_probe_capacity`, `miserver_get_probe_limit_recommendation`). Since miServer
   contract v1.25 the limit is a slowdown budget: probes may slow each token by at most 5% of the model's
   own measured time (decode per generated token, prefill per 1,000 prompt tokens). There is no limit in
   behaviours (max_behaviours reads null, "not enforced"); the recommendation's capacity block says how many
   reference sets and dense probes fit. To change it, `miserver_request_probe_limits` with the recommendation's
   digest, or with decode_budget / prefill_budget as {value, unit: "pct" (default) | "ms"}; it waits for
   the operator in miServer. approval.superseded: true marks a pre-v1.25 ms approval the 5% budget replaced.
No step needs the UI, a script or a file download.
"""


_WSP = """\
WEIGHT-SPACE PROGRAMMING (ENH-010) — the `wsp` tools, and what waits for whom

miForge proposes edits to a probe's weights; miWorkbench keeps every held-out row
and scores miForge's candidates on them. Two steps on this side change state, and
BOTH ALWAYS WAIT FOR THE OPERATOR (whatever MCP_PROBE_GPU_APPROVAL says). Between
them, `build_wsp_bundle`(probe_id, heldout_view_ids?, supplement_view_ids?) packs the
ready captures into the bundle a miForge experiment edits against: CPU, no approval,
no held-out use spent (ENH-014 PW3a); it refuses capture_not_ready, heldout_reused
and bundle_kind_unsupported before queueing:

1. `capture_wsp_heldout`(probe_id, dataset_ids?) — capture the probe's held-out
   activations: a GPU job that loads the probe's model once, on ONE card, captures
   each held-out set at the probe's layer and checks each set REPRODUCES its stored
   evaluation (`parity`; a capture that does not is unusable). Read first:
     * every call reads `GET /wsp/captures/preflight` — the sets and their rows,
       which would run (a set already ready, pending or running is kept), and
       whether a card has the memory the model needs NOW (the loader's own figure:
       weights at the row's quantization plus 2 GB headroom, on the card the run
       asks for, "auto" = the freest);
     * no card has it → {"refused": "gpu_memory_insufficient", ...}: nothing is
       filed or spent. Free a card (another job, or miServer's resident model —
       `gpu_preflight` shows both) and call again. The route refuses the same way
       for the operator (409 `gpu_memory_insufficient`), before anything is queued;
     * every set already captured or under way → nothing is filed; the answer
       lists the sets.
   A probe evaluated without recorded positions is refused
   `evaluation_positions_not_recorded`: re-evaluate it (`evaluate_probe_monitor`).
   A `supplement` view (register_probe_dataset role supplement: extra PRACTICE
   rows, negatives only, such as another generator's) is evaluated and captured
   the same way; its evaluation never counts towards the rung, and it goes into a
   bundle only as a validation-only practice supplement, never as a held-out set.

2. `import_wsp_candidate`(candidate_id | run_document, patch_manifest,
   edit_npz_b64; acknowledgement?) — import a verdicted miForge candidate as a NEW
   probe (`derived_from` names the parent, which never changes). The new probe
   EARNS ITS RUNG AT IMPORT: the import calibrates it and evaluates it on every
   held-out capture, then sets its rung from those evaluations, so it can come in
   at rung 2 (`pm_ae08dd79a26e` did). `get_task_status` carries the rung.
     * `candidate_id` (`wspc_…`) alone: miForge's API supplies the run document,
       the patch manifest and `edit.npz` (MIFORGE_API_URL on this server; without
       it the answer is {"unavailable": "miforge", ...}). Or pass the three
       verbatim. Given together, each document must be that candidate's:
       `candidate_run_mismatch`, `candidate_bundle_mismatch` or
       `candidate_patch_mismatch` is refused before anything is filed, as is a
       candidate miForge has not evaluated (`run_not_evaluated`).
   A verdict other than `improved` needs `acknowledgement` {verdict, reason}. So does
   an `improved` that no fresh primary held-out set confirms (each primary set that
   read improved has `heldout_uses` above 1; miForge's standing `improved_unconfirmed`,
   FU-7b): its acknowledgement names `improved_unconfirmed`. The
   route's checks run only on the approved re-call; a refusal there (`nothing_to_import`,
   `acknowledgement_required`, `patch_base_mismatch`, `patch_hash_mismatch`,
   `patch_outside_limits`, `run_sha256_mismatch`, ...) spends the approval
   (`failed`): fix the input and file a new one.

THE APPROVAL, for both: the first call files ONE request and answers
{"approval_request_id", "status": "pending_approval"}. Poll `get_approval_status`
(it never spends). Once approved, re-call with the SAME arguments plus
approval_request_id: the tool sends the request to its route with the id in the
approval-request header and the ROUTE spends it — once, and only for the
payload the operator saw (other arguments answer status "mismatch"). A spent,
denied, expired or failed id answers its status; file a new request by calling
without the id. You cannot approve; the operator does, in miWorkbench's Approvals
view, where the capture's card shows the sets, their rows and the GPU it will use.

Then poll the returned task with `get_task_status`.

EXPERIMENTS (`manage_wsp_experiment`, ENH-014 PW3a): `start`(probe_id, bundle_id,
kind, task, endpoint_id, primary_sets, mode?, options?) asks miForge to run an
edit on a ready bundle. MIFORGE'S operator decides it: the answer's `approval` says
decide_in "miforge", then "server_runs"; miForge starts the run itself once
approved, so never call start again for it. Poll `get`(experiment_id); the
experiment is under `experiment`. `list`(probe_id) also shows runs started in
miForge on the probe's bundles. A candidate with no verdict
(`awaiting_evaluation`) is scored by `evaluate`(experiment_id), which spends a use
of every held-out set and so waits for miWorkbench's operator (re-call with
approval_request_id; nothing is filed when miForge is not configured or the
experiment does not await an evaluation). A `verdicted` experiment is imported
with `import_wsp_candidate`(experiment_id, acknowledgement?): the verdict THAT
experiment evaluated, never a later one; it waits for the operator like the
other imports.

BUNDLES (`build_wsp_bundle`, above) name their sets:
`heldout_view_ids` is exactly which held-out views go in (the calibration capture
always does) and `supplement_view_ids` the practice supplements. A held-out set
miForge has already scored is refused `heldout_reused` (read from miForge's own
held-out uses; 503 when they cannot be read), and so is one that shares a row key
with an earlier bundle of the probe: a held-out set is scored in one bundle's
history only.
"""


_PROBE_MONITORS = """\
A probe monitor is a linear detector for one concept over one layer's residual stream, with an evidence ladder
computed from the evidence. The chain, in order (moved here from the server instructions, 045 FR-5):

1. Data. `list_datasets` finds what is downloaded; `download_dataset` brings one in (a pinned `revision` keeps it
   reproducible); `get_dataset_rows` reads its rows before any view exists. `register_probe_dataset` makes a view of it: train, eval, calibration, everyday_text or
   nonsense_text; `create_nonsense_text_dataset` makes and registers a nonsense set (`exclude_view_ids` for a
   fresh one that shares no row, by text key, with earlier sets: a new held-out set must).
2. Rules. `recommend_probe_rules` says which pooling rules fit the training view, from its span column. A run that
   omits a recommended rule is refused unless `config.acknowledge_rule_choice` says why.
3. Cost. `forecast_probe_training_run` checks host memory on the CPU before any GPU is asked for.
4. Train. `start_probe_training_run` is a GPU start and waits for the operator: the first call returns
   {"approval_request_id", "status": "pending_approval"}; re-call with the same arguments plus that id once
   approved. Poll `get_approval_status`; you cannot approve it. Then `list_probe_monitors(run_id)`.
5. Evaluate. `evaluate_probe_monitor` is the second GPU start, gated the same way. Rung 2 is reached when every
   out-of-distribution set clears 0.5 AND catches at least half its positives at the shipped bar, plus an
   everyday_text and a nonsense_text set with few false alarms.
6. Ship. `build_probe_definition` builds the portable `mistudio.probe-definition/v1` document; below rung 2 it needs
   an acknowledgement. `miserver_import_probe` and `miserver_arm_probe` serve it.
`recalibrate_probe_monitor`, `start_probe_judge_run` and `start_probe_spot_check` are gated like the two starts.
"""


_RESULTS = """\
What a tool answers, and what its annotations mean (045; phase B adds the suite's result language).

Every answer is one of four shapes:
  * the resource you asked for (a dict, or a list as structuredContent {"result": [...]});
  * {"unavailable": <app>, "reason": …}: miWorkbench's backend, miServer or miDataworks is down. Report the reason;
    do not retry in a loop;
  * {"refused": <code>, …, "next": …}: the request was understood and declined. Follow `next`;
  * a pending approval: {"approval_request_id", "status": "pending_approval"} for miWorkbench's own GPU starts
    (re-call with the same arguments plus that id once approved; poll `get_approval_status`), or
    {"approval_id", "status": "pending", …} from miServer or miDataworks, which run the request themselves once the
    operator approves (poll `miserver_get_approval_status` or `dataworks_get_approval_status`; never re-submit).
    You never approve anything; the operator decides in that app's approvals page.

The suite's result language (`mistudio.result-language/v1`, the suite's shared contract, vendored here) adds two
keys and never changes an existing one:
  * `approval`: every pending or decided approval, whatever the app, as {id, status, decide_in, then, summary,
    call_again_with?, action?, expires_at?, reason?}. `status` is pending | approved | executing | executed | failed
    | rejected | expired. `decide_in` names the app whose operator decides (miworkbench, miserver, midataworks).
    `then: "server_runs"`: that app runs it once when approved; poll its status tool, never re-submit.
    `then: "call_again_with"`: once approved YOU make the call in `call_again_with` ({tool, args}: the same
    arguments plus approval_request_id), once. The three status tools (get_approval_status,
    miserver_get_approval_status, dataworks_get_approval_status) answer the same `approval`.
  * `next_steps`: a list of {tool, args, why}, each a tool on this server, beside the legacy `next` (a string, a
    tool name or a list, kept exactly as it was). Prefer `next_steps`; `[]` means there is no call to make (an
    operator step, or nothing left to do). An answer whose `approval` still waits names its poll FIRST: the
    deciding app's status tool with the id (get_approval_status {approval_request_id}, or the app's own with
    {approval_id}).

An error result (isError) teaches in four parts:
  line 1  <code>: <one-line message>   e.g. backend_409_probe_not_trained, miserver_503, dataworks_404,
          unknown_arguments, invalid_arguments, steering_guardrail, internal_error (lower case; an app's own code
          keeps its original spelling in the text below)
  line 2  fix: <what to change>
  line 3  next: <JSON list of {tool, args, why}>, [] when there is none
  then    the original text, unchanged (the backend's status and detail).

Every structured answer also arrives as `structuredContent`, valid against the tool's `outputSchema`. Nearly every
tool's schema is typed from the answer contract of each app it calls (miWorkbench's own, miServer's and
miDataworks'): `required` lists what the route always sends, extra keys are allowed, and the legacy `next` is never
constrained. A refusal, an `unavailable` and a pending approval are alternatives beside the answer. The few tools
left on the generic envelope are listed, with the reason, in the server's `output_schemas.json`.

Annotations, from one table (`tool_classes.py`), the same for every client:
  * readOnlyHint: the tool changes nothing. It starts no job, GPU work or model call, files no approval, spends no
    paid call and writes no row, file or artifact. A client may run it without asking.
  * destructiveHint: the tool deletes, purges, clears or cancels something, changes served weights in place, or
    changes a setting that enables a later deletion. Every `cancel_*` tool is destructive: it stops work you or
    someone else started.
  * neither: a write. It changes something that can be changed back, or starts work.
Each tool also has a `title`. `miworkbench_howto()` reports `enabled_tool_count`, the tools this server registered,
beside `tool_count`, every tool any category can register.
"""


_JLENS = """\
J-Lens: from a fitted lens to work that acts on it (ENH-016, feature 050).

Reading a lens is never gated: `jlens_readout`, `jlens_probe`, `jlens_token_check` and
`jlens_attention_readout` run on any model, with or without a fitted artifact. Work that ACTS on a
lens's answers is governed by the lens's gate: interventions (`run_jlens_intervention`), watchlists
(`create_jlens_watchlist`), annotation sweeps (`start_jlens_annotation_sweep`), decomposition
(`jlens_decompose`) and the exports (to miServer, and `publish_jlens_artifact` to the Hugging Face Hub).

The chain, one step at a time:
1. Fit: `jlens_cost_estimate` (operation `artifact_construction`), then `fit_jlens_artifact`. The fit
   records the weights identity it ran on (repository, revision, dtype, quantization, origin).
   A model whose full-layer fit does not fit one card is fitted in LAYER GROUPS: price it with
   `jlens_cost_estimate(group_layers=...)` (the peak is one group's), fit each group with
   `fit_jlens_artifact(layers=[...], part_label=...)` on the same corpus and recipe, check the parts
   with `list_jlens_fit_parts`, then `merge_jlens_parts` (CPU). A label already kept is refused before
   the fit queues (`jlens_part_exists`; pass replace_part). The library versions include the
   miWorkbench build, so no miWorkbench deploy between the group fits. The merge refuses parts that differ in
   weights identity, d_model, target_layer, freeze_qk, freeze_norms, library versions, corpus or
   convergence threshold, or overlap in layers: `jlens_merge_mismatch` names the field and each part's
   value (refit that group or leave it out); `jlens_merge_refused` is fewer than two parts, a missing
   part or an unrecorded recipe field; `jlens_merge_invalid` is a merged lens that failed a CPU check
   (nothing staged); `jlens_staging_occupied` is a fit already staged (re-validate it, or pass
   replace_staged). The merged lens is STAGED with a fresh SHA-256 and gate state none: publish it
   with `revalidate_jlens_artifact`, then record its gate.
2. Validate: `validate_jlens_artifact`; `list_jlens_artifacts` shows the verdict and the gate block.
3. Band report: `compute_jlens_band_report` with its REQUIRED `control_seed`; read it with
   `get_jlens_band_report`.
4. Replication: `start_jlens_replication_run` over the reference's six sets (multihop, multilingual,
   order_ops, poetry, typo, association), each naming a dataset downloaded at a recorded commit, with
   the reference's `reference_commit`. A GPU start: it waits for the operator (first call pending,
   re-call with the same arguments plus `approval_request_id`). Read the stored reports, newest first,
   with `list_jlens_replication_reports`, one with `get_jlens_replication_report`. Every report is
   kept, favourable or not; `legacy-unbound` can be read but never cited.
5. Gate: `record_jlens_gate` (GO, GO at larger scale, or NO-GO; a GO cites a `replication_report_id`).
   An agent's gate record ALWAYS waits for the operator: the first call answers pending, the approved
   re-call records it. Read the gate with `get_jlens_gate`.
6. Use: the governed tools above. Every governed result carries a `gate` block (state, identity
   check, the lens digest, any override it ran under).

Gate states: none, go, go_at_larger_scale, no_go, stale (the lens file, its band report or the
weights changed after the gate was recorded). The identity check reads match, stale or not_checked.
Governed work runs only on go or go_at_larger_scale with identity check match, or under an override.

Overrides: `request_jlens_override` (slug, path_class, reason) asks the operator to let ONE use of ONE
lens file run while its gate blocks it. Path classes: intervention, watchlist, annotation,
decomposition, export_miserver, export_hf. It answers pending; once approved it STANDS: send the
refused request again, unchanged, with no approval id. Calling it again answers standing;
not_needed means the gate does not block that use. `list_jlens_overrides` lists grants (revoked ones
included); `revoke_jlens_override` asks the operator to revoke one, which stops new runs only.

Refusals and their `next` (each refusal carries a `next` list you can call as given):
- `jlens_ungated`: the gate blocks this use. next: `get_jlens_gate`, `request_jlens_override`.
- `jlens_stale_lens`: the lens was fitted on other weights than the model loads now. next:
  `fit_jlens_artifact` on the weights loaded now.
- `jlens_identity_unrecorded`: the lens records no weights identity; a gate record or an export needs
  one, and no override covers an export. next: `fit_jlens_artifact`.
- `jlens_band_report_missing`, `jlens_band_report_seed_missing`: next: `compute_jlens_band_report`.
- `jlens_gate_replication_unbound`, `jlens_gate_replication_unknown`: a GO must cite a report
  measured on this lens file. next: `get_jlens_replication_report`.
- `jlens_gate_record_needs_approval`: you reached the operator's own gate route. next:
  `record_jlens_gate`, which files the approval.
- `jlens_override_lens_changed`: the lens changed after the override was requested; request again.
- `jlens_override_reason_required`: an override needs a non-empty `reason`.
- `jlens_override_not_found`: no grant has that approval id. next: `list_jlens_overrides`.
- `jlens_lens_changed_since_queued`: the lens changed between queueing and running; queue again.
- `jlens_replication_set_unpinned`, `jlens_replication_set_unknown`: a set names no pinned dataset,
  or is not one of the six (or is named twice); fix that set and call again.
"""


TOPICS: dict[str, str] = {
    "overview": _OVERVIEW,
    "probe_monitors": _PROBE_MONITORS,
    "results": _RESULTS,
    "behaviour_detectors": _BEHAVIOUR_DETECTORS,
    "tool_map": _TOOL_MAP,
    "discovery_pipeline": _DISCOVERY_PIPELINE,
    "circuit_authoring": _CIRCUIT_AUTHORING,
    "finding_features": _FINDING_FEATURES,
    "strength_calibration": _STRENGTH_CALIBRATION,
    "evidence_ladder": _EVIDENCE_LADDER,
    "model_management": _MODEL_MANAGEMENT,
    "serving": _SERVING,
    "troubleshooting": _TROUBLESHOOTING,
    "wsp": _WSP,
    "jlens": _JLENS,
}



#: The guide tool's description, built from `TOPICS` so a new topic cannot be missing from it (045 FR-5). An
#: expression after `def` is not a docstring, so the description is passed to `@mcp.tool(description=...)`.
HOWTO_DESCRIPTION = "\n\n".join([
    "START HERE for circuit, steering and probe work: workflow guidance an agent cannot infer from tool signatures.",
    "Explains the miWorkbench (discover/calibrate) → miServer (serve) split, the exact document shapes that cross "
    "between them, how to pick real features, how to choose steering strengths that do not destroy generation, what "
    "the evidence rungs gate, which symptoms mislead, and what every answer shape means.",
    "Call with no argument for the overview and the topic list. Topics: "
    + ", ".join(sorted([*TOPICS, "tools"])) + ".",
    "Written because an agent ran the full loop and lost most of a session rediscovering things this server already "
    "knew: a `/v1` suffix that does not belong, a nested member shape that reads as missing data, and a strength "
    "scale ~50x off, which shipped token soup to production.",
])

# ── Generated coverage ─────────────────────────────────────────────────────



def _run_sync(coro):
    """Await `coro` whether or not a loop is already running.

    `_all_tools()` is called from an async tool AND from sync tests, so it
    cannot assume either context.
    """
    import asyncio
    import concurrent.futures

    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    # Inside a loop: run it on a worker thread with its own loop.
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()


def _all_tools() -> dict[str, list[tuple[str, str]]]:
    """Every tool the SERVER ACTUALLY REGISTERS, with its one-line summary.

    Derived by BUILDING THE SERVER and reading `list_tools()` — the same call
    an agent makes. Everything else is a proxy for that and can disagree with
    it.

    An earlier version scanned module SOURCE for `@mcp.tool()` decorators and
    called that "the live registry" in its own docstring. An adversarial pass
    defeated it five ways, all invisible: a tool registered by a helper or a
    loop (`mcp.tool()(fn)`) rather than a literal decorator; a module imported
    but absent from CATEGORY_MODULES — the ORIGINAL F20 defect verbatim; an
    aliased decorator. Each left a real tool out of the index while every guard
    stayed green, because the scanner and the guards shared the same blind
    spot and the contract generator laundered it on regeneration.

    A source scanner over a hand-maintained module list is the exact failure
    mode this index exists to end. The registry is the only authority on what
    is registered, so ask it.

    Category attribution still comes from the module maps: `list_tools()`
    returns a flat list with no category, so the server is built once per
    category. A tool in no map cannot be attributed — and cannot be reached by
    an agent either, which is the point.
    """
    from ..config import MCPSettings
    from ..server import build_server
    from . import EXTERNAL_PRODUCTS, all_categories

    # MIS-E2E-115: do NOT write to os.environ.
    #
    # This used to `os.environ.setdefault("MILLM_API_URL", "http://millm.invalid")`  # p9: keep, an old variable name, still read or refused by name
    # so the miserver_* categories would register long enough to be listed. But
    # `setdefault` is a permanent process mutation: after any agent called
    # `miworkbench_howto` — a read-only documentation tool — the unauthenticated
    # `/health` endpoint, which re-reads the setting per request, advertised
    # `http://millm.invalid` as the configured miServer URL for the life of the  # p9: keep, rename history
    # process. A docs lookup silently changed what the server reported about
    # its own configuration.
    #
    # The placeholder now rides on the throwaway settings object below, so it
    # exists only for this enumeration.

    # One placeholder URL per external product, on the throwaway settings only (Feature 034:
    # read from the product table, so a new product's categories are enumerated too).
    overrides = {p.spec.override_field: f"http://{p.spec.name}.invalid"
                 for p in EXTERNAL_PRODUCTS}
    out: dict[str, list[tuple[str, str]]] = {}
    for category in all_categories():
        mcp, _client = build_server(
            MCPSettings(tool_categories=category, allow_anonymous=True, **overrides),
            stdio=True,
        )
        # `miworkbench_howto` is itself an async tool, so this runs INSIDE a
        # running loop and `asyncio.run` raises there. A blanket `except:
        # continue` hid that and returned an EMPTY index — a silent blanking
        # of the completeness guarantee, which is the exact failure this whole
        # effort exists to prevent. Never swallow here.
        tools = _run_sync(mcp.list_tools())
        entries: list[tuple[str, str]] = []
        for tool in tools:
            summary = " ".join((tool.description or "").split())
            cut = summary.find(". ")
            if 0 < cut < 160:
                summary = summary[: cut + 1]
            entries.append((tool.name, summary[:170]))
        if entries:
            out[category] = sorted(entries)
    return out


def register(mcp: MCPServer, client: MiWorkbenchClient, settings: MCPSettings) -> None:
    @mcp.tool(description=HOWTO_DESCRIPTION)
    async def miworkbench_howto(topic: Annotated[Optional[str], Field(description="Guidance topic. Omit for the overview and the topic list")] = None) -> Any:
        # `tools` is DERIVED, not prose — it lives beside the written topics
        # so an agent discovers it the same way, but its content comes from
        # the live registry and cannot go stale.
        index = _all_tools()
        total = sum(len(v) for v in index.values())
        available = sorted([*TOPICS, "tools"])

        if topic is None:
            return {
                "topics": available,
                "tool_count": total,
                # 045 FR-5: the tools THIS server registered, beside every tool any category registers.
                "enabled_tool_count": len(mcp._tool_manager.list_tools()),  # noqa: SLF001
                "categories": sorted(index),
                "overview": TOPICS["overview"],
            }

        key = topic.strip().lower().replace("-", "_").replace(" ", "_")

        if key == "tools":
            return {
                "topic": "tools",
                "tool_count": total,
                "note": (
                    "Derived from the live registry — complete by construction. "
                    "Categories not enabled in MCP_TOOL_CATEGORIES are listed "
                    "here but will not appear in your tool list; that is "
                    "configuration, not a missing feature."
                ),
                "tools": {
                    cat: [{"name": n, "summary": d} for n, d in entries]
                    for cat, entries in sorted(index.items())
                },
            }

        if key not in TOPICS:
            return {
                "error": (
                    f"unknown topic {topic!r}. Available: "
                    f"{', '.join(available)}. Call with no argument for "
                    "the overview."
                ),
                "topics": available,
            }
        return {"topic": key, "guidance": TOPICS[key]}
