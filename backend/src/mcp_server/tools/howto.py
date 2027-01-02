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
  math_fixes          the ENH-018 math corrections and results made before them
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

BARRIER STEERING (ENH-019; miServer 056): a barrier probe can steer served
replies at its layer wherever the barrier is violated. miServer owns every
rule (the alpha range, the gates, the BARRIER_STEER_* refusals); these five
relay one request each and answer miServer's body unchanged:
  `miserver_preview_barrier_steering(probe_id, alpha?)` reads the arm gates'
  verdict first and files nothing (`refusal` is what an arm would answer, null
  when it would be filed; `facts` are the operator's approval card).
  Gate 8 (`BARRIER_STEER_PARITY_REQUIRED`) names its `details.part`:
  `steer_parity_file` (send the steer-parity file with
  miserver_upload_probe_weights, file="steer_parity"), `scoring` or
  `steer_parity` not_run (run miserver_probe_parity), `steer_parity` failed
  (the served rule did not reproduce the cases: rebuild the definition in
  miWorkbench). The refusal's `next_steps` name the call.
  `miserver_arm_barrier_steering(probe_id, alpha?)` waits for the operator in
  miServer's Approvals page (`barrier_steer_arm`); `miserver_disarm_barrier_
  steering(probe_id)` waits too (`barrier_steer_disarm`: it removes a guard);
  poll miserver_get_approval_status. `miserver_barrier_steering_status` reads
  what is armed, per layer. `miserver_barrier_steering_captures(probe_id?,
  since?, until?, limit?)` RETURNS USER TEXT (steered replies captured while
  capture is on); nothing here logs or keeps it.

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
             SAE, layer, and `barrier_ids`: the steering barriers in scope while
             it is active)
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
  serving    miserver_get_serving_math (the fix version, conventions,
   math      thresholds and encode rules served now),
             miserver_list_rerun_items (what was computed before the fix
             and where to re-run it; SAEs and steering that now differ)
  coding     miserver_agent_endpoints_status (requests, errors, misfit
   agents    tool calls and prompt reuse, counted since miServer started)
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
                              a file or a training, rename (or apply suggested_name),
                              upload (a publish: waits), delete (waits)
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
  import_jlens_wsp_candidate a miForge J-Lens repair as a NEW lens (derived id;
                            the parent never changes); partial re-gate when only
                            the edited layers changed, else the full gate; ALWAYS
                            waits for the operator; a GPU job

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
  get_gpu_status                  every card: memory, processes, lease, jobs. A
                                  process that is not miWorkbench's is listed in
                                  `other_processes` (owner: not miWorkbench); its
                                  memory is `foreign_memory_mib`. Read
                                  `occupied_by_others: true` as BUSY: another app
                                  (e.g. miServer's served model) holds the card
  gpu_preflight                   "may I start GPU work on this card?" across the
                                  suite (asks miServer and miForge too)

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
  miserver_apply_adapter          apply a LoRA adapter (waits in miServer)
  miserver_remove_adapter         remove it (waits in miServer)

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
no held-out use spent (ENH-014 PW3a); it refuses capture_not_ready, heldout_reused,
bundle_kind_unsupported and wsp_phase_not_enabled before queueing:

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
kind, task, objective, endpoint_id, primary_sets, mode?, options?) asks miForge to
run an edit on a ready bundle; `objective` says what the run is for (miForge
requires it), and options may carry A2's scope, guards, min_gain_pp and fitting.
A2 verdicts may read mixed:<guard> or out_of_scope (`standing`); an import names
that exact value. MIFORGE'S operator decides it: the answer's `approval` says
decide_in "miforge", then "server_runs"; miForge starts the run itself once
approved, so never call start again for it. Poll `get`(experiment_id); the
experiment is under `experiment`. `get`(miforge_run_id="wsp_...") reads the
experiment of one miForge run. `list` answers COMPACT rows (id, miforge_run_id,
candidate_id, kind, mode, status, verdict, standing, construction, created_at),
newest first, 20 a page (`limit` up to 200, `offset` = the answer's
`next_offset`): name probe_id, miforge_run_id or candidate_id ("wspc_..."), and
narrow with status, kind or mode. The list is complete only when
`next_offset` is null. Runs started in miForge on the probe's bundles
are listed too. `full`=true (with probe_id) pages whole experiments: large, read
one with `get` instead. A candidate with no verdict
(`awaiting_evaluation`) is scored by `evaluate`(experiment_id), which spends a use
of every held-out set and so waits for miWorkbench's operator (re-call with
approval_request_id; nothing is filed when miForge is not configured or the
experiment is not evaluable). A `verdicted` experiment whose `unmeasured`
verdict never reached the scorer (no scorer call_id) may be evaluated again;
an answered verdict never is. A `verdicted` experiment is imported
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

BUNDLE KINDS (ENH-019 071): the kind follows the probe's architecture. A linear
probe makes a `linear_probe` bundle (unchanged); an MLP probe an `mlp_probe` bundle
whose tensors are the head's file in order: `mean`, `std` (never editable), then
`layers.<i>.weight`/`.bias` (and `layers.<i>.norm.*` with LayerNorm), all editable;
its baselines add `mlp_refit` (a small MLP retrained on the same practice rows)
to the linear five (`baselines_available` lists what was fitted). A barrier probe
(`barrier_probe`) is not in this build yet; an MLP probe with the `attention` rule,
a reserved architecture or an SAE-feature probe is `bundle_kind_unsupported`.
Each non-linear kind is SWITCHED OFF until the operator turns its runtime setting
on in Settings -> Environment: `wsp_mlp_enabled`, `wsp_barrier_enabled` (miForge's
settings have the same names; both apps must be on). Off, `build_wsp_bundle`
answers 409 `wsp_phase_not_enabled` and the detail's `setting` names the key;
`get_environment_settings` shows its value. You cannot change it: report it. A
captured MLP probe's held-out sets need no setting; the capture is the same tool.
An imported MLP candidate becomes a NEW MLP probe (same architecture and
parameters as its parent) that earns its rung at import.

J-LENS BUNDLES (056; miForge 025's kinds). Two kinds:
- `jlens_layers`: `build_jlens_wsp_bundle`(slug, layers) cuts the named layers
  (each lens_layer.<n> as stored, editable; the unembedding and the measured
  final norm, read-only). Practice rows are the vendored J-Lens evaluation sets;
  multihop (the gate set), multilingual and poetry_heldout (miWorkbench's own
  poetry set, public-domain couplets) stay held out.
- `jlens_watchlist`: `build_jlens_wsp_bundle`(slug, layers, watchlist_version_id,
  calibration_source) cuts a calibrated 054 version (concept directions and
  thresholds, editable). The thresholds are RE-CUT in miForge's units at export
  (a token's score is the largest over the bundled layers of directions[c, l] . h_l,
  a row fires when any token reaches the bar) on the version's own calibration
  rows (`calibration_source`, named as the calibration named them; refused
  `watchlist_calibration_rows_mismatch` when they are not that record's rows),
  at each concept's recorded target. The version's own thresholds are named in
  the manifest's description. Those rows become the bundle's labelled
  `jlens-calibration` set (residuals only, never text).
CAPTURE: `capture_jlens_wsp_heldout`(bundle_id) captures the held-out residuals
and the model's own next-token top-k beside the bundle (never served).
BASELINE (`jlens_layers`): `fit_jlens_wsp_baseline`(bundle_id, n_prompts?) runs a
fresh fit of the bundle's layers on the same corpus budget (default: the lens's
own prompt count, drawn from the default fit corpus) with the bundle directory
as its output: never staged, published or kept as a part. It spends a
`fit_jlens_artifact` approval when an agent calls the REST route directly. Build,
capture and baseline load the model on a card; from this server each QUEUES AT
ONCE with no approval step (the MCP pod is exempt from their GPU gates, as for
fit_jlens_artifact), and an agent calling the REST routes directly files an
approval and waits for the operator. Poll `get_task_status`.
`list_jlens_wsp_bundles`(slug) shows each bundle's state (`heldout_capture`,
`refit_baseline`).
SCORING: miForge posts `miworkbench.jlens-wsp-score-request/v1` to /wsp/score.
A `jlens_layers` call answers per edited layer KL to the model, top-1 and top-k
agreement (described, never the lens's quality), the structural and envelope
checks and the band rows, for the parent, the candidate, the controls,
`baseline:refit` and `baseline:logit_lens`; it refuses `baseline_not_available`
until the refit baseline has run, `capture_changed` if its file is not the one
sealed. A `jlens_watchlist` call scores every head in the bundle's units on each
held-out set and, with labels, on the calibration set (judged like a probe):
the parent, the candidate, the controls, `baseline:threshold_recut` (the
parent's directions, bars re-cut on the practice rows) and
`baseline:diff_of_means` (directions from the calibration threshold_fit rows).

A REPAIRED J-LENS (ENH-016 056): `import_jlens_wsp_candidate`(candidate_id or the
three documents, band_prompts) imports miForge's repair of a `jlens_layers`
bundle as a NEW lens `<parent lens id>--wsp-<8 hex of the patch>`; the parent
lens never changes. When the parent records a weights identity, the repair
names it and every unedited layer is bit-identical, only the edited layers'
structural and envelope checks and band rows re-run and the parent's gate is
carried (`decided_in: wsp_partial_regate`); otherwise the full gate runs and the
answer names why (`full_gate_reasons`). `acquisition` and `out_of_scope` are
shown when miForge sets them; an `out_of_scope` verdict needs an
acknowledgement naming it. Waits for the operator; then a GPU job. PARTIAL
RE-GATE: the derived lens's gate answer reads `decided_in: wsp_partial_regate`
and lists the carried layers with the parent's digest; any mismatch (no parent
identity, another identity, an unedited layer that moved) runs the full gate.
"""


_PROBE_MONITORS = """\
A probe monitor is a detector for one concept over one layer's residual stream (a linear head by default, or a
small MLP head), with an evidence ladder computed from the evidence. The chain, in order (moved here from the server instructions, 045 FR-5):

1. Data. `list_datasets` finds what is downloaded; `download_dataset` brings one in (a pinned `revision` keeps it
   reproducible); `get_dataset_rows` reads its rows before any view exists. `register_probe_dataset` makes a view of it: train, eval, calibration, everyday_text or
   nonsense_text; `create_nonsense_text_dataset` makes and registers a nonsense set (`exclude_view_ids` for a
   fresh one that shares no row, by text key, with earlier sets: a new held-out set must).
2. Rules. `recommend_probe_rules` says which pooling rules fit the training view, from its span column. A run that
   omits a recommended rule is refused unless `config.acknowledge_rule_choice` says why.
3. Cost. `forecast_probe_training_run` checks host memory on the CPU before any GPU is asked for. The head:
   `list_probe_architectures` lists the types (`linear`, `mlp`, and reserved ones not available yet); pass
   `architecture` (e.g. {"type": "mlp", "params": {"hidden_widths": [256, 256]}}) to the forecast and the start. A
   reserved type, a rule or basis the type does not allow, or a head larger than the model is refused before
   any approval is filed.
4. Train. `start_probe_training_run` is a GPU start and waits for the operator: the first call returns
   {"approval_request_id", "status": "pending_approval"}; re-call with the same arguments plus that id once
   approved. Poll `get_approval_status`; you cannot approve it. Then `list_probe_monitors(run_id)`.
5. Evaluate. `evaluate_probe_monitor` is the second GPU start, gated the same way. Rung 2 is reached when every
   out-of-distribution set clears 0.5 AND catches at least half its positives at the shipped bar, plus an
   everyday_text and a nonsense_text set with few false alarms.
6. Ship. `build_probe_definition` builds the portable definition (`mistudio.probe-definition/v1`; an MLP probe's is
   v2, a JSON document plus a separate weights file); below rung 2 it needs an acknowledgement.
   `miserver_import_probe(mistudio_probe_id=…)` has miWorkbench send it to miServer itself, the weights file
   streamed after the document; then `miserver_arm_probe`. Two steps when the upload does not finish: an answer
   with `head_state: "awaiting_weights"` means miServer holds the document and waits for the file; send it with
   `miserver_upload_probe_weights(probe_id, mistudio_probe_id)` (never paste a v2 document inline).
   A barrier probe (070) can also steer: `miserver_arm_barrier_steering` (see `serving`). Its definition carries a
   third file, the steer-parity file, sent after the weights file; `steer_parity_state: "awaiting_sidecar"` (or an
   arm refused `BARRIER_STEER_PARITY_REQUIRED` with `details.part: "steer_parity_file"`) means send it with
   `miserver_upload_probe_weights(probe_id, mistudio_probe_id, file="steer_parity")`, then `miserver_probe_parity`.
`recalibrate_probe_monitor`, `start_probe_judge_run` and `start_probe_spot_check` are gated like the two starts.

Barrier probes (070). `architecture={"type": "barrier_mlp", "params": {...}}` on the forecast and the start trains K
barriers b_k over the layer (one per concept of `params.concept_column`, or K unlabeled ones); a barrier is positive
where the text is safe, and a token violates when the composed barrier B is below zero. Before it can steer, measure
what steering costs: `start_barrier_acceptance(probe_id, unsafe_view_id, capability_view_id, harm_prompt_id,
task_prompt_id, judge_endpoint, judge_model, capability_drop_max, refusal_rise_max, alpha_grid?)` is a GPU start
gated like the others (its approval card carries the forecast: generated tokens, steered positions, judge calls).
It runs alpha 0 unsteered and each grid alpha, judges harm, refusals and task quality, and recommends the largest
alpha with every smaller one inside both limits. Poll `get_barrier_acceptance`; `list_barrier_acceptances(probe_id)`
lists them; `cancel_barrier_acceptance` stops one. The next `build_probe_definition` carries the newest matching
acceptance as the definition's `steering` block; then read the gates (`miserver_preview_barrier_steering`) and arm it
in miServer (`miserver_arm_barrier_steering`). `list_probe_monitors` states each barrier probe's `steering`
(`can_steer`, the carried acceptance and its alpha, or why none qualifies).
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
   WHILE IT RUNS, `get_task_status` (and `list_active_jobs`) carries `progress_detail`: `prompts_seen` of
   `total_prompts`, `last_delta` against `convergence_delta` (`delta_ratio` under 1 means below threshold),
   `converged`, and `projected_converged_at_prompt`, an ESTIMATE (the delta taken to fall as c/n; null before 100).
   A model whose full-layer fit does not fit one card is fitted in LAYER GROUPS AUTOMATICALLY (053 D-053-A):
   the one `fit_jlens_artifact` call dispatches every group of the plan as its own GPU task (answer
   `grouped: true`, `task_id` = the parent, `groups` = each group's label and task id), the last group to
   finish merges them into staging, and cancelling the parent cancels every group; `get_jlens_fit_groups` reads
   each group's progress. To fit in steps instead,
   price it with
   `jlens_cost_estimate(group_layers=...)` (the peak is one group's), fit each group with
   `fit_jlens_artifact(layers=[...], part_label=...)` on the same corpus and recipe, check the parts
   with `list_jlens_fit_parts`, then `merge_jlens_parts` (CPU). The fit follows the reference implementation
   (ENH-016 B4): positions 0-15 and the last are excluded, prompts are cut to 128 tokens, the default corpus is
   1000 WikiText-103 records, and it stops when the running mean's relative change falls under 0.002
   (converged; split-half agreement is recorded beside it, not used to stop). A part fitted since then is
   resumable: `fit_jlens_artifact(resume_from_part=<label>, max_prompts=200)` adds NEW prompts to its saved
   state (no GPU hour spent twice), refusing by field name a different recipe, weights or library versions
   (`jlens_fit_state_mismatch`), a reused prompt, or a part with no state (`jlens_part_not_resumable`); a killed
   part fit resumes from its last checkpoint when re-run. A part fitted by other fitter source (field
   `fitter_code`) continues only with `acknowledge_fitter_change=true`: it then spans two fitter versions and
   records both digests with the prompts each produced (`fitter_code_chain`, `spans_fitter_versions`).
   A fit that PUBLISHES keeps its state as the part `pub-<lens id>` (answer `state_part`; the listing's
   `published_lens_id`), replaced by the next publish into that slot; a measure-only fit keeps nothing. To continue a
   published lens: `fit_jlens_artifact(resume_from_part="pub-<lens id>", max_prompts=N)` grows the part (the
   served lens is untouched), then `merge_jlens_parts(parts=["pub-<lens id>"], as_variant=true)` stages it as a new
   lens and `revalidate_jlens_artifact(lens_id=...)` publishes it. A label already kept is refused before
   the fit queues (`jlens_part_exists`; pass replace_part). A deploy between the group fits is fine:
   the merge ignores the build in the library versions and compares the fitter's source digest (`fitter_code`).
   The merge refuses parts that differ in
   weights identity, d_model, target_layer, freeze_qk, freeze_norms, library versions, fitter_code, corpus or
   convergence threshold, or overlap in layers: `jlens_merge_mismatch` names the field and each part's
   value (refit that group or leave it out); `jlens_part_being_written` is a part a queued or running fit
   writes or continues (`task_ids`: wait for it or cancel it); `jlens_merge_refused` is fewer than two parts without
   as_variant (one part with as_variant=true stages that part as a new lens; the part stays resumable), a missing
   part or an unrecorded recipe field; `jlens_merge_invalid` is a merged lens that failed a CPU check
   (nothing staged); `jlens_staging_occupied` is a fit already staged (re-validate it, or pass
   replace_staged). The merged lens is STAGED with a fresh SHA-256 and gate state none: publish it
   with `revalidate_jlens_artifact`, then record its gate.
   Documents: `validate_jlens_document` reads a J-space document by its kind and stores nothing; it
   sends a `mistudio.jlens-artifact/v2` (an acquired lens's, from `get_jlens_artifact_document`) to
   its own route. `jlens_document_wrong_route` means the document reached the other route (the
   answer's `route` names the right one); call `validate_jlens_document` rather than the route.
   CAPACITY PLAN (053): `jlens_cost_estimate(model_id=..., layers=[...])` answers `plan` against the cards
   and host memory detected now: one_pass, groups (the group size that fits), does_not_fit or unknown;
   `fit_jlens_artifact` refuses `jlens_fit_does_not_fit` before queuing, with the figures and the group plan.
   For bit-identical merged groups pass `chunk_n_inputs` (the one-pass layer count) on each part fit.
   THE STANDARD RECIPE (defaults): WikiText-103 built into consecutive 2000-character chunks
   (`corpus_construction` chunks; records is one prompt per row), 1000 prompts, the final target block, and
   the window-mean `stop_rule` (mean of the last 10 per-prompt running-mean changes under 0.002, after 100;
   each change is the MEAN over source layers of ||mean_n - mean_{n-1}|| / ||mean_n||, the reference's mean_rel_change).
   `stop_rule: fixed_count` consumes the whole corpus (or max_prompts) instead of stopping at convergence;
   layer-group fits (automatic or by part_label) use it so the merge equals a one-pass fit.
   MEASURE FIRST: `fit_jlens_artifact(measure_only=true)` runs the fit under the same approval and writes
   nothing but a measurement; `list_jlens_fit_measurements` lists every fit's wall time, card peak and host
   peak beside what the plan quoted. `cancel_jlens_task` stops a fit, a pass@k run or a replication run at
   its next prompt or item; a cancelled row stays cancelled.
2. Validate: `validate_jlens_artifact`; `list_jlens_artifacts` shows the verdict and the gate block.
   A model may hold several lenses (ENH-016 B5): the lens id is its directory name, `<model-slug>` for the
   default and `<model-slug>@<variant>` for the others. Fit, acquire and merge take as_variant (the variant
   name is derived, never typed), and the band, gate, publish, revalidate and readout tools take lens_id
   (none means the default). `set_default_jlens` swaps a variant into the default slot; it refuses
   `jlens_lens_in_use` while a J-lens task of the model is queued or running (wait for or cancel its task_ids).
   CONSUMER CHECKS (053): with the lens mounted in miServer, `run_jlens_consumer_checks(slug)` runs
   CROSS_IMPLEMENTATION (this readout beside miServer's, top-5 per layer, both modes) and ROUND_TRIP, and
   writes both into validation.json. When miServer is absent, lacks these bytes or does not mount them the
   answer is `status: not_run` with `reason` and `next` (e.g. `miserver_mount_jlens_lens`): nothing queued,
   both stay DEFERRED. Otherwise a GPU start, queued at once from this server; poll get_task_status.
3. Band report: `compute_jlens_band_report` with its REQUIRED `control_seed`; read it with
   `get_jlens_band_report`. It carries two LABELLED sets, `layer_sets.every_layer` and
   `layer_sets.paper_25_point` (the paper's 25 evenly spaced points; null with `coincide` at 25 layers or
   fewer); pass `prompts_source` and `disjoint_from_fit_corpus` so the report says what it was measured on.
4. Replication: `start_jlens_replication_run` over the reference's six sets (multihop, multilingual,
   order_ops, poetry, typo, association). The six are VENDORED at the reference's pinned commit, so
   `slug` alone runs all six; name a set with a dataset downloaded at a recorded commit to use other
   rows, and `reference_commit` defaults to the vendored sets' commit. A GPU start, queued at once from this server
   (a REST agent other than this server waits for the operator). Read the stored reports, newest first,
   with `list_jlens_replication_reports`, one with `get_jlens_replication_report`. Every report is
   kept, favourable or not; `legacy-unbound` can be read but never cited.
   pass@k: `start_jlens_pass_at_k` measures pass@1, pass@5, pass@10 and the AUC per set for the lens
   AND the logit-lens baseline (both over the lens's fitted layers, each set read at its own position);
   a GPU start, queued at once like the replication run. Read the table and the recorded
   acceptance gate with `get_jlens_pass_at_k`. THE ACCEPTANCE GATE (validate, publish, revalidate,
   acquire) is the multihop pass@10: a lens is accepted only when its figure is strictly greater than
   the logit lens's; both numbers are in the lens's validation.json. The single readout case (spider)
   is recorded beside it for information only. A refit that scores a LOWER multihop pass@10 than the
   published lens is refused unless `allow_quality_regression` is passed.
   Corpus band (055): before a new model's fit corpus is built, `measure_jlens_corpus_band` measures
   its CHARACTER band from a reference whose band is known (characters per token of both tokenizers on
   one dataset's texts; both revisions stored, else `jlens_corpus_band_revision_missing`);
   `list_jlens_corpus_bands` (target_model=) reads it, and miDataworks reads the same route.
   An ACQUIRED lens (`acquire_jlens_artifact`) records no weights identity, so its check reads not checked and
   cannot be gated: `record_jlens_identity(slug, reason[, revision])` records the operator's statement of
   the weights it was fitted on (the loaded weights' commit, or the one its publisher names); it waits
   for the operator and never overwrites an identity a fit measured.
5. Gate: `record_jlens_gate` (GO, GO at larger scale, or NO-GO; a GO cites a `replication_report_id`).
   An agent's gate record ALWAYS waits for the operator: the first call answers pending, the approved
   re-call records it. Read the gate with `get_jlens_gate`.
6. Use: the governed tools above. Every governed result carries a `gate` block (state, identity
   check, the lens digest, any override it ran under).
7. Hand the lens to miServer (051-B): `publish_jlens_artifact` first (a handoff names the Hub bytes
   miServer fetches, by both digests). `list_jlens_handoffs` shows the stored handoffs and `readiness`
   (publication current, the intervention records as profile candidates with `record_key`).
   `get_jlens_interventions(slug)` lists the records compactly (one row each, by `record_key`, paged with
   offset/limit); `get_jlens_intervention_record(record_key)` reads one whole (`jlens_intervention_record_unknown`: no current
   record has that key; a refit drops a lens's earlier records). Then
   `export_jlens_handoff` (a GPU start, queued at once from this server like the replication run; poll
   `get_task_status`) writes one `miworkbench.jlens-handoff/v1` document; send it to miServer BY ID with
   `send_jlens_handoff_to_miserver(handoff_id, include_watchlists?, include_profiles?)`: miWorkbench posts the
   stored document itself (one with profiles is too large for a tool call) and answers one report per item
   (`get_jlens_handoff` reads the document; a small one can also go to miServer's lens import as `handoff`); sending a
   stale handoff is refused `jlens_handoff_stale` (export again). A `stale`
   handoff (lens changed or republished) must not be imported as current: export again. Refusals:
   `jlens_not_published` (publish first), `jlens_publication_stale` (the latest publication is of
   another lens file or recorded no Hub commit: publish this one), `jlens_profile_unknown` (a record
   key not in readiness), `jlens_profile_unvalidated` (a record below rung 2 or not separated from
   control: pass `acknowledge_unvalidated` with a reason), `jlens_watchlist_incomplete` (a watchlist's
   scoring block lacks the field named in `field`), `jlens_scoring_definition_unknown` (a scoring
   definition outside the closed registry), `jlens_handoff_invalid` (the document breaks the contract
   rule named in `rule`; nothing written).
8. Put the profiles on the Hub beside the lens (2026-12-18): `publish_jlens_handoff_to_hub(handoff_id,
   access_token?, include_watchlists?)` uploads the handoff's profiles (and watchlists) under the lens's
   published directory with `documents-index.json` (each file's SHA-256 and the lens digest it binds), in
   one Hub commit, and records it (`list_jlens_hub_documents_publications`). Refused before any upload:
   a stale handoff, `jlens_hub_lens_mismatch` (the Hub lens is absent or not the bytes the handoff binds:
   publish the lens, export again), `jlens_hub_token_missing`, `jlens_hub_nothing_to_publish`. miServer
   then reads them with `miserver_list_jlens_hub_documents` and imports one with
   `miserver_import_jlens_hub_document` (its lens must be imported there first; imports stay inactive).

Prices (055): `jlens_decompose` and `build_jlens_template_lens` are PRICED before they queue. Over
the runtime budget (`jlens_decomposition_budget_seconds`, `jlens_template_lens_budget_seconds`, the
operator's settings) they refuse `jlens_over_budget` with price_seconds, budget_seconds and setting,
nothing queued and no approval spent; `jlens_unpriced` when the model's shape cannot be read. Read
the price first with `jlens_price_check` (operation, request); `jlens_cost_estimate` takes
`lens_type="jacobian"` to include a Jacobian lens's atom norms.

Steering comparison (055): `run_jlens_steering_comparison` (GPU, queued at once from this server; the lens's
gate applies as for an intervention) compares, per concept (token, SAE feature), the J-lens
direction, the SAE DECODER row and the unembedding row at the SAE's layer over one grid of
residual-norm multiples, each against a norm-matched control: top-1/top-5 with Wilson intervals,
CE increase on neutral texts, first separating strength. `comparison` is null with
`reason: "arm_missing:<arm>"` when an arm could not run; a grid with a non-positive strength is
`jlens_comparison_no_concepts`. Concepts: `propose_jlens_steering_concepts`
(from decoder-surface Jacobian annotations; `artifact_id` keeps one lens's rows; an empty
`items` carries `reason`, e.g. `logit_lens_only`). Proposals come RANKED (`ranking.method`
`jlens_readout_evidence_v1`): each item has `score` (0-1), `rank` and `evidence` naming every
component with its value. The evidence exists without bands: `concentration` (the percentile of the
row's lens kurtosis among the candidates: how sharply the readout names one token, the readout
statistic of the J-lens recipe; NOT workspace alignment, which only bands decide), `lens_agreement`
(overlap with the same feature's logit-lens readout, the comparison the recipe's gate makes) and
`label_agreement` (with the feature's label); weights 0.5/0.25/0.25 over the components present, the
score halved for a multi-token concept. With bands (`ranking.uses_bands`) workspace features come
first. Ties break by feature_index; `min_score` and `limit` filter after ranking (an empty answer
is `below_min_score`). Read with `get_jlens_steering_comparison`,
`list_jlens_steering_comparisons`.

Annotation sweeps (`start_jlens_annotation_sweep`) and single annotations
(`annotate_jlens_feature`) read through a Jacobian lens: `artifact_id`
(a lens id from `list_jlens_artifacts`, any case) or the model's default lens. They never fall
back to the logit lens: no usable lens is refused `jlens_sweep_no_lens` with a `next`, an
unknown lens id `jlens_artifact_unknown`. Under an approved override, pass
`acknowledge_ungated` with `override_reason`. The answer names `lens_id` and `has_bands`;
without a band report (`compute_jlens_band_report`, which also takes a lens id as its model id)
every `workspace_class` is `unknown`.

Interventions (`run_jlens_intervention`) follow the published method ('Verbalizable
Representations Form a Global Workspace'):
- Directions: direction_basis jacobian_pullback (DEFAULT with artifact_id) uses the lens vector
  v = J_lᵀu/‖J_lᵀu‖ per layer, u = the mean unembedding row over the token's pieces; unembedding
  (DEFAULT without a lens) uses u/‖u‖.
- coordinate_swap is the PSEUDOINVERSE exchange: V = [v_from v_to], c = V⁺h, h' = h + V(σ(c) − c),
  σ swapping the two coordinates. Exact for non-orthogonal pairs; the orthogonal complement of span(V)
  is unchanged; near-parallel pairs are refused. Recorded as `swap_formula "pseudoinverse"`.
- positions: "all" (DEFAULT), "prompt" (no special tokens), "last", or indices (negative from the
  end). The scored position is always the last (`measured_positions: "last-per-prompt"`, the handoff contract's word).
- layers: omit to use the lens's WORKSPACE BAND (band report [workspace_start, motor_start), within
  the fitted layers); with no lens or no band, layers are required. Above a quarter of the stack the
  result carries over_layer_budget (a warning, never a cap).
- The control is norm-matched under every primitive: at each layer and position it moves the
  residual along a seeded random unit direction by the distance the intervention moved it.

Saved swap demonstrations (054): save_jlens_swap_demo keeps a recipe (pairs by group, band layers,
alpha, bases, control_seed; refused jlens_swap_too_few_trials below four trials per group);
run_jlens_swap_demo dispatches each group x basis x direction behind the intervention gate and records
the method (pseudoinverse swap, measured positions, layers source, displacement-matched control seed,
Wilson 95% intervals); list_jlens_swap_demos shows intervened vs control rates and separation.

Watchlists (054): create_jlens_watchlist saves version 1 bound to the lens digest (validate_only to
check only); list_jlens_watchlists / get_jlens_watchlist report each version's staleness
(lens_refitted, lens_missing); new_jlens_watchlist_version makes an immutable new version;
calibrate_jlens_watchlist (GPU, queued at once from this server) sets thresholds at a STATED target_fpr from
negative rows, refuses selection or session rows, reports check 4 per real split (absent split:
measured false) and writes a new version. import_jlens_annotation_labels attaches judge verdicts to
annotations and never writes feature names; remove_jlens_annotation_verdicts takes them off again (one
feature's verdict from a version, or the whole version's on an SAE), never touching a label.
054 refusals: `jlens_swap_multi_token_answer` (an answer is not one token: use its single-token form, often with
a leading space, or re-call save_jlens_swap_demo / run_jlens_swap_demo with acknowledge_multi_token=true),
`jlens_intervention_prompts_unknown` (no prompts kept for that run: get_jlens_interventions for a run whose prompts
were kept, or pass the prompts to run_jlens_intervention yourself), `jlens_too_many_prompts` (kept plus added prompts
exceed 512: get_jlens_intervention_prompts shows the kept ones; send fewer), `jlens_swap_too_few_trials` (more pairs per group), `jlens_swap_basis_unknown`
(jacobian_pullback or unembedding), `jlens_pair_columns_missing` (name the missing columns),
`jlens_calibration_overlaps_selection` and `jlens_session_rows_in_threshold_fit` (calibrate on rows
held apart), `jlens_calibration_split_overlap` (a row id in two splits: keep fit and measurement rows apart),
`jlens_watchlist_stale` (new_jlens_watchlist_version rebinds the current lens, then calibrate), `jlens_fpr_target_required`, `jlens_calibration_scope_unsupported`, row sources
`jlens_source_kind_unknown`, `jlens_source_empty`, `jlens_source_too_large`, `jlens_source_unknown`,
a miDataworks source ({kind: midataworks, version_id, split}) refuses `jlens_source_set_kind_wrong` / `jlens_dataset_ambiguous`
(name the marked split), `jlens_version_not_downloaded` (download_dataset at the publish commit), `jlens_version_unpublished`,
`jlens_watchlist_unknown` (list_jlens_watchlists), `jlens_artifact_unknown` (list_jlens_artifacts).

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
  one, and no override covers an export. next: `record_jlens_identity` (an acquired lens), `fit_jlens_artifact`.
- `jlens_identity_recorded`: the lens already records an identity; it is never overwritten (refit instead).
- `jlens_identity_unreadable`: the lens's model is not registered or not downloaded here, or its weights record no
  commit and none was given: download the model, or pass the commit as revision.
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

J-Lens data from miDataworks (052; only when miDataworks is connected, otherwise the version paths refuse
`midataworks_not_connected` and everything above works unchanged):
- Build the data in miDataworks: `dataworks_plan_fit_corpus` / `dataworks_build_fit_corpus` (a fitting corpus from
  the model's recipe), publish it there, then `download_dataset` its fit split at the publish commit.
  `list_midataworks_jlens_sets` (set_kind fit_corpus or replication_eval) and `get_midataworks_jlens_set` show the
  shelf as miWorkbench's pickers see it.
- Fit from it: `fit_jlens_artifact` with dataset_version_id. The version is read WHOLE (its mark supplies n, band and
  seed; fewer n_prompts is a recorded subsample). A plain dataset_id with several splits or no text column needs
  split and column. Every fit stores its fitting-row hashes (no text) beside the lens.
- Replication sets: start_jlens_replication_run's sets take version_id (a replication_eval version).
- The overlap check: `run_jlens_overlap_check` (CPU, stored, `list_jlens_overlap_checks`) compares the lens's fitting
  rows with each evaluation set's rows after normalisation. A replication run runs the same check before queuing.
- Version refusals, all before any download or GPU work: `jlens_manifest_invalid`, `jlens_version_unpublished`,
  `jlens_sensitive_fit_corpus` (sensitive, or no sensitivity stated), `jlens_fit_corpus_unformable`,
  `jlens_fit_corpus_too_small` (under 100 rows, by the manifest or by usable rows), `jlens_fit_params_conflict`,
  `jlens_version_rows_mismatch`, `jlens_eval_set_unmarked`, `jlens_eval_set_needs_version` (a plain dataset named
  while miDataworks is connected: name a version), `jlens_dataset_ambiguous` (name split and column), and
  `jlens_version_not_downloaded`. next: `download_dataset` at the publish commit, then send the request again.
- `jlens_eval_overlap`: evaluation rows appear in the fitting corpus, or a lens fitted before 052 cannot be checked.
  next: `run_jlens_overlap_check`; to run anyway send acknowledge_overlap with overlap_reason (recorded).
- Relays: the dataworks category also carries miDataworks' minimal-pair, calibration, leakage, review-queue and
  judge tools and its J-Lens set tools (`dataworks_list_jlens_sets`, `dataworks_get_jlens_set`,
  `dataworks_run_jlens_overlap`, `dataworks_get_jlens_overlap`), each one call with miDataworks' own arguments.

A repaired lens back from miForge (056; topic='wsp' teaches the bundle, capture, baseline and import):
`import_jlens_wsp_candidate` refuses before anything is queued, or ends its job with the code:
- `jlens_wsp_bundle_unknown`: the run's bundle is not a ready jlens_layers bundle here, or its lens is gone. next:
  `list_jlens_wsp_bundles`.
- `jlens_wsp_parent_changed`: the parent lens changed since the bundle was cut, or no longer loads; cut a new bundle
  with `build_jlens_wsp_bundle`.
- `jlens_wsp_derived_id_taken`: this patch was imported before; its lens is listed by `list_jlens_artifacts`.
- `jlens_wsp_model_missing`: no model registered here is the lens's model. next: `download_model`.
- `jlens_wsp_validation_failed`: the repaired lens fails a validation class (the refusal names it); nothing is kept.
"""


_MATH_FIXES = """\
MATH CORRECTIONS (ENH-018, feature 057): what changed, and what to do about results made before

A suite audit found numbers in miWorkbench that did not compute what their method names. Each correction has a fix
id `057.<name>`. New results carry a stamp for every fix they were computed with. Results stored BEFORE a fix keep
their numbers (nothing is recomputed or deleted) and show the label "computed before ENH-018 fix 057.<name>".

READ THE STATE (all read-only; nothing here starts work):
- `list_math_fixes`: every fix with its findings, the artifact kinds it covers, which stored results it applies to,
  and how many were computed before it (`count`; `unchecked_kinds` are kinds the counter could not check).
- `list_math_rerun_items` (fix_id, limit, offset): the affected artifacts, one page per fix, each with
  `rerun: {tool, args}` (the MCP call that re-runs it) or null (label only: nothing to re-run).
- `get_math_fix_stamps` (kind, artifact_id): which fixes one artifact was made with, and the `missing` labels.
- `get_l1_advice` (architecture, d_model, latent_dim): the advised L1 weight with its warning bars and formula.
Re-running is your call. Re-run what you rely on, through the tool the item names, e.g. `run_circuit_faithfulness`,
`validate_circuit_edges`, `manage_sae_training`, `start_probe_training_run`, `calibrate_jlens_watchlist`.

WHAT CHANGED, BY AREA:
- SAE training: a training that omits l1_alpha uses `get_l1_advice`'s default: standard_anthropic λ = 5 / d_model
  (was 5.0); standard_saelens, skip and transcoder λ = 5e-4 · sqrt(16384 / latent_dim). TopK and BatchTopK compute
  their main loss in normalised space; a latent is dead for AuxK after 10,000,000 input vectors without firing; AuxK's
  k defaults to a power of two near d_model / 2. A TopK SAE exports its k in `activation_fn_kwargs.k` and reloads;
  an export from before 057 must be exported again to carry k.
- Faithfulness (method `faithfulness/2`): necessity by the circuit-benchmark (MIB) formula; the output layer is
  never ablated; the complement is EVERY latent at each upstream layer, ablated in one product (a top-N cap is
  recorded as `top_n`); per-member necessity is reported. A single-layer circuit answers `not_measurable`.
- Rung 2 (method `057.rung2`): an edge needs at least the required prompts, an effect beyond the shuffled null, AND
  an exact two-sided sign test that passes Holm's correction over the run's edges at alpha 0.05. The prompts needed
  grow with the number of edges (10 per edge at 20 edges). Old manifests replay under their recorded rule in
  `reproduce_validation`.
- Steering: one sign rule (a negative strength IS the direction; a sign applies only to a non-negative strength).
  `scope` is `all` (every position) or `generated` (only positions at or after the prompt). A member whose |strength|
  times intensity_range[1] exceeds 300 is REFUSED `steering_strength_out_of_range`, never clamped; exactly 300
  passes. `steer_compare` and `steer_combined` add control arms by default (reversed direction, and a random
  direction of the same norm with seeds 0 and 1); `steer_sweep` has them off; turning them off is recorded.
  Answers report `relative_push` (push size over the mean hidden-state norm) and flag `nonunit_decoder`. A hidden
  state the hooks cannot steer refuses `layout_not_supported` instead of returning unsteered text.
- J-Lens: a lens config must state `target_layer` and the position fields (else `recipe_field_missing`). The gate
  passes only when the lower bound of the 95% paired bootstrap interval of (lens minus logit lens) multihop pass@10
  is above 0. Interventions add random-subspace controls with two seeds. Watchlist calibration reports a family
  false-positive rate, with a Sidak per-concept target when you set a family target.
- Probes: a group-split audit refuses `group_leak` when an evaluation or calibration view shares a group or exact
  text with training; AUROC intervals use a group bootstrap where rows are grouped (`interval_method`).
- Cluster allocation: `compute_cluster_allocation` reads sourced constants; an unknown frequency no longer gives 10.

REFUSAL CODES (family "math fixes"): `steering_strength_out_of_range` (reduce the member strengths or the range),
`steering_scope_not_supported` (scope image_token is reserved), `steering_scope_not_expressible_in_v1` (a v1
document can carry only scope all), `steering_sign_conflict` (a v2 member's sign disagrees with its strength),
`steering_unit_not_supported`, `layout_not_supported`, `group_leak` (remove the shared rows from the view),
`recipe_field_missing` (state target_layer in the lens config).

New document versions (`cluster-definition` 2, `circuit-definition` 2 and `steering-definition` 1, which carry the
scope, range and sign) are written only when the setting `steering_v2_export_enabled` is on; until then exports are v1.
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
    "math_fixes": _MATH_FIXES,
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
