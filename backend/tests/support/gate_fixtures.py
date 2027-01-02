"""The gated routes' design table and one valid agent request per route (045 FR-13, FR-14; FTDD §16.2, §16.2b).

`DESIGN` is FTDD §16.2's rows (and §16.2b's publishes) as live full path templates with the action FTID §11a's table
fixes for each (R2M-15: a route an MCP tool calls takes that tool's name; row 28 is `build_probe_definition`).
`DEFERRED` holds the design rows not yet gated on this branch, each with its reason; a route leaves the design only by a
recorded design change (A27).

`sample_request(route)` builds a request the route's OWN parsing accepts: required path, query and body values
generated from the route's dependant (the first value each schema admits), with per-route overrides where a schema
admits a value its validators refuse. It is the source of the published payload vectors.
"""
from __future__ import annotations

import re
from typing import Any

#: row → (full path template, action). The method is `METHODS[row]`, POST unless named (ENH-014 PW3a: the class 2
#: deletes, `D` rows).
DESIGN: dict[Any, tuple[str, str]] = {
    1: ("/api/v1/circuit-capture", "start_circuit_capture"),
    2: ("/api/v1/circuit-capture/{run_id}/confirm", "confirm_circuit_capture"),
    3: ("/api/v1/circuit-discovery/{run_id}/attribution", "run_attribution_pass"),
    4: ("/api/v1/circuit-discovery/{run_id}/validate", "validate_circuit_edges"),
    5: ("/api/v1/validation-manifests/{manifest_id}/reproduce", "reproduce_validation"),
    6: ("/api/v1/circuits/{circuit_id}/faithfulness", "run_circuit_faithfulness"),
    7: ("/api/v1/circuits/{circuit_id}/calibration", "calibrate_circuit_strength"),
    8: ("/api/v1/circuits/calibration-manifests/{manifest_id}/reproduce", "reproduce_calibration"),
    9: ("/api/v1/circuits/steering-samples", "record_steering_samples"),
    10: ("/api/v1/jlens/fit", "fit_jlens_artifact"),
    11: ("/api/v1/jlens/artifacts/revalidate", "revalidate_jlens_artifact"),
    12: ("/api/v1/jlens/band-report", "compute_jlens_band_report"),
    13: ("/api/v1/jlens/readout", "jlens_readout"),
    14: ("/api/v1/jlens/probe", "jlens_probe"),
    15: ("/api/v1/jlens/decompose", "jlens_decompose"),
    16: ("/api/v1/jlens/template-lens", "build_jlens_template_lens"),
    17: ("/api/v1/jlens/interventions", "run_jlens_intervention"),
    18: ("/api/v1/jlens/acquire", "acquire_jlens_artifact"),
    19: ("/api/v1/models/download", "download_model"),
    20: ("/api/v1/models/{model_id}/redownload", "redownload_model"),
    21: ("/api/v1/models/{model_id}/extract-activations", "extract_activations"),
    22: ("/api/v1/models/{model_id}/extractions/{extraction_id}/retry", "retry_extraction"),
    23: ("/api/v1/probe-monitors/runs", "start_probe_training_run"),
    24: ("/api/v1/probe-monitors/probes/{probe_id}/evaluate", "evaluate_probe_monitor"),
    25: ("/api/v1/probe-monitors/probes/{probe_id}/recalibrate", "recalibrate_probe_monitor"),
    26: ("/api/v1/probe-monitors/probes/{probe_id}/score", "score_probe_monitor"),
    27: ("/api/v1/probe-monitors/probes/{probe_id}/score-batch", "score_probe_monitor_batch"),
    28: ("/api/v1/probe-monitors/probes/{probe_id}/definition", "build_probe_definition"),
    29: ("/api/v1/probe-monitors/behaviours/{key}/family/score-batch", "score_probe_family_batch"),
    30: ("/api/v1/steering/async/compare", "steer_compare"),
    31: ("/api/v1/steering/async/sweep", "steer_sweep"),
    32: ("/api/v1/steering/async/combined", "steer_combined"),
    33: ("/api/v1/trainings", "train_sae"),
    34: ("/api/v1/trainings/{training_id}/evaluate", "evaluate_training"),
    35: ("/api/v1/trainings/{training_id}/control", "resume_training"),
    36: ("/api/v1/saes/{sae_id}/extract-features", "extract_features"),
    37: ("/api/v1/saes/batch-extract-features", "batch_extract_features"),
    38: ("/api/v1/labeling", "start_labeling"),
    39: ("/api/v1/labeling/{extraction_job_id}/resume-sweep", "start_labeling_resume_sweep"),
    40: ("/api/v1/neuronpedia/export", "neuronpedia_export"),
    41: ("/api/v1/neuronpedia/compute-dashboard-data", "compute_dashboard_data"),
    42: ("/api/v1/neuronpedia/push-local", "push_to_neuronpedia_local"),
    43: ("/api/v1/task-queue/{task_queue_id}/retry", "retry_task"),
    44: ("/api/v1/probe-monitors/judge-runs", "start_probe_judge_run"),
    45: ("/api/v1/probe-monitors/spot-checks", "start_probe_spot_check"),
    46: ("/api/v1/labeling/trials", "run_labeling_trial"),
    47: ("/api/v1/labeling/panel", "start_labeling"),
    # Row 48, `POST /extractions/{extraction_id}/label`, left the design by a recorded design change (A27): ENH-014
    # retired it (D13, PW3 FR-3b.15, "A 69's approval vector leaves the vectors document") and the ENH-015 train removed
    # it (Q-E3 (a)). Its action, `start_labeling`, stays gated on rows 38 and 47.
    49: ("/api/v1/extractions/{extraction_id}/analyze-nlp", "trigger_nlp_analysis"),
    50: ("/api/v1/features/{feature_id}/label/enhanced", "run_enhanced_labeling"),
    51: ("/api/v1/extractions/{extraction_id}/label/enhanced/batch", "run_enhanced_labeling_batch"),
    52: ("/api/v1/probe-monitors/judge-prompts/try", "try_judge_prompt"),
    # ENH-010 044 (FR-1; 045 NEEDS N-4): the WSP held-out capture, a GPU start, gated with the approval class
    # `capture_wsp_heldout` (FTASKS 4.4, 2026-11-19; DEFERRED on 044-A, when phase 2 refused every agent).
    53: ("/api/v1/wsp/captures", "capture_wsp_heldout"),
    # 050 P5 task 5.5 (FR-050.24): a replication run holds the model on a card; the route spends the approval, the MCP
    # pod exempt as the fit. Its sets are pinned by the handler, after the gate, as every GPU route refuses its body.
    54: ("/api/v1/jlens/replication-runs", "start_jlens_replication_run"),
    # ENH-016 B3: a pass@k evaluation holds the model on a card; the route spends the approval, the MCP pod exempt.
    55: ("/api/v1/jlens/pass-at-k", "start_jlens_pass_at_k"),
    # ENH-016 051-B: a handoff export runs forward passes on a card; the route spends the approval, the MCP pod exempt.
    56: ("/api/v1/jlens/handoffs", "export_jlens_handoff"),
    # ENH-016 053 FR-8: the consumer checks load the model for miWorkbench's readout of each case; route spends it.
    57: ("/api/v1/jlens/artifacts/{slug}/consumer-checks", "run_jlens_consumer_checks"),
    # 054 FR-4: a watchlist calibration holds the model on a card over every row; the route spends the approval.
    58: ("/api/v1/jlens/watchlists/{watchlist_id}/calibrate", "calibrate_jlens_watchlist"),
    # 054 FR-2: a swap-demo replay dispatches interventions; it spends the existing intervention class, once per run.
    59: ("/api/v1/jlens/swap-demos/{demo_id}/runs", "run_jlens_intervention"),
    # ENH-016 055 FR-4: the J-lens against SAE steering comparison holds the model on a card for every arm's steered
    # passes; the route spends the approval, the MCP pod exempt as the pass@k run.
    60: ("/api/v1/jlens/steering-comparisons", "run_jlens_steering_comparison"),
    # 056 tasks 1.3, 2.2: a J-Lens WSP bundle build and its held-out capture load the lens's model on a card; each
    # route spends its approval, the MCP pod exempt as the pass@k run.
    61: ("/api/v1/jlens/artifacts/{slug}/wsp-bundles", "build_jlens_wsp_bundle"),
    62: ("/api/v1/jlens/wsp-bundles/{bundle_id}/heldout-capture", "capture_jlens_wsp_heldout"),
    # ENH-016 056 FR-3 (row 63): importing a miForge-repaired J-Lens loads the model on a card (SEMANTIC, the band rows); the
    # route spends the approval and refuses the MCP pod without an id (044's `approval_gated`, like W1).
    63: ("/api/v1/jlens/wsp/candidates/import", "import_jlens_wsp_candidate"),
    # 056 FTDD §4 (row 64; operator 2026-12-20): the refit baseline is 053's fit on a card with the bundle directory
    # as its target; it spends the fit's own class, the MCP pod exempt as for the fit.
    64: ("/api/v1/jlens/wsp-bundles/{bundle_id}/refit-baseline", "fit_jlens_artifact"),
    # ENH-019 070 (FR-070.8, D37; row 65): a barrier probe's steering acceptance generates with the probe's model on a
    # card (or split across cards) for every alpha arm; the route spends the approval, the MCP pod exempt (its tool
    # files through `/mcp/approvals` and re-calls with the id, as the probe GPU starts).
    65: ("/api/v1/probe-monitors/probes/{probe_id}/barrier-acceptances", "start_barrier_acceptance"),
    "P1": ("/api/v1/probe-monitors/probes/{probe_id}/publish", "publish_probe_definition"),
    "P2": ("/api/v1/probe-monitors/behaviours/{key}/family/publish", "publish_probe_family"),
    "P3": ("/api/v1/saes/upload", "upload_sae"),
    "P4": ("/api/v1/jlens/publish", "publish_jlens_artifact"),
    # Hub profiles (2026-12-18): a handoff's profiles and watchlists published beside the lens.
    "P5": ("/api/v1/jlens/handoffs/{handoff_id}/hub-documents", "publish_jlens_handoff_to_hub"),
    # ENH-010 044 FTASKS 14.2 (FR-14): a candidate import registers a new probe (CPU, queue `wsp`), so the GPU walk
    # never derives it; gated by name like the publishes. `W` rows are 044's non-GPU gated routes.
    "W1": ("/api/v1/wsp/candidates/import", "import_wsp_candidate"),
    # Train W-2 (044 FR-14): the experiment import, the same class; the route spends the approval.
    "W2": ("/api/v1/wsp/experiments/{experiment_id}/import", "import_wsp_candidate"),
    # ENH-014 PW3a (FR-3.0.3; D14 class 2): the unrecoverable deletes and prunes. Not GPU work, so the GPU walk never
    # derives them; gated by name like the publishes. (W-7's two deletes, `DELETE /extractions/{id}` and
    # `DELETE /steering/experiments/{id}`, were backed out by PW3a and are re-applied as D10 and D11 below, each under
    # its classifier row.)
    "D1": ("/api/v1/models/{model_id}/extractions", "delete_activation_extractions"),
    "D2": ("/api/v1/saes/{sae_id}", "delete_sae"),
    "D3": ("/api/v1/trainings/{training_id}", "delete_training"),
    "D4": ("/api/v1/trainings/{training_id}/checkpoints/prune", "prune_training_checkpoints"),
    "D5": ("/api/v1/trainings/checkpoints/prune-all", "prune_all_checkpoints"),
    "D6": ("/api/v1/trainings/{training_id}/checkpoints/{checkpoint_id}", "delete_training_checkpoint"),
    "D7": ("/api/v1/circuit-capture/{run_id}", "delete_circuit_capture"),
    "D8": ("/api/v1/circuit-discovery/{run_id}", "delete_circuit_discovery"),
    "D9": ("/api/v1/probe-monitors/spot-checks/{check_id}", "delete_probe_spot_check"),
    # Integration (train W-ENH014): PW3a's backed-out D11, the route half of W-7's MCP-layer gate, re-applied under
    # ENH014-CLASSIFIER-GATING's "newly gated" row. The MCP pod stays exempt (its tool files and consumes first).
    "D11": ("/api/v1/steering/experiments/{experiment_id}", "delete_experiment"),
    # Train W-ENH014b: PW3a's D10, the extraction delete, re-applied under ENH014-D10-ROW3 ("newly covered with its
    # gate"): the route left `excluded` with its marker and pending 202. The MCP pod stays exempt, as for D11.
    "D10": ("/api/v1/extractions/{extraction_id}", "delete_extraction"),
}

#: ENH-014 PW3a: a row's method when it is not POST.
METHODS: dict[Any, str] = {row: "DELETE" for row in ("D1", "D2", "D3", "D6", "D7", "D8", "D9", "D10", "D11")}


def method_of(row: Any) -> str:
    # Integration (train W-ENH014): PW3b's rows carry their own method in `PARITY_DESIGN` (below).
    if row in PARITY_DESIGN:
        return PARITY_DESIGN[row][0]
    return METHODS.get(row, "POST")


#: ENH-014 PW3 Q-C1 (a) (2026-11-30): the rows whose route gates EVERY agent, the MCP pod included, because a PW3a
#: family tool reaches it and relays its 202 (`approval_gate.EVERY_AGENT`). Every other row keeps the pod exempt.
POD_GATED: frozenset[Any] = frozenset({
    20, 21, 22, 33, 34, 35, 36, 37, 38, 40, 41, 42, 43, 49, 51, "P3",
    "D1", "D2", "D3", "D4", "D5", "D6", "D7", "D8", "D9",
})

#: ENH-014 PW3 (FR-3.0.3, Q-C1 (a)): the class 1 and class 2 routes the parity waves gate, for EVERY agent (the MCP
#: pod's included). Not GPU work, and not POST only, so they are kept apart from FTDD §16.2's `DESIGN`, whose rows the
#: GPU backstop and the covered-route cases read: row → (METHOD, full path template, action). One block per sub-wave.
PARITY_DESIGN: dict[Any, tuple[str, str, str]] = {
    # PW3b (047b TD-4): a cluster profile's delete (Q-C2 row 2); a checkpoint-pruning key's write or delete (row 10),
    # armed by `approval_gate.PRUNE_POLICY_ARM` (a sample with another key is not gated).
    "PW3b-1": ("DELETE", "/api/v1/cluster-profiles/{profile_id}", "delete_cluster_profile"),
    "PW3b-2": ("PUT", "/api/v1/settings", "set_checkpoint_prune_policy"),
    "PW3b-3": ("DELETE", "/api/v1/settings/{key}", "set_checkpoint_prune_policy"),
    # PW3a's WSP slice (FR-3a.19; train W-ENH014c, 047a-wsp TD-4): an experiment's evaluation spends a use of every
    # held-out set (D14 class 1). Armed by `wsp_experiments.EVALUATE_ARM` (miForge configured and the experiment awaits
    # an evaluation), so it is kept out of `DESIGN`, whose rows the GPU and Hub sweeps drive with no fake miForge.
    "PW3a-W3": ("POST", "/api/v1/wsp/experiments/{experiment_id}/evaluate", "evaluate_wsp_experiment"),
    # 2026-12-26: a candidate's re-score spends held-out uses; armed by `RESCORE_ARM` (miForge configured and the
    # experiment's candidate has an answered verdict), kept out of `DESIGN` as PW3a-W3.
    "PW3a-W4": ("POST", "/api/v1/wsp/experiments/{experiment_id}/rescore", "rescore_wsp_experiment"),
    # 050 P4 task 4.5 (FR-050.7; ENH016-W-GATE-ROUTE, operator 2026-12-09): an agent's J-lens gate record, gated for
    # every agent (the MCP pod included) and spent by its route. Its first dependency refuses a record the gate cannot
    # be bound to before anything is filed; `arm_world` binds it for the sample.
    "J1": ("POST", "/api/v1/jlens/gate-requests", "record_jlens_gate"),
    # Gap G-M (2026-12-19): an agent's record of an acquired lens's weights identity, gated for every agent and spent
    # by its route; its first dependency refuses a record that cannot be written before anything is filed.
    "J2": ("POST", "/api/v1/jlens/identity-records", "record_jlens_identity"),
}

#: 050 P4 task 4.4 (FR-050.14 to .17): the routes whose HANDLER files the approval (not `require_consumed_approval`),
#: declaring the pending 202 beside their own answers. An override request answers 200 `standing` or `not_needed`
#: without filing anything, which only the handler can tell (it reads the gate state and the standing overrides); the
#: revocation files the operator's decision the same way. Each is tested in `test_jlens_overrides.py` (an agent's call
#: answers 202 pending with ONE approval row) and must stay OUT of the dependency-gated set.
HANDLER_FILED: dict[tuple[str, str], str] = {
    ("POST", "/api/v1/jlens/overrides"): "request_jlens_override",
    ("POST", "/api/v1/jlens/overrides/{approval_id}/revoke"): "revoke_jlens_override",
}

#: The parity rows' path values, where a sample's generated one would leave the route's arm unarmed.
PARITY_PATH_OVERRIDES: dict[Any, dict] = {"PW3b-3": {"key": "checkpoint_prune_enabled"}}


def design_row(row: Any) -> tuple[str, str, str]:
    """`(METHOD, full path template, action)` of a `DESIGN` row (POST) or a `PARITY_DESIGN` row."""
    if row in PARITY_DESIGN:
        return PARITY_DESIGN[row]
    path, action = DESIGN[row]
    return method_of(row), path, action


#: Design rows not gated on this branch yet, with the reason. Each must be gated by the task named.
DEFERRED: dict[Any, str] = {}  # rows 30 – 32 left it with FTASKS 21.6 (steering is caller-executed); row 53 with
# 044 FTASKS 4.4 (2026-11-19). A deferred row must refuse EVERY agent before its handler (R2 review fix OR2-044a-H1):
# the GPU backstop's sweep proves it (`BACKSTOP_UNREACHED`), and `test_every_gpu_route_is_gated` requires both.

#: Values merged into a row's generated body where its schema admits a value a validator refuses (a one-of, a
#: format, an enum checked in a validator), so the route's own parsing accepts the call.
BODY_OVERRIDES: dict[Any, dict] = {
    10: {"prompts": ["The capital of France is"]},
    16: {"vocabulary": {"capital": [" Paris"]}},
    17: {"layers": [1]},  # ENH-016 B1: layers are required without artifact_id
    19: {"repo_id": "fixture-org/fixture-model"},
    21: {"hook_types": ["residual"]},
    # Part C gap 6 (train 3): prompts became one of three optional sources, so a required-fields body has none.
    12: {"prompts": ["x"]},  # the value the required field used to fill, so the published vector is unchanged
    26: {"text": "fixture text"},
    27: {"inputs": [{"text": "fixture text"}]},
    29: {"inputs": [{"text": "fixture text"}]},
    33: {"model_id": "m_fixture"},
    35: {"action": "resume"},  # the arm: only resume is a GPU start
    38: {"labeling_method": "local"},
    39: {"config": {"labeling_method": "local"}},
    47: {"labeling_method": "local"},
    52: {"prompt_id": "jp_fixture"},
    54: {"reference_commit": "581d3986", "sets": [{"name": "multihop", "dataset_id": "fx_dataset_id"}]},
    55: {"sets": ["multihop"]},
    60: {"prompts": ["a", "b", "c", "d"], "grid": [1.0], "concepts": [{"token": "q", "feature_index": 0}],
         "control_seed": 0},
    61: {"layers": [1]},
    # 056 merge: the import takes edit_npz_b64 OR candidate_id (now both optional); the value the required field used
    # to fill, so the published vector is unchanged.
    63: {"edit_npz_b64": "x", "run_document": {}, "patch_manifest": {}},  # documents optional since experiment_id (2026-12-23)
    "P3": {"repo_id": "fixture-org/fixture-sae"},
    "PW3b-2": {"key": "checkpoint_prune_enabled", "value": "true", "category": "general"},
}

#: Query values a row needs (its arm reads them).
QUERY_OVERRIDES: dict[Any, dict] = {
    25: {"recut_windows": True},  # the arm: only the GPU re-cut is gated
}


def _merge(base: Any, patch: dict) -> Any:
    if not isinstance(base, dict):
        return patch
    out = dict(base)
    for key, value in patch.items():
        out[key] = _merge(out.get(key), value) if isinstance(value, dict) and isinstance(out.get(key), dict) else value
    return out


def _sample(schema: dict, defs: dict) -> Any:
    """The first value a JSON schema admits (required fields only), through `$ref`, `anyOf` and `oneOf`."""
    if not isinstance(schema, dict):
        return "x"
    ref = schema.get("$ref")
    if isinstance(ref, str) and ref.startswith("#/$defs/"):
        return _sample(defs.get(ref.split("/")[-1], {}), defs)
    for key in ("anyOf", "oneOf"):
        options = [s for s in schema.get(key) or [] if s.get("type") != "null"]
        if options:
            return _sample(options[0], defs)
    if "const" in schema:
        return schema["const"]
    if schema.get("enum"):
        return schema["enum"][0]
    kind = schema.get("type")
    if kind == "string":
        return "x" * max(1, int(schema.get("minLength", 1)))
    if kind == "integer":
        return int(max(schema.get("minimum", 1), schema.get("exclusiveMinimum", 0) + 1))
    if kind == "number":
        low = schema.get("minimum", schema.get("exclusiveMinimum", 0))
        high = schema.get("maximum", schema.get("exclusiveMaximum", low + 1))
        return (low + high) / 2
    if kind == "boolean":
        return False
    if kind == "array":
        return [_sample(schema.get("items", {}), defs) for _ in range(int(schema.get("minItems", 0)))]
    if kind == "object":
        props = schema.get("properties") or {}
        return {k: _sample(props[k], defs) for k in schema.get("required", []) if k in props}
    return "x"


def _model_sample(annotation: Any) -> Any:
    """The first value a body annotation admits, through its JSON schema."""
    from pydantic import TypeAdapter

    schema = TypeAdapter(annotation).json_schema()
    return _sample(schema, schema.get("$defs") or {})


def _routes(app):
    from src.core.approval_gate import iter_routes

    return {(m, path): route for path, route in iter_routes(app) for m in route.methods}


def sample_request(app, row: Any) -> dict:
    """`{"path": concrete path, "path_params", "query", "body"}` for one design row."""
    from src.core.approval_gate import _flat

    method, template, _action = design_row(row)
    route = _routes(app)[(method, template)]
    path_params = {name: f"fx_{name}" for name in re.findall(r"\{([^}]+)\}", template)}
    path_params.update(PARITY_PATH_OVERRIDES.get(row, {}))
    flat = _flat(route)
    query = {}
    for param in flat.query_params:
        if param.field_info.is_required():
            query[param.alias] = _model_sample(param.field_info.annotation)
    query.update(QUERY_OVERRIDES.get(row, {}))
    if not flat.body_params:
        body = None
    elif len(flat.body_params) == 1:
        body = _model_sample(flat.body_params[0].field_info.annotation)
    else:
        body = {p.alias: _model_sample(p.field_info.annotation) for p in flat.body_params}
    if row in BODY_OVERRIDES:
        body = _merge(body, BODY_OVERRIDES[row])
    concrete = template
    for name, value in path_params.items():
        concrete = concrete.replace("{" + name + "}", value)
    return {"path": concrete, "path_params": path_params, "query": query, "body": body, "method": method_of(row)}


def stub_pre_gate_reads(monkeypatch: Any) -> None:
    """ENH-016 055 debt (01634371d): the steering comparison (row 60) reads its neutral dataset BEFORE the approval
    gate, so a sampled id ('x') would refuse 404 there and the gate would never be reached. The read is stubbed to a
    readable sample for the gate tests; the gate is what they test. No other gated row reads `_dataset_texts`."""
    from src.api.v1.endpoints import jlens as endpoint

    async def neutral(db, dataset_id, column, n, seed):
        return ["neutral text"] * n, {"dataset_id": dataset_id, "column": "text", "n": n, "sample_seed": seed,
                                      "sha256": "0" * 64}

    monkeypatch.setattr(endpoint, "_dataset_texts", neutral)


def arm_world(row: Any, monkeypatch: Any) -> None:
    """The world a row's ARM needs before an agent's call, where the sample alone leaves the gate unarmed (train
    W-ENH014c). `PW3a-W3`, the experiment evaluation: miForge answering (`wsp_forge.FakeForge`) and the sampled
    experiment (`fx_experiment_id`) awaiting an evaluation with a candidate (`wsp_experiments.EVALUATE_ARM`). Every
    other row needs nothing. `J1`, an agent's gate record (050 4.5): the request route's first dependency refuses a
    record the gate cannot be bound to (no lens for the sampled model) before the gate is reached, so the bind is a
    no-op here; the gate itself is what the row tests."""
    if row == "J2":
        # Gap G-M: the record route's first dependency refuses a record that cannot be written (no lens for the
        # sampled slug) before the gate is reached; the gate itself is what the row tests.
        from src.api.v1.endpoints import jlens as endpoint

        async def plan(*_a, **_k):
            return None

        monkeypatch.setattr(endpoint, "_identity_record_plan", plan)
        return
    if row == "J1":
        from src.api.v1.endpoints import jlens as endpoint

        async def bound(*_a, **_k):
            return None

        monkeypatch.setattr(endpoint, "_bind_gate_request", bound)
        return
    if row not in ("PW3a-W3", "PW3a-W4"):
        return
    from src.core.database import SyncSessionLocal
    from src.models.wsp import WspExperiment
    from tests.support.wsp_forge import FakeForge

    FakeForge().install(monkeypatch)
    # PW3a-W4 (the re-score) arms on a candidate whose verdict reached the scorer.
    status, verdict = (("verdicted", {"value": "improved", "scorer": {"call_id": "call_fx"}}) if row == "PW3a-W4"
                       else ("awaiting_evaluation", None))
    with SyncSessionLocal() as db:
        found = db.get(WspExperiment, "fx_experiment_id")
        if found is None:
            db.add(WspExperiment(id="fx_experiment_id", kind="repair", status=status, origin="miforge",
                                 miforge_run_id="wsr_fx", run={"candidate_id": "wspc_000000000001"}, verdict=verdict))
        else:
            found.status, found.verdict = status, verdict
        db.commit()
