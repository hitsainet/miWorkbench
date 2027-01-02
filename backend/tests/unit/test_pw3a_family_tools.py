"""PW3a's family and single-action tools, through the LIVE registry (ENH-014 PW3 FR-3.0.1 to FR-3.0.4, FR-3a.1 to 3a.17).

Every call goes through the SDK's own client (which validates the answer against the tool's advertised output schema)
over the REAL `MiWorkbenchClient` and a per-route fake (`mcp_drive.ContractBackend`: a covered route answers its
contract's neutral body, and the fake check judges every answer). For each tool and each action:

- the ONE request it sends: method, path, query and exact JSON body (`CASES`), and only that one;
- an argument foreign to the action is refused `argument_not_for_action` and NOTHING is sent;
- a class 3 action without its acknowledgement is refused `not_acknowledged` and nothing is sent;
- a class 1 or 2 action: the route's pending 202 reaches the agent as `pending_approval` with `approval.call_again_with`
  naming this tool, these arguments and the id; the re-call carries the id in the approval-request header;
- the registry: each tool is on its category's built server and on the deployed server (`k8s/base/mcp.yaml`), its
  annotations are its strictest action's, and the build refuses a family whose rows and selector disagree.

Controls (record `0xcc/reviews/train_pw3a_2026-11-30.md`, F-rows): each `@mcp.tool()` line removed; one action mapped
to its neighbour's route; one acknowledgement check removed; one action row deleted; a destructive row weakened to
write; `saes` dropped from the manifest. Each turns a test here red.
"""
from __future__ import annotations

from typing import Any

import pytest

from tests.support import mcp_drive

M, X, S, T, C, J, L = "m_1", "ext_1", "sae_1", "train_1", "ckpt_1", "job_1", "lj_1"

#: (tool, arguments) → (METHOD, path under /api/v1, query, JSON body). One row per action (and per NLP target).
CASES: list[tuple[str, dict[str, Any], tuple[str, str, dict[str, str], Any]]] = [
    ("manage_activation_extraction",
     {"action": "estimate", "model_id": M, "dataset_id": "ds_1", "layer_indices": [3], "hook_types": ["residual"],
      "max_samples": 10, "options": {"batch_size": 4}},
     ("POST", f"/models/{M}/estimate-extraction", {},
      {"dataset_id": "ds_1", "layer_indices": [3], "hook_types": ["residual"], "max_samples": 10, "batch_size": 4})),
    ("manage_activation_extraction",
     {"action": "start", "model_id": M, "dataset_id": "ds_1", "layer_indices": [3], "hook_types": ["residual"],
      "max_samples": 10},
     ("POST", f"/models/{M}/extract-activations", {},
      {"dataset_id": "ds_1", "layer_indices": [3], "hook_types": ["residual"], "max_samples": 10})),
    ("manage_activation_extraction", {"action": "retry", "model_id": M, "extraction_id": X},
     ("POST", f"/models/{M}/extractions/{X}/retry", {}, {})),
    ("manage_activation_extraction", {"action": "cancel", "model_id": M, "extraction_id": X},
     ("POST", f"/models/{M}/extractions/{X}/cancel", {}, None)),
    ("manage_activation_extraction", {"action": "delete", "model_id": M, "extraction_ids": [X]},
     ("DELETE", f"/models/{M}/extractions", {}, {"extraction_ids": [X]})),
    ("manage_model", {"action": "rename", "model_id": M, "name": "renamed"},
     ("PATCH", f"/models/{M}", {}, {"name": "renamed"})),
    ("manage_model", {"action": "redownload", "model_id": M, "quantization": "FP16", "options": {"gpu": "auto"}},
     ("POST", f"/models/{M}/redownload", {}, {"quantization": "FP16", "gpu": "auto"})),
    ("manage_feature_extraction", {"action": "start", "sae_id": S, "dataset_id": "ds_1", "options": {"top_k_examples": 5}},
     ("POST", f"/saes/{S}/extract-features", {"dataset_id": "ds_1"}, {"top_k_examples": 5})),
    ("manage_feature_extraction", {"action": "start_batch", "sae_ids": [S], "dataset_id": "ds_1"},
     ("POST", "/saes/batch-extract-features", {}, {"sae_ids": [S], "dataset_id": "ds_1"})),
    ("manage_feature_extraction", {"action": "cancel", "sae_id": S},
     ("POST", f"/saes/{S}/cancel-extraction", {}, None)),
    ("manage_feature_extraction", {"action": "preflight", "sae_id": S, "dataset_id": "ds_1"},
     ("POST", "/gpu-starts/preflight", {},
      {"action": "extract_features", "args": {"dataset_id": "ds_1", "sae_id": S}})),
    ("manage_sae", {"action": "download", "repo_id": "org/r", "filepath": "l3/sae.safetensors"},
     ("POST", "/saes/download", {}, {"repo_id": "org/r", "filepath": "l3/sae.safetensors"})),
    ("manage_sae", {"action": "preview", "repo_id": "org/r"},
     ("POST", "/saes/hf/preview", {}, {"repo_id": "org/r"})),
    ("manage_sae", {"action": "import_file", "file_path": "/data/saes/x", "name": "x", "options": {"layer": 3}},
     ("POST", "/saes/import/file", {}, {"file_path": "/data/saes/x", "name": "x", "layer": 3})),
    ("manage_sae", {"action": "import_training", "training_id": T},
     ("POST", "/saes/import/training", {}, {"training_id": T})),
    ("manage_sae", {"action": "rename", "sae_id": S, "name": "new name", "options": {"description": "d"}},
     ("PATCH", f"/saes/{S}", {}, {"name": "new name", "description": "d"})),
    ("manage_sae", {"action": "rename", "sae_id": S, "options": {"use_suggested_name": True}},
     ("PATCH", f"/saes/{S}", {}, {"use_suggested_name": True})),
    ("manage_sae", {"action": "upload", "sae_id": S, "repo_id": "org/r", "filepath": "sae"},
     ("POST", "/saes/upload", {}, {"sae_id": S, "repo_id": "org/r", "filepath": "sae"})),
    ("manage_sae", {"action": "delete", "sae_id": S, "force": True},
     ("DELETE", f"/saes/{S}", {"force": "true"}, None)),
    ("manage_sae_training",
     {"action": "start", "model_id": M, "dataset_ids": ["ds_1"], "hyperparameters": {"latent_dim": 64}},
     ("POST", "/trainings", {}, {"model_id": M, "dataset_ids": ["ds_1"], "hyperparameters": {"latent_dim": 64}})),
    ("manage_sae_training", {"action": "control", "training_id": T, "control": "pause"},
     ("POST", f"/trainings/{T}/control", {}, {"action": "pause"})),
    ("manage_sae_training", {"action": "evaluate", "training_id": T, "options": {"token_budget": 1000}},
     ("POST", f"/trainings/{T}/evaluate", {"token_budget": "1000"}, None)),
    ("manage_sae_training", {"action": "finalize", "training_id": T, "checkpoint_step": 500},
     ("POST", f"/trainings/{T}/finalize", {"checkpoint_step": "500"}, None)),
    ("manage_sae_training", {"action": "delete", "training_id": T},
     ("DELETE", f"/trainings/{T}", {}, None)),
    ("manage_training_checkpoints", {"action": "prune", "training_id": T},
     ("POST", f"/trainings/{T}/checkpoints/prune", {}, None)),
    ("manage_training_checkpoints", {"action": "prune_all"},
     ("POST", "/trainings/checkpoints/prune-all", {}, None)),
    ("manage_training_checkpoints", {"action": "delete", "training_id": T, "checkpoint_id": C, "allow_best": True},
     ("DELETE", f"/trainings/{T}/checkpoints/{C}", {"allow_best": "true"}, None)),
    ("manage_neuronpedia", {"action": "export", "sae_id": S, "options": {"gpu": "auto"}},
     ("POST", "/neuronpedia/export", {}, {"sae_id": S, "gpu": "auto"})),
    ("manage_neuronpedia", {"action": "cancel_export", "job_id": J},
     ("POST", f"/neuronpedia/export/{J}/cancel", {}, None)),
    ("manage_neuronpedia", {"action": "delete_export", "job_id": J, "acknowledge_permanent": True},
     ("DELETE", f"/neuronpedia/export/{J}", {}, None)),
    ("manage_neuronpedia", {"action": "push_local", "sae_id": S, "feature_indices": [1, 2],
                            "options": {"visibility": "public"}},
     ("POST", "/neuronpedia/push-local", {"sae_id": S, "visibility": "public"}, [1, 2])),
    ("manage_neuronpedia", {"action": "compute_dashboard_data", "sae_id": S, "feature_indices": [1]},
     ("POST", "/neuronpedia/compute-dashboard-data", {}, {"sae_id": S, "feature_indices": [1]})),
    ("manage_labeling_job", {"action": "start", "extraction_id": X, "labeling_method": "local",
                             "options": {"local_model": "q"}},
     ("POST", "/labeling", {}, {"extraction_job_id": X, "labeling_method": "local", "local_model": "q"})),
    ("manage_labeling_job", {"action": "cancel", "labeling_job_id": L},
     ("POST", f"/labeling/{L}/cancel", {}, None)),
    ("manage_labeling_job", {"action": "delete", "labeling_job_id": L, "acknowledge_permanent": True},
     ("DELETE", f"/labeling/{L}", {}, None)),
    ("manage_nlp_analysis", {"action": "run", "extraction_id": X, "options": {"batch_size": 50}},
     ("POST", f"/extractions/{X}/analyze-nlp", {}, {"batch_size": 50})),
    ("manage_nlp_analysis", {"action": "run", "feature_id": "feat_1"},
     ("POST", "/features/feat_1/analyze-nlp", {}, None)),
    ("manage_nlp_analysis", {"action": "cancel", "extraction_id": X},
     ("POST", f"/extractions/{X}/cancel-nlp", {}, None)),
    ("manage_nlp_analysis", {"action": "reset", "extraction_id": X},
     ("POST", f"/extractions/{X}/reset-nlp", {}, {"clear_feature_analysis": False})),
    ("manage_enhanced_labeling_job", {"action": "start_batch", "extraction_id": X, "starred_only": True},
     ("POST", f"/extractions/{X}/label/enhanced/batch", {}, {"starred_only": True})),
    ("manage_enhanced_labeling_job", {"action": "cancel", "job_id": J},
     ("POST", f"/enhanced-labeling/{J}/cancel", {}, None)),
    ("delete_circuit_run", {"kind": "capture", "run_id": "cap_1"},
     ("DELETE", "/circuit-capture/cap_1", {}, None)),
    ("delete_circuit_run", {"kind": "discovery", "run_id": "dsc_1"},
     ("DELETE", "/circuit-discovery/dsc_1", {}, None)),
    ("delete_probe_spot_check", {"check_id": "sc_1"},
     ("DELETE", "/probe-monitors/spot-checks/sc_1", {}, None)),
    ("delete_behaviour", {"key": "deception", "acknowledge_permanent": True},
     ("DELETE", "/probe-monitors/behaviours/deception", {}, None)),
    ("manage_steering_recovery", {"action": "free_gpu", "acknowledge_live_change": True},
     ("POST", "/steering/cleanup", {}, None)),
    ("manage_steering_recovery", {"action": "reset", "acknowledge_live_change": True},
     ("POST", "/steering/reset", {}, None)),
    ("manage_failed_tasks", {"action": "dismiss", "task_type": "training", "source_id": T},
     ("POST", f"/task-queue/failed/training/{T}/dismiss", {}, None)),
    # B 121 (train W-ENH014b): dismissal is reversible.
    ("manage_failed_tasks", {"action": "undismiss", "task_type": "training", "source_id": T},
     ("DELETE", f"/task-queue/failed/training/{T}/dismiss", {}, None)),
    ("manage_failed_tasks", {"action": "dismiss_all"},
     ("POST", "/task-queue/failed/dismiss-all", {}, None)),
    ("manage_failed_tasks", {"action": "delete", "task_queue_id": "tq_1", "acknowledge_permanent": True},
     ("DELETE", "/task-queue/tq_1", {}, None)),
    ("manage_failed_tasks", {"action": "retry", "task_queue_id": "tq_1", "param_overrides": {"batch_size": 2}},
     ("POST", "/task-queue/tq_1/retry", {}, {"param_overrides": {"batch_size": 2}})),
    ("release_analysis_gpu", {}, ("POST", "/analysis/cleanup", {}, None)),
    ("build_wsp_bundle", {"probe_id": "pm_1", "heldout_view_ids": ["v1"]},
     ("POST", "/wsp/bundles", {}, {"probe_id": "pm_1", "heldout_view_ids": ["v1"]})),
]

TOOLS = {
    "manage_activation_extraction": "models", "manage_model": "models", "manage_feature_extraction": "saes",
    "manage_sae": "saes", "manage_sae_training": "saes", "manage_training_checkpoints": "saes",
    "manage_neuronpedia": "saes", "manage_labeling_job": "labeling", "manage_nlp_analysis": "labeling",
    "manage_enhanced_labeling_job": "labeling", "delete_circuit_run": "circuits",
    "delete_probe_spot_check": "probe_monitors", "delete_behaviour": "probe_monitors",
    "manage_steering_recovery": "steering", "manage_failed_tasks": "jobs", "release_analysis_gpu": "jobs",
    "build_wsp_bundle": "wsp",
}

#: FPRD §3.5, the D14 class of each action, written out (not read from the table under test).
CLASSES = {
    ("manage_activation_extraction", "estimate"): 4, ("manage_activation_extraction", "start"): 1,
    ("manage_activation_extraction", "retry"): 1, ("manage_activation_extraction", "cancel"): 4,
    ("manage_activation_extraction", "delete"): 2, ("manage_model", "rename"): 4, ("manage_model", "redownload"): 1,
    ("manage_feature_extraction", "start"): 1, ("manage_feature_extraction", "start_batch"): 1,
    ("manage_feature_extraction", "cancel"): 4, ("manage_feature_extraction", "preflight"): 4, ("manage_sae", "download"): 4, ("manage_sae", "preview"): 4,
    ("manage_sae", "import_file"): 4, ("manage_sae", "import_training"): 4, ("manage_sae", "rename"): 4, ("manage_sae", "upload"): 1,
    ("manage_sae", "delete"): 2, ("manage_sae_training", "start"): 1, ("manage_sae_training", "control"): 1,
    ("manage_sae_training", "evaluate"): 1, ("manage_sae_training", "finalize"): 3, ("manage_sae_training", "delete"): 2,
    ("manage_training_checkpoints", "prune"): 2, ("manage_training_checkpoints", "prune_all"): 2,
    ("manage_training_checkpoints", "delete"): 2, ("manage_neuronpedia", "export"): 1,
    ("manage_neuronpedia", "cancel_export"): 4, ("manage_neuronpedia", "delete_export"): 3,
    ("manage_neuronpedia", "push_local"): 1, ("manage_neuronpedia", "compute_dashboard_data"): 1,
    ("manage_labeling_job", "start"): 1, ("manage_labeling_job", "cancel"): 4, ("manage_labeling_job", "delete"): 3,
    ("manage_nlp_analysis", "run"): 1, ("manage_nlp_analysis", "cancel"): 4, ("manage_nlp_analysis", "reset"): 3,
    ("manage_enhanced_labeling_job", "start_batch"): 1, ("manage_enhanced_labeling_job", "cancel"): 4,
    ("delete_circuit_run", "capture"): 2, ("delete_circuit_run", "discovery"): 2,
    ("manage_steering_recovery", "free_gpu"): 3, ("manage_steering_recovery", "reset"): 3,
    ("manage_failed_tasks", "dismiss"): 4, ("manage_failed_tasks", "undismiss"): 4,
    ("manage_failed_tasks", "dismiss_all"): 4,
    ("manage_failed_tasks", "delete"): 3, ("manage_failed_tasks", "retry"): 1,
}


@pytest.fixture(scope="module")
def world():
    with pytest.MonkeyPatch.context() as mp:
        backend = mcp_drive.ContractBackend()
        with mcp_drive.patched_routes(mp, backend):
            servers = {c: mcp_drive.build_category(c) for c in sorted(set(TOOLS.values()))}
            yield backend, servers
            backend.unmapped.clear()


def _calls(backend) -> list:
    return [(m, p, b) for m, p, b in backend.calls if not p.endswith("/health")]


def _requests(backend) -> list:
    return [r for r in backend.requests if not r.url.path.endswith("/health")]


#: The covered routes that answer no JSON (the contract's `excluded`, a 204): the fake answers them no content.
NO_CONTENT = [("DELETE", "/api/v1/labeling/{}"), ("DELETE", "/api/v1/probe-monitors/behaviours/{}"),
              ("DELETE", "/api/v1/task-queue/{}")]


def _call(world, tool: str, args: dict):
    backend, servers = world
    backend.routes.clear(), backend.calls.clear(), backend.requests.clear(), backend.unmapped.clear()
    for method, path in NO_CONTENT:
        backend.answer(method, path, "", status=204)
    result = mcp_drive.call(servers[TOOLS[tool]], tool, args)
    assert not backend.unmapped, sorted(backend.unmapped)
    return result


def _id(case) -> str:
    tool, args, _ = case
    return f"{tool}:{args.get('action') or args.get('kind') or '-'}:{'feature' if 'feature_id' in args else ''}"


# ── the one request of each action ───────────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("case", CASES, ids=_id)
def test_each_action_sends_its_one_request(case, world):
    tool, args, (method, path, query, body) = case
    result = _call(world, tool, args)
    assert not result.is_error, result.content[0].text[:400]
    assert "refused" not in (result.structured_content or {}), result.structured_content
    backend, _ = world
    assert _calls(backend) == [(method, "/api/v1" + path, body)]
    [request] = _requests(backend)
    assert dict(request.url.params) == query
    assert "X-MiStudio-Approval-Request" not in request.headers


def test_every_action_has_a_case():
    from src.mcp_server.tool_classes import ACTION_CLASSES

    covered = {(t, a.get("action") or a.get("kind")) for t, a, _ in CASES}
    wanted = {(t, a) for t, rows in ACTION_CLASSES.items() for a in rows if t in TOOLS}
    assert wanted <= covered, sorted(wanted - covered)
    assert set(CLASSES) == wanted, sorted(set(CLASSES) ^ wanted)


def test_each_action_row_has_the_fprd_class():
    from src.mcp_server.tool_classes import ACTION_CLASSES

    got = {(t, a): row.gate for t, rows in ACTION_CLASSES.items() for a, row in rows.items() if t in TOOLS}
    assert got == CLASSES
    for (tool, action), gate in CLASSES.items():
        row = ACTION_CLASSES[tool][action]
        assert bool(row.approval_action) == (gate in (1, 2)), (tool, action)
        assert bool(row.acknowledge) == (gate == 3), (tool, action)
        if gate == 2:
            assert row.kind == "destructive", (tool, action)


# ── refused before anything is sent ──────────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("case", [c for c in CASES if "action" in c[1] or "kind" in c[1]], ids=_id)
def test_an_argument_foreign_to_the_action_sends_nothing(case, world):
    from src.mcp_server.tool_classes import ACTION_CLASSES, FAMILY_SELECTOR, family_arguments

    tool, args, _ = case
    selector = FAMILY_SELECTOR.get(tool, "action")
    row = ACTION_CLASSES[tool][args[selector]]
    allowed = set(row.args) | {selector, "approval_request_id" if row.approval_action else selector,
                               row.acknowledge or selector}
    foreign = sorted(family_arguments(tool) - allowed)
    if not foreign:
        pytest.skip(f"{tool}({selector}={args[selector]}) uses every argument the tool declares")
    sample = {"options": {"x": 1}, "force": True, "allow_best": True, "delete_files": True, "starred_only": True,
              "clear_feature_analysis": True, "checkpoint_step": 1, "allow_failed": True, "max_samples": 1,
              "layer_indices": [1], "hook_types": ["r"], "extraction_ids": ["e"], "sae_ids": ["s"],
              "dataset_ids": ["d"], "hyperparameters": {"a": 1}, "feature_ids": ["f"], "feature_indices": [1],
              "param_overrides": {"a": 1}, "control": "pause", "acknowledge_permanent": True,
              "acknowledge_live_change": True}.get(foreign[0], "x_1")
    result = _call(world, tool, {**args, foreign[0]: sample})
    assert result.structured_content["refused"] == "argument_not_for_action", result.structured_content
    assert result.structured_content["argument"] == foreign[0]
    assert "Nothing was sent" in result.structured_content["message"]
    assert _calls(world[0]) == []


@pytest.mark.parametrize("tool,args", [
    ("manage_activation_extraction", {"action": "cancel", "model_id": M}),
    ("manage_sae_training", {"action": "start", "model_id": M, "dataset_ids": ["d"]}),
    ("manage_training_checkpoints", {"action": "delete", "training_id": T}),
    ("manage_failed_tasks", {"action": "dismiss", "task_type": "training"}),
    ("manage_failed_tasks", {"action": "undismiss", "source_id": T}),
])
def test_a_missing_argument_sends_nothing(tool, args, world):
    result = _call(world, tool, args)
    assert result.structured_content["refused"] == "argument_missing_for_action", result.structured_content
    assert _calls(world[0]) == []


@pytest.mark.parametrize("args", [{"action": "run"}, {"action": "run", "extraction_id": X, "feature_id": "f"}])
def test_nlp_run_takes_exactly_one_target(args, world):
    result = _call(world, "manage_nlp_analysis", args)
    assert result.structured_content["refused"] == "argument_missing_for_action"
    assert _calls(world[0]) == []


@pytest.mark.parametrize("tool,args,ack", [
    ("manage_neuronpedia", {"action": "delete_export", "job_id": J}, "acknowledge_permanent"),
    ("manage_labeling_job", {"action": "delete", "labeling_job_id": L}, "acknowledge_permanent"),
    ("manage_failed_tasks", {"action": "delete", "task_queue_id": "tq_1"}, "acknowledge_permanent"),
    ("manage_steering_recovery", {"action": "free_gpu"}, "acknowledge_live_change"),
    ("manage_steering_recovery", {"action": "reset"}, "acknowledge_live_change"),
    ("manage_sae_training", {"action": "finalize", "training_id": T, "force": True}, "acknowledge_permanent"),
    ("manage_nlp_analysis", {"action": "reset", "extraction_id": X, "clear_feature_analysis": True},
     "acknowledge_permanent"),
    ("delete_behaviour", {"key": "deception"}, "acknowledge_permanent"),
])
def test_a_class_3_action_without_its_acknowledgement_sends_nothing(tool, args, ack, world):
    result = _call(world, tool, args)
    assert result.structured_content["refused"] == "not_acknowledged", result.structured_content
    assert result.structured_content["argument"] == ack
    assert _calls(world[0]) == []


def test_finalize_with_force_and_its_acknowledgement_sends_force(world):
    _call(world, "manage_sae_training", {"action": "finalize", "training_id": T, "force": True,
                                          "acknowledge_permanent": True})
    [request] = _requests(world[0])
    assert dict(request.url.params) == {"force": "true"}


@pytest.mark.parametrize("key", ["access_token", "openai_api_key", "token", "hf_token"])
def test_a_secret_in_options_sends_nothing(key, world):
    for tool, args in (("manage_sae", {"action": "download", "repo_id": "o/r", "filepath": "f"}),
                       ("manage_labeling_job", {"action": "start", "extraction_id": X, "labeling_method": "openai"})):
        result = _call(world, tool, {**args, "options": {key: "sk-secret"}})
        assert result.structured_content["refused"] == "secret_not_accepted", result.structured_content
        assert "sk-secret" not in result.content[0].text
        assert _calls(world[0]) == []


# ── class 1 and 2: the route's pending 202, relayed with call_again_with; the re-call's header ──────────────────


def _pending(action: str, path: str, method: str) -> dict:
    from src.core.approval_gate import PendingApproval, pending_approval_body

    return pending_approval_body(PendingApproval("apr_pw3a1", action, {"_method": method, "_route": "/api/v1" + path}))


GATED = [c for c in CASES if CLASSES.get((c[0], c[1].get("action") or c[1].get("kind"))) in (1, 2)
         and "feature_id" not in c[1]] + [c for c in CASES if c[0] == "delete_probe_spot_check"]


@pytest.mark.parametrize("case", GATED, ids=_id)
def test_a_gated_action_relays_the_routes_pending_answer(case, world):
    from src.mcp_server.tool_classes import ACTION_CLASSES

    tool, args, (method, path, _query, _body) = case
    selector = args.get("action") or args.get("kind")
    action = ACTION_CLASSES[tool][selector].approval_action if tool in ACTION_CLASSES else "delete_probe_spot_check"
    backend, _ = world
    backend.routes.clear()
    result = _call_with_pending(world, tool, args, method, path, action)
    answer = result.structured_content
    assert answer["status"] == "pending_approval" and answer["approval_request_id"] == "apr_pw3a1", answer
    assert answer["action"] == action
    again = answer["approval"]["call_again_with"]
    assert again["tool"] == tool
    # the call's own arguments (its defaults, `None`, included), plus the id
    assert {k: v for k, v in again["args"].items() if v is not None} == {**args, "approval_request_id": "apr_pw3a1"}
    assert answer["approval"]["decide_in"] == "miworkbench"
    assert len(_calls(backend)) == 1
    # the re-call: the same request, with the id in the header the route's gate reads
    backend.routes.clear(), backend.calls.clear(), backend.requests.clear()
    mcp_drive.call(world[1][TOOLS[tool]], tool, {**args, "approval_request_id": "apr_pw3a1"})
    [request] = _requests(backend)
    assert request.headers["X-MiStudio-Approval-Request"] == "apr_pw3a1"
    assert (request.method, request.url.path) == (method, "/api/v1" + path)


def _call_with_pending(world, tool, args, method, path, action):
    backend, servers = world
    backend.calls.clear(), backend.requests.clear(), backend.unmapped.clear()
    backend.answer(method, "/api/v1" + path, _pending(action, path, method), status=202)
    result = mcp_drive.call(servers[TOOLS[tool]], tool, args)
    backend.routes.clear()
    assert not result.is_error, result.content[0].text[:400]
    return result


def test_a_recall_the_route_will_not_spend_answers_its_status(world):
    backend, servers = world
    backend.calls.clear(), backend.requests.clear()
    backend.answer("DELETE", f"/api/v1/trainings/{T}", {"detail": {"status": "pending", "reason": None}}, status=409)
    result = mcp_drive.call(servers["saes"], "manage_sae_training",
                            {"action": "delete", "training_id": T, "approval_request_id": "apr_x"})
    backend.routes.clear()
    assert result.structured_content["status"] == "pending", result.structured_content
    assert "Call again later" in result.structured_content["hint"]


# ── the registry ─────────────────────────────────────────────────────────────────────────────────────────────────


def test_each_tool_is_on_its_categorys_built_server(world):
    _backend, servers = world
    listed = {t.name: c for c, mcp in servers.items() for t in mcp_drive.wire_tools(mcp)}
    assert {t: listed.get(t) for t in TOOLS} == TOOLS


def test_each_tool_is_on_the_deployed_server():
    from tests.support.live_registry import deployed_tools

    mp = pytest.MonkeyPatch()
    try:
        assert set(TOOLS) <= deployed_tools(mp), sorted(set(TOOLS) - deployed_tools(mp))
    finally:
        mp.undo()


def test_a_family_tools_annotations_are_its_strictest_actions(world):
    from src.mcp_server.tool_classes import ACTION_CLASSES

    _backend, servers = world
    wire = {t.name: t for mcp in servers.values() for t in mcp_drive.wire_tools(mcp)}
    for tool, rows in ACTION_CLASSES.items():
        if tool not in TOOLS:
            continue
        kinds = {row.kind for row in rows.values()}
        hints = wire[tool].annotations
        assert hints.destructive_hint is ("destructive" in kinds), tool
        assert hints.read_only_hint is (kinds == {"read"}), tool
    # FPRD §3.5: every family here has a delete, cancel, prune or live change, so each is destructive on the wire
    assert all(wire[t].annotations.destructive_hint for t in TOOLS if t not in ("release_analysis_gpu", "build_wsp_bundle", "manage_model")), \
        sorted(t for t in TOOLS if not wire[t].annotations.destructive_hint)


def test_the_build_refuses_a_family_whose_rows_and_selector_disagree(monkeypatch):
    from src.mcp_server import tool_classes

    rows = dict(tool_classes.ACTION_CLASSES["manage_model"])
    rows.pop("redownload")
    monkeypatch.setitem(tool_classes.ACTION_CLASSES, "manage_model", rows)
    with pytest.raises(RuntimeError, match="manage_model: selector values"):
        mcp_drive.build_category("models")


def test_the_build_refuses_a_family_whose_arguments_and_rows_disagree(monkeypatch):
    """ENH-014 train review (survivor FAM-args): `check_families` also refuses a family tool whose declared arguments
    are not exactly its rows' (FR-3.0.2: an argument no row classifies, or a row argument the tool cannot take).
    Disabling that comparison stayed green. A row naming an argument `manage_model` does not declare: no build.
    Control: `if set(props) != family_arguments(tool):` disabled → red."""
    import dataclasses

    from src.mcp_server import tool_classes

    rows = dict(tool_classes.ACTION_CLASSES["manage_model"])
    rows["rename"] = dataclasses.replace(rows["rename"], args=(*rows["rename"].args, "display_colour"))
    monkeypatch.setitem(tool_classes.ACTION_CLASSES, "manage_model", rows)
    with pytest.raises(RuntimeError, match=r"manage_model: arguments .* != the rows'"):
        mcp_drive.build_category("models")


def test_the_selectors_are_the_tools_registered_enums(world):
    from src.mcp_server.tool_classes import ACTION_CLASSES, FAMILY_SELECTOR

    _backend, servers = world
    wire = {t.name: t for mcp in servers.values() for t in mcp_drive.wire_tools(mcp)}
    for tool, rows in ACTION_CLASSES.items():
        if tool in TOOLS:
            prop = wire[tool].input_schema["properties"][FAMILY_SELECTOR.get(tool, "action")]
            assert set(prop["enum"]) == set(rows) and FAMILY_SELECTOR.get(tool, "action") in wire[tool].input_schema["required"]


def test_the_header_name_is_the_gates():
    from src.core.approval_payload import APPROVAL_REQUEST_HEADER
    from src.mcp_server.families import APPROVAL_REQUEST_HEADER as TOOLS_HEADER

    assert TOOLS_HEADER == APPROVAL_REQUEST_HEADER


@pytest.mark.parametrize("tool,args,key", [
    ("manage_labeling_job", {"action": "start", "extraction_id": X, "labeling_method": "local"}, "extraction_job_id"),
    ("manage_sae", {"action": "download", "repo_id": "o/r", "filepath": "f"}, "repo_id"),
    ("manage_sae_training", {"action": "evaluate", "training_id": T}, "headers"),
])
def test_options_cannot_override_a_named_argument(tool, args, key, world):
    result = _call(world, tool, {**args, "options": {key: "other"}})
    assert result.structured_content["refused"] == "argument_not_for_action", result.structured_content
    assert result.structured_content["argument"] == f"options.{key}"
    assert _calls(world[0]) == []


@pytest.mark.parametrize("code,status", [("capture_not_ready", 409), ("heldout_reused", 409),
                                         ("bundle_kind_unsupported", 422)])
def test_a_bundle_refusal_reaches_the_agent_with_its_code(code, status, world):
    """FR-3a.18: the route's own refusals pass through, by code."""
    backend, servers = world
    backend.calls.clear(), backend.requests.clear()
    backend.answer("POST", "/api/v1/wsp/bundles", {"detail": {"code": code, "message": "m"}}, status=status)
    result = mcp_drive.call(servers["wsp"], "build_wsp_bundle", {"probe_id": "pm_1"})
    backend.routes.clear()
    assert result.is_error and code in result.content[0].text, result.content[0].text[:300]
    assert len(_calls(backend)) == 1


# ── ENH-014 train review F3: one name for the live-change acknowledgement ─────────────────────────────────────────


def test_every_live_change_acknowledgement_has_pw1s_name():
    """PW3 FR-3.0.3 says the class 3 live-change flag is "aligned with PW1's name"; PW1 decided `acknowledge_live_change`
    (W-6's attach and detach, the PW1r relays), and PW3a shipped `acknowledge_live` on `manage_steering_recovery`: one
    server, two names for one confirmation, so an agent that learned one was refused by the other. Read from every
    category's built server (the wire schema), not from the source. Control: `tool_classes._LIVE` back to
    `"acknowledge_live"` (with the tool's argument) → red."""
    names = set()
    for mcp in mcp_drive.build_every_category().values():
        for tool in mcp_drive.wire_tools(mcp):
            names |= {p for p in (tool.input_schema.get("properties") or {}) if p.startswith("acknowledge_live")}
    assert names == {"acknowledge_live_change"}, names
