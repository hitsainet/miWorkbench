"""ENH-006 D79 (2026-10-29): every action miWorkbench's queue holds is classified as a settings change or not.

⚠ Since train W-ENH014b (decision ENH014-PW3B-D1, 2026-11-30) the queue DOES hold settings changes (PW3b's
checkpoint-pruning write or delete), and "Approve all settings changes (N)" is built: `test_approve_batch_settings.py`
and the frontend's `ApproveAllSettings.test.tsx`. The history below is kept; this file now pins that the
classification here IS the batch's (`SETTINGS_CHANGE_ACTIONS`, `BATCH_KINDS["settings"]`).

(Before 2026-11-30:)

The operator decision: when two or more SETTINGS-CHANGE requests wait, one named button approves them all. miServer,
miDataworks and miForge each queue agent settings writes for approval and build that button. miWorkbench's own queue
(`agent_approval_requests`, filed through `POST /mcp/approvals`) holds none:

* steering (`steer_*`, backend-executed), probe GPU runs (caller-executed) and code-rule runs (a durable record);
* runtime settings are never queued — `PUT`/`DELETE /environment/{key}` refuse agents outright (403), and no MCP
  tool writes them (`test_mcp_environment_tool.py::test_no_registered_tool_writes_the_environment`, ENH-003 D5);
* miServer's settings requests are decided in miServer (ENH-008 D1), never relayed into this queue.

So the honest build here is no SETTINGS batch button. (D81, the same day, added the code-rule batch:
`test_approve_batch_code_rules.py`; its `kind: "settings"` is refused 422.) This file keeps that true ON PURPOSE: every key of the LIVE
`APPROVABLE_TOOLS` table (the authority both the filing validator and approve/consume read) must be classified
below as a non-settings action. The day someone adds a tool to the queue, the exact-set test goes red and its
message asks the question: if the new tool changes a setting, build D79's "Approve all settings changes (N)"
(banner + Approvals page, `POST /mcp/approvals/approve-batch`, see the miServer/miDataworks/miForge builds).

Negative controls (recorded in `0xcc/reviews/approve_all_settings_controls_2026-10-29.md`):
  N1 add `"set_environment_setting": (Execution.BACKEND, "/api/v1/environment/log_level")` to APPROVABLE_TOOLS →
     the exact-set test, the settings-endpoint test and the validator test go red.
  N2 drop `dependencies=[Depends(_refuse_agents)]` from `set_environment_override` → the agent-refusal test goes red.
"""

from __future__ import annotations

import asyncio

import pytest
from httpx import ASGITransport, AsyncClient
from pydantic import ValidationError

from src.core.deps import get_db
from src.mcp_server.client import AGENT_HEADER
from src.api.v1.endpoints.mcp_approvals import APPROVABLE_TOOLS, ApprovalCreateRequest, Execution
from src.main import app

#: Every action miWorkbench's queue holds, and why it is not a settings change. Adding a key to APPROVABLE_TOOLS
#: without classifying it here fails `test_every_queued_action_is_classified_and_none_is_a_settings_change`.
NON_SETTINGS_ACTIONS: dict[str, str] = {
    # ENH-010 044 (FTASKS 4.4, 14.2): a GPU capture of held-out activations, and a new probe from a candidate (it
    # earns its rung at import).
    # ENH-014 D14 rule 2 (train W-7): an unrecoverable delete of a row and what hangs off it; no setting changes.
    "delete_extraction": "deletes one extraction and its features (data, not a setting)",
    "delete_experiment": "deletes one saved steering experiment (data, not a setting)",
    "capture_wsp_heldout": "GPU held-out capture task",
    "import_wsp_candidate": "registers a new probe (CPU import task); no setting changes",
    "import_jlens_wsp_candidate": "writes a NEW derived lens beside its parent (056); no setting changes",
    # ENH-014 PW3a FR-3a.19 (train W-ENH014c): miForge scores one candidate (a wsp worker task); no setting changes.
    "evaluate_wsp_experiment": "evaluates one experiment's candidate (spends held-out uses); no setting changes",
    "rescore_wsp_experiment": "re-scores one experiment's candidate with new settings (spends held-out uses); no setting changes",
    "steer_compare": "GPU steering task",
    "steer_sweep": "GPU steering task",
    "steer_combined": "GPU steering task",
    "start_probe_training_run": "GPU probe training run",
    "evaluate_probe_monitor": "GPU probe evaluation",
    "start_probe_judge_run": "judge run against miServer's GPU",
    "start_probe_spot_check": "judge spot-check against miServer's GPU",
    "recalibrate_probe_monitor": "GPU re-scoring of a probe's negatives",
    "code_rule_approve": "operator approval to run code (a durable per-hash record)",
    "mcp_client_connect": "ENH-015: an MCP client asks to connect (a sign-in, never a stored setting)",
    # 045 FR-13 (FTID §11a): the REST gate's actions. Each starts GPU work, makes an outside (paid) model call or
    # publishes to the Hugging Face Hub; none writes a setting.
    **{action: "045 REST gate: a GPU start" for action in (
        "start_circuit_capture", "confirm_circuit_capture", "run_attribution_pass", "validate_circuit_edges",
        "reproduce_validation", "run_circuit_faithfulness", "calibrate_circuit_strength", "reproduce_calibration",
        "record_steering_samples", "fit_jlens_artifact", "revalidate_jlens_artifact", "compute_jlens_band_report",
        "jlens_readout", "jlens_probe", "jlens_decompose", "build_jlens_template_lens", "run_jlens_intervention",
        "extract_activations", "retry_extraction", "score_probe_monitor", "score_probe_monitor_batch",
        "build_probe_definition", "score_probe_family_batch", "train_sae", "evaluate_training", "resume_training",
        "extract_features", "batch_extract_features", "neuronpedia_export", "compute_dashboard_data",
        "push_to_neuronpedia_local", "retry_task", "trigger_nlp_analysis")},
    **{action: "045 REST gate: a Hub download (and the GPU or disk it fills)" for action in (
        "download_model", "redownload_model", "acquire_jlens_artifact")},
    **{action: "045 REST gate: an outside model call (a judge or labeller, possibly paid)" for action in (
        "start_labeling", "start_labeling_resume_sweep", "run_labeling_trial", "run_enhanced_labeling",
        "run_enhanced_labeling_batch", "try_judge_prompt")},
    **{action: "045 REST gate: a Hub publish" for action in (
        "publish_probe_definition", "publish_probe_family", "upload_sae", "publish_jlens_artifact",
        "publish_jlens_handoff_to_hub")},
    # ENH-014 PW3b (Q-C2 row 2, D14 class 2): deletes an authored cluster profile; no setting changes.
    "delete_cluster_profile": "ENH-014 class 2 delete of a cluster profile",
    # ENH-014 PW3a (D14 class 2, `PARITY_DELETE_ACTIONS`; classified at integration, train W-ENH014): unrecoverable
    # deletes of rows, files and checkpoints; the checkpoint prunes delete checkpoint files now, they write no policy.
    **{action: "ENH-014 PW3a class 2 delete of data (no setting changes)" for action in (
        "delete_activation_extractions", "delete_circuit_capture", "delete_circuit_discovery", "delete_probe_spot_check",
        "delete_sae", "delete_training", "delete_training_checkpoint", "prune_all_checkpoints",
        "prune_training_checkpoints")},
    # 050 P4 (FR-050.13 to .15): an override of a blocked J-lens gate, its revocation (RECORD actions: approving writes
    # the grant or the revocation event), and an agent's Phase-0 gate record (4.5, FR-050.7). None writes a setting.
    "acknowledge_jlens_ungated": "050: an override of a blocked J-lens gate (an append-only grant event)",
    "revoke_jlens_override": "050: the revocation of a J-lens override (an append-only event)",
    "record_jlens_gate": "050 4.5: an agent's Phase-0 gate record (gate.json beside the lens)",
    "record_jlens_identity": "gap G-M: an agent's record of an acquired lens's weights identity (its config.yaml)",
    "start_jlens_replication_run": "050 P5: a replication run (GPU work writing one stored report beside the lens)",
    "run_jlens_steering_comparison": "ENH-016 055: a steering comparison (GPU work writing one stored comparison row)",
    "start_jlens_pass_at_k": "ENH-016 B3: a pass@k evaluation (GPU work writing one stored report beside the lens)",
    "export_jlens_handoff": "ENH-016 051-B: a handoff export (GPU work writing one handoff document beside the lens)",
    "calibrate_jlens_watchlist": "ENH-016 054: a watchlist calibration (GPU work writing the watchlist's calibration record)",
    "run_jlens_consumer_checks": "ENH-016 053: the consumer checks (GPU work rewriting two classes of the lens's validation report)",
    "build_jlens_wsp_bundle": "056: a J-Lens WSP bundle build (GPU work writing one bundle directory and its row)",
    "capture_jlens_wsp_heldout": "056: a J-Lens WSP held-out capture (GPU work writing the bundle's held-out files)",
    "start_barrier_acceptance": ("ENH-019 070: a barrier probe's steering acceptance (GPU generation per alpha and judge "
                                 "calls, writing one acceptance row); no setting changes"),
}

#: ENH-014 PW3b (Q-C2 row 10): miWorkbench's FIRST settings-change approval, an agent's write or delete of a
#: checkpoint-pruning key. ENH-006 D79's batch is built for it (ENH014-PW3B-D1, train W-ENH014b).
SETTINGS_CHANGE_ACTIONS: dict[str, str] = {
    "set_checkpoint_prune_policy": "D79: batched by 'Approve all settings changes (N)'",
}

#: Route prefixes that write a miWorkbench setting. A queued backend-executed action must never call one.
SETTINGS_PREFIXES = ("/api/v1/environment", "/api/v1/settings")


def test_every_queued_action_is_classified_and_none_is_a_settings_change():
    live = set(APPROVABLE_TOOLS)
    known = set(NON_SETTINGS_ACTIONS) | set(SETTINGS_CHANGE_ACTIONS)
    assert not set(NON_SETTINGS_ACTIONS) & set(SETTINGS_CHANGE_ACTIONS)
    from src.api.v1.endpoints.mcp_approvals import BATCH_KINDS
    from src.api.v1.endpoints.mcp_approvals import SETTINGS_CHANGE_ACTIONS as LIVE_SETTINGS

    assert set(SETTINGS_CHANGE_ACTIONS) == set(LIVE_SETTINGS) == set(BATCH_KINDS["settings"]), (
        "the settings changes classified here are not the ones 'Approve all settings changes' batches")
    assert live == known, (
        f"miWorkbench's approval queue changed: added {sorted(live - known)}, removed {sorted(known - live)}. "
        "Classify each new action in NON_SETTINGS_ACTIONS. If it CHANGES A SETTING, ENH-006 D79 applies: build "
        "'Approve all settings changes (N)' (banner + Approvals page, POST /mcp/approvals/approve-batch, "
        "operator-only, pre-check before approving any, per-item results with a shared batch_id) as miServer, "
        "miDataworks and miForge did, and replace this file with that feature's tests."
    )


def test_no_backend_executed_action_calls_a_settings_route():
    for tool, (kind, endpoint) in APPROVABLE_TOOLS.items():
        if kind is Execution.BACKEND:
            assert endpoint and not endpoint.startswith(SETTINGS_PREFIXES), (tool, endpoint)


@pytest.mark.parametrize("tool_name", ["set_environment_setting", "environment_set", "settings_update"])
def test_the_filing_validator_refuses_a_settings_change(tool_name):
    """`POST /mcp/approvals` validates `tool_name` against the same table: a settings write cannot be filed."""
    with pytest.raises(ValidationError):
        ApprovalCreateRequest(tool_name=tool_name, payload={"value": "DEBUG"})


def _agent_write(method: str) -> tuple[int, dict, list[str]]:
    """Send an agent's settings write through the LIVE app (no DB: `get_db` is overridden and records use)."""
    used: list[str] = []

    async def _no_db():
        used.append("db")
        yield None

    async def go():
        app.dependency_overrides[get_db] = _no_db
        try:
            async with AsyncClient(transport=ASGITransport(app=app), base_url="http://t") as c:
                r = await c.request(method, "/api/v1/environment/log_level", headers={AGENT_HEADER: "mcp"},
                                    json={"value": "DEBUG"} if method == "PUT" else None)
                return r.status_code, r.json(), used
        finally:
            app.dependency_overrides.pop(get_db, None)

    return asyncio.run(go())


@pytest.mark.parametrize("method", ["PUT", "DELETE"])
def test_settings_writes_refuse_agents_instead_of_queueing(method):
    """Runtime settings are the operator's, directly: an agent's settings write is a 403, never a pending request
    that a batch would approve."""
    status, body, _ = _agent_write(method)
    assert status == 403, (status, body)
    assert body["detail"]["code"] == "environment_operator_only"
    assert "approval_request_id" not in str(body)


def test_the_batch_route_has_exactly_the_two_kinds():
    """D81 built the batch for CODE RULES; D79's settings batch joined it in train W-ENH014b (ENH014-PW3B-D1). Runtime
    environment settings stay out of both: they are never queued."""
    from src.api.v1.endpoints.mcp_approvals import BATCH_KINDS

    assert set(BATCH_KINDS) == {"code_rules", "settings"}
    assert all(not tools & {"set_environment_setting"} for tools in BATCH_KINDS.values())
    paths = app.openapi()["paths"]
    assert "/api/v1/mcp/approvals/approve-batch" in paths
