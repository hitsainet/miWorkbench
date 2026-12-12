"""What stays of the P3 MCP cut after its script was deleted at ENH-009 P7 (042 FTASKS 18.12; FTID §3.9).

`scripts/rebrand/mcp_cut.py` (plan / apply / verify) did its work at P3 and was deleted at P7. Its OUTPUT stays as
history and as the authority the cut's lasting guarantees are checked against: `mcp_rename_map.json` (the map the
cut applied) and `assertion_counts.json` (the per-file counts it planned against). The two helpers the
registry checks need moved here unchanged, so `test_mcp_cut.py` keeps holding FR-042.15 (a) - (e) on the live
registry of every later tree.
"""
from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

SUPPORT = Path(__file__).resolve().parent
MAP_PATH = SUPPORT / "mcp_rename_map.json"


#: Tools registered AFTER the P3 cut, each with the increment that added it. The cut's totals hold as the map's plus
#: these; a tool in neither is still a failure, and an entry here that the map also names is refused
#: (`test_tools_added_after_the_cut_are_new_names`). Added by ENH-010 G5 (OVN-wsp-workbench-3).
ADDED_AFTER_THE_CUT: dict[str, str] = {
    "list_jlens_fit_parts": "ENH-016 053 layer-group fit parts (operator decision 2026-12-10, category `jlens`)",
    "merge_jlens_parts": "ENH-016 053 layer-group fit parts (operator decision 2026-12-10, category `jlens`)",
    "miserver_import_watchlist": "ENH-016 ledger row 047-2 (miServer contract v1.38 watchlist relays, category `miserver_jlens`, 2026-12-10)",
    "miserver_list_watchlists": "ENH-016 ledger row 047-2 (miServer contract v1.38 watchlist relays, category `miserver_jlens`, 2026-12-10)",
    "miserver_get_watchlist": "ENH-016 ledger row 047-2 (miServer contract v1.38 watchlist relays, category `miserver_jlens`, 2026-12-10)",
    "miserver_arm_watchlist": "ENH-016 ledger row 047-2 (miServer contract v1.38 watchlist relays, category `miserver_jlens`, 2026-12-10)",
    "miserver_disarm_watchlist": "ENH-016 ledger row 047-2 (miServer contract v1.38 watchlist relays, category `miserver_jlens`, 2026-12-10)",
    "miserver_delete_watchlist": "ENH-016 ledger row 047-2 (miServer contract v1.38 watchlist relays, category `miserver_jlens`, 2026-12-10)",
    "miserver_watchlist_events": "ENH-016 ledger row 047-2 (miServer contract v1.38 watchlist relays, category `miserver_jlens`, 2026-12-10)",
    "miserver_get_watchlist_event": "ENH-016 ledger row 047-2 (miServer contract v1.38 watchlist relays, category `miserver_jlens`, 2026-12-10)",
    "miserver_clear_watchlist_events": "ENH-016 ledger row 047-2 (miServer contract v1.38 watchlist relays, category `miserver_jlens`, 2026-12-10)",
    "miserver_import_jlens_profile": "ENH-016 ledger row 048-2 (miServer contract v1.39 intervention-profile relays, category `miserver_jlens`, 2026-12-10)",
    "miserver_list_jlens_profiles": "ENH-016 ledger row 048-2 (miServer contract v1.39 intervention-profile relays, category `miserver_jlens`, 2026-12-10)",
    "miserver_get_jlens_profile": "ENH-016 ledger row 048-2 (miServer contract v1.39 intervention-profile relays, category `miserver_jlens`, 2026-12-10)",
    "miserver_activate_jlens_profile": "ENH-016 ledger row 048-2 (miServer contract v1.39 intervention-profile relays, category `miserver_jlens`, 2026-12-10)",
    "miserver_deactivate_jlens_profile": "ENH-016 ledger row 048-2 (miServer contract v1.39 intervention-profile relays, category `miserver_jlens`, 2026-12-10)",
    "miserver_delete_jlens_profile": "ENH-016 ledger row 048-2 (miServer contract v1.39 intervention-profile relays, category `miserver_jlens`, 2026-12-10)",
    "miserver_delete_jlens_lens": "ENH-016 051 task 5.2 (miServer contract v1.37 J-Lens relays, category `miserver_jlens`, 2026-12-10)",
    "miserver_get_jlens_lens": "ENH-016 051 task 5.2 (miServer contract v1.37 J-Lens relays, category `miserver_jlens`, 2026-12-10)",
    "miserver_import_jlens_lens": "ENH-016 051 task 5.2 (miServer contract v1.37 J-Lens relays, category `miserver_jlens`, 2026-12-10)",
    "miserver_jlens_readout": "ENH-016 051 task 5.2 (miServer contract v1.37 J-Lens relays, category `miserver_jlens`, 2026-12-10)",
    "miserver_list_jlens_lenses": "ENH-016 051 task 5.2 (miServer contract v1.37 J-Lens relays, category `miserver_jlens`, 2026-12-10)",
    "miserver_mount_jlens_lens": "ENH-016 051 task 5.2 (miServer contract v1.37 J-Lens relays, category `miserver_jlens`, 2026-12-10)",
    "miserver_request_jlens_ungated_override": "ENH-016 051 task 5.2 (miServer contract v1.37 J-Lens relays, category `miserver_jlens`, 2026-12-10)",
    "miserver_revoke_jlens_ungated_override": "ENH-016 051 task 5.2 (miServer contract v1.37 J-Lens relays, category `miserver_jlens`, 2026-12-10)",
    "miserver_unmount_jlens_lens": "ENH-016 051 task 5.2 (miServer contract v1.37 J-Lens relays, category `miserver_jlens`, 2026-12-10)",
    "list_jlens_publications": "ENH-016 051 task 2.3 (a lens's Hub publications, category `jlens`, 2026-12-10)",
    "backfill_probe_truncation": "ENH-010 G5 task 3.3 (miWorkbench G5 list, 2026-11-16)",
    "get_probe_evaluation_rows": "ENH-010 FU-7a gap G-1 (an evaluation's rows with their text, 2026-11-26)",
    "get_dataset_rows": "ENH-010 FU-7a (a download's rows with no probe dataset view, 2026-11-26)",
    "start_jlens_replication_run": "ENH-016 050 P5 5.6 (a replication run over the reference's six sets, waits for the operator, category `jlens`, 2026-12-10)",
    "list_jlens_replication_reports": "ENH-016 050 P5 5.6 (a lens's stored replication reports, newest first, category `jlens`, 2026-12-10)",
    "list_jlens_overrides": "ENH-016 050 P4 4.4 (the J-lens overrides and whether each stands, category `jlens`, 2026-12-09)",
    "request_jlens_override": "ENH-016 050 P4 4.4 (an override of a blocked J-lens gate, waits for the operator, category `jlens`, 2026-12-09)",
    "revoke_jlens_override": "ENH-016 050 P4 4.4 (revoke a J-lens override, waits for the operator, category `jlens`, 2026-12-09)",
    "capture_wsp_heldout": "ENH-010 044 FTASKS 4.4 (the gated WSP capture, category `wsp`, 2026-11-19)",
    "import_wsp_candidate": "ENH-010 044 FTASKS 14.2 (the gated WSP candidate import, category `wsp`, 2026-11-19)",
    "miserver_probe_sessions": "O11 (operator 2026-11-28; 038 FTASKS 5.2): probe sessions, metadata only, category `miserver_probes`",
    "miserver_list_saes": "UI-MCP-PARITY (operator 2026-11-29; train W-6, miServer contract v1.34): the SAEs miServer holds, category `miserver_runtime`",
    "miserver_attach_sae": "UI-MCP-PARITY (operator 2026-11-29; train W-6, miServer contract v1.34): attach an SAE or a multi-SAE set, category `miserver_runtime`",
    "miserver_detach_sae": "UI-MCP-PARITY (operator 2026-11-29; train W-6, miServer contract v1.34): detach an SAE, category `miserver_runtime`",
    "miserver_update_profile": "UI-MCP-PARITY (operator 2026-11-29; train W-6, miServer contract v1.34): edit a profile or cluster (the SAE re-point of live check 3.3), category `miserver_runtime`",
    "miserver_delete_profile": "UI-MCP-PARITY (operator 2026-11-29; train W-6, miServer contract v1.34): delete a profile, category `miserver_runtime`",
    "miserver_delete_cluster": "UI-MCP-PARITY (operator 2026-11-29; train W-6, miServer contract v1.34): delete an imported cluster, category `miserver_clusters`",
    "miserver_steering": "ENH-014 PW1 (train PW1r, miServer contract v1.35): global SAE steering, a family tool, category `miserver_runtime`",
    "miserver_monitoring": "ENH-014 PW1 (train PW1r, miServer contract v1.35): feature monitoring, a family tool, category `miserver_runtime`",
    "miserver_sae": "ENH-014 PW1 (train PW1r, miServer contract v1.35): SAE download, preview, cancel and delete, a family tool, category `miserver_runtime`",
    "miserver_profile": "ENH-014 PW1 (train PW1r, miServer contract v1.35): profile create, save-current, import and export, a family tool, category `miserver_runtime`",
    "miserver_set_environment": "ENH-014 PW1 (train PW1r, miServer contract v1.35): non-telemetry runtime settings, category `miserver_runtime`",
    "miserver_reset_breaker": "ENH-014 PW1 (train PW1r, miServer contract v1.35): reset a circuit breaker, category `miserver_runtime`",
    "miserver_test_hf_token": "ENH-014 PW1 (train PW1r, miServer contract v1.35): check the saved HuggingFace token, category `miserver_runtime`",
    "miserver_model_lock": "ENH-014 PW1 (train PW1r, miServer contract v1.35): lock or unlock a model, category `miserver_models`",
    "miserver_delete_probe_session": "ENH-014 PW1 (train PW1r, miServer contract v1.35): delete a probe session (approval), category `miserver_probes`",
    "miserver_delete_batch_file": "ENH-014 PW1 (train PW1r, miServer contract v1.35): delete a batch file (an output file: approval), category `miserver_inference`",
    "miserver_set_model_context_ceiling": ("miServer contract v1.30 (a GGUF model's stored context ceiling, "
                                           "category `miserver_models`, 2026-11-21)"),
    # ── ENH-014 PW3a ──
    "manage_activation_extraction": "ENH-014 PW3a (UI/MCP parity, 2026-11-30): category `models`",
    "manage_model": "ENH-014 PW3a (UI/MCP parity, 2026-11-30): category `models`",
    "manage_feature_extraction": "ENH-014 PW3a (UI/MCP parity, 2026-11-30): category `saes`",
    "manage_sae": "ENH-014 PW3a (UI/MCP parity, 2026-11-30): category `saes`",
    "manage_sae_training": "ENH-014 PW3a (UI/MCP parity, 2026-11-30): category `saes`",
    "manage_training_checkpoints": "ENH-014 PW3a (UI/MCP parity, 2026-11-30): category `saes`",
    "manage_neuronpedia": "ENH-014 PW3a (UI/MCP parity, 2026-11-30): category `saes`",
    "manage_labeling_job": "ENH-014 PW3a (UI/MCP parity, 2026-11-30): category `labeling`",
    "manage_nlp_analysis": "ENH-014 PW3a (UI/MCP parity, 2026-11-30): category `labeling`",
    "manage_enhanced_labeling_job": "ENH-014 PW3a (UI/MCP parity, 2026-11-30): category `labeling`",
    "delete_circuit_run": "ENH-014 PW3a (UI/MCP parity, 2026-11-30): category `circuits`",
    "delete_probe_spot_check": "ENH-014 PW3a (UI/MCP parity, 2026-11-30): category `probe_monitors`",
    "delete_behaviour": "ENH-014 PW3a (UI/MCP parity, 2026-11-30): category `probe_monitors`",
    "manage_steering_recovery": "ENH-014 PW3a (UI/MCP parity, 2026-11-30): category `steering`",
    "manage_failed_tasks": "ENH-014 PW3a (UI/MCP parity, 2026-11-30): category `jobs`",
    "release_analysis_gpu": "ENH-014 PW3a (UI/MCP parity, 2026-11-30): category `jobs`",
    "build_wsp_bundle": "ENH-014 PW3a FR-3a.18 (UI/MCP parity, 2026-11-30): category `wsp`",
    "manage_wsp_experiment": "ENH-014 PW3a FR-3a.19 (UI/MCP parity, train W-ENH014c, 2026-11-30): category `wsp`",
    # ENH-014 PW3b (UI-MCP-PARITY; the PW3 FPRD sub-wave 3b, 2026-11-30): presets, settings and curation.
    **{name: f"ENH-014 PW3b (FPRD §3.3, 2026-11-30): {what}" for name, what in (
        ("manage_extraction_template", "extraction templates, category `presets`"),
        ("manage_prompt_template", "prompt templates, category `presets`"),
        ("manage_training_template", "training templates, category `presets`"),
        ("manage_labeling_prompt_template", "labeling prompt templates, category `presets`"),
        ("list_presets", "the presets' read, category `presets`"),
        ("manage_setting", "non-secret settings, category `settings`"),
        ("manage_cluster_profile", "edit, delete and import a cluster profile, category `profiles`"),
        ("manage_dataset", "rename, filter defaults and delete a dataset, category `probe_monitors`"),
        ("manage_tokenization", "tokenize, preview, cancel and delete, category `probe_monitors`"),
        ("set_feature_star", "a feature's star, category `labeling`"),
        ("list_judge_endpoint_models", "a judge endpoint's models, category `labeling`"),
        ("refine_cluster_edge", "a cluster edge's member pairs, category `circuits`"),
    )},
    "stage_steering_setup": "Staged steering setups (operator 2026-12-05, \"Yes, auto-apply\"): stage a whole Steering-page setup, category `steering`",
    "get_staged_steering_setup": "Staged steering setups (operator 2026-12-05): read a staged setup, or the newest unapplied, category `steering`",
    "mark_staged_steering_setup_applied": "Staged steering setups (operator 2026-12-05): mark one applied (withdraw it), category `steering`",
}


def load_map() -> dict[str, Any]:
    return json.loads(MAP_PATH.read_text(encoding="utf-8"))


def digest(value: Any, renames: Mapping[str, str] | None = None) -> str:
    """SHA-256 of `value`'s canonical JSON; with `renames` ({old: new}), each `new` is read back as `old`."""
    text = json.dumps(value, sort_keys=True, default=repr)
    for old, new in (renames or {}).items():
        text = text.replace(new, old)
    return hashlib.sha256(text.encode()).hexdigest()


def registered_names_with_duplicates() -> list[str]:
    """Every tool registration of the real build, counting a second registration of one name.

    MCPServer's tool manager keeps one entry per name (a second `add_tool` warns and keeps the first), so a
    module registered twice is invisible in `list_tools()`. Count `add_tool` calls instead, on the real build.
    """
    import pytest
    from mcp.server.mcpserver.tools.tool_manager import ToolManager

    from src.mcp_server.config import MCPSettings
    from src.mcp_server.products import PRODUCTS
    from src.mcp_server.server import build_server
    from src.mcp_server.tools import all_categories

    seen: list[str] = []
    original = ToolManager.add_tool

    def counting(self, fn, name=None, *args, **kwargs):  # noqa: ANN001
        tool = original(self, fn, name, *args, **kwargs)
        seen.append(name or getattr(tool, "name", None) or fn.__name__)
        return tool

    mp = pytest.MonkeyPatch()
    try:
        mp.setattr(ToolManager, "add_tool", counting)
        for spec in PRODUCTS:
            mp.setenv(spec.url_env, f"http://{spec.name}.test")
        build_server(MCPSettings(tool_categories=",".join(sorted(all_categories())), allow_anonymous=True),
                     stdio=True)
    finally:
        mp.undo()
    return seen


def duplicate_problems(names: list[str], data: Mapping[str, Any]) -> list[str]:
    """FR-042.15 (d): no name registered twice, and no old name registered beside its new one."""
    problems = []
    dups = sorted({n for n in names if names.count(n) > 1})
    if dups:
        problems.append(f"(d) registered twice: {dups}")
    beside = sorted(o for o, n in data["tools"].items() if o in names and n in names)
    if beside:
        problems.append(f"(d) old name registered beside its new one: {beside}")
    return problems
