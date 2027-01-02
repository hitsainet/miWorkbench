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
    "start_barrier_acceptance": "ENH-019 070-B (a barrier probe's steering acceptance, GPU, waits for the operator, category `probe_monitors`, 2026-12-27)",
    "get_barrier_acceptance": "ENH-019 070-B (one steering acceptance, category `probe_monitors`, 2026-12-27)",
    "list_barrier_acceptances": "ENH-019 070-B (a barrier probe's steering acceptances, newest first, category `probe_monitors`, 2026-12-27)",
    "cancel_barrier_acceptance": "ENH-019 070-B (stop a steering acceptance, category `probe_monitors`, 2026-12-27)",
    "list_jlens_fit_parts": "ENH-016 053 layer-group fit parts (operator decision 2026-12-10, category `jlens`)",
    "merge_jlens_parts": "ENH-016 053 layer-group fit parts (operator decision 2026-12-10, category `jlens`)",
    "set_default_jlens": "ENH-016 B5 multi-lens slots (operator 2026-12-12, category `jlens`)",
    "compare_jlens_lenses": "ENH-016 Part C gap 5 lens comparison (2026-12-13, category `jlens`)",
    "get_jlens_lens_comparison": "ENH-016 Part C gap 5 lens comparison (2026-12-13, category `jlens`)",
    "rename_sent_jlens_profile": "Demo gaps 2026-12-19 G1: the UI's profile rename through miWorkbench (category `jlens`)",
    "get_jlens_intervention_prompts": "Demo gaps 2026-12-19 G2: a credited run's per-prompt results (category `jlens`)",
    "get_jlens_intervention_record": "Gap G-J 2026-12-19: one intervention record whole, by key (category `jlens`)",
    "delete_jlens_intervention_prompts": "Demo gaps 2026-12-19 G3: deleting a run's kept prompts (category `jlens`)",
    "miserver_rename_jlens_profile": "Demo gaps 2026-12-19 G1: miServer contract v1.52 relay (category `miserver_jlens`)",
    "set_sent_jlens_profile_scope": "J-Lens write scope 2026-12-19: the UI's scope control through miWorkbench (category `jlens`; miServer v1.51)",
    "send_jlens_handoff_to_miserver": "acceptance 2026-12-18 G1/G2: a stored handoff imported into miServer by id (category `jlens`)",
    "publish_jlens_handoff_to_hub": "Hub profiles 2026-12-18 (operator approval): a handoff's profiles and watchlists published beside the lens (category `jlens`)",
    "list_jlens_hub_documents_publications": "Hub profiles 2026-12-18 (operator approval): the recorded Hub publications of a handoff (category `jlens`)",
    "miserver_list_jlens_hub_documents": "Hub profiles 2026-12-18 (operator approval): miServer contract v1.50 relay (category `miserver_jlens`)",
    "miserver_set_jlens_profile_scope": "J-Lens write scope 2026-12-19 (operator decision, miForge 026): miServer contract v1.51 relay (category `miserver_jlens`)",
    "miserver_import_jlens_hub_document": "Hub profiles 2026-12-18 (operator approval): miServer contract v1.50 relay (category `miserver_jlens`)",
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
    "start_jlens_pass_at_k": "ENH-016 B3 (pass@k over the vendored six sets for the lens and the logit lens, waits for the operator, category `jlens`, 2026-12-12)",
    "run_jlens_consumer_checks": "ENH-016 053 FR-8 (CROSS_IMPLEMENTATION and ROUND_TRIP against miServer's mounted lens, waits for the operator, category `jlens`, 2026-12-12)",
    "list_jlens_fit_measurements": "ENH-016 053 FR-1 (measured J-lens fits beside the plan's quote, category `jlens`, 2026-12-12)",
    "preflight_gpu_start": "GPU-start preflight 2026-12-21 (a gated GPU start's preconditions read before its approval is filed, POST /gpu-starts/preflight)",
    "get_l1_advice": "ENH-018 057 FR-057.1 (the sparsity-weight advice table, category `read`, 2026-12-18)",
    "list_math_fixes": "ENH-018 057 FR-057.39 (the math fixes and how many stored artifacts each left computed before it, category `read`, 2026-12-18)",
    "list_math_rerun_items": "ENH-018 057 FR-057.39 (the re-run list: artifacts computed before a fix, with the tool that re-runs each, category `read`, 2026-12-18)",
    "get_math_fix_stamps": "ENH-018 057 FR-057.39 (the fix stamps one stored artifact carries, category `read`, 2026-12-18)",
    "miserver_get_serving_math": "ENH-018 057-D FR-057.47 (miServer 049's served math, category `miserver_runtime`, "
                                 "2026-12-18)",
    "miserver_list_rerun_items": "ENH-018 057-D FR-057.47 (miServer 049's re-run list, category `miserver_runtime`, "
                                 "2026-12-18)",
    "get_jlens_fit_groups": "ENH-016 053 D-053-A (an automatic grouped fit's parent and each group's progress, category `jlens`, 2026-12-14)",
    "get_jlens_pass_at_k": "ENH-016 B3 (a lens's pass@k table and recorded acceptance gate, category `jlens`, 2026-12-12)",
    "dataworks_plan_minimal_pairs": "ENH-016 052 (miDataworks 026 J-Lens relay, category `dataworks`, 2026-12-12)",
    "dataworks_start_minimal_pairs": "ENH-016 052 (miDataworks 026 J-Lens relay, category `dataworks`, 2026-12-12)",
    "dataworks_get_minimal_pair_chain": "ENH-016 052 (miDataworks 026 J-Lens relay, category `dataworks`, 2026-12-12)",
    "dataworks_list_calibration_sets": "ENH-016 052 (miDataworks 026 J-Lens relay, category `dataworks`, 2026-12-12)",
    "dataworks_get_calibration_set": "ENH-016 052 (miDataworks 026 J-Lens relay, category `dataworks`, 2026-12-12)",
    "dataworks_compute_calibration": "ENH-016 052 (miDataworks 026 J-Lens relay, category `dataworks`, 2026-12-12)",
    "dataworks_run_leakage_check": "ENH-016 052 (miDataworks 026 J-Lens relay, category `dataworks`, 2026-12-12)",
    "dataworks_get_leakage_report": "ENH-016 052 (miDataworks 026 J-Lens relay, category `dataworks`, 2026-12-12)",
    "dataworks_get_leakage_pairs": "ENH-016 052 (miDataworks 026 J-Lens relay, category `dataworks`, 2026-12-12)",
    "dataworks_create_review_queue": "ENH-016 052 (miDataworks 026 J-Lens relay, category `dataworks`, 2026-12-12)",
    "dataworks_get_review_decisions": "ENH-016 052 (miDataworks 026 J-Lens relay, category `dataworks`, 2026-12-12)",
    "dataworks_aggregate_judges": "ENH-016 052 (miDataworks 026 J-Lens relay, category `dataworks`, 2026-12-12)",
    "dataworks_check_judge_independence": "ENH-016 052 (miDataworks 026 J-Lens relay, category `dataworks`, 2026-12-12)",
    "dataworks_plan_fit_corpus": "ENH-016 052 (miDataworks 026 J-Lens relay, category `dataworks`, 2026-12-12)",
    "dataworks_build_fit_corpus": "ENH-016 052 (miDataworks 026 J-Lens relay, category `dataworks`, 2026-12-12)",
    "dataworks_run_jlens_overlap": "ENH-016 052 (miDataworks 026 J-Lens relay, category `dataworks`, 2026-12-12)",
    "dataworks_get_jlens_overlap": "ENH-016 052 (miDataworks 026 J-Lens relay, category `dataworks`, 2026-12-12)",
    "dataworks_list_jlens_sets": "ENH-016 052 (miDataworks 026 J-Lens relay, category `dataworks`, 2026-12-12)",
    "dataworks_get_jlens_set": "ENH-016 052 (miDataworks 026 J-Lens relay, category `dataworks`, 2026-12-12)",
    "dataworks_get_jlens_token_check": "ENH-016 052 4.4 (miDataworks 026 phases 3-5 relay, answers revision 15, category `dataworks`, 2026-12-13)",
    "dataworks_build_watchlist_calibration_set": "ENH-016 052 4.4 (miDataworks 026 phases 3-5 relay, answers revision 15, category `dataworks`, 2026-12-13)",
    "dataworks_build_control_vocabulary": "ENH-016 052 4.4 (miDataworks 026 phases 3-5 relay, answers revision 15, category `dataworks`, 2026-12-13)",
    "dataworks_import_annotation_features": "ENH-016 052 4.4 (miDataworks 026 phases 3-5 relay, answers revision 15, category `dataworks`, 2026-12-13)",
    "dataworks_start_annotation_judging": "ENH-016 052 4.4 (miDataworks 026 phases 3-5 relay, answers revision 15, category `dataworks`, 2026-12-13)",
    "dataworks_create_annotation_queues": "ENH-016 052 4.4 (miDataworks 026 phases 3-5 relay, answers revision 15, category `dataworks`, 2026-12-13)",
    "dataworks_build_annotation_labels": "ENH-016 052 4.4 (miDataworks 026 phases 3-5 relay, answers revision 15, category `dataworks`, 2026-12-13)",
    "run_jlens_overlap_check": "ENH-016 052 (evaluation rows that appear in a lens's fitting corpus, category `jlens`, 2026-12-12)",
    "list_jlens_overlap_checks": "ENH-016 052 (a lens's stored overlap checks, category `jlens`, 2026-12-12)",
    "list_midataworks_jlens_sets": "ENH-016 052 (miDataworks J-Lens sets, relayed, category `jlens`, 2026-12-12)",
    "get_midataworks_jlens_set": "ENH-016 052 (one miDataworks J-Lens set, relayed, category `jlens`, 2026-12-12)",
    "export_jlens_handoff": "ENH-016 051-B (a lens's miworkbench.jlens-handoff/v1 document for miServer, waits for the operator, category `jlens`, 2026-12-12)",
    "list_jlens_handoffs": "ENH-016 051-B (a lens's stored handoffs and export readiness, category `jlens`, 2026-12-12)",
    "get_jlens_handoff": "ENH-016 051-B (one stored handoff document, category `jlens`, 2026-12-12)",
    "list_jlens_watchlists": "054 (ENH-016 watchlists, swap demos, calibration, judge import, category `jlens`, 2026-12-12)",
    "get_jlens_watchlist": "054 (ENH-016 watchlists, swap demos, calibration, judge import, category `jlens`, 2026-12-12)",
    "new_jlens_watchlist_version": "054 (ENH-016 watchlists, swap demos, calibration, judge import, category `jlens`, 2026-12-12)",
    "calibrate_jlens_watchlist": "054 (ENH-016 watchlists, swap demos, calibration, judge import, category `jlens`, 2026-12-12)",
    "save_jlens_swap_demo": "054 (ENH-016 watchlists, swap demos, calibration, judge import, category `jlens`, 2026-12-12)",
    "list_jlens_swap_demos": "054 (ENH-016 watchlists, swap demos, calibration, judge import, category `jlens`, 2026-12-12)",
    "run_jlens_swap_demo": "054 (ENH-016 watchlists, swap demos, calibration, judge import, category `jlens`, 2026-12-12)",
    "import_jlens_annotation_labels": "054 (ENH-016 watchlists, swap demos, calibration, judge import, category `jlens`, 2026-12-12)",
    "remove_jlens_annotation_verdicts": "debt B item 1 (removal of imported judge verdicts, category `jlens`, 2026-12-15)",
    "record_jlens_identity": "gap G-M (an acquired lens's weights identity, category `jlens`, 2026-12-19)",
    "jlens_price_check": "ENH-016 055 (a decomposition's or template-lens build's price against its runtime budget, starts nothing, category `jlens`, 2026-12-12)",
    "measure_jlens_corpus_band": "ENH-016 055 (a target model's fit-corpus character band, CPU, tokenizers only, category `jlens`, 2026-12-12)",
    "list_jlens_corpus_bands": "ENH-016 055 (stored character bands, filtered by target model; miDataworks reads the same route, category `jlens`, 2026-12-12)",
    "run_jlens_steering_comparison": "ENH-016 055 (J-lens against SAE steering on one model, GPU, waits for the operator, category `jlens`, 2026-12-12)",
    "get_jlens_steering_comparison": "ENH-016 055 (one steering comparison, category `jlens`, 2026-12-12)",
    "list_jlens_steering_comparisons": "ENH-016 055 (steering comparisons, newest first, category `jlens`, 2026-12-12)",
    "propose_jlens_steering_concepts": "ENH-016 055 (concepts proposed from decoder-surface Jacobian annotations, category `jlens`, 2026-12-12)",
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
    "miserver_apply_adapter": "miServer contract v1.54 (migration 050, the operator's LoRA adapter apply; approval), category `miserver_models`, 2026-12-23",
    "miserver_remove_adapter": "miServer contract v1.54 (migration 050, the operator's LoRA adapter remove; approval), category `miserver_models`, 2026-12-23",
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
    "build_jlens_wsp_bundle": "ENH-016 056 (a J-Lens WSP bundle for miForge, GPU, waits for the operator, category `wsp`, 2026-12-20)",
    "capture_jlens_wsp_heldout": "ENH-016 056 (a J-Lens WSP bundle's held-out capture, GPU, waits for the operator, category `wsp`, 2026-12-20)",
    "fit_jlens_wsp_baseline": "ENH-016 056 (a jlens_layers bundle's refit baseline, 053's fit, GPU, waits for the operator, category `wsp`, 2026-12-20)",
    "list_jlens_wsp_bundles": "ENH-016 056 (a lens's J-Lens WSP bundles, newest first, category `wsp`, 2026-12-20)",
    "import_jlens_wsp_candidate": "ENH-016 056 (a miForge J-Lens repair as a new lens, GPU, waits for the operator, category `wsp`, 2026-12-20)",
    "list_probe_architectures": "ENH-019 069 probe architectures (2026-12-22 provisional, category `probe_monitors`)",
    "miserver_upload_probe_weights": "ENH-019 069 weights upload relay (miServer 055 FR-055.24)",
    "miserver_arm_barrier_steering": "ENH-019 070-C barrier-steering arm relay (miServer 056 FR-056.4; waits in miServer, `barrier_steer_arm`), category `miserver_probes`",
    "miserver_disarm_barrier_steering": "ENH-019 070-C barrier-steering disarm relay (miServer 056 FR-056.28; waits in miServer, `barrier_steer_disarm`), category `miserver_probes`",
    "miserver_barrier_steering_status": "ENH-019 070-C barrier-steering status relay (miServer 056 FR-056.43), category `miserver_probes`",
    "miserver_barrier_steering_captures": "ENH-019 070-C steered-text captures relay (miServer 056 FR-056.59, D38; returns user text), category `miserver_probes`",
    "miserver_preview_barrier_steering": "ENH-019 070 debt TD-056-1: the arm gates' verdict before filing (miServer 056 FR-056.7, `GET /api/probes/{probe_id}/steer/preview`; confirm_token withheld, D35), category `miserver_probes`",
    "miserver_agent_endpoints_status": "ENH-020 057 task 9.3 (miServer FR-057.30's status of its coding-agent endpoints, contract v1.60, category `miserver_runtime`, 2027-01-02)",
}

#: Tools the cut recorded whose documented call LATER gained arguments, each with the change that did it. The cut's
#: guarantee is that the RENAME changed no payload; a later, intended API change is not the rename, and it is recorded
#: here rather than rewriting the cut's map. `test_mcp_cut` skips these in the payload comparison and requires each one
#: to really differ from the map (a stale entry is red), so nothing else can hide behind the list.
PAYLOAD_CHANGED_AFTER_THE_CUT: dict[str, str] = {
    "list_probe_monitors": "ENH-019 071 10.0 (architecture, variant, rule, layer and min_rung filters; operator request 2026-12-29)",
    "list_probe_training_runs": "ENH-019 071 10.0 (architecture filter; operator request 2026-12-29)",
    "get_behaviour": "ENH-019 071 10.0 (architecture filter on a behaviour's probes; operator request 2026-12-29)",
    "millm_list_probes": "ENH-019 071 10.0 (relays miServer's architecture, hf_id and layer filters; miServer c1fa9da7)",
    "millm_probe_events": "ENH-019 071 10.0 (relays miServer's architecture filter on probe events; miServer c1fa9da7)",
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
