"""Every tool's title and honest annotations, in ONE table (045 FR-1 – FR-4; PADR IDL-64).

A tool with no row stops `build_server`: `apply_tool_classes` raises, so a new tool (or a new category, such as 044's
`wsp`) cannot ship unannotated. `tests/unit/test_tool_classes.py` reads the LIVE registry and checks every row against
the wire and against FR-3's honesty rules; the generated contract's ⚠️ comes from here, never from docstring words.

Kinds are CHAIN_PLAN A13's:
  * read: changes nothing. It starts no job, GPU work or model call, files no approval, spends no paid call and
    writes no row, file or artifact. A read that issues a POST names why in `why` (rule 4).
  * destructive: deletes, purges, clears or cancels; changes served weights in place; or changes a setting that
    enables later deletion. A `delete`, `purge`, `clear` or `cancel` word in the name, or a recorded DELETE call,
    makes a tool destructive (rules 2 and 3).
  * write: everything else.
Proxied tools carry their source app's hints (A13): `dataworks_*` rows are checked against miDataworks' published
table (FR-17), `miserver_*` rows follow these rules.

`result` is the tool's output envelope (FR-4). Every row is `object` today: a tool's list-ness belongs to the backend
route it relays (292 of the 342 tools when the table was seeded, 2026-11-16, answer whatever the route answers, a dict or a list), so the only envelope true of
every answer is the object envelope, which admits a list wrapped as `{"result": [...]}` (OVN-mcp-workbench-4).

Leaf module: no import from the mcp_server package, none from `src.*` (the MCP pod has no database; memory
`mcp-server-is-a-separate-deployment`).
"""
from __future__ import annotations

import functools
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Optional

from mcp.types import ToolAnnotations

Kind = Literal["read", "write", "destructive"]
Result = Literal["list", "object", "none"]
Approval = Optional[Literal["call_again_with", "server_runs"]]
# ENH-014 PW3 OQ-2 (2026-11-30): `miforge` added; the vendored result language's `app_id` already names it
# (`vendored/mistudio-result-language-v1.json`), and `manage_wsp_experiment` `start` relays miForge's pending.  # p9: keep, the suite contract's file name (miAssist owns it)
DecideIn = Optional[Literal["miworkbench", "miserver", "midataworks", "miforge"]]


@dataclass(frozen=True)
class ToolClass:
    title: str
    kind: Kind
    result: Result = "object"
    approval: Approval = None
    decide_in: DecideIn = None
    why: str = ""


def _r(title: str, **kw: Any) -> ToolClass:
    return ToolClass(title, "read", **kw)


def _w(title: str, **kw: Any) -> ToolClass:
    return ToolClass(title, "write", **kw)


def _d(title: str, **kw: Any) -> ToolClass:
    return ToolClass(title, "destructive", **kw)


#: One row per tool name, by category then name. Seeded from the live registry on 2026-11-16 (FTASKS 2.1, I45-D1)
#: and checked against FTID Appendix A; every difference is recorded in the 045 controls record.
TOOL_CLASSES: dict[str, ToolClass] = {
    # ── circuits ──
    'build_circuit_from_discovery': _w('Build circuit from discovery'),
    'calibrate_circuit_strength': _w('Calibrate circuit strength'),
    'cancel_attribution_pass': _d('Cancel attribution pass'),
    'cancel_circuit_calibration': _d('Cancel circuit calibration'),
    'cancel_circuit_capture': _d('Cancel circuit capture'),
    'cancel_circuit_discovery': _d('Cancel circuit discovery'),
    'cancel_circuit_faithfulness': _d('Cancel circuit faithfulness'),
    'cancel_edge_validation': _d('Cancel edge validation'),
    'cancel_steering_samples': _d('Cancel steering samples'),
    'confirm_circuit_capture': _w('Confirm circuit capture'),
    'create_circuit': _w('Create circuit'),
    'delete_circuit': _d('Delete circuit'),
    'export_circuit_definition': _r('Export circuit definition'),
    'export_circuit_slices': _r(
        'Export circuit slices',
        why='a pure POST: renders per-layer slices of a stored circuit, writes nothing (endpoints/circuits.py export-slices)',
    ),
    'get_circuit': _r('Get circuit'),
    'get_discovery_results': _r('Get discovery results'),
    'get_steering_samples': _r('Get steering samples'),
    'get_validation_manifest': _r('Get validation manifest'),
    'import_circuit_definition': _w('Import circuit definition'),
    'list_circuit_captures': _r('List circuit captures'),
    'list_circuits': _r('List circuits'),
    'list_validation_manifests': _r('List validation manifests'),
    'promote_circuit': _w('Promote circuit'),
    'record_steering_samples': _w('Record steering samples'),
    'reproduce_calibration': _w('Reproduce calibration'),
    'reproduce_validation': _w('Reproduce validation'),
    'run_attribution_pass': _w('Run attribution pass'),
    'run_circuit_discovery': _w('Run circuit discovery'),
    'run_circuit_faithfulness': _w('Run circuit faithfulness'),
    'start_circuit_capture': _w('Start circuit capture'),
    'update_circuit': _w('Update circuit'),
    'validate_circuit_edges': _w('Validate circuit edges'),
    # ── dataworks ──
    'dataworks_build_version_files': _w('miDataworks: build version files'),
    'dataworks_cancel_job': _d('miDataworks: cancel job'),
    'dataworks_delete_version': _d('miDataworks: delete version', approval='server_runs', decide_in='midataworks'),
    'dataworks_get_approval_status': _r('miDataworks: get approval status'),
    'dataworks_get_detector_send': _r('miDataworks: get detector send'),
    'dataworks_get_detector_set': _r('miDataworks: get detector set'),
    'dataworks_get_probe_results': _r('miDataworks: get probe results'),
    'dataworks_get_version': _r('miDataworks: get version'),
    'dataworks_get_version_manifest': _r(
        'miDataworks: get version manifest',
        why='FR-17, R2A-6: the relay makes one GET /api/v1/versions/{version_id}/handoff-manifest; its source also POSTs '
            '/publish-builds and GETs /publish-builds/{build_id} when no files exist, so the sets differ and the relay '
            'is read-only by its own call',
    ),
    'dataworks_job_status': _r('miDataworks: job status'),
    # 052 FR-052.13: the J-Lens relays (`dataworks_jlens.py`). None is gated in miDataworks' contract.
    'dataworks_aggregate_judges': _w('miDataworks: aggregate judges'),
    'dataworks_build_fit_corpus': _w('miDataworks: build J-Lens fit corpus'),
    'dataworks_check_judge_independence': _r(
        'miDataworks: check judge independence',
        why='a pure POST: compares recorded identities, stores nothing',
    ),
    'dataworks_compute_calibration': _w('miDataworks: compute calibration'),
    'dataworks_create_review_queue': _w('miDataworks: create review queue'),
    'dataworks_get_calibration_set': _r('miDataworks: get calibration set'),
    'dataworks_get_jlens_overlap': _r('miDataworks: get J-Lens overlap'),
    'dataworks_get_jlens_set': _r('miDataworks: get J-Lens set'),
    'dataworks_get_leakage_pairs': _r('miDataworks: get leakage pairs'),
    'dataworks_get_leakage_report': _r('miDataworks: get leakage report'),
    'dataworks_get_minimal_pair_chain': _r('miDataworks: get minimal pair chain'),
    'dataworks_get_review_decisions': _r('miDataworks: get review decisions'),
    'dataworks_list_calibration_sets': _r('miDataworks: list calibration sets'),
    'dataworks_list_jlens_sets': _r('miDataworks: list J-Lens sets'),
    'dataworks_plan_fit_corpus': _r(
        'miDataworks: plan J-Lens fit corpus',
        why='a pure POST: a dry run that writes nothing',
    ),
    'dataworks_plan_minimal_pairs': _r(
        'miDataworks: plan minimal pairs',
        why='a pure POST: a dry run that writes nothing',
    ),
    'dataworks_run_jlens_overlap': _w('miDataworks: run J-Lens overlap check'),
    'dataworks_run_leakage_check': _w('miDataworks: run leakage check'),
    'dataworks_start_minimal_pairs': _w('miDataworks: start minimal pairs'),
    # debt2 item 1: miDataworks answers revision 15 (026 phases 3-5). Kinds follow miDataworks' own table.
    'dataworks_get_jlens_token_check': _r('miDataworks: get J-Lens token check'),
    'dataworks_build_watchlist_calibration_set': _w('miDataworks: build watchlist calibration set'),
    'dataworks_build_control_vocabulary': _w('miDataworks: build control vocabulary'),
    'dataworks_import_annotation_features': _w('miDataworks: import annotation features'),
    'dataworks_start_annotation_judging': _w('miDataworks: start annotation judging'),
    'dataworks_create_annotation_queues': _w('miDataworks: create annotation queues'),
    'dataworks_build_annotation_labels': _w('miDataworks: build annotation labels'),
    'dataworks_list_datasets': _r('miDataworks: list datasets'),
    'dataworks_list_detector_sends': _r(
        'miDataworks: list detector sends',
        why='FR-17: the relay GETs /api/v1/detector-sets/{set_id}/sends, its source GETs /api/v1/detector-sends; '
            'classified by its own GET',
    ),
    'dataworks_list_detector_sets': _r('miDataworks: list detector sets'),
    'dataworks_publish_version': _w('miDataworks: publish version', approval='server_runs', decide_in='midataworks'),
    'dataworks_refresh_probe_results': _w('miDataworks: refresh probe results'),
    'dataworks_reread_behaviour_definition': _w('miDataworks: reread behaviour definition'),
    # 046-3: NOT gated. miDataworks' contract answers the resume route `202 SendResumed` only, with no
    # `x-approval-action` (the send was approved when it started); the row claimed an approval that never comes.
    'dataworks_resume_detector_send': _w('miDataworks: resume detector send'),
    'dataworks_send_detector_set': _w(
        'miDataworks: send detector set',
        approval='server_runs',
        decide_in='midataworks',
        why='FR-17: the relay POSTs /api/v1/detector-sets/{set_id}/send; its source also GETs '
            '/publish-builds/{build_id}; a write either way',
    ),
    'dataworks_start_label_run': _w('miDataworks: start label run', approval='server_runs', decide_in='midataworks'),
    # ── experiments ──
    'delete_experiment': _d('Delete experiment', approval='call_again_with', decide_in='miworkbench'),  # from `admin` (ENH-014 D11)
    'get_experiment': _r('Get experiment'),
    'list_experiments': _r('List experiments'),
    'save_experiment': _w('Save experiment'),
    # ── groups ──
    'cancel_feature_grouping': _d('Cancel feature grouping'),
    'compute_feature_groups': _w('Compute feature groups'),
    'find_features_by_token': _r('Find features by token'),
    'find_related_features': _r('Find related features'),
    'get_feature_group_members': _r('Get feature group members'),
    'get_feature_groups': _r('Get feature groups'),
    'get_grouping_status': _r('Get grouping status'),
    # ── jlens ──
    'acquire_jlens_artifact': _w('Acquire J-lens artifact'),
    'compare_jlens_lenses': _w('Compare J-lens lenses'),
    'get_jlens_lens_comparison': _r('Get J-lens lens comparison'),
    'annotate_jlens_feature': _w('Annotate J-lens feature'),
    'build_jlens_template_lens': _w('Build J-lens template lens'),
    'cancel_jlens_task': _d('Cancel J-lens task'),
    'compute_jlens_band_report': _w('Compute J-lens band report'),
    'create_jlens_watchlist': _w('Create J-lens watchlist'),
    'calibrate_jlens_watchlist': _w('Calibrate J-lens watchlist'),
    'get_jlens_watchlist': _r('Get J-lens watchlist'),
    'import_jlens_annotation_labels': _w('Import J-lens annotation labels'),
    'remove_jlens_annotation_verdicts': _d('Remove J-lens annotation verdicts'),
    'list_jlens_swap_demos': _r('List J-lens swap demos'),
    'list_jlens_watchlists': _r('List J-lens watchlists'),
    'new_jlens_watchlist_version': _w('New J-lens watchlist version'),
    'run_jlens_swap_demo': _w('Run J-lens swap demo'),
    'save_jlens_swap_demo': _w('Save J-lens swap demo'),
    'fit_jlens_artifact': _w('Fit J-lens artifact'),
    'get_jlens_artifact_document': _r('Get J-lens artifact document'),
    'get_jlens_band_report': _r('Get J-lens band report'),
    'get_jlens_decomposition': _r('Get J-lens decomposition'),
    'get_jlens_gate': _r('Get J-lens gate'),
    'get_jlens_interventions': _r('Get J-lens interventions'),
    'get_jlens_intervention_record': _r('Get J-lens intervention record'),
    'get_jlens_intervention_prompts': _r('Get J-lens intervention prompts'),
    'delete_jlens_intervention_prompts': _d('Delete J-lens intervention prompts'),
    'get_jlens_probe': _r('Get J-lens probe'),
    'get_jlens_readout': _r('Get J-lens readout'),
    'get_jlens_replication_report': _r('Get J-lens replication report'),
    'get_jlens_pass_at_k': _r('Get J-lens pass@k report'),
    'get_jlens_steering_comparison': _r('Get J-lens steering comparison'),
    'list_jlens_steering_comparisons': _r('List J-lens steering comparisons'),
    'list_jlens_corpus_bands': _r('List J-lens corpus bands'),
    'propose_jlens_steering_concepts': _r('Propose J-lens steering concepts'),
    'jlens_price_check': _r(
        'J-lens price check',
        why='a pure POST (the priced request travels in the body): prices it against its budget, starts and stores nothing',
    ),
    'get_jlens_template_lens': _r('Get J-lens template lens'),
    'jlens_attention_readout': _w('J-lens attention readout'),
    'jlens_cost_estimate': _r('J-lens cost estimate'),
    'jlens_decompose': _w('J-lens decompose'),
    'jlens_probe': _w('J-lens probe'),
    'jlens_readout': _w('J-lens readout'),
    'jlens_token_check': _r(
        'J-lens token check',
        why="a pure POST: resolves strings against the model's tokenizer, stores nothing",
    ),
    'list_jlens_artifacts': _r('List J-lens artifacts'),
    'list_jlens_disagreements': _r('List J-lens disagreements'),
    'list_jlens_overrides': _r('List J-lens overrides'),
    'list_jlens_publications': _r('List J-lens publications'),
    'list_jlens_handoffs': _r('List J-lens handoffs'),
    'list_jlens_hub_documents_publications': _r('List J-lens handoff Hub publications'),
    'get_jlens_handoff': _r('Get J-lens handoff'),
    'list_jlens_fit_parts': _r('List J-lens fit parts'),
    'list_jlens_fit_measurements': _r('List J-lens fit measurements'),
    'get_jlens_fit_groups': _r('Read a grouped J-lens fit'),
    'list_jlens_replication_reports': _r('List J-lens replication reports'),
    'list_jlens_overlap_checks': _r('List J-lens overlap checks'),
    'list_midataworks_jlens_sets': _r('List miDataworks J-Lens sets'),
    'get_midataworks_jlens_set': _r('Get miDataworks J-Lens set'),
    'preview_jlens_repo': _r(
        'Preview J-lens repo',
        why="a pure POST (a token travels in the body, not the query): lists a Hub repository's lens files, stores nothing",
    ),
    'publish_jlens_artifact': _w('Publish J-lens artifact'),
    'record_jlens_gate': _w('Record J-lens gate', approval='call_again_with', decide_in='miworkbench'),
    'record_jlens_identity': _w('Record J-lens weights identity', approval='call_again_with', decide_in='miworkbench'),
    'request_jlens_override': _w('Request J-lens override', approval='call_again_with', decide_in='miworkbench'),
    'restore_jlens_artifact': _w('Restore J-lens artifact'),
    'set_default_jlens': _w('Set default J-lens'),
    'merge_jlens_parts': _w('Merge J-lens fit parts'),
    'revalidate_jlens_artifact': _w('Revalidate J-lens artifact'),
    'revoke_jlens_override': _w('Revoke J-lens override', approval='call_again_with', decide_in='miworkbench'),
    'run_jlens_intervention': _w('Run J-lens intervention'),
    'run_jlens_overlap_check': _w('Run J-lens overlap check', why='052: stores the report beside the lens'),
    'start_jlens_annotation_sweep': _w('Start J-lens annotation sweep'),
    'start_jlens_replication_run': _w('Start J-lens replication run'),
    'start_jlens_pass_at_k': _w('Start J-lens pass@k evaluation'),
    'export_jlens_handoff': _w('Export J-lens handoff'),
    'send_jlens_handoff_to_miserver': _w('Send J-lens handoff to miServer'),
    'set_sent_jlens_profile_scope': _w('Set scope of a J-lens profile sent to miServer'),
    'rename_sent_jlens_profile': _w('Rename a J-lens profile sent to miServer'),
    'publish_jlens_handoff_to_hub': _w('Publish J-lens handoff documents to Hub'),
    'run_jlens_consumer_checks': _w('Run J-lens consumer checks against miServer'),
    'run_jlens_steering_comparison': _w('Run J-lens steering comparison'),
    'measure_jlens_corpus_band': _w('Measure J-lens corpus band'),
    'validate_jlens_artifact': _w('Validate J-lens artifact'),
    'validate_jlens_document': _r(
        'Validate J-lens document',
        why='a pure POST: validates a document by its kind, stores NOTHING',
    ),
    # ── jobs ──
    'get_gpu_status': _r('Get GPU status'),
    'get_task_status': _r('Get task status'),
    'gpu_preflight': _r('GPU preflight'),
    'preflight_gpu_start': _r('Preflight a GPU start',
                              why='a pure POST: reads a GPU start\'s preconditions; files and starts nothing'),
    'list_active_jobs': _r('List active jobs'),
    'list_gpus': _r('List GPUs'),
    # ── labeling ──
    'cancel_labeling_resume_sweep': _d('Cancel labeling resume sweep'),
    'compare_labeling_trials': _r('Compare labeling trials'),
    'get_enhanced_label': _r('Get enhanced label'),
    'get_labeling_coverage': _r('Get labeling coverage'),
    'get_labeling_resume_sweep': _r('Get labeling resume sweep'),
    'get_labeling_trial': _r('Get labeling trial'),
    'list_labeling_templates': _r('List labeling templates'),
    'list_labeling_trials': _r('List labeling trials'),
    'resume_labeling': _w('Resume labeling'),
    'run_enhanced_labeling': _w('Run enhanced labeling'),
    'run_labeling_trial': _w('Run labeling trial'),
    'start_labeling_resume_sweep': _w('Start labeling resume sweep'),
    'update_feature_label': _w('Update feature label'),
    # ── miserver_circuits ──
    'miserver_activate_circuit': _w('miServer: activate circuit'),
    'miserver_circuit_claims': _r('miServer: circuit claims'),
    'miserver_circuit_sensing_clear': _d('miServer: circuit sensing clear'),
    'miserver_circuit_sensing_disable': _w('miServer: circuit sensing disable'),
    'miserver_circuit_sensing_enable': _w('miServer: circuit sensing enable'),
    'miserver_circuit_sensing_event': _r('miServer: circuit sensing event'),
    'miserver_circuit_sensing_events': _r('miServer: circuit sensing events'),
    'miserver_circuit_sensing_status': _r('miServer: circuit sensing status'),
    'miserver_circuit_status': _r('miServer: circuit status'),
    'miserver_deactivate_circuit': _w('miServer: deactivate circuit'),
    'miserver_delete_circuit': _d('miServer: delete circuit'),
    'miserver_export_circuit': _r('miServer: export circuit'),
    'miserver_import_circuit': _w('miServer: import circuit'),
    'miserver_list_circuits': _r('miServer: list circuits'),
    'miserver_release_circuit_claims': _w('miServer: release circuit claims'),
    'miserver_set_circuit_intensity': _w('miServer: set circuit intensity'),
    # ── miserver_clusters ──
    'miserver_activate_cluster': _w('miServer: activate cluster'),
    'miserver_cluster_hub_definitions': _r('miServer: cluster hub definitions'),
    'miserver_deactivate_cluster': _w('miServer: deactivate cluster'),
    'miserver_delete_cluster': _d('miServer: delete cluster'),
    'miserver_export_cluster': _r('miServer: export cluster'),
    'miserver_hub_search': _r('miServer: hub search'),
    'miserver_import_cluster': _w('miServer: import cluster'),
    'miserver_list_clusters': _r('miServer: list clusters'),
    # ── miserver_jlens (ENH-016 051, miServer contract v1.37) ──
    'miserver_delete_jlens_lens': _d('miServer: delete J-lens lens'),
    'miserver_get_jlens_lens': _r('miServer: get J-lens lens'),
    'miserver_import_jlens_lens': _w('miServer: import J-lens lens'),
    'miserver_jlens_readout': _r('miServer: J-lens readout', why='pure POST: a readout of the mounted lens; stores and changes nothing'),
    'miserver_list_jlens_lenses': _r('miServer: list J-lens lenses'),
    'miserver_mount_jlens_lens': _w('miServer: mount J-lens lens', approval='server_runs', decide_in='miserver'),
    'miserver_request_jlens_ungated_override': _w('miServer: request J-lens ungated override', approval='server_runs',
                                                  decide_in='miserver'),
    'miserver_revoke_jlens_ungated_override': _d('miServer: revoke J-lens ungated override', approval='server_runs',
                                                 decide_in='miserver'),
    'miserver_unmount_jlens_lens': _w('miServer: unmount J-lens lens'),
    # ── miserver_jlens watchlists (047-2, contract v1.38) and intervention profiles (048-2, v1.39) ──
    'miserver_import_watchlist': _w('miServer: import J-lens watchlist'),
    'miserver_list_watchlists': _r('miServer: list J-lens watchlists'),
    'miserver_get_watchlist': _r('miServer: get J-lens watchlist'),
    'miserver_arm_watchlist': _w('miServer: arm J-lens watchlist', approval='server_runs', decide_in='miserver'),
    'miserver_disarm_watchlist': _w('miServer: disarm J-lens watchlist'),
    'miserver_delete_watchlist': _d('miServer: delete J-lens watchlist'),
    'miserver_watchlist_events': _r('miServer: J-lens watch events'),
    'miserver_get_watchlist_event': _r('miServer: get J-lens watch event'),
    'miserver_clear_watchlist_events': _d('miServer: clear J-lens watch events'),
    'miserver_import_jlens_profile': _w('miServer: import J-lens intervention profile'),
    'miserver_list_jlens_hub_documents': _r('miServer: list J-lens Hub documents'),
    'miserver_import_jlens_hub_document': _w('miServer: import J-lens Hub document'),
    'miserver_list_jlens_profiles': _r('miServer: list J-lens intervention profiles'),
    'miserver_get_jlens_profile': _r('miServer: get J-lens intervention profile'),
    'miserver_set_jlens_profile_scope': _w('miServer: set J-lens intervention profile scope'),
    'miserver_rename_jlens_profile': _w('miServer: rename J-lens intervention profile'),
    'miserver_activate_jlens_profile': _w('miServer: activate J-lens intervention profile', approval='server_runs',
                                          decide_in='miserver'),
    'miserver_deactivate_jlens_profile': _w('miServer: deactivate J-lens intervention profile'),
    'miserver_delete_jlens_profile': _d('miServer: delete J-lens intervention profile'),
    # ── miserver_inference ──
    'miserver_batch_lease': _w('miServer: batch lease'),
    'miserver_batch_results': _r('miServer: batch results'),
    'miserver_batch_status': _r('miServer: batch status'),
    'miserver_cancel_batch': _d('miServer: cancel batch'),
    'miserver_embeddings': _w('miServer: embeddings'),
    'miserver_generate': _w('miServer: generate'),
    'miserver_score_chat': _w('miServer: score chat'),
    'miserver_score_completion': _w('miServer: score completion'),
    'miserver_submit_batch': _w('miServer: submit batch'),
    'miserver_upload_batch_file': _w('miServer: upload batch file'),
    # ENH-014 PW1 (train PW1r, miServer contract v1.35): an output file's delete waits for miServer's operator.
    'miserver_delete_batch_file': _d('miServer: delete batch file', approval='server_runs', decide_in='miserver'),
    # ── miserver_models ──
    'miserver_acquire_lease': _w('miServer: acquire lease'),
    'miserver_cancel_download': _d('miServer: cancel download'),
    'miserver_delete_model': _d('miServer: delete model', approval='server_runs', decide_in='miserver'),
    'miserver_download_model': _w('miServer: download model'),
    'miserver_get_approval_status': _r('miServer: get approval status'),
    'miserver_get_model': _r('miServer: get model'),
    'miserver_lease_status': _r('miServer: lease status'),
    'miserver_list_approvals': _r('miServer: list approvals'),
    'miserver_list_models': _r('miServer: list models'),
    'miserver_load_model': _w('miServer: load model', approval='server_runs', decide_in='miserver'),
    'miserver_preview_model_repo': _r(
        'miServer: preview model repo',
        why="a pure POST: miServer lists a Hub repository's files, nothing is downloaded or stored",
    ),
    'miserver_release_lease': _d('miServer: release lease', why='rule 3: issues a DELETE (releases a lease)'),
    'miserver_renew_lease': _w('miServer: renew lease'),
    'miserver_set_model_context_ceiling': _w(
        'miServer: set model context ceiling', approval='server_runs', decide_in='miserver'),
    'miserver_unload_model': _w('miServer: unload model', approval='server_runs', decide_in='miserver'),
    'miserver_apply_adapter': _w('miServer: apply LoRA adapter', approval='server_runs', decide_in='miserver'),
    'miserver_remove_adapter': _w('miServer: remove LoRA adapter', approval='server_runs', decide_in='miserver'),
    # ENH-014 PW1 (train PW1r, miServer contract v1.35).
    'miserver_model_lock': _w('miServer: lock or unlock a model'),
    # ── miserver_probes ──
    'miserver_arm_behaviour': _w('miServer: arm behaviour'),
    'miserver_arm_probe': _w('miServer: arm probe'),
    'miserver_clear_behaviour_rule_signals': _d('miServer: clear behaviour rule signals'),
    'miserver_clear_behaviour_verdict': _d('miServer: clear behaviour verdict'),
    'miserver_clear_probe_events': _d('miServer: clear probe events'),
    'miserver_delete_probe': _d('miServer: delete probe'),
    'miserver_delete_rule_set': _d('miServer: delete rule set'),
    'miserver_disarm_behaviour': _w('miServer: disarm behaviour'),
    'miserver_disarm_probe': _w('miServer: disarm probe'),
    'miserver_evaluate_rule_set': _r(
        'miServer: evaluate rule set',
        why="a pure POST: runs one stored rule set on the caller's text in miServer, nothing is stored",
    ),
    'miserver_get_behaviour_rule_signals': _r('miServer: get behaviour rule signals'),
    'miserver_get_behaviour_verdict': _r('miServer: get behaviour verdict'),
    'miserver_get_probe': _r('miServer: get probe'),
    'miserver_get_probe_event': _r('miServer: get probe event'),
    'miserver_get_probe_limit_recommendation': _r('miServer: get probe limit recommendation'),
    'miserver_get_rule_set': _r('miServer: get rule set'),
    'miserver_import_probe': _w('miServer: import probe'),
    'miserver_import_rule_set': _w('miServer: import rule set', approval='server_runs', decide_in='miserver'),
    'miserver_list_behaviours': _r('miServer: list behaviours'),
    'miserver_list_probes': _r('miServer: list probes'),
    'miserver_list_rule_sets': _r('miServer: list rule sets'),
    'miserver_list_rule_validators': _r('miServer: list rule validators'),
    'miserver_measure_probe_capacity': _w(
        'miServer: measure probe capacity',
        approval='server_runs',
        decide_in='miserver',
    ),
    'miserver_probe_capacity': _r('miServer: probe capacity'),
    'miserver_probe_events': _r('miServer: probe events'),
    'miserver_probe_hub_definitions': _r('miServer: probe hub definitions'),
    'miserver_probe_hub_search': _r('miServer: probe hub search'),
    'miserver_probe_parity': _w('miServer: probe parity'),
    'miserver_probe_sessions': _r('miServer: probe sessions'),
    'miserver_probe_status': _r('miServer: probe status'),
    'miserver_recalibrate_probe': _w('miServer: recalibrate probe'),
    'miserver_upload_probe_weights': _w('miServer: upload probe weights'),
    # ENH-019 070-C (FR-070.10, D8, D38): miServer 056's barrier steering, relayed.
    'miserver_arm_barrier_steering': _w(
        'miServer: arm barrier steering', approval='server_runs', decide_in='miserver'),
    'miserver_disarm_barrier_steering': _w(
        'miServer: disarm barrier steering', approval='server_runs', decide_in='miserver'),
    'miserver_preview_barrier_steering': _r('miServer: preview barrier steering'),
    'miserver_barrier_steering_status': _r('miServer: barrier steering status'),
    'miserver_barrier_steering_captures': _r('miServer: barrier steering captures'),
    'miserver_request_probe_limits': _w(
        'miServer: request probe limits',
        approval='server_runs',
        decide_in='miserver',
    ),
    'miserver_score_probes': _w('miServer: score probes'),
    'miserver_set_behaviour_rule_signals': _w('miServer: set behaviour rule signals'),
    'miserver_set_behaviour_verdict': _w('miServer: set behaviour verdict'),
    'miserver_validate_rule_set': _r(
        'miServer: validate rule set',
        why='a pure POST: miServer validates the document and its cases, writing nothing',
    ),
    # ENH-014 PW1 (train PW1r, miServer contract v1.35; decision D7): waits for miServer's operator.
    'miserver_delete_probe_session': _d(
        'miServer: delete probe session', approval='server_runs', decide_in='miserver'),
    # ── miserver_runtime ──
    'miserver_activate_profile': _w('miServer: activate profile'),
    'miserver_agent_endpoints_status': _r('miServer: agent endpoints status'),
    'miserver_attach_sae': _w('miServer: attach SAE'),
    'miserver_deactivate_profile': _w('miServer: deactivate profile'),
    'miserver_delete_profile': _d('miServer: delete profile'),
    'miserver_detach_sae': _w('miServer: detach SAE'),
    'miserver_get_environment': _r('miServer: get environment'),
    'miserver_get_environment_history': _r('miServer: get environment history'),
    'miserver_get_serving_math': _r('miServer: get serving math'),
    'miserver_list_rerun_items': _r('miServer: list re-run items'),
    'miserver_list_profiles': _r('miServer: list profiles'),
    'miserver_list_saes': _r('miServer: list SAEs'),
    'miserver_set_intensity': _w('miServer: set intensity'),
    'miserver_update_profile': _w('miServer: update profile'),
    'miserver_set_telemetry': _w('miServer: set telemetry', approval='server_runs', decide_in='miserver'),
    'miserver_status': _r('miServer: what is steering right now'),
    # ENH-014 PW1 (train PW1r, miServer contract v1.35): the admin UI's controls as family tools (decision D17).
    'miserver_steering': _d('miServer: global SAE steering'),
    'miserver_monitoring': _d('miServer: feature monitoring'),
    'miserver_sae': _d('miServer: SAE files'),
    'miserver_profile': _w('miServer: create, save, import or export a profile'),
    # Integration (train W-ENH014): miServer's PUT /api/environment files `telemetry_write` for a telemetry key (contract
    # v1.35); the tool refuses those keys first, and relays a pending answer if miServer ever files one, so the row says
    # where the operator decides (`test_result_language_approval.py::test_the_gated_set_is_derived`).
    'miserver_set_environment': _w('miServer: set runtime settings', approval='server_runs', decide_in='miserver'),
    'miserver_reset_breaker': _w('miServer: reset a circuit breaker'),
    'miserver_test_hf_token': _r(
        'miServer: test the saved HuggingFace token',
        why='a pure POST: miServer checks its saved token against the Hub and stores nothing; no token in or out',
    ),
    # ── miserver_sensing ──
    'miserver_get_sensing_event': _r('miServer: get sensing event'),
    'miserver_sensing_clear': _d('miServer: sensing clear'),
    'miserver_sensing_config': _w('miServer: sensing config'),
    'miserver_sensing_disable': _w('miServer: sensing disable'),
    'miserver_sensing_enable': _w('miServer: sensing enable'),
    'miserver_sensing_events': _r('miServer: sensing events'),
    'miserver_sensing_status': _r('miServer: sensing status'),
    # ── models ──
    'cancel_model_download': _d('Cancel model download'),
    'delete_model': _d('Delete model'),
    'download_model': _w('Download model'),
    'get_model': _r('Get model'),
    'get_model_architecture': _r('Get model architecture'),
    'list_models': _r('List models'),
    # ── probe_monitors ──
    'archive_behaviour': _w('Archive behaviour'),
    'archive_judge_prompt': _w('Archive judge prompt'),
    'archive_probe_dataset': _w('Archive probe dataset'),
    'backfill_probe_truncation': _w('Backfill probe truncation'),
    'build_probe_definition': _w('Build probe definition'),
    'cancel_blend_evaluation': _d('Cancel blend evaluation'),
    'cancel_dataset_download': _d('Cancel dataset download'),
    'cancel_detector_rules_evaluation': _d('Cancel detector rules evaluation'),
    'cancel_probe_judge_run': _d('Cancel probe judge run'),
    'cancel_probe_spot_check': _d('Cancel probe spot check'),
    'cancel_probe_training_run': _d('Cancel probe training run'),
    'clone_judge_prompt': _w('Clone judge prompt'),
    'compare_detectors_across_models': _r('Compare detectors across models'),
    'create_behaviour': _w('Create behaviour'),
    'create_judge_prompt': _w('Create judge prompt'),
    'create_nonsense_text_dataset': _w('Create nonsense text dataset'),
    'delete_judge_prompt': _d('Delete judge prompt'),
    'delete_probe_training_run': _d('Delete probe training run'),
    'download_dataset': _w('Download dataset'),
    'evaluate_detector_with_rules': _w('Evaluate detector with rules'),
    'evaluate_probe_blends': _w('Evaluate probe blends'),
    'evaluate_probe_monitor': _w('Evaluate probe monitor', approval='call_again_with', decide_in='miworkbench'),
    'evaluate_rule_signals': _r(
        'Evaluate rule signals',
        why='a pure POST: one text through the rule engine, nothing is stored or logged',
    ),
    'export_behaviour_verdict': _r(
        'Export behaviour verdict',
        why='a pure POST: builds the verdict document, nothing is stored or started',
    ),
    'export_judge_prompt': _r('Export judge prompt'),
    'export_probe_definition': _r('Export probe definition'),
    'export_probe_family': _r('Export probe family'),
    'forecast_probe_training_run': _r(
        'Forecast probe training run',
        why='a pure POST: tokenises on the CPU to forecast host memory; no GPU, no row, no task',
    ),
    'get_behaviour': _r('Get behaviour'),
    'get_behaviour_checklist': _r('Get behaviour checklist'),
    'get_behaviour_history': _r('Get behaviour history'),
    'get_blend_report': _r('Get blend report'),
    'get_blend_report_scores': _r('Get blend report scores'),
    'get_detector_rules_evaluation': _r('Get detector rules evaluation'),
    'get_detector_success_report': _w(
        'Get detector success report',
        why='POSTs and stores its report immutably (endpoints/behaviour_detectors.py; R1A-15)',
    ),
    'get_judge_prompt': _r('Get judge prompt'),
    'get_probe_breakdown': _r('Get probe breakdown'),
    'get_probe_dataset': _r('Get probe dataset'),
    'get_probe_dataset_rows': _r('Get probe dataset rows'),
    'get_probe_evaluation_rows': _r('Get probe evaluation rows'),
    'get_probe_evaluation_scores': _r('Get probe evaluation scores'),
    'get_probe_family': _r('Get probe family'),
    'get_probe_family_score_result': _r('Get probe family score result'),
    'get_probe_monitor_report': _r('Get probe monitor report'),
    'get_probe_score_result': _r('Get probe score result'),
    'get_probe_spot_check': _r('Get probe spot check'),
    'get_probe_training_run': _r('Get probe training run'),
    'get_spot_check_availability': _r('Get spot check availability'),
    'get_suggested_blend': _r('Get suggested blend'),
    'import_judge_prompt': _w('Import judge prompt'),
    'import_judge_prompt_from_rubric': _w('Import judge prompt from rubric'),
    'link_behaviour_view': _w('Link behaviour view'),
    'list_behaviour_versions': _r('List behaviour versions'),
    'list_behaviours': _r('List behaviours'),
    'list_blend_reports': _r('List blend reports'),
    'list_detector_rules_evaluations': _r('List detector rules evaluations'),
    'list_detector_success_reports': _r('List detector success reports'),
    'list_judge_prompts': _r('List judge prompts'),
    'list_midataworks_rubrics_for_judging': _r('List midataworks rubrics for judging'),
    'list_probe_architectures': _r('List probe architectures'),
    'list_probe_datasets': _r('List probe datasets'),
    'list_probe_judge_runs': _r('List probe judge runs'),
    'list_probe_monitors': _r('List probe monitors'),
    'list_probe_spot_checks': _r('List probe spot checks'),
    'list_probe_training_runs': _r('List probe training runs'),
    'new_behaviour_version': _w('New behaviour version'),
    'new_judge_prompt_version': _w('New judge prompt version'),
    'preview_judge_prompt': _r(
        'Preview judge prompt',
        why="a pure POST: renders the judge's messages for a few rows, nothing is sent to any model",
    ),
    'publish_probe_definition': _w('Publish probe definition'),
    'publish_probe_family': _w('Publish probe family'),
    'read_detector_success_report': _r('Read detector success report'),
    'recalibrate_probe_monitor': _w('Recalibrate probe monitor', approval='call_again_with', decide_in='miworkbench'),
    'recommend_probe_rules': _r('Recommend probe rules'),
    'register_probe_dataset': _w('Register probe dataset'),
    'request_code_rule_approval': _w('Request code rule approval', approval='call_again_with', decide_in='miworkbench'),
    'rerun_blend_report': _w('Rerun blend report'),
    'score_probe_family': _w('Score probe family'),
    'score_probe_family_batch': _w('Score probe family batch'),
    'score_probe_monitor': _w('Score probe monitor'),
    'score_probe_monitor_batch': _w('Score probe monitor batch'),
    'set_behaviour_probe_role': _w('Set behaviour probe role'),
    'set_probe_behaviour': _w('Set probe behaviour'),
    'set_suggested_blend': _w('Set suggested blend'),
    'start_probe_judge_run': _w('Start probe judge run', approval='call_again_with', decide_in='miworkbench'),
    # ENH-019 070 (FR-070.12): a barrier probe's steering acceptance (a GPU job, MCP-layer approval).
    'start_barrier_acceptance': _w('Start barrier steering acceptance', approval='call_again_with',
                                   decide_in='miworkbench'),
    'get_barrier_acceptance': _r('Get barrier steering acceptance'),
    'list_barrier_acceptances': _r('List barrier steering acceptances'),
    'cancel_barrier_acceptance': _d('Cancel barrier steering acceptance'),
    'start_probe_spot_check': _w('Start probe spot check', approval='call_again_with', decide_in='miworkbench'),
    'start_probe_training_run': _w('Start probe training run', approval='call_again_with', decide_in='miworkbench'),
    'try_judge_prompt': _w('Try judge prompt'),
    'unarchive_behaviour': _w('Unarchive behaviour'),
    'unarchive_judge_prompt': _w('Unarchive judge prompt'),
    'unarchive_probe_dataset': _w('Unarchive probe dataset'),
    'unlink_behaviour_view': _d('Unlink behaviour view', why='rule 3: issues a DELETE (removes a view link)'),
    'update_judge_prompt': _w('Update judge prompt'),
    'update_probe_dataset_columns': _w('Update probe dataset columns'),
    'validate_rule_set': _w(
        'Validate rule set',
        why='not read-only: the validate route stores inline code documents ("Stores nothing but inline code documents")',
    ),
    # ── profiles ──
    'export_cluster_definition': _r('Export cluster definition'),
    'get_cluster_profile': _r('Get cluster profile'),
    'list_cluster_profiles': _r('List cluster profiles'),
    'save_cluster_profile': _w('Save cluster profile'),
    # ── read ──
    'delete_extraction': _d('Delete extraction', approval='call_again_with', decide_in='miworkbench'),  # from `admin` (ENH-014 D11)
    'get_approval_status': _r('Get approval status'),
    'get_dataset': _r('Get dataset'),
    'get_dataset_rows': _r('Get dataset rows'),
    'get_environment_settings': _r('Get environment settings'),
    'get_extraction_summary': _r('Get extraction summary'),
    'get_feature': _r('Get feature'),
    'get_l1_advice': _r('Get L1 advice'),  # 057 FR-057.1
    'list_math_fixes': _r('List math fixes'),  # 057 FR-057.39
    'list_math_rerun_items': _r('List math re-run items'),  # 057 FR-057.39
    'get_math_fix_stamps': _r('Get math fix stamps'),  # 057 FR-057.39
    'get_feature_ablation': _w(
        'Get feature ablation',
        why='A13: writes an analysis cache row (services/analysis_service.py _cache_analysis)',
    ),
    'get_feature_by_index': _r('Get feature by index'),
    'get_feature_correlations': _w(
        'Get feature correlations',
        why='A13: writes an analysis cache row (services/analysis_service.py _cache_analysis)',
    ),
    'get_feature_examples': _r('Get feature examples'),
    'get_feature_logit_lens': _w(
        'Get feature logit lens',
        why='A13: writes an analysis cache row (services/analysis_service.py _cache_analysis) and runs the SAE decoder and model head on the CPU',
    ),
    'get_feature_nlp_analysis': _r('Get feature NLP analysis'),
    'get_feature_token_analysis': _r('Get feature token analysis'),
    'get_sae': _r('Get SAE'),
    'get_training': _r('Get training'),
    'list_datasets': _r('List datasets'),
    'list_extractions': _r('List extractions'),
    'list_saes': _r('List SAEs'),
    'list_trainings': _r('List trainings'),
    'miworkbench_howto': _r('miWorkbench guide: workflows and topics (start here)'),
    'search_features': _r('Search features'),
    # ── steering ──
    'cancel_steering_task': _d('Cancel steering task'),
    'compute_cluster_allocation': _r(
        'Compute cluster allocation',
        why='a pure POST: CPU weight-only SAE load and arithmetic, no row, no task (endpoints/steering.py cluster-allocation)',
    ),
    'enter_steering_mode': _w('Enter steering mode'),
    'exit_steering_mode': _w('Exit steering mode'),
    'get_steering_mode': _r('Get steering mode'),
    'get_steering_result': _r('Get steering result'),
    'get_staged_steering_setup': _r('Get staged steering setup'),
    'mark_staged_steering_setup_applied': _w('Mark staged steering setup applied'),
    'steer_combined': _w('Steer combined', approval='call_again_with', decide_in='miworkbench'),
    'steer_compare': _w('Steer compare', approval='call_again_with', decide_in='miworkbench'),
    'steer_sweep': _w('Steer sweep', approval='call_again_with', decide_in='miworkbench'),
    'stage_steering_setup': _w('Stage steering setup'),
    'steering_status': _r('Steering status'),
    # ── wsp ──
    'capture_wsp_heldout': _w('Capture WSP held-out activations', approval='call_again_with', decide_in='miworkbench'),
    'import_wsp_candidate': _w('Import WSP candidate', approval='call_again_with', decide_in='miworkbench'),
    # ENH-016 056 FR-3: a miForge-repaired J-Lens as a NEW lens (the operator decides).
    'import_jlens_wsp_candidate': _w('Import J-Lens WSP candidate', approval='call_again_with', decide_in='miworkbench'),
    # ── ENH-014 PW3b (presets, settings, curation): the eight family tools' rows are DERIVED from ACTION_CLASSES ──
    'list_presets': _r('List presets'),
    'set_feature_star': _w('Set feature star'),
    'list_judge_endpoint_models': _r(
        'List judge endpoint models',
        why='a pure POST: lists the models an OpenAI-compatible endpoint serves; POST only because the UI may send a '
            'key, which the tool never does (endpoints/labeling.py fetch_openai_models)',
    ),
    'refine_cluster_edge': _r(
        'Refine cluster edge',
        why='a pure POST: CPU association statistics over a stored capture, no row, no task '
            '(endpoints/circuit_discovery.py refine-cluster-edge)',
    ),
}


# ── family tools: one row per ACTION (ENH-014 PW3 FR-3.0.1, FR-3.0.2; decisions Q-B1 (a), Q-B2 (a), D14) ──────────
#
# A family tool (`manage_<resource>`, D17 item 1) writes one resource family through a required selector argument
# (`action`, or `kind` for `delete_circuit_run`). Each action has its own row here: the ONE route it calls, its kind,
# its D14 gate class and the arguments it uses. The tool's `TOOL_CLASSES` row is DERIVED from them (the strictest kind;
# `call_again_with` when any action waits for miWorkbench's operator), so the annotations cannot drift from the actions.
# `apply_tool_classes` refuses a family tool whose selector's values differ from its rows, or whose arguments differ
# from the union of its rows' (a server with an unclassified action does not build). The tool refuses, before sending
# anything, an argument its action does not use and a missing one it needs (`families.check`).
#
# Gate classes (D14): 1 spend and 2 unrecoverable delete → the ROUTE's `require_consumed_approval(approval_action,
# exempt_agents=frozenset())` (Q-C1 (a)): the first call answers 202 pending, the tool relays it with `call_again_with`,
# the re-call carries the id and the route consumes it; 3 recreatable delete or live change → `acknowledge` must be
# true (`acknowledge_when`: only when that argument is set); 4 → nothing.

Gate = Literal[1, 2, 3, 4]


@dataclass(frozen=True)
class ActionClass:
    route: str                                   # "METHOD /path" under /api/v1, as `route_map` normalises it
    kind: Kind
    gate: Gate
    args: tuple[str, ...] = ()                   # the arguments this action uses, besides the selector
    required: tuple[str, ...] = ()
    approval_action: Optional[str] = None        # class 1 and 2: the route's gate action
    acknowledge: Optional[str] = None            # class 3: the argument that must be true
    acknowledge_when: Optional[str] = None       # class 3 only when this argument is set (`finalize` with `force`)
    arm: str = ""                                # when the class applies, for a conditional gate (training control)
    extra_routes: tuple[str, ...] = ()           # an action reaching a second route by its arguments (NLP `run`)


def _a(route: str, kind: Kind, gate: Gate, required: tuple[str, ...] = (), optional: tuple[str, ...] = (),
       **kw: Any) -> ActionClass:
    return ActionClass(route, kind, gate, tuple(required) + tuple(optional), tuple(required), **kw)


_PERMANENT, _LIVE = "acknowledge_permanent", "acknowledge_live_change"

#: The selector argument of each family tool (`action` unless named).
FAMILY_SELECTOR: dict[str, str] = {"delete_circuit_run": "kind"}

#: The title of each family tool.
FAMILY_TITLES: dict[str, str] = {
    # ── PW3a (ENH-014; FPRD §3.5) ──
    "manage_activation_extraction": "Manage activation extraction",
    "manage_model": "Manage model",
    "manage_feature_extraction": "Manage feature extraction",
    "manage_sae": "Manage SAE",
    "manage_sae_training": "Manage SAE training",
    "manage_training_checkpoints": "Manage training checkpoints",
    "manage_neuronpedia": "Manage Neuronpedia",
    "manage_labeling_job": "Manage labeling job",
    "manage_nlp_analysis": "Manage NLP analysis",
    "manage_enhanced_labeling_job": "Manage enhanced labeling job",
    "delete_circuit_run": "Delete circuit run",
    "manage_steering_recovery": "Manage steering recovery",
    "manage_failed_tasks": "Manage failed tasks",
    # ── PW3a's WSP slice (FR-3a.19; train W-ENH014c) ──
    "manage_wsp_experiment": "Manage WSP experiment",
    # ── PW3b (FR-3b.1 to 3b.10; its own `FAMILY_ACTIONS` table until ENH-015 merged the two, item A) ──
    "manage_extraction_template": "Manage extraction templates",
    "manage_prompt_template": "Manage prompt templates",
    "manage_training_template": "Manage training templates",
    "manage_labeling_prompt_template": "Manage labeling prompt templates",
    "manage_setting": "Manage a setting",
    "manage_cluster_profile": "Manage cluster profiles",
    "manage_dataset": "Manage datasets",
    "manage_tokenization": "Manage tokenizations",
}

def _template_rows(base: str, **extra: ActionClass) -> dict[str, ActionClass]:
    """A PW3b preset family's six common actions on `base` (FR-3b.1 to 3b.4), plus any of its own."""
    return {
        "create": _a(f"POST {base}", "write", 4, ("template",)),
        "update": _a(f"PATCH {base}/{{}}", "write", 4, ("template_id", "template")),
        "delete": _a(f"DELETE {base}/{{}}", "destructive", 3, ("template_id",), acknowledge=_PERMANENT),
        "favorite": _a(f"POST {base}/{{}}/favorite", "write", 4, ("template_id",)),
        "import": _a(f"POST {base}/import", "write", 4, ("import_document",), ("overwrite_duplicates",)),
        "export": _a(f"POST {base}/export", "read", 4, (), ("template_ids",)),
        **extra,
    }


#: tool → action → its row. PW3a's families (FR-3a.1 to 3a.16; FPRD §3.5 gives each class's reason).
ACTION_CLASSES: dict[str, dict[str, ActionClass]] = {
    # ── PW3a (ENH-014) ──
    "manage_activation_extraction": {  # FR-3a.1 (category models)
        "estimate": _a("POST /models/{}/estimate-extraction", "read", 4,
                       ("model_id", "dataset_id", "layer_indices", "hook_types", "max_samples"), ("options",)),
        "start": _a("POST /models/{}/extract-activations", "write", 1,
                    ("model_id", "dataset_id", "layer_indices", "hook_types", "max_samples"), ("options",),
                    approval_action="extract_activations"),
        "retry": _a("POST /models/{}/extractions/{}/retry", "write", 1, ("model_id", "extraction_id"), ("options",),
                    approval_action="retry_extraction"),
        "cancel": _a("POST /models/{}/extractions/{}/cancel", "destructive", 4, ("model_id", "extraction_id")),
        "delete": _a("DELETE /models/{}/extractions", "destructive", 2, ("model_id", "extraction_ids"),
                     approval_action="delete_activation_extractions"),
    },
    "manage_model": {  # FR-3a.2 (models)
        "rename": _a("PATCH /models/{}", "write", 4, ("model_id", "name")),
        "redownload": _a("POST /models/{}/redownload", "write", 1, ("model_id", "quantization"), ("options",),
                         approval_action="redownload_model"),
    },
    "manage_feature_extraction": {  # FR-3a.3 (saes)
        "start": _a("POST /saes/{}/extract-features", "write", 1, ("sae_id",), ("dataset_id", "options"),
                    approval_action="extract_features"),
        "start_batch": _a("POST /saes/batch-extract-features", "write", 1, ("sae_ids", "dataset_id"), ("options",),
                          approval_action="batch_extract_features"),
        "cancel": _a("POST /saes/{}/cancel-extraction", "destructive", 4, ("sae_id",)),
        # 2026-12-21: the start's preconditions (tokenization, SAE, datasets, card memory), read; files nothing.
        "preflight": _a("POST /gpu-starts/preflight", "read", 4, (), ("sae_id", "sae_ids", "dataset_id", "options")),
    },
    "manage_sae": {  # FR-3a.4 (saes); no action takes a token (IDL-64 A17, A28)
        "download": _a("POST /saes/download", "write", 4, ("repo_id", "filepath"), ("options",)),
        "preview": _a("POST /saes/hf/preview", "read", 4, ("repo_id",)),
        "import_file": _a("POST /saes/import/file", "write", 4, ("file_path",), ("name", "options")),
        "rename": _a("PATCH /saes/{}", "write", 4, ("sae_id",), ("name", "options")),
        "import_training": _a("POST /saes/import/training", "write", 4, ("training_id",), ("options",)),
        "upload": _a("POST /saes/upload", "write", 1, ("sae_id", "repo_id", "filepath"), ("options",),
                     approval_action="upload_sae"),
        "delete": _a("DELETE /saes/{}", "destructive", 2, ("sae_id",), ("delete_files", "force"),
                     approval_action="delete_sae"),
    },
    "manage_sae_training": {  # FR-3a.5 (saes)
        "start": _a("POST /trainings", "write", 1, ("model_id", "dataset_ids", "hyperparameters"), ("options",),
                    approval_action="train_sae"),
        "control": _a("POST /trainings/{}/control", "write", 1, ("training_id", "control"),
                      approval_action="resume_training", arm="class 1 on resume (the route's RESUME_ARM), 4 otherwise"),
        "evaluate": _a("POST /trainings/{}/evaluate", "write", 1, ("training_id",), ("options",),
                       approval_action="evaluate_training"),
        "finalize": _a("POST /trainings/{}/finalize", "write", 3, ("training_id",),
                       ("checkpoint_step", "allow_failed", "force"), acknowledge=_PERMANENT, acknowledge_when="force",
                       arm="class 3 with force (overwrites the community export), 4 otherwise"),
        "delete": _a("DELETE /trainings/{}", "destructive", 2, ("training_id",), approval_action="delete_training"),
    },
    "manage_training_checkpoints": {  # FR-3a.6 (saes)
        "prune": _a("POST /trainings/{}/checkpoints/prune", "destructive", 2, ("training_id",),
                    approval_action="prune_training_checkpoints"),
        "prune_all": _a("POST /trainings/checkpoints/prune-all", "destructive", 2,
                        approval_action="prune_all_checkpoints"),
        "delete": _a("DELETE /trainings/{}/checkpoints/{}", "destructive", 2, ("training_id", "checkpoint_id"),
                     ("allow_best",), approval_action="delete_training_checkpoint"),
    },
    "manage_neuronpedia": {  # FR-3a.7 (saes; D6, Q-B3)
        "export": _a("POST /neuronpedia/export", "write", 1, ("sae_id",), ("options",),
                     approval_action="neuronpedia_export"),
        "cancel_export": _a("POST /neuronpedia/export/{}/cancel", "destructive", 4, ("job_id",)),
        "delete_export": _a("DELETE /neuronpedia/export/{}", "destructive", 3, ("job_id",), acknowledge=_PERMANENT),
        "push_local": _a("POST /neuronpedia/push-local", "write", 1, ("sae_id",), ("feature_indices", "options"),
                         approval_action="push_to_neuronpedia_local"),
        "compute_dashboard_data": _a("POST /neuronpedia/compute-dashboard-data", "write", 1, ("sae_id",),
                                     ("feature_indices", "options"), approval_action="compute_dashboard_data"),
    },
    "manage_labeling_job": {  # FR-3a.8 (labeling)
        "start": _a("POST /labeling", "write", 1, ("extraction_id", "labeling_method"), ("options",),
                    approval_action="start_labeling"),
        "cancel": _a("POST /labeling/{}/cancel", "destructive", 4, ("labeling_job_id",)),
        "delete": _a("DELETE /labeling/{}", "destructive", 3, ("labeling_job_id",), acknowledge=_PERMANENT),
    },
    "manage_nlp_analysis": {  # FR-3a.9 (labeling)
        "run": _a("POST /extractions/{}/analyze-nlp", "write", 1, (), ("extraction_id", "feature_id", "options"),
                  approval_action="trigger_nlp_analysis", extra_routes=("POST /features/{}/analyze-nlp",),
                  arm="class 1 with extraction_id; class 4 with feature_id (Q-C2 row 9); exactly one of the two"),
        "cancel": _a("POST /extractions/{}/cancel-nlp", "destructive", 4, ("extraction_id",)),
        "reset": _a("POST /extractions/{}/reset-nlp", "destructive", 3, ("extraction_id",),
                    ("clear_feature_analysis",), acknowledge=_PERMANENT, acknowledge_when="clear_feature_analysis",
                    arm="class 3 with clear_feature_analysis (Q-C2 row 8), 4 otherwise"),
    },
    "manage_enhanced_labeling_job": {  # FR-3a.10 (labeling)
        "start_batch": _a("POST /extractions/{}/label/enhanced/batch", "write", 1, ("extraction_id",),
                          ("feature_ids", "starred_only"), approval_action="run_enhanced_labeling_batch"),
        "cancel": _a("POST /enhanced-labeling/{}/cancel", "destructive", 4, ("job_id",)),
    },
    "delete_circuit_run": {  # FR-3a.11 (circuits); selector `kind`
        "capture": _a("DELETE /circuit-capture/{}", "destructive", 2, ("run_id",),
                      approval_action="delete_circuit_capture"),
        "discovery": _a("DELETE /circuit-discovery/{}", "destructive", 2, ("run_id",),
                        approval_action="delete_circuit_discovery"),
    },
    "manage_steering_recovery": {  # FR-3a.15 (steering; D7)
        "free_gpu": _a("POST /steering/cleanup", "destructive", 3, acknowledge=_LIVE),
        "reset": _a("POST /steering/reset", "write", 3, acknowledge=_LIVE),
    },
    "manage_failed_tasks": {  # FR-3a.16 (jobs)
        "dismiss": _a("POST /task-queue/failed/{}/{}/dismiss", "write", 4, ("task_type", "source_id")),
        "dismiss_all": _a("POST /task-queue/failed/dismiss-all", "write", 4),
        # B 121 (ENH014-PD1-B121, train W-ENH014b): dismissal is reversible; this lists the failure again.
        "undismiss": _a("DELETE /task-queue/failed/{}/{}/dismiss", "write", 4, ("task_type", "source_id")),
        "delete": _a("DELETE /task-queue/{}", "destructive", 3, ("task_queue_id",), acknowledge=_PERMANENT),
        "retry": _a("POST /task-queue/{}/retry", "write", 1, ("task_queue_id",), ("param_overrides",),
                    approval_action="retry_task"),
    },
    "manage_wsp_experiment": {  # FR-3a.19 (wsp; 047a-wsp TD-1). B 143, B 144.
        # Class 1, but the approval is MIFORGE'S (IDL-54): miForge files it, decides it and runs the start; the tool
        # relays it with decide_in miforge. No miWorkbench approval action, hence the arm text.
        "start": _a("POST /wsp/experiments", "write", 1,
                    ("probe_id", "bundle_id", "kind", "task", "objective", "endpoint_id", "primary_sets"),
                    ("mode", "options"),
                    arm="class 1 decided in miForge (its own approval, relayed with decide_in miforge); no "
                        "miWorkbench gate"),
        # Compact rows by default (`GET /wsp/experiments/rows`); `full` reads the probe's whole experiments.
        "list": _a("GET /wsp/experiments/rows", "read", 4, (),
                   ("probe_id", "lens_slug", "miforge_run_id", "candidate_id", "status", "kind", "mode", "limit",
                    "offset", "full"), extra_routes=("GET /wsp/experiments",)),
        # By experiment_id, or by miForge's run id (found through the rows route first); the tool needs one of them.
        "get": _a("GET /wsp/experiments/{}", "read", 4, (), ("experiment_id", "miforge_run_id"),
                  extra_routes=("GET /wsp/experiments/rows",)),
        # Spends a use of every held-out set (P24). The ROUTE gates every agent; its arm leaves unarmed a call that
        # would be refused before anything is spent (047a-wsp TD-5), which no row needs to say.
        "evaluate": _a("POST /wsp/experiments/{}/evaluate", "write", 1, ("experiment_id",),
                       approval_action="evaluate_wsp_experiment"),
        # 2026-12-26 (miForge run contract revision 10). A re-score spends a use of the held-out sets it scores: the
        # ROUTE gates every agent (its arm leaves unarmed a call refused before anything is spent).
        "rescore": _a("POST /wsp/experiments/{}/rescore", "write", 1, ("experiment_id",),
                      ("primary_sets", "min_gain_pp", "guards", "B"), approval_action="rescore_wsp_experiment"),
        "rescores": _a("GET /wsp/experiments/{}/rescores", "read", 4, ("experiment_id",)),
        # Class 1 decided in miForge (wsp_session, relayed with decide_in miforge), as start.
        "submit": _a("POST /wsp/experiments/{}/submissions", "write", 1, ("experiment_id", "program"),
                     ("support_kind",),
                     arm="class 1 decided in miForge (its own approval, relayed with decide_in miforge); no "
                         "miWorkbench gate"),
    },
    # ── PW3b (ENH-014 FR-3b.1 to 3b.10). Moved here from PW3b's own `FAMILY_ACTIONS` (ENH-015 item A; integration
    # debt, `0xcc/reviews/train_w-enh014_integration_2026-11-30.md` §2): one table, one build check, one contract
    # table. The tools still run `family.check` (their refusal wording is unchanged); its specs are derived here
    # (`action_specs`).
    **{tool: _template_rows(base, **extra) for tool, (base, extra) in {
        "manage_extraction_template": ("/extraction-templates", {}),
        "manage_prompt_template": ("/prompt-templates",
                                   {"duplicate": _a("POST /prompt-templates/{}/duplicate", "write", 4, ("template_id",))}),
        "manage_training_template": ("/training-templates", {}),
    }.items()},
    "manage_labeling_prompt_template": {
        **{k: v for k, v in _template_rows("/labeling-prompt-templates").items() if k != "favorite"},
        "clone": _a("POST /labeling-prompt-templates/{}/clone", "write", 4, ("template_id",), ("new_name",)),
        "set_default": _a("POST /labeling-prompt-templates/{}/set-default", "write", 4, ("template_id",)),
    },
    # The five checkpoint-pruning keys are class 2 (`set_checkpoint_prune_policy`, Q-C2 row 10), every other key class
    # 4: the route's arm decides (`approval_gate.PRUNE_POLICY_ARM`).
    "manage_setting": {
        "set": _a("PUT /settings", "write", 2, ("key", "value"), approval_action="set_checkpoint_prune_policy",
                  arm="class 2 for a checkpoint-pruning key (the route's PRUNE_POLICY_ARM), 4 otherwise"),
        "delete": _a("DELETE /settings/{}", "destructive", 2, ("key",), approval_action="set_checkpoint_prune_policy",
                     arm="class 2 for a checkpoint-pruning key (the route's PRUNE_POLICY_ARM), 4 otherwise"),
    },
    "manage_cluster_profile": {
        "update": _a("PATCH /cluster-profiles/{}", "write", 4, ("profile_id",),
                     ("name", "narrative", "members", "budget", "sae_id", "unbind_sae", "steering_scope")),
        "delete": _a("DELETE /cluster-profiles/{}", "destructive", 2, ("profile_id",),
                     approval_action="delete_cluster_profile"),
        "import": _a("POST /cluster-profiles/import", "write", 4, ("definition",), ("bind_sae_id",)),
    },
    "manage_dataset": {
        "update": _a("PATCH /datasets/{}", "write", 4, ("dataset_id",),
                     ("name", "tokenization_filter_enabled", "tokenization_filter_mode",
                      "tokenization_junk_ratio_threshold")),
        "delete": _a("DELETE /datasets/{}", "destructive", 3, ("dataset_id",), acknowledge=_PERMANENT),
    },
    "manage_tokenization": {
        "create": _a("POST /datasets/{}/tokenize", "write", 4, ("dataset_id", "model_id"),
                     ("max_length", "stride", "padding", "truncation", "add_special_tokens", "return_attention_mask",
                      "enable_cleaning", "tokenization_filter_enabled", "tokenization_filter_mode",
                      "tokenization_junk_ratio_threshold", "remove_all_punctuation", "custom_filter_chars",
                      "text_column", "chat_format", "pack_sequences", "shuffle", "shuffle_seed")),
        "preview": _a("POST /datasets/tokenize-preview", "read", 4, ("tokenizer_name", "text"),
                      ("max_length", "padding", "truncation", "add_special_tokens", "return_attention_mask")),
        "cancel": _a("POST /datasets/{}/tokenizations/{}/cancel", "destructive", 4, ("dataset_id", "tokenization_id")),
        "delete": _a("DELETE /datasets/{}/tokenizations/{}", "destructive", 3, ("dataset_id", "tokenization_id"),
                     acknowledge=_PERMANENT),
    },
}

_STRICTER = {"read": 0, "write": 1, "destructive": 2}


def family_row(tool: str) -> ToolClass:
    """The `TOOL_CLASSES` row of a family tool: its strictest action's kind; `call_again_with` (miWorkbench decides)
    when any action is gated in the route."""
    actions = ACTION_CLASSES[tool].values()
    kind = max((a.kind for a in actions), key=_STRICTER.__getitem__)
    gated = any(a.approval_action for a in actions)
    return ToolClass(FAMILY_TITLES[tool], kind, approval="call_again_with" if gated else None,
                     decide_in="miworkbench" if gated else None)


def family_arguments(tool: str) -> set[str]:
    """Every argument a family tool declares: the selector, each action's, the acknowledgements and the approval id."""
    out = {FAMILY_SELECTOR.get(tool, "action")}
    for row in ACTION_CLASSES[tool].values():
        out |= set(row.args)
        if row.acknowledge:
            out.add(row.acknowledge)
        if row.approval_action:
            out.add("approval_request_id")
    return out


def action_specs(tool: str) -> dict[str, Any]:
    """`{action: family.ActionSpec}` for a PW3b family tool's `family.check`, DERIVED from its rows: the row's required
    arguments in order; optional, its other arguments, its acknowledgement and (a gated action) `approval_request_id`."""
    from .family import ActionSpec

    out = {}
    for action, row in ACTION_CLASSES[tool].items():
        optional = [a for a in row.args if a not in row.required]
        if row.acknowledge:
            optional.append(row.acknowledge)
        if row.approval_action:
            optional.append("approval_request_id")
        out[action] = ActionSpec(tuple(row.required), tuple(optional))
    return out


def check_families(tools: list[Any]) -> None:
    """`build_server` refuses a family tool whose selector values are not exactly its rows, or whose declared arguments
    are not exactly its rows' (FR-3.0.2)."""
    by_name = {t.name: t for t in tools}
    problems = []
    for tool, rows in ACTION_CLASSES.items():
        registered = by_name.get(tool)
        if registered is None:
            continue  # its category is off
        schema = registered.parameters or {}
        props = schema.get("properties") or {}
        selector = props.get(FAMILY_SELECTOR.get(tool, "action")) or {}
        values = set(selector.get("enum") or [])
        if values != set(rows):
            problems.append(f"{tool}: selector values {sorted(values)} != action rows {sorted(rows)}")
        if set(props) != family_arguments(tool):
            problems.append(f"{tool}: arguments {sorted(props)} != the rows' {sorted(family_arguments(tool))}")
        if TOOL_CLASSES.get(tool) != family_row(tool):
            # PW3b's `family_problems` check, kept at the merge (ENH-015 item A): the tool row is its rows' strictest
            # kind and gates iff an action does; a row written over the derived one is refused.
            problems.append(f"{tool}: tool row {TOOL_CLASSES.get(tool)!r} is not the one its rows derive")
    for tool in sorted(by_name):
        if tool.startswith("manage_") and tool not in ACTION_CLASSES:
            problems.append(f"{tool}: a manage_* family tool with no rows")
    if problems:
        raise RuntimeError("family tools that do not match their rows in ACTION_CLASSES (mcp_server/tool_classes.py): "
                           + "; ".join(problems))


TOOL_CLASSES.update({tool: family_row(tool) for tool in ACTION_CLASSES})

#: PW3a's single-action tools (FPRD §3.5).
TOOL_CLASSES.update({
    "delete_probe_spot_check": _d("Delete probe spot-check", approval="call_again_with", decide_in="miworkbench"),
    "delete_behaviour": _d("Delete behaviour"),
    "release_analysis_gpu": _w("Release analysis GPU"),
    "build_wsp_bundle": _w("Build WSP bundle"),
    # 056: J-Lens WSP bundles; the two GPU starts are filed and spent by their routes (MCP pod exempt).
    "build_jlens_wsp_bundle": _w("Build J-Lens WSP bundle"),
    "capture_jlens_wsp_heldout": _w("Capture J-Lens WSP held-out sets"),
    "fit_jlens_wsp_baseline": _w("Fit J-Lens WSP refit baseline"),
    "list_jlens_wsp_bundles": _r("List J-Lens WSP bundles"),
})


def apply_tool_classes(mcp: Any) -> int:
    """Set every registered tool's `title` and annotations from `TOOL_CLASSES` (FR-2). Called by `build_server`
    after every category registered; removing that call fails
    `test_tool_classes.py::test_every_tool_is_annotated_on_the_wire`.

    Raises `RuntimeError` naming every tool with no row: a server with an unclassified tool does not build.
    Both hints are set explicitly (True or False, never None)."""
    manager = mcp._tool_manager  # noqa: SLF001 — no public hook for this in the SDK (as server.py)
    tools = manager.list_tools()
    missing = sorted(t.name for t in tools if t.name not in TOOL_CLASSES)
    if missing:
        raise RuntimeError(f"tools with no row in TOOL_CLASSES (mcp_server/tool_classes.py): {missing}")
    check_families(tools)
    for tool in tools:
        row = TOOL_CLASSES[tool.name]
        tool.title = row.title
        tool.annotations = ToolAnnotations(
            title=row.title,
            read_only_hint=row.kind == "read",
            destructive_hint=row.kind == "destructive",
        )
    return len(tools)


#: The non-error shapes every tool may answer besides its resource (FR-4): `{"unavailable", "reason"}`,
#: `{"refused", …}`, and a pending approval in any of its three spellings.
_ENVELOPE_ALTERNATIVES: list[dict[str, Any]] = [
    {"required": ["unavailable"]},
    {"required": ["refused"]},
    {"required": ["approval_id"]},
    {"required": ["approval_request_id"]},
    {"required": ["approval"]},
]


def envelope_schema(kind: Result, contract: Optional[dict[str, Any]] = None) -> Optional[dict[str, Any]]:
    """The output schema for a row's `result` kind (FTDD §6.1). `none` has none.

    An object envelope admits any object; a list envelope admits `{"result": [...]}` or one of the other non-error
    shapes. Phase B passes the vendored contract to add `approval` and `next_steps`. NOTHING EVER ADDS A `next`
    PROPERTY (A30; R1A-14): the contract defines none, and today's `next` is a string in some answers and an object
    or a list in others, so constraining it would make a client raise on a valid answer."""
    if kind == "none":
        return None
    if kind == "list":
        schema: dict[str, Any] = {
            "type": "object",
            "anyOf": [{"required": ["result"], "properties": {"result": {"type": "array"}}},
                      *_ENVELOPE_ALTERNATIVES],
        }
    else:
        schema = {"type": "object"}
    if contract is not None:
        schema.setdefault("properties", {}).update(result_language_properties(contract))
    return schema


#: The result-language keys every structured answer may carry (the vendored contract's `result_fields`).
RESULT_LANGUAGE_KEYS = ("approval", "next_steps")


def result_language_properties(contract: dict[str, Any]) -> dict[str, Any]:
    """`{"approval": …, "next_steps": …}` from the vendored contract's `result_fields`, inlined, with no `$ref` left
    (the SDK client raises on a reference it cannot resolve, `mcp/client/session.py:1150`), and WITHOUT the
    contract's `description` strings (046 WT6, BR-7): they repeated up to 2,266 bytes in every one of 346 tools'
    schemas, and the contract itself is where they are read. The one definition both the generic envelope and the
    generated typed schemas (`scripts/generate_output_schemas.py`) use."""
    defs = contract.get("$defs") or {}
    fields = (defs.get("result_fields") or {}).get("properties") or {}
    return {key: without_offset_formats(without_descriptions(_inline(fields[key], defs)))
            for key in RESULT_LANGUAGE_KEYS if key in fields}


#: The `format` values an advertised output schema never carries (hotfix fix/046-1-datetime-format, 2026-11-26). Both
#: need an RFC 3339 offset (`Z` or `+hh:mm`), and the backend serialises naive datetimes without one
#: (`2026-11-26T10:15:00.123456`): an MCP client that asserts formats (the production JS client, ajv) then rejects the
#: WHOLE answer, as it did every `list_cluster_profiles` row ("data/data/0/created_at must match format date-time").
#: Removing the annotation changes no route's served bytes; emitting `Z` instead would change every REST answer for
#: every consumer. The value stays `{"type": "string"}`. The contracts themselves (`docs/schemas/`, the vendored
#: documents) keep their formats: only what a tool ADVERTISES is stripped.
OFFSET_FORMATS = frozenset({"date-time", "time"})


def without_offset_formats(schema: Any) -> Any:
    """`schema` with every `format` KEYWORD in `OFFSET_FORMATS` removed (a property NAMED `format` is kept)."""
    if isinstance(schema, list):
        return [without_offset_formats(item) for item in schema]
    if not isinstance(schema, dict):
        return schema
    out: dict[str, Any] = {}
    for key, value in schema.items():
        if key == "format" and isinstance(value, str) and value in OFFSET_FORMATS:
            continue
        if key in ("properties", "$defs", "patternProperties", "dependentSchemas") and isinstance(value, dict):
            out[key] = {name: without_offset_formats(sub) for name, sub in value.items()}
        else:
            out[key] = without_offset_formats(value)
    return out


def without_descriptions(schema: Any) -> Any:
    """`schema` with every `description` KEYWORD removed (a property NAMED `description` is kept). Applied to the
    result language (046 WT6) and, since ENH-014 PW3 FR-3a.0, to every generated output schema whole
    (`scripts/generate_output_schemas.tool_schema`)."""
    if isinstance(schema, list):
        return [without_descriptions(item) for item in schema]
    if not isinstance(schema, dict):
        return schema
    out: dict[str, Any] = {}
    for key, value in schema.items():
        if key == "description" and isinstance(value, str):
            continue
        if key in ("properties", "$defs", "patternProperties", "dependentSchemas") and isinstance(value, dict):
            out[key] = {name: without_descriptions(sub) for name, sub in value.items()}
        else:
            out[key] = without_descriptions(value)
    return out


def _inline(schema: Any, defs: dict[str, Any]) -> Any:
    """`schema` with every `#/$defs/<name>` reference replaced by a copy of that definition (the contract has no
    recursive definitions)."""
    if isinstance(schema, list):
        return [_inline(item, defs) for item in schema]
    if not isinstance(schema, dict):
        return schema
    ref = schema.get("$ref")
    if isinstance(ref, str) and ref.startswith("#/$defs/"):
        rest = {k: v for k, v in schema.items() if k != "$ref"}
        return {**_inline(defs[ref.split("/")[-1]], defs), **_inline(rest, defs)}
    return {key: _inline(value, defs) for key, value in schema.items()}


#: The generated per-tool output schemas (`backend/scripts/generate_output_schemas.py`; 045 follow-up, debt RL-1).
OUTPUT_SCHEMAS_PATH = Path(__file__).parent / "output_schemas.json"


@functools.lru_cache(maxsize=1)
def load_output_schemas() -> dict[str, dict[str, Any]]:
    """`{tool: schema}` of the tools typed by their route's body, from the generated file shipped in this package (it
    imports nothing from the backend). Raises when the file is missing: it ships in the image the MCP pod runs, so a
    missing copy is a packaging defect that must fail the build, never a run-time state."""
    tools: dict[str, dict[str, Any]] = json.loads(OUTPUT_SCHEMAS_PATH.read_text(encoding="utf-8"))["tools"]
    return tools


def output_schema(name: str, contract: Optional[dict[str, Any]] = None,
                  typed: Optional[dict[str, dict[str, Any]]] = None) -> Optional[dict[str, Any]]:
    """The `outputSchema` a tool advertises: its generated typed schema WHOLE, when it has one and its row's envelope
    is `object` (046 FR-046.23: the generator builds the answer, the alternatives and the result-language
    `approval` and `next_steps`, `scripts/generate_output_schemas.py`); else the envelope (045 FR-4)."""
    kind = TOOL_CLASSES[name].result
    envelope = envelope_schema(kind, contract)
    own = (load_output_schemas() if typed is None else typed).get(name)
    if own is None or envelope is None or kind != "object":
        return envelope
    return own


def apply_output_schemas(mcp: Any, contract: Optional[dict[str, Any]] = None,
                         typed: Optional[dict[str, dict[str, Any]]] = None) -> int:
    """Advertise each structured row's `outputSchema` (FR-4): its typed schema where the generated file has one (045
    follow-up, RL-1), else the envelope. Called by `build_server` AFTER `normalise_results`, which wraps only tools
    without an output schema: the other order would leave every tool unwrapped. A typed schema naming a tool with no
    row is a stale file and stops the build. Returns how many tools gained a schema."""
    typed = load_output_schemas() if typed is None else typed
    stale = sorted(set(typed) - set(TOOL_CLASSES))
    if stale:
        raise RuntimeError(f"output_schemas.json types tools with no row in TOOL_CLASSES: {stale}. Regenerate: "
                           "cd backend && python -m scripts.generate_output_schemas --write")
    manager = mcp._tool_manager  # noqa: SLF001
    count = 0
    for tool in manager.list_tools():
        schema = output_schema(tool.name, contract, typed)
        if schema is None:
            continue
        tool.fn_metadata.output_schema = schema
        tool.__dict__.pop("output_schema", None)  # the SDK caches it (`cached_property`, tools/base.py)
        count += 1
    return count
