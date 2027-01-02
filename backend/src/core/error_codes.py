"""miWorkbench's error codes: the one registry (train W-4; operator decision WB-ERROR-CODES-DOC, 2026-11-29).

An error code is the `code` of an HTTP error answer whose `detail` is an object: `{"detail": {"code": ..., ...}}`,
answered with a 4xx or 5xx status. `CODES` lists every code miWorkbench's routes send, with its status(es), a one-line
meaning and its route family. It is what a client (miAssist's `app_errors.yaml` guidance, its 5.6a test) keys on.

**Published.** The error-code document (`error_codes_document.DOCUMENT_FILENAME`, in `docs/schemas/`) is generated from
this module by
`src/api/error_codes_document.py` and pinned by `tests/unit/test_error_codes_document.py` (regenerate with
`MIWORKBENCH_WRITE_CONTRACTS=1` on that test). A new code is additive; removing or renaming one is breaking and needs a
v2 document. The answer contract (`answers_contract.CONTRACT_FILENAME`) is not changed by any of this.

**Held to the code.** `tests/unit/test_error_codes_registry.py` fails when a code is sent that is not here, or when a
code here is sent by nothing and is not marked `reserved`:

* the runtime check (`tests/support/error_code_check.py`, wired into the answer middleware): every error answer a
  `src.` route gives during the test session must carry a registered code, at a registered status;
* the static check (`tests/support/error_code_sites.py`): every site in `src/` that sets a code, resolved through
  constants, exception attributes and the helpers that carry a code from their caller, must name a registered code,
  and every literal status beside it must be registered; the scan fails closed on anything it cannot resolve;
* the WSP import's and scorer's own refusal tables (`wsp_import.REFUSALS`, `schemas.wsp_scoring.REFUSALS`), read
  live, must agree with this registry.

Not here: FastAPI's own 422 (its `detail` is a list, with no code; miAssist names that case `invalid_body` itself);
a string `detail`; the MCP server's `{"refused": <code>}` tool answers; codes inside a 2xx body (a report's `reasons`,
a stored `failure`). A sibling app's own refusal relayed by miWorkbench carries that app's code and is listed under
`RELAYED`, not here.

Code sites keep their literals: the guard holds them to this registry, so the 151 sites did not have to be rewritten
(W-3 finding item 5). `require(code)` returns a code by name and raises on an unregistered one, for a new site that
wants the registry in its own text.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Union


@dataclass(frozen=True)
class ErrorCode:
    statuses: tuple[int, ...]
    families: tuple[str, ...]
    meaning: str
    #: Why a listed code is sent by no route today (it stays listed so a consumer's key keeps its meaning).
    reserved: Optional[str] = None


@dataclass(frozen=True)
class Relay:
    """Another app's refusals that a miWorkbench route relays with that app's own code."""

    app: str
    #: The key and value every relayed `detail` carries, which tells a relayed code from one of miWorkbench's.
    marker: tuple[str, str]
    families: tuple[str, ...]
    meaning: str


#: Route or tool families, as a client groups them.
FAMILIES: dict[str, str] = {
    "approvals": "the approval gate and the approvals queue (`/api/v1/mcp/approvals`, every gated route)",
    "behaviours": "the behaviour catalogue, its versions, views, probe roles and probe families",
    "blends": "probe blend reports and suggested blends",
    "code rules": "operator code rules and their isolated runner",
    "datasets": "datasets and their rows",
    "detectors": "detector success reports, behaviour verdicts, breakdowns and cross-model comparisons",
    "gpu starts": "the GPU-start preflight: preconditions read before a GPU start's approval is filed or spent "
                  "(`/gpu-starts/preflight`, every gated GPU start)",
    "features": "SAE features, their labels and feature groups",
    "jlens": "J-Lens lenses: the Phase-0 gate, its overrides, weights identity, replication and every gated use "
             "(050)",
    "judge prompts": "the judge-prompt library, rubric imports and judge runs",
    "labeling": "labeling and the provider keys it uses",
    "math fixes": "ENH-018 corrections: steering documents, ranges, splits, recipes and stamps (057)",
    "models": "models, their files on disk and Hugging Face access",
    "probe datasets": "probe dataset views: registration, columns, archive and purge",
    "probe monitors": "probe training, evaluation, recalibration, scoring and backfills",
    "rules": "rule sets and rules evaluations",
    "saes": "SAEs and the cluster profiles bound to them",
    "settings": "runtime settings and stored settings",
    "spot checks": "session spot-checks against miServer",
    "steering": "steering tasks and multi-layer allocation",
    "system": "system routes (legacy-name reports)",
    "wsp": "weight-space programming: captures, bundles, scoring, experiments and candidate imports",
}

_SCORING_RESERVED = ("listed in the WSP scoring contract's refusal table (`miworkbench-wsp-scoring-v1.json`); "
                     "the scorer sends it in no path today")

RELAYED: dict[str, Relay] = {
    "miforge": Relay("miforge", ("decide_in", "miforge"), ("wsp",),
                     "miForge's own refusal of a weight-space experiment, relayed with miForge's code and status "
                     "(a 5xx from miForge is relayed as 409)"),
}


def _e(statuses: Union[int, tuple[int, ...]], families: Union[str, tuple[str, ...]], meaning: str,
       reserved: Optional[str] = None) -> ErrorCode:
    st = (statuses,) if isinstance(statuses, int) else tuple(statuses)
    fa = (families,) if isinstance(families, str) else tuple(families)
    return ErrorCode(tuple(sorted(st)), tuple(sorted(fa)), meaning, reserved)


_057_RESERVED = ("057 (ENH-018) push 057-A publishes it before any route sends it; the steering, capture, probe "
                 "and J-Lens routes send it once their phase is wired (057 FTASKS 5.0 to 11.0)")

CODES: dict[str, ErrorCode] = {
    "tokenization_missing": _e(409, "gpu starts", "the dataset has no tokenization for the job's model (and length); "
                               "tokenize it first (`next`: manage_tokenization create)"),
    "tokenization_not_ready": _e(409, "gpu starts", "the tokenization the job would read is queued, running or failed"),
    "model_not_ready": _e(409, "gpu starts", "the job's model is not ready (downloading, loading or failed)"),
    "dataset_not_ready": _e(409, "gpu starts", "the job's dataset is not ready (downloading, processing or failed)"),
    "layer_out_of_range": _e(409, "gpu starts", "a requested layer is outside the model's recorded depth"),
    "referenced_id_missing": _e(409, "gpu starts", "an id the GPU start names (model, dataset, SAE, extraction) does "
                                "not exist or is not usable"),
    "gpu_memory_exceeds_card": _e(409, "gpu starts", "the job needs more memory than the TOTAL of any card it may use"),
    "labeling_model_unavailable": _e(409, "gpu starts", "the local labeling model is not on disk and cannot be "
                                     "fetched from the Hub (missing, gated without access, or unreachable)"),
    "ALREADY_COMPUTING": _e(409, "features", "a feature-grouping run is already in progress for this extraction"),
    "NO_INDEX": _e(409, "features", "the feature-grouping index is not computed yet; compute it first"),
    "PROFILES_BOUND": _e(409, "saes", "cluster profiles are bound to this SAE; delete them or retry with force"),
    "PROTECTED_LABEL": _e(409, "features", "the feature has a protected enhanced label; pass override_protected"),
    "RESULT_BACKEND_TIMEOUT": _e(503, "steering", "the task result backend did not answer in time"),
    "STEERING_CIRCUIT_OPEN": _e(503, "steering", "steering is paused by its circuit breaker after repeated failures"),
    "acknowledgement_required": _e(409, "wsp", "importing this candidate needs an acknowledgement naming its verdict"),
    "agent_header_invalid": _e(400, "probe datasets", "the agent header is not a short lower-case name"),
    "agent_token_not_accepted": _e(422, ("approvals", "models"),
                                   "an agent may not send a token; the operator stores it in Settings"),
    # ENH-014 train review F1: a retired alias of a gated route refused every agent. Both aliases left with ENH-014's
    # removal (PW3 Q-E3 (a), ENH-015 train), so nothing sends it; reserved, because removing a code is breaking.
    "alias_needs_approval": _e(403, "approvals",
                               "a retired alias would skip its route's approval; call the route it names",
                               reserved="retired with the two delete aliases it guarded (PW3 Q-E3 (a), ENH-015 train): "
                                        "kept so the v1 document loses no code"),
    "already_linked": _e(409, "behaviours", "the view is already linked to this behaviour"),
    "ambiguous_model": _e(409, "detectors", "several models have a probe of this behaviour; name one"),
    "ambiguous_probe": _e(409, "detectors", "several probes of this behaviour exist on the model; name one"),
    "approval_filed_by_its_route": _e(422, "approvals",
                                      "this action is filed by its own route, not by the generic approvals route"),
    "approval_not_applicable": _e(422, "approvals", "an approval id was sent for a call that needs no approval"),
    "approval_operator_only": _e(403, "approvals", "approving or denying a request is the operator's alone"),
    "architecture_basis_unsupported": _e(422, "probe monitors",
                                         "the architecture cannot read this basis (the SAE-feature variant; 069 D069-6)"),
    "architecture_filter_unknown": _e(422, "probe monitors",
                                      "a probe list's architecture filter is not all, linear, nonlinear or a "
                                      "registered type; `accepted` lists the values"),
    "architecture_not_available": _e(422, "probe monitors",
                                     "the probe architecture is reserved or unknown (069 FR-069.2)"),
    "architecture_rule_unsupported": _e(422, "probe monitors",
                                        "a rule the probe architecture does not allow (attention for mlp; 069 D069-2)"),
    "blended_takes_one_strength": _e(422, "steering", "Blended mode sums one strength per feature; compare several in Compare mode"),
    "feature_layer_mismatch": _e(422, "steering", "a staged feature names a layer other than its SAE's"),
    "feature_out_of_range": _e(422, "steering", "a feature index is outside the SAE's width"),
    # 050 (ENH-016): recording a gate refuses what it cannot bind (FR-050.2 to FR-050.6).
    "jlens_band_report_missing": _e(409, "jlens", "no band report is stored for this lens; compute one first"),
    "jlens_band_report_seed_missing": _e(409, "jlens",
                                         "the stored band report records no control seed; recompute it"),
    "jlens_gate_replication_unbound": _e(409, "jlens", "a GO or GO-AT-LARGER-SCALE gate must cite a replication "
                                                       "report measured on this lens file"),
    "jlens_gate_replication_unknown": _e(409, "jlens", "no replication report with this id is stored for the lens"),
    "jlens_identity_unrecorded": _e(409, "jlens", "the lens records no weights identity; a gate record or an "
                                    "export needs one, so refit the lens, or record an acquired lens's identity "
                                    "(record_jlens_identity)"),
    # Gap G-M (2026-12-19): recording an acquired lens's weights identity.
    "jlens_identity_recorded": _e(409, "jlens", "the lens already records a weights identity; it is never "
                                  "overwritten (refit a lens fitted on other weights)"),
    # ENH-016 056 FR-3: importing a miForge-repaired J-Lens (`POST /jlens/wsp/candidates/import`).
    "jlens_wsp_bundle_unknown": _e(409, ("jlens", "wsp"), "the run's bundle is not a ready jlens_layers bundle of this "
                                                          "miWorkbench, or the lens it was cut from is gone"),
    "jlens_wsp_derived_id_taken": _e(409, ("jlens", "wsp"), "the derived lens id of this patch already exists; the "
                                                            "patch was imported before"),
    "jlens_wsp_model_missing": _e(409, ("jlens", "wsp"), "no model registered here is the repaired lens's model, so "
                                                         "it cannot be validated"),
    "jlens_wsp_parent_changed": _e(409, ("jlens", "wsp"), "the parent lens changed since the bundle was cut from it, "
                                                          "or no longer loads"),
    "jlens_wsp_validation_failed": _e(422, ("jlens", "wsp"), "the repaired lens fails a local validation class"),
    "jlens_identity_unreadable": _e(409, "jlens", "the lens's model weights cannot be read here (no model row, not "
                                    "downloaded, or no commit and none given), so no identity can be recorded"),
    "jlens_sweep_no_lens": _e(409, "jlens", "no usable J-lens resolves for the annotation sweep (none for the model, "
                                            "no serviceable validation, or not fitted at the SAE's layer); it never "
                                            "falls back to the logit lens"),
    "jlens_stale_lens": _e(409, "jlens", "the lens was fitted on other weights than the model loads now; refit it"),
    "jlens_ungated": _e(409, "jlens", "the lens has no open gate for this use (none, stale or NO-GO, or its identity "
                        "is unrecorded); record a gate or run under an override"),
    # ENH-016 051-B: the handoff export's refusals (POST /jlens/handoffs and build_jlens_handoff_task).
    "jlens_not_published": _e(409, "jlens", "the lens has no publication; publish it to the Hub before a handoff"),
    "jlens_publication_stale": _e(409, "jlens", "the latest publication is of another lens file, or recorded no Hub "
                                                "commit; publish this one"),
    "jlens_watchlist_incomplete": _e(409, "jlens", "a watchlist's scoring block lacks a field (named in `field`)"),
    "jlens_scoring_definition_unknown": _e(422, "jlens", "the scoring definition id is not in the closed registry"),
    "jlens_profile_unvalidated": _e(409, "jlens", "an intervention record is below rung 2 or not separated from "
                                                  "control; acknowledge it with a reason"),
    "jlens_profile_unknown": _e(404, "jlens", "no intervention record with this key describes the lens file"),
    "jlens_intervention_prompts_unknown": _e(404, "jlens", "no prompts are kept for this intervention run (made before "
                                                           "prompts were kept, deleted, or no such run)"),
    "jlens_intervention_record_unknown": _e(404, "jlens", "no intervention record with this key describes a current "
                                                          "lens file"),
    "jlens_too_many_prompts": _e(422, "jlens", "a run's kept prompts plus the added ones exceed 512"),
    "jlens_handoff_invalid": _e(422, "jlens", "the handoff breaks a contract rule (named in `rule`)"),
    "jlens_handoff_stale": _e(409, "jlens", "the stored handoff no longer describes its lens (changed or republished); "
                                            "export a new one"),
    # Hub profiles (operator 2026-12-18): publishing a handoff's profiles and watchlists beside the lens on the Hub.
    "jlens_hub_lens_mismatch": _e(409, "jlens", "the lens on the Hub is not the file this handoff's profiles bind "
                                                "(absent, or republished since); publish the lens, export again"),
    "jlens_hub_token_missing": _e(400, "jlens", "publishing to the Hub needs a token with write access; none was "
                                                "given and none is configured"),
    "jlens_hub_nothing_to_publish": _e(422, "jlens", "the handoff carries none of the documents asked for"),
    # ENH-016 053 (operator, 2026-12-10): merging layer-group fit parts (`POST /jlens/parts/merge`).
    # Train 3 fix A (2026-12-13): the two document-validation routes each read their own kinds.
    "jlens_document_wrong_route": _e(422, "jlens", "the document's kind is validated by the other document route "
                                     "(named in `route`): v2 artifacts by /jlens/documents/validate-v2, the rest by "
                                     "/jlens/documents/validate"),
    "jlens_merge_refused": _e(409, "jlens", "the parts cannot be merged: too few, one missing or unreadable, or a "
                                            "required recipe field unrecorded (named in `field`)"),
    "jlens_merge_mismatch": _e(409, "jlens", "the parts disagree on a recipe field or overlap in layers (named in "
                                             "`field`, each part's value in `values`); refit or leave one out"),
    "jlens_merge_invalid": _e(422, "jlens", "the merged artifact failed a CPU validation class; nothing was staged"),
    "jlens_part_exists": _e(409, "jlens", "a layer-group part is already kept under this part_label; choose another "
                                          "label or pass replace_part"),
    "jlens_part_being_written": _e(409, "jlens", "a queued or running fit writes or continues a part the merge names "
                                                 "(`parts`: label to task id, `task_ids`); wait for it or cancel it"),
    "jlens_staging_occupied": _e(409, "jlens", "the model's staging directory already holds a fit; re-validate it, "
                                               "or pass replace_staged"),
    # ENH-016 B5 (multi-lens slots): `POST /jlens/artifacts/{lens_id}/make-default`.
    "jlens_lens_in_use": _e(409, "jlens", "a J-lens task of this model is queued or running, so no lens of it may "
                                          "change slot now; wait for it or cancel it (`task_ids`)"),
    # 054 (ENH-016): swap demos, saved watchlists, calibration and judge-label import, refused before dispatch.
    "jlens_swap_multi_token_answer": _e(409, "jlens", "a swap-demo answer is not one token in the model's vocabulary "
                                                      "(the swap scores its first piece only); acknowledge it with "
                                                      "acknowledge_multi_token"),
    "jlens_swap_too_few_trials": _e(400, "jlens", "a swap-demo answer group has fewer trials than separation from the "
                                                  "control needs (`count`, `minimum`)"),
    "jlens_swap_basis_unknown": _e(400, "jlens", "a swap demo names a direction basis other than jacobian_pullback or "
                                                 "unembedding"),
    "jlens_pair_columns_missing": _e(400, "jlens", "the rows lack a required column (named in `missing`)"),
    "jlens_calibration_overlaps_selection": _e(400, "jlens", "the calibration rows overlap the rows used to choose "
                                                             "the concepts (`overlap`); calibrate on rows held apart"),
    "jlens_calibration_split_overlap": _e(400, "jlens", "a calibration row id sits in more than one split, or twice "
                                                        "(`row_ids`, `count`); fit and measurement rows must be apart"),
    "jlens_watchlist_stale": _e(409, "jlens", "the watchlist's latest version names another lens file than the lens "
                                              "holds now; add a version (it binds the current lens), then calibrate"),
    "jlens_session_rows_in_threshold_fit": _e(400, "jlens", "recorded session rows sit in threshold_fit (`count`); "
                                                            "they are only measured against"),
    "jlens_fpr_target_required": _e(400, "jlens", "a calibration needs a false-positive target in (0, 1)"),
    "jlens_calibration_scope_unsupported": _e(400, "jlens", "v1 calibrates scope 'all' with mean or max aggregation"),
    "jlens_source_kind_unknown": _e(400, "jlens", "a row source is inline, dataset or midataworks"),
    "jlens_source_empty": _e(400, "jlens", "the row source holds no rows"),
    "jlens_source_too_large": _e(400, "jlens", "the row source holds more rows than one run takes (`rows`, `limit`)"),
    "jlens_source_unknown": _e(400, "jlens", "the named dataset does not exist"),
    "jlens_midataworks_reader_pending": _e(400, "jlens", "reading a miDataworks version needs feature 052's reader; "
                                                         "pass the rows inline or as a downloaded dataset",
                                           reserved="retired by 054 (2026-12-14): a midataworks row source now reads "
                                                    "the version through 052's reader; kept so the v1 document loses "
                                                    "no code"),
    "jlens_source_set_kind_wrong": _e(422, "jlens", "the miDataworks version's split is not marked with the set kind "
                                                    "this action reads (minimal_pairs, watchlist_calibration or "
                                                    "annotation_labels)"),
    "jlens_watchlist_unknown": _e((400, 404), "jlens", "no saved watchlist has this id"),
    "jlens_artifact_unknown": _e((400, 404), "jlens", "no committed J-lens artifact has this identifier"),
    "jlens_lens_changed_since_queued": _e(409, "jlens", "the lens changed after the work was queued; queue it again"),
    "gate_ticket_missing": _e(409, "jlens", "work naming a lens reached the worker without the gate's ticket"),
    "jlens_override_lens_changed": _e(409, "jlens", "the lens changed after the override was requested; request it "
                                      "again so the operator decides on this lens"),
    "jlens_override_not_found": _e(404, "jlens", "no override grant has this approval id"),
    "jlens_override_reason_required": _e(422, "jlens", "an override needs a non-empty reason"),
    # 050 P4 task 4.5 (FR-050.7; suite agent 2026-12-09, option (c)): an agent's gate record goes to POST /gate-requests.
    "jlens_gate_record_needs_approval": _e(403, "jlens", "an agent's gate record waits for the operator: send it to "
                                           "POST /jlens/gate-requests (record_jlens_gate)"),
    # 050 P5 (FR-050.27, BR-102): every evaluation set of a replication run names a pinned dataset; sent by
    # POST /jlens/replication-runs (task 5.5) before the approval is filed.
    "jlens_replication_set_unpinned": _e((404, 409), "jlens", "an evaluation set names no dataset, or one downloaded without "
                                         "a recorded commit; download it pinned and name that dataset"),
    # ENH-016 B4 Part B: POST /jlens/fit with resume_from_part (registered on the train; B4 sent them unregistered).
    "jlens_fit_state_mismatch": _e((400, 409), "jlens", "the resumed part's saved state disagrees with this request "
                                   "(part_label, layers, weights or recipe); fit a new part or match the saved recipe"),
    "jlens_part_not_resumable": _e(409, "jlens", "the part has no saved fit state (fitted before resumable fits); "
                                   "refit it from scratch"),
    # ENH-016 053 FR-3: POST /jlens/fit refuses before dispatch when no detected card and host hold the fit in one
    # pass; `facts.plan` carries the figures and, when smaller groups fit, the group plan (`next`: one part fit per
    # group, then merge_jlens_parts).
    "jlens_fit_does_not_fit": _e(409, "jlens", "no detected card and host memory hold this fit in one pass; fit the "
                                 "layer groups the plan names (part_label each, then merge_jlens_parts), or free memory"),
    # ENH-016 055 (FR-1, FR-2, FR-4)
    "jlens_over_budget": _e(409, "jlens", "the decomposition or template-lens build is priced over its runtime budget "
                            "(price, budget and setting named); nothing was queued and no approval spent"),
    "jlens_unpriced": _e(409, "jlens", "no price can be stated for the request (the model's shape is unknown); it is "
                         "not started"),
    "jlens_corpus_band_revision_missing": _e(409, "jlens", "a tokenizer's resolved revision cannot be read, so the "
                                             "corpus band is not stored"),
    "jlens_comparison_no_concepts": _e(422, "jlens", "a steering comparison names no concepts, an empty strength grid "
                                       "or too few texts"),
    "jlens_replication_set_unknown": _e(422, "jlens", "an evaluation set name is not one of the reference's six, or "
                                        "is named twice"),
    # 052 (FR-052.2 to .11): fits and evaluation sets from miDataworks versions, and the overlap check.
    "jlens_manifest_invalid": _e(422, "jlens", "the version's manifest does not validate against the vendored schema "
                                 "(the JSON path is in `path`)"),
    "jlens_version_unpublished": _e(409, "jlens", "the miDataworks version is not published with a commit"),
    "jlens_sensitive_fit_corpus": _e(409, "jlens", "the version is sensitive, or states no sensitivity (read as "
                                     "sensitive); a lens fitted on it would be published"),
    "jlens_fit_corpus_unformable": _e(422, "jlens", "the version is not a fitting corpus: one split named `fit` with a "
                                      "`fit_corpus` mark and a `text` column"),
    "jlens_fit_corpus_too_small": _e(409, "jlens", "fewer fitting rows than the fit's floor of 100 (manifest_rows, "
                                     "usable_rows, minimum)"),
    "jlens_fit_params_conflict": _e(422, "jlens", "the request narrows the version's corpus (more prompts than its "
                                    "mark, or a narrower band)"),
    "jlens_version_not_downloaded": _e(409, "jlens", "the version's split is not downloaded here at its commit; "
                                       "download it (next)"),
    "jlens_version_rows_mismatch": _e(409, "jlens", "the downloaded split's rows differ from the manifest's"),
    "jlens_dataset_ambiguous": _e(422, "jlens", "the dataset has several splits or no `text` column; name `split` and "
                                  "`column`"),
    "jlens_eval_set_needs_version": _e(422, "jlens", "miDataworks is connected, so an evaluation set must be a "
                                       "`replication_eval` version, not a plain dataset"),
    "jlens_eval_set_unmarked": _e(422, "jlens", "the version has no split marked `replication_eval` for this "
                                  "evaluation set"),
    "jlens_eval_overlap": _e(409, "jlens", "evaluation rows overlap the lens's fitting corpus, or it cannot be "
                             "checked; acknowledge with a reason to run"),
    # ENH-015 FR-17: Connected clients (list, revoke, per-client keys) are the operator's, in the UI.
    "mcp_clients_operator_only": _e(403, "approvals", "connected MCP clients are listed, revoked and issued by the operator alone"),
    "mcp_client_not_found": _e(404, "approvals", "no connected MCP client has this id"),
    "approval_required": _e(403, "approvals", "this agent call needs an approved request id"),
    "approve_batch_duplicate_ids": _e(422, "approvals", "a batch approval lists an id more than once"),
    "approve_batch_no_settings_requests": _e(422, "approvals", "the queue holds no settings-change requests to batch",
                                             reserved="retired by ENH-006 D79 (train W-ENH014b): the queue now batches "
                                                      "its settings changes; kept so the v1 document loses no code"),
    "approve_batch_refused": _e(409, "approvals", "some ids are not waiting requests of that kind; nothing was approved"),
    "approve_batch_unknown_kind": _e(422, "approvals", "the batch kind is not one of the known kinds"),
    "artifacts_broken": _e(500, "detectors", "a stored artifact failed its integrity check and cannot be served"),
    "baseline_not_available": _e(409, "wsp", "the bundle has no fitted baseline of that kind"),
    "barrier_acceptance_active": _e(409, "probe monitors", "a steering acceptance for this barrier probe is already "
                                    "pending or running (070 FR-070.8)"),
    "barrier_acceptance_grid_invalid": _e(422, "probe monitors", "the alpha grid is empty, holds duplicates, or a value "
                                          "outside 0 < alpha <= 1, miServer's admissible range (070 FR-070.8)"),
    "barrier_acceptance_limits_required": _e(422, "probe monitors", "a steering acceptance needs both limits: "
                                             "capability_drop_max and refusal_rise_max (070 D070-11)"),
    "barrier_acceptance_not_barrier": _e(422, "probe monitors", "a steering acceptance needs a barrier_mlp probe "
                                         "with a stored head (070 FR-070.8)"),
    "barrier_acceptance_not_found": _e(404, "probe monitors", "no steering acceptance has this id"),
    "barrier_acceptance_view_invalid": _e(422, "probe monitors", "an acceptance view is missing, archived, or not an "
                                          "eval view (070 FR-070.8)"),
    "barrier_concept_column_unknown": _e(422, "probe monitors", "the barrier concept column is not a stored column "
                                         "snapshot of the training view (070 FR-070.2)"),
    "barrier_concept_without_rows": _e(422, "probe monitors", "a barrier concept value has no unsafe row in the "
                                       "training view, so its barrier would never see an unsafe token (070 FR-070.2)"),
    "behaviour_archived": _e((409, 422), ("behaviours", "blends", "spot checks"),
                             "the behaviour is archived; unarchive it first"),
    "behaviour_changes_identity": _e(422, "judge prompts",
                                     "a new version would judge another behaviour; clone the prompt instead"),
    "behaviour_exists": _e(409, "behaviours", "the behaviour is already catalogued; make a new version instead"),
    "behaviour_in_use": _e(409, "behaviours", "the behaviour is used by records; archive it instead of deleting"),
    "behaviour_not_catalogued": _e(422, "spot checks", "the behaviour is not catalogued"),
    "blend_fit_overlap": _e(422, "blends", "the blend-fit view is also named as a test view"),
    "blend_report_stale": _e(409, ("blends", "detectors"), "the blend report is stale; re-run it"),
    "broker_unavailable": _e(503, ("blends", "rules"), "the task broker is down; the task could not be queued"),
    "bundle_file_not_listed": _e(404, "wsp", "the file is not one of the bundle's files"),
    "bundle_kind_unsupported": _e(422, "wsp", "this probe kind has no bundle kind"),
    "bundle_not_found": _e(404, "wsp", "no such bundle"),
    "bundle_not_of_probe": _e(422, "wsp", "the bundle belongs to another probe"),
    "bundle_not_ready": _e(409, "wsp", "the bundle is not ready"),
    "bundle_request_invalid": _e(422, "wsp", "the bundle request names a view twice or in two roles"),
    "bundle_schema_invalid": _e(500, "wsp", "the bundle manifest miWorkbench built does not validate"),
    "bundle_sensitivity_stale": _e(409, "wsp", "the bundle's data sensitivity changed since it was built; rebuild it"),
    "bundle_sha256_mismatch": _e(409, "wsp", "the bundle_sha256 named is not this bundle's"),
    "calibration_array_unreadable": _e(409, "probe monitors", "a stored calibration array could not be read"),
    "calibration_arrays_disagree": _e(409, "probe monitors", "stored calibration arrays and their mask differ in size"),
    "calibration_mask_missing": _e(409, ("detectors", "probe monitors"),
                                   "the truncation mask for stored calibration scores is missing"),
    "calibration_misaligned": _e(500, "rules", "the probe's calibration negatives and positions differ in length"),
    "calibration_positions_not_recorded": _e(409, ("blends", "rules", "wsp"),
                                             "a calibration evaluation has no recorded row positions; re-evaluate"),
    "calibration_samples_differ": _e(409, "blends", "members' calibration evaluations used different sample sizes"),
    "calibration_set_missing": _e(409, "wsp", "a barrier_probe bundle holds no calibration set to read its structural "
                                              "bars and matched comparators on"),
    "calibration_view": _e(422, "behaviours", "the view is a calibration set and has no positive labels to confirm"),
    "calibration_view_needs_sample": _e(422, "probe monitors", "a calibration view is evaluated only on a sample"),
    "candidate_not_the_registered_patch": _e(409, "wsp", "a candidate head is not the run's registered patch (or the "
                                                         "run cannot be resolved through miForge)"),
    "candidate_outside_patch_limits": _e(422, "wsp", "a candidate head changes more entries than its limit"),
    "candidate_refused": _e(409, "detectors", "the candidate was refused at calibration and has no bar to serve"),
    "candidate_unknown": _e(422, "blends", "the name is not a candidate of this report"),
    "cap_exceeded": _e((422, 429), ("behaviours", "blends", "probe monitors"),
                       "the request is over a configured size or concurrency cap"),
    "capture_changed": _e(409, "wsp", "a held-out capture is not the one the bundle was sealed on"),
    "capture_concepts_missing": _e(409, "wsp", "a barrier probe's held-out set has unsafe rows but its view carries no "
                                               "readable snapshot of the probe's concept column"),
    "capture_not_ready": _e(409, "wsp", "the probe's held-out captures are missing or have not passed parity"),
    "capture_parity_failed": _e(409, "wsp", "a held-out capture failed its parity check"),
    "check_running": _e(409, "spot checks", "a spot-check of this behaviour is still running"),
    "code_rule_cases_failed": _e(422, "code rules", "the code's own cases fail in the runner; nothing was filed"),
    "code_rule_digest_mismatch": _e((409, 422), "code rules", "the code-rule document does not hash to the named sha"),
    "code_rule_document_missing": _e((409, 422), ("code rules", "rules"),
                                     "no document is held for a code rule the rule set names; send it inline"),
    "code_rule_in_within_n": _e(422, "rules", "within_n needs positions, and a code rule reports only a count"),
    "code_rule_invalid": _e(422, "code rules", "the code-rule document is not valid"),
    "code_rule_limit_below_floor": _e(409, "code rules", "a runner limit setting is below the runner contract's floor"),
    "code_rule_nondeterministic": _e(422, "code rules", "a case gave different answers on two runs; nothing was filed"),
    "code_rule_not_approved": _e(409, "code rules", "the code rule is not approved by the operator"),
    "code_rule_not_found": _e(404, "code rules", "no such code rule is stored"),
    "code_rule_operator_only": _e(403, "code rules", "approving or revoking operator code is the operator's alone"),
    "code_rule_params_invalid": _e(422, "rules", "a code-rule signal's params are refused by its document's schema"),
    "code_rule_positions_needed": _e(422, "rules", "this use of a code rule needs positions, which it cannot report"),
    "code_rule_unreferenced": _e(422, "code rules", "a code rule sent is named by no signal of the rule set"),
    "colliding_field": _e(422, "approvals", "a body field and a path or query field share a name"),
    "column_absent": _e((409, 422), ("probe datasets", "probe monitors", "rules"),
                        "the named column is not a column of the split"),
    "column_not_additive": _e(422, "probe datasets", "declared columns can be added, never removed or renamed"),
    "column_not_declared": _e(422, ("blends", "detectors"), "the column is not declared on the view"),
    "confirm_operator_only": _e(403, "behaviours", "confirming what a view's positive labels mean is the operator's"),
    "control_index_out_of_range": _e(422, "wsp", "control:<n> is at or above the run's control count",
                                     reserved=_SCORING_RESERVED),
    "control_not_the_seeded_permutation": _e(409, "wsp", "a control head is not the run's seeded permutation",
                                             reserved=_SCORING_RESERVED),
    "coverage_regressed": _e(409, "wsp", "a barrier candidate no longer covers an unsafe held-out row its parent "
                                         "covered (composed or for one sub-barrier); the import names the rows"),
    "dataset_gone": _e(409, "probe datasets", "the dataset behind the view is gone"),
    "dataset_identity_mismatch": _e(409, "detectors", "the probe was trained on another dataset version"),
    "dataset_not_found": _e(404, ("behaviours", "judge prompts", "wsp"), "no such probe dataset"),
    "dataset_version_unknown": _e(404, "detectors", "no registered view comes from that dataset version"),
    "decision_changed": _e(409, "probe monitors", "the probe's decision changed since the preview; preview again"),
    "default_prompt_missing": _e(409, "judge prompts", "no prompt was named and the default is not in the library"),
    "definition_weights_absent": _e(404, "probe monitors", "the probe's built definition has no weights file: a "
                                    "v1 (linear) definition, or none built yet (069 FR-069.12)"),
    "definition_weights_mismatch": _e(409, "probe monitors", "the stored weights file's SHA-256 differs from the one "
                                      "its definition states; build again (069 FR-069.12)"),
    "derived_bars_not_recuttable": _e(409, "probe monitors",
                                      "derived bars cannot move: their negatives were never stored"),
    "download_gone": _e(409, "probe monitors", "the downloaded dataset behind the view is gone"),
    "editor_endpoint_unknown": _e(422, "wsp", "miForge has no editor endpoint by that id"),
    "empty_system_prompt": _e(422, "judge prompts", "the judge's instructions are empty"),
    "empty_title": _e(422, "judge prompts", "the prompt has no title"),
    "engine_error": _e(409, "blends", "the blend engine could not fit or calibrate the blend"),
    "environment_operator_only": _e(403, "settings", "runtime settings are the operator's; an agent files a request"),
    "evaluation_artifacts_broken": _e(500, "probe monitors", "an evaluation's stored score arrays failed a check"),
    "evaluation_not_found": _e(404, "probe monitors", "no such evaluation of this probe"),
    "evaluation_positions_not_recorded": _e(409, "wsp", "no recorded held-out evaluation of this probe there"),
    "exclude_view_not_found": _e(404, "probe monitors", "an excluded probe dataset view does not exist"),
    "exclude_view_unreadable": _e(422, "probe monitors", "an excluded view's rows could not be read"),
    "exclusion_shortfall": _e(422, "probe monitors", "too few rows remain once the excluded rows are left out"),
    "experiment_documents_mismatch": _e(409, "wsp", "miForge served another run or bundle than the experiment's"),
    "experiment_import_in_progress": _e(409, "wsp", "an import of this experiment is already running"),
    "experiment_not_awaiting_evaluation": _e(409, "wsp", "only a candidate with no verdict is evaluated"),
    "experiment_filter_required": _e(422, "wsp", "an experiment list names a probe, a J-Lens, a miForge run id or a candidate id"),
    "experiment_not_found": _e(404, "wsp", "no such experiment"),
    "experiment_not_rescorable": _e(409, "wsp", "only a candidate with an answered verdict is re-scored"),
    "experiment_has_no_run": _e(409, "wsp", "the experiment has no miForge run to submit a program like"),
    "rescore_settings_missing": _e(422, "wsp", "a re-score changes at least one evaluation setting"),
    "rescore_not_sent": _e(503, "wsp", "the re-score could not be recorded or sent to the worker; nothing ran"),
    "support_kind_invalid": _e(422, "wsp", "a submitted program's support set is practice or practice_train"),
    "experiment_not_verdicted": _e(409, "wsp", "only a verdicted candidate is imported"),
    "experiment_not_jlens": _e(409, "wsp", "the experiment is not on a J-Lens bundle; import it as a probe"),
    "external_endpoint_needs_not_sensitive": _e(409, "wsp", "only a not-sensitive bundle may reach an external editor"),
    "family_export_blocked": _e(409, "behaviours", "blockers stop the family export; nothing was exported"),
    "field_unknown": _e(422, "rules", "a rule-set output names a field that does not exist"),
    "form_unavailable": _e(422, "rules", "a signal's form is not in this engine"),
    "function_not_declared": _e(422, ("code rules", "rules"), "a case names a function the document does not declare"),
    "gpu_memory_insufficient": _e(409, "wsp", "no card has the memory the capture needs now"),
    "hash_mismatch": _e(422, "judge prompts", "the document's text does not hash to its stated hash"),
    "head_ceiling_unknown": _e(422, "probe monitors", "no probe_definition_max_bytes setting and no readable "
                               "checkpoint weights bound the probe head (069 D20)"),
    "head_shape_mismatch": _e(422, "wsp", "a head's tensors do not match the parent's shapes"),
    "head_tensors_required": _e(422, "wsp", "a candidate head carries no tensors"),
    "head_too_large": _e(422, "probe monitors", "the probe definition (JSON and weights file) exceeds the ceiling: "
                         "the model's weight bytes or probe_definition_max_bytes (069 D20)"),
    "heldout_history_unreadable": _e(409, "wsp", "an earlier bundle's rows can no longer be read"),
    "heldout_overlaps_practice": _e(409, "wsp", "the training view is a held-out split and cannot give practice rows"),
    "heldout_ref_mismatch": _e(422, "wsp", "heldout_ref must equal the bundle's exactly"),
    "heldout_reused": _e(409, "wsp", "held-out rows were already used by an earlier bundle of this probe"),
    "wsp_phase_not_enabled": _e(409, "wsp", "this probe's weight-space bundle kind is switched off; the answer names "
                                            "the setting (wsp_mlp_enabled or wsp_barrier_enabled) that turns it on"),
    "heldout_set_head_budget_exhausted": _e(409, "wsp", "a held-out set would be read by too many distinct heads"),
    "heldout_uses_unavailable": _e(503, "wsp", "miForge's held-out uses could not be read; nothing was queued"),
    "invalid_answer_form": _e(422, "judge prompts", "the answer form is not valid"),
    "invalid_behaviour": _e(422, "judge prompts", "the behaviour key is not well formed"),
    "invalid_endpoint": _e(422, "judge prompts", "the judge endpoint is not valid"),
    "invalid_field": _e(422, ("behaviours", "blends", "detectors", "probe datasets", "probe monitors", "rules"),
                        "a request field is not valid (the answer names the field)"),
    "invalid_field_map": _e(422, "judge prompts", "the field map names targets that are not placeholders"),
    "invalid_key": _e(422, "behaviours", "the behaviour key is not well formed"),
    "invalid_max_chars": _e(422, "judge prompts", "max_chars is outside the allowed range"),
    "invalid_name": _e(422, "judge prompts", "the prompt name is not well formed"),
    "invalid_template": _e(422, "judge prompts", "the prompt template is not valid"),
    "invalid_version": _e(422, "judge prompts", "the document's version is not a whole number from 1"),
    "key_mismatch": _e(422, "behaviours", "the probe detects another behaviour than this one"),
    "key_not_for_this_host": _e(422, "labeling", "the stored OpenAI key is not bound to this endpoint's host"),
    "labels_disagree": _e(409, "blends", "two members' labels differ on a view"),
    "layer_meaning_changed": _e(409, "probe monitors",
                                "the artefact's layer numbers no longer mean what they did; record it again"),
    "legacy_names_store_unavailable": _e(503, "system", "the legacy-name report store is not available"),
    "lengths_not_recoverable": _e(409, "probe monitors", "a per-length table cannot be re-scored: lengths were not kept"),
    "member_identity_missing": _e(409, "detectors", "members have no detector digest (no built definition)"),
    "member_not_in_family": _e(422, "behaviours", "named probes do not exist or do not carry the behaviour key"),
    "member_retired_or_deleted": _e(409, "blends", "the report named members now retired or deleted"),
    "member_scores_constant": _e(422, "blends", "a member's blend-fit scores have zero spread"),
    "member_scores_missing": _e(409, "blends", "members have no stored per-row scores on a view the blend needs"),
    "members_incompatible": _e(422, "blends", "the members differ in a way a blend cannot combine"),
    "members_misaligned": _e(409, "blends", "a member kept too few of the rows every member scored"),
    "members_too_few": _e(422, "blends", "a blend needs at least two members"),
    "midataworks_error": _e(502, "judge prompts", "miDataworks answered with an error"),
    "midataworks_not_connected": _e(503, ("judge prompts", "jlens"), "miDataworks is not connected to this miWorkbench"),
    "midataworks_unreachable": _e(502, ("judge prompts", "jlens"), "miDataworks did not answer"),
    "midataworks_not_found": _e(404, "jlens", "miDataworks has no such version or set"),
    "miforge_not_configured": _e(503, "wsp", "miForge is not configured (MIFORGE_API_URL is not set)"),
    "miserver_not_configured": _e(503, "jlens", "miServer is not connected (MISERVER_API_URL is not set)"),
    "miserver_unreachable": _e(502, "jlens", "miServer did not answer"),
    "miserver_refused": _e((404, 409, 413, 422, 502, 507), ("jlens", "probe monitors"),
                           "miServer refused the request; its own code is in `miserver_code` (e.g. "
                           "JLENS_PROFILE_ACTIVE, JLENS_WRITE_SCOPE_UNSUPPORTED, PROBE_HEAD_SIZE_MISMATCH, "
                           "PROBE_HEAD_TOO_LARGE, PROBE_HEAD_TENSOR_MISMATCH, INSUFFICIENT_STORAGE); a probe send's "
                           "`step` names the file (import | weights | steer_parity)"),
    "miserver_send_failed": _e(502, "probe monitors", "the send of a probe definition, its weights file or a "
                               "barrier's steer-parity file to miServer failed in transport; `step` (import | weights "
                               "| steer_parity) and `bytes_sent` say where (069 FR-069.21, 070)"),
    "miforge_unavailable": _e(503, "wsp", "miForge could not be reached"),
    "millm_unavailable": _e(503, "spot checks", "miServer is not reachable for the spot-check (frozen name, DR-60)"),
    "mismatch": _e(422, "approvals", "the approved request does not match this call's route or payload"),
    "missing_evaluation": _e(409, "rules", "the probe has no evaluation of the view with recorded positions"),
    "mixed_sae_within_layer": _e(422, "steering", "one layer's features reference more than one SAE"),
    "model_ambiguous": _e(422, ("jlens", "steering"), "several models match this name, repository id or lens id; "
                                                    "name one by id"),
    "model_files_not_on_disk": _e(409, "models", "the model's files are not on disk; download it again"),
    "model_not_downloaded": _e(409, "probe monitors", "the model is not downloaded on this deployment"),
    "model_not_found": _e(404, ("probe monitors", "steering"), "no such model"),
    "model_required": _e(422, "behaviours", "the family has members on several models; name one"),
    "name_exists": _e(409, "judge prompts", "a judge prompt by that name already exists"),
    "no_behaviour": _e(409, "rules", "the probe names no behaviour"),
    "no_calibration_array": _e(409, "probe monitors", "the probe has no stored calibration negatives"),
    "no_calibration_view": _e(409, ("detectors", "probe monitors", "rules"), "the probe has no calibration view"),
    "no_change": _e(422, "behaviours", "the text equals the current version's; nothing to version"),
    "no_primary_probe": _e(422, "spot checks", "the behaviour has no primary probe"),
    "no_probe": _e(404, "detectors", "no probe of the behaviour exists yet"),
    "no_rule_set": _e((409, 422), ("blends", "detectors", "rules"), "no rule set is available where one is needed"),
    "no_suggested_blend": _e(404, "blends", "no suggested blend for the behaviour on that model"),
    "no_token": _e(401, "behaviours", "no Hugging Face token was given or stored"),
    "not_a_probe": _e(404, "blends", "the id is a blend report, not a probe"),
    "not_archived": _e(409, "probe datasets", "only an archived view can be deleted permanently"),
    "not_found": _e(404, ("behaviours", "blends", "detectors", "judge prompts", "probe datasets", "rules", "spot checks"),
                    "the named resource does not exist"),
    "not_linked": _e(404, "behaviours", "the view has no explicit link to the behaviour"),
    "not_nfc": _e(422, "rules", "a string in the rule set is not Unicode NFC"),
    "not_running": _e(409, "spot checks", "the spot-check is no longer running"),
    "not_this_behaviours_task": _e(404, "behaviours", "the task is not a family score of this behaviour"),
    "not_this_probes_task": _e(404, "probe monitors", "the task is not a score of this probe"),
    "nothing_changed": _e(422, "judge prompts", "the new version would send exactly what the old one sends"),
    "nothing_to_import": _e(409, "wsp", "the run has no candidate to import"),
    "operator_or_service_only": _e(403, "wsp", "an agent caller may not use this route"),
    "over_cap": _e(422, ("behaviours", "detectors", "probe datasets", "rules"), "a page or list size is over its cap"),
    "parent_tensors_not_accepted": _e(422, "wsp", "a parent or baseline head may not carry tensors"),
    "patch_base_mismatch": _e(409, "wsp", "the run's bundle or parent is not this miWorkbench's"),
    "patch_chain_unresolved": _e(409, "wsp", "a chained patch is imported only on top of the patch it names"),
    "patch_hash_mismatch": _e(422, "wsp", "the patch is not the run's (a hash differs)"),
    "patch_malformed": _e(422, "wsp", "the patch or its arrays are malformed"),
    "patch_outside_limits": _e(422, "wsp", "the patch changes tensors that are not editable"),
    "pattern_refused": _e(422, "rules", "a signal's pattern is refused"),
    "pattern_too_large": _e(422, "rules", "a signal's compiled pattern is over its memory cap"),
    "persistence_mismatch": _e(500, "wsp", "the imported candidate did not read back as written; rolled back"),
    "persistence_mismatch_arithmetic_differs": _e(409, "wsp", "this host's arithmetic differs; re-score here first"),
    "persistence_reference_missing": _e(409, "wsp", "no score call scored exactly these tensors"),
    "positions_not_recorded": _e(409, ("detectors", "probe monitors"), "the evaluation has no recorded row positions"),
    "positions_not_recoverable": _e(409, "probe monitors", "no contract window reproduces the run's scope"),
    "positive_from_required": _e(422, "judge prompts", "say which rating and above means the behaviour is present"),
    "positive_verdicts_required": _e(422, "judge prompts", "say which verdicts mean the behaviour is present"),
    "practice_capture_mismatch": _e(409, "wsp", "the run's practice capture files are gone or differ"),
    "precision_mismatch": _e(409, "probe monitors", "the request's precision differs from the probe's capture"),
    "primary_exists": _e(409, "behaviours", "the behaviour already has a primary probe"),
    "primary_not_armed": _e(422, "spot checks", "the primary probe is not armed in miServer"),
    "primary_sets_unknown": _e(422, "wsp", "name one or more of the bundle's held-out sets as primary"),
    "probe_dataset_archived": _e(409, ("judge prompts", "probe datasets"), "the probe dataset view is archived"),
    "probe_not_found": _e(404, ("behaviours", "detectors", "probe monitors", "rules", "wsp"), "no such probe"),
    "prompt_archived": _e((409, 422), ("judge prompts", "spot checks"), "the judge prompt version is archived"),
    "prompt_behaviour_mismatch": _e(422, "spot checks", "the prompt judges another behaviour"),
    "prompt_changed": _e(409, "spot checks", "the judge prompt changed since it was chosen"),
    "prompt_locked": _e(409, "judge prompts", "the prompt has been used by runs; make a new version instead"),
    "prompt_not_found": _e(404, "spot checks", "no such judge prompt"),
    "prompt_template_ambiguous": _e(422, "steering", "several prompt templates share this name; name one by id"),
    "prompt_template_not_found": _e(404, "steering", "no prompt template has this id or name"),
    "prompts_empty": _e(422, "steering", "the staged setup has no non-empty prompt"),
    "prompts_required": _e(422, "steering", "a staged setup names exactly one of a prompt template or prompts"),
    # ENH-014 PW3b (047b TD-4): the deprecated bulk route refused an agent a checkpoint-pruning key. The bulk route left
    # with ENH-014's removal (PW3 Q-E3 (a), ENH-015 train); reserved, because removing a code is breaking.
    "prune_policy_needs_approval": _e(403, "settings", "a checkpoint-pruning setting waits for the operator's approval; "
                                                    "set it with PUT /settings, which files the request",
                                      reserved="retired with PUT /settings/bulk, the one route that sent it (PW3 Q-E3 "
                                               "(a), ENH-015 train): kept so the v1 document loses no code"),
    "purge_blocked": _e(409, "probe datasets", "the view is still used; its blockers are listed"),
    "purge_operator_only": _e(403, "probe datasets", "permanent delete is the operator's alone"),
    "purge_raced": _e(409, "probe datasets", "the view changed during the purge; nothing was deleted"),
    "reason_required": _e(422, "code rules", "a decision on operator code needs a reason"),
    "render_mismatch": _e(409, "probe monitors", "the probe's render differs from the one it was captured with"),
    "report_in_use": _e(409, "blends", "the report backs the current suggested blend"),
    "report_not_done": _e(409, "blends", "the blend report has not completed"),
    "report_not_of_behaviour": _e(422, ("behaviours", "blends", "detectors"), "the report is of another behaviour"),
    "rows_moved": _e(409, "probe monitors", "the view's rows moved since the evaluation; its rows cannot be joined"),
    "rows_not_on_disk": _e(409, "datasets", "the dataset's rows are not on disk"),
    "rows_pruned": _e(409, "blends", "the report's per-row values were pruned"),
    "rows_unreadable": _e(422, "judge prompts", "the view's rows could not be read"),
    "rubric_field_unmapped": _e(422, "judge prompts", "the rubric uses a field with no mapping"),
    "rubric_messages_unsupported": _e(422, "judge prompts", "only one system and one user message can be imported"),
    "rubric_no_system": _e(422, "judge prompts", "the rubric has no system message"),
    "rubric_not_found": _e(404, "judge prompts", "miDataworks has no such rubric"),
    "rubric_parser_unsupported": _e(422, "judge prompts", "the rubric's parser has no mapping"),
    "rubric_style_unsupported": _e(422, "judge prompts", "only binary and pointwise rubrics can be imported"),
    "rubric_unmappable": _e(422, "judge prompts", "the rubric cannot be mapped to a judge prompt"),
    "rule_choice_omits_recommendation": _e(422, "probe monitors",
                                           "the run omits a recommended rule without an acknowledgement"),
    "rule_set_behaviour_mismatch": _e(422, "rules", "the rule set is for another behaviour"),
    "rule_set_cases_failed": _e(422, "rules", "the rule set's own cases fail on this engine"),
    "rule_set_digest_mismatch": _e(422, "rules", "the rule set does not hash to the named digest"),
    "rule_set_invalid": _e(422, "rules", "the rule set document is not valid"),
    "rule_set_missing": _e((409, 500), ("detectors", "rules"), "the rule set named is not stored here"),
    "rule_set_not_listed": _e(422, "probe datasets", "the rule set is not in the manifest's rule-set listing"),
    "rule_set_unresolvable": _e(503, "rules", "the rule set could not be read from miDataworks; send it inline"),
    "rule_signal_error": _e(422, "rules", "a signal failed on this input"),
    "rule_verdicts_missing": _e(409, "blends", "the rule set's verdicts are not cached for some views"),
    "rules_spend_budget": _e(422, "rules", "the rules alone flag too many calibration negatives for the target"),
    "run_document_invalid": _e(422, "wsp", "the run document is not valid"),
    "run_gone": _e(409, ("probe monitors", "rules"), "the probe's run row is gone"),
    "run_not_evaluated": _e(409, "wsp", "the run has no verdict"),
    "run_sha256_mismatch": _e(422, "wsp", "run_sha256 does not reproduce from the document"),
    "runner_contract_unknown": _e(422, "rules", "a code rule names a runner format this engine does not serve"),
    "runner_refused_cases": _e((422, 503), "code rules", "the runner could not run the code's own cases"),
    "runner_unavailable": _e(409, ("blends", "code rules"), "this miWorkbench has no operator-code runner"),
    "running": _e(409, "spot checks", "cancel the spot-check before deleting it"),
    "sae_ambiguous": _e(422, "steering", "several SAEs share this display name; name one by id"),
    "sae_has_no_layer": _e(422, "steering", "the SAE records no layer, so the Steering page cannot steer it"),
    "sae_layer_mismatch": _e(422, "steering", "a feature is routed to an SAE trained on another layer"),
    "sae_format_unsupported": _e(422, "saes", "the published SAE's class or hook has no exact form in miWorkbench"),
    "sae_model_mismatch": _e((409, 422), ("gpu starts", "saes", "steering"), "the SAE belongs to another model than the one named"),
    "sae_not_found": _e(404, "steering", "no SAE has this id or display name (a staged steering setup)"),
    "sae_not_ready": _e((409, 422), ("gpu starts", "steering"), "the SAE is not ready (still downloading, converting or failed)"),
    "sae_records_no_model": _e(422, "steering", "the SAE records no model row; name the model"),
    "patch_ref_sha256_mismatch": _e(409, "wsp", "a score head's patch_ref edit.npz is not its patch_sha256"),
    "patch_ref_unavailable": _e(503, "wsp", "a score head names patch_ref and miForge cannot serve the patch file"),
    "score_timeout": _e(503, "wsp", "the score call ran past its timeout; nothing was recorded"),
    "scorer_busy": _e(429, "wsp", "a score call is running; retry shortly"),
    "settings_operator_only": _e(403, "settings", "this setting is the operator's; an agent cannot change it"),
    "size": _e(422, "spot checks", "the spot-check size is out of range"),
    "span_needs_text": _e(422, "probe monitors", "a span column's row is not plain text"),
    "span_out_of_range": _e(422, "probe monitors", "a span lies outside its row's text"),
    "span_unreadable": _e(422, "probe monitors", "a span cell cannot be read as offsets"),
    "split_changed": _e(409, "rules", "the view's split changed since it was registered"),
    "spot_check_pin_operator_only": _e(403, "probe monitors", "keeping or releasing a spot-check's recorded text is the operator's alone"),  # ENH-014 PW3a
    "staged_setup_not_found": _e(404, "steering", "no staged steering setup has this id"),
    "stale_base_version": _e(409, "behaviours", "the base version is not the current one; read it again"),
    "sub_question_mismatch": _e(422, "probe monitors", "the evaluation view answers another sub-question"),
    "sub_question_not_declared": _e(422, "probe monitors", "the behaviour version does not declare that sub-question"),
    "sub_question_undeclared": _e(422, "probe monitors", "the behaviour is not catalogued, so declares no sub-question"),
    "target_fpr_invalid": _e(422, "probe monitors", "the target false-positive rate is not valid"),
    "target_fpr_unaffordable": _e(422, "probe monitors", "the negatives cannot express that false-positive rate"),
    "test_view_is_member_training_view": _e(422, "blends", "a test view is a member probe's training view"),
    "token_rejected": _e(401, "behaviours", "Hugging Face rejected the token"),
    "too_many_heads": _e(422, "wsp", "the score call carries more heads than allowed"),
    "too_many_saes": _e(422, "steering", "the allocation references more SAEs than the cap"),
    "too_many_values": _e(422, "probe datasets", "a grouping column has more distinct values than allowed"),
    "training_view_unconfirmed": _e(422, "behaviours", "the probe's training view's labels are not confirmed"),
    "truncation_backfill_mismatch": _e(409, "probe monitors", "the evaluation's stored arrays are not aligned"),
    "truncation_backfill_unavailable": _e(409, "probe monitors", "the evaluation predates the arrays a backfill needs"),
    "union_not_measured": _e(409, "detectors", "the union has no realised false-positive rate"),
    "union_over_budget": _e(409, "detectors", "the union fires over its target; acknowledge to export"),
    "unknown_body_field": _e(422, "approvals", "the body names a field the route does not declare"),
    "unknown_legacy_name": _e(422, "system", "the reported name is not a legacy name"),
    "unknown_query_field": _e(422, "approvals", "the query names a field the route does not declare"),
    "unknown_reporter": _e(422, "system", "the reporter is not a known app"),
    "unsafe_integer": _e(422, "rules", "the document cannot be canonicalised (an integer is out of the safe range)"),
    "validation_failed": _e(422, "wsp", "the experiment request is not valid"),
    "validator_params_invalid": _e(422, "rules", "a validator's parameters are refused"),
    "validator_unknown": _e(422, "rules", "a validator is not in this engine"),
    "version_exists": _e(409, "judge prompts", "that version already exists with different content"),
    "version_immutable": _e(409, "behaviours", "a published version cannot be changed; make a new one"),
    "version_not_found": _e(404, ("detectors", "probe monitors"), "the behaviour has no such version"),
    "veto_scope_needs_verdict_kind": _e(422, ("blends", "detectors"),
                                        "a veto scoped to some members needs a verdict-kind candidate"),
    "veto_scope_not_members": _e(422, "blends", "veto_scope names probes that are not members"),
    "view_ambiguous": _e(422, "blends", "several views have that role; name one"),
    "view_archived": _e(409, "blends", "a view the blend needs is archived"),
    "view_gone": _e(409, "probe monitors", "the view the evaluation ran on is gone"),
    "view_missing": _e(422, "blends", "no unarchived view has the needed role"),
    "view_not_found": _e(404, ("detectors", "wsp"), "no such view"),
    "view_not_in_report": _e(422, "blends", "the view is not one of the report's views"),
    "windows_scored_nothing": _e(409, "probe monitors", "re-scoring the windows produced no thresholds"),
    "wrong_format": _e(422, "judge prompts", "the document is not in the expected format"),
    # 056 (ENH-016): the J-Lens WSP export. The route refuses the first four before queueing; the build and capture
    # jobs fail their row with the rest (the bundle row's `error`, and the task's failure).
    "lens_layers_not_fitted": _e(422, "wsp", "a named layer has no matrix in the lens"),
    # The held-out choice of a J-Lens bundle (`heldout_sets`, 025 8.2's poetry rerun), refused before anything queues.
    "heldout_sets_empty": _e(422, "wsp", "heldout_sets names no set; omit it for the default"),
    "heldout_set_is_practice": _e(422, "wsp", "a named held-out set is a practice set"),
    "heldout_sets_unknown": _e(422, "wsp", "a named held-out set is not a known evaluation set"),
    "watchlist_version_not_found": _e(404, "wsp", "no watchlist version has that id"),
    "watchlist_of_another_lens": _e(422, "wsp", "the watchlist version was built on another lens"),
    "watchlist_required": _e(422, "wsp", "a jlens_watchlist bundle names a watchlist version"),
    "watchlist_not_calibrated": _e(409, "wsp", "a concept of the watchlist version has no threshold yet"),
    "watchlist_token_empty": _e(422, "wsp", "a concept token tokenises to nothing"),
    "final_norm_not_rms": _e(409, "wsp", "the model's final norm is not rms(x) * gain, so miForge cannot restate it"),
    "lens_file_unreadable": _e(409, "wsp", "the lens file did not deserialise"),
    "bundle_tensor_dtype_unsupported": _e(409, "wsp", "a tensor's dtype has no bundle dtype"),
    "bundle_format_refused": _e(500, "wsp", "a bundle file is not safetensors, .npy, .json or raw floats"),
    "practice_row_empty": _e(409, "wsp", "a practice row has no tokens"),
    # 056 (operator 2026-12-20): a watchlist bundle's thresholds are re-cut in miForge's units on the version's
    # calibration rows; the route refuses the first two before queueing, the builder the third.
    "watchlist_calibration_rows_required": _e(422, "wsp", "a jlens_watchlist bundle names its version's calibration "
                                                          "rows (calibration_source)"),
    "watchlist_calibration_rows_mismatch": _e((409, 422), "wsp", "the calibration rows named are not the version's "
                                                                 "calibration record's rows (409), or they hold no "
                                                                 "threshold_fit negatives to re-cut on (422)"),
    "watchlist_thresholds_unconverted": _e(500, "wsp", "a watchlist's thresholds were not re-cut in the bundle's "
                                                       "units"),
    # 057 (ENH-018) FTDD section 8: the "math fixes" family. Published in push 057-A before any route sends them
    # (writers off). Seven are raised by the steering-document reader and the encode loader
    # (`services/steering_scope.py`, `services/sae_loading.py`), which no route calls yet; all ten stay `reserved`
    # until phases B and C wire a route that answers with them (review M2).
    # 057 FTASKS 11.3: sent by `POST /probe-monitors/runs` (`split_audit_for`) and by `start_probe_training_run`.
    "group_leak": _e(409, "math fixes", "an evaluation or calibration view shares a group or exact text with training"),
    "layout_not_supported": _e(422, "math fixes", "the hidden-state layout is not one the steering hooks can steer"),
    # 057 phase 10 (FR-057.25/.26): sent by the J-Lens publish, handoff and document routes.
    "recipe_field_missing": _e(409, "math fixes", "a lens config lacks target_layer or a position field"),
    "sae_config_incomplete": _e(409, "math fixes",
                                "a TopK SAE without a recorded k, or a config missing a field its encode needs", reserved=_057_RESERVED),
    "sensing_threshold_missing": _e(409, "math fixes", "a capture layer has no probe maximum to set its threshold from", reserved=_057_RESERVED),
    "steering_scope_not_expressible_in_v1": _e(409, "math fixes", "a v1 document cannot carry a scope other than all"),
    "steering_scope_not_supported": _e(422, "math fixes",
                                       "the steering scope is unknown or reserved (image_token until 065)"),
    "steering_sign_conflict": _e(422, "math fixes", "a v2 member's sign disagrees with the sign of its strength"),
    "steering_strength_out_of_range": _e(422, "math fixes",
                                         "a member's |strength| times intensity_range[1] exceeds the bound of 300"),
    "steering_unit_not_supported": _e(422, "math fixes",
                                      "the strength unit is not raw_decoder_absolute (residual_norm_relative is "
                                      "reserved until 065)"),
}


class UnregisteredErrorCode(KeyError):
    """A code `require` was asked for that `CODES` does not list."""


def require(code: str) -> str:
    """`code`, when it is registered; else `UnregisteredErrorCode`. For a site that names its code through the
    registry."""
    if code not in CODES:
        raise UnregisteredErrorCode(f"{code!r} is not a registered miWorkbench error code (src/core/error_codes.py)")
    return code


def relay_of(detail: dict) -> Optional[Relay]:
    """The relay a refusal's `detail` comes from (by its marker), or None for one of miWorkbench's own."""
    for relay in RELAYED.values():
        key, value = relay.marker
        if detail.get(key) == value:
            return relay
    return None
