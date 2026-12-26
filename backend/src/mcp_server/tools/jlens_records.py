"""Feature 054 (ENH-016) tools, category `jlens`: saved watchlists and calibration, the swap demonstration, and the
judge-label import. Each tool is one route of `api/v1/endpoints/jlens_records.py` (UI parity: the J-Lens page's
Watchlist, Swap demonstration and Calibration cards, and the disagreement queue's judge section).
"""

from typing import Annotated, Any, Dict, List, Literal, Optional, Union

from mcp.server.mcpserver import MCPServer
from pydantic import Field

from ..client import MiWorkbenchClient
from ..config import MCPSettings
from .jlens import GPU_PARAMETER

SOURCE_DESCRIPTION = (
    "Where the rows come from: {\"kind\": \"inline\", \"rows\": [...]} | {\"kind\": \"dataset\", \"dataset_id\": ..., "
    "\"split\": ...} (a downloaded miWorkbench dataset with the same columns) | {\"kind\": \"midataworks\", "
    "\"version_id\": ..., \"split\": ...} (a published miDataworks version: the split marked minimal_pairs, "
    "watchlist_calibration or annotation_labels for this action, named when several are marked, downloaded here at "
    "the publish commit - refused jlens_version_not_downloaded with next download_dataset otherwise; "
    "midataworks_not_connected when miDataworks is not configured)"
)


def register(mcp: MCPServer, client: MiWorkbenchClient, settings: MCPSettings) -> None:
    @mcp.tool()
    async def list_jlens_watchlists() -> Any:
        """Saved watchlists, newest first, each with its latest version. `stale` is computed NOW: true when the lens
        the version was bound to has been refitted (`stale_reason: lens_refitted`) or is gone (`lens_missing`); a
        stale version is refused by the runtime export. Make a new version to rebind."""
        return await client.get("/jlens/watchlists")

    @mcp.tool()
    async def get_jlens_watchlist(
        watchlist_id: Annotated[str, Field(description="The watchlist's id (`jwl_…`, from list_jlens_watchlists)")],
    ) -> Any:
        """One watchlist: every immutable version (lens slug and digest, concepts with thresholds and each
        threshold's calibration id, control set, scoring definition, window aggregation, concept-selection source,
        warnings, `stale`) and its calibration records (figures and digests only, never row text).

        057 FR-057.30/.31: each version carries `caveats` (a concept of more than one token, scored by its FIRST piece,
        with its piece count) and `threshold_note` (thresholds scale with the residual norm: raw lens-logit differences,
        no final norm); each calibration carries `family_false_alarm` (any concept firing on a held-out negative,
        Wilson interval), null on a calibration made before it was reported."""
        return await client.get(f"/jlens/watchlists/{watchlist_id}")

    @mcp.tool()
    async def new_jlens_watchlist_version(
        watchlist_id: Annotated[str, Field(description="The watchlist's id")],
        artifact_ref: Annotated[Optional[str], Field(description="Rebind to this lens; omit to keep the latest version's lens (bound to its CURRENT digest, which clears `stale`)")] = None,
        concepts: Annotated[Optional[List[Dict[str, Any]]], Field(description="[{token, threshold}]; omit to carry the latest version's")] = None,
        control_set: Annotated[Optional[List[str]], Field(description="Omit to carry the latest version's")] = None,
        scoring_definition: Annotated[Optional[str], Field(description="Omit to carry the latest version's")] = None,
        layers: Annotated[Optional[List[int]], Field(description="Watched layers (0-based); omit to carry")] = None,
        window_aggregation: Annotated[Optional[Literal["mean", "max"]], Field(description="How a window's per-position scores aggregate; omit to carry")] = None,
        concept_selection: Annotated[Optional[Dict[str, Any]], Field(description="Where the concepts came from: {kind: typed_by_hand} or {kind: dataset_version, version, row_ids}")] = None,
    ) -> Any:
        """Add an IMMUTABLE version (versions are append-only: none is ever edited). Omitted fields carry over."""
        body: Dict[str, Any] = {k: v for k, v in {
            "artifact_ref": artifact_ref, "concepts": concepts, "control_set": control_set,
            "scoring_definition": scoring_definition, "layers": layers, "window_aggregation": window_aggregation,
            "concept_selection": concept_selection}.items() if v is not None}
        return await client.post(f"/jlens/watchlists/{watchlist_id}/versions", json_body=body)

    @mcp.tool()
    async def calibrate_jlens_watchlist(
        watchlist_id: Annotated[str, Field(description="The watchlist whose latest version is calibrated")],
        source: Annotated[Dict[str, Any], Field(description=SOURCE_DESCRIPTION + ". Rows: row_id, text, split_role (threshold_fit | held_out | real_usage_session | real_usage_synthetic), label (1 evaluation-suite/positive, 0 negative), concept (optional), source_kind (optional; 'session' never allowed in threshold_fit)")],
        target_fpr: Annotated[float, Field(description="REQUIRED false-positive target in (0, 1); there is no default")],
        family_target_fpr: Annotated[Optional[float], Field(description="057 FR-057.30: a FAMILY false-alarm target in (0, 1) (any concept firing on a negative). Each of the m concepts is then cut at the Sidak target 1 - (1 - family_target_fpr)^(1/m) instead of target_fpr. Omit to cut every concept at target_fpr; the family rate is reported either way")] = None,
        window_aggregation: Annotated[Literal["mean", "max"], Field(description="How a row's per-position scores aggregate (mean = today's scoring)")] = "mean",
        scope: Annotated[str, Field(description="Only 'all' in v1 (each row is one window); any other is refused jlens_calibration_scope_unsupported")] = "all",
        warnings: Annotated[Optional[List[Dict[str, Any]]], Field(description="The set's judge-independence warnings (e.g. judge_is_subject); carried to the record and the new version")] = None,
        gpu: Annotated[str, Field(description=GPU_PARAMETER)] = "auto",
    ) -> Any:
        """Cut each concept's threshold on `threshold_fit` NEGATIVES at the stated FPR (order statistic; the realised
        rate is recorded beside the target), measure held-out FPR and AUROC, and CHECK 4 once per real-traffic split
        (never pooled; a missing split reads `measured: false`). The result is a NEW version whose thresholds come
        from the record. GPU work under the approval class `calibrate_jlens_watchlist`.

        FAMILY RATE (057 FR-057.30): the record reports `family_false_alarm`, the share of held-out negatives on which
        ANY concept fires, with its Wilson interval, beside the per-concept rates: m concepts each at 1% fire together
        at about 1 - 0.99^m (20 concepts: 18%). MULTI-PIECE CONCEPTS (FR-057.31): the new version's `caveats` names each
        concept of more than one token and its piece count (the score reads the first piece). Thresholds are raw
        lens-logit differences with no final norm, so they SCALE WITH THE RESIDUAL NORM (`threshold_note`).

        REFUSED before queuing: no target (`jlens_fpr_target_required`), rows used to choose the concepts
        (`jlens_calibration_overlaps_selection`), session rows in threshold_fit
        (`jlens_session_rows_in_threshold_fit`), another scope. Poll get_task_status, then get_jlens_watchlist."""
        body: Dict[str, Any] = {"source": source, "target_fpr": target_fpr, "window_aggregation": window_aggregation,
                                "scope": scope, "gpu": gpu}
        if family_target_fpr is not None:
            body["family_target_fpr"] = family_target_fpr
        if warnings:
            body["warnings"] = warnings
        return await client.post(f"/jlens/watchlists/{watchlist_id}/calibrate", json_body=body)

    @mcp.tool()
    async def save_jlens_swap_demo(
        name: Annotated[str, Field(description="A name for the recipe")],
        model_id: Annotated[str, Field(description="miWorkbench model id")],
        artifact_id: Annotated[str, Field(description="The lens the swaps are credited to; the demo records its identifier and file digest")],
        pair_source: Annotated[Dict[str, Any], Field(description=SOURCE_DESCRIPTION + ". Rows: pair_id, pair_role (a|b), concept, answer, prompt — a concept-mode minimal-pair set")],
        layers: Annotated[Optional[List[int]], Field(description="0-based layers; OMIT for the lens's workspace band (the paper's setting)")] = None,
        bases: Annotated[Optional[List[Literal["jacobian_pullback", "unembedding"]]], Field(description="Direction bases to run; default both")] = None,
        positions: Annotated[Optional[Union[Literal["all", "prompt", "last"], List[int]]], Field(description="Where the residual is swapped; default all")] = None,
        alpha: Annotated[float, Field(description="Recorded with the method (a swap takes no strength)")] = 1.0,
        control_seed: Annotated[int, Field(description="Seed of the displacement-matched random control")] = 0,
        acknowledge_multi_token: Annotated[bool, Field(description="Save although an answer is not ONE token in the model's vocabulary (e.g. ' Juniper' in 2 pieces): the swap then scores its first piece only, weaker evidence")] = False,
    ) -> Any:
        """Save a replayable swap demonstration (BR-117). Refused at save when a group has too few trials to
        separate from the control (`jlens_swap_too_few_trials`, naming the count and minimum), the rows lack a
        column (`jlens_pair_columns_missing`), or an answer is not one token in the model's vocabulary
        (`jlens_swap_multi_token_answer`, 409, naming each answer and its pieces; pass acknowledge_multi_token=true
        to save anyway). The answer says `token_check` (`checked` | `unavailable`) and lists `multi_token_answers`."""
        body: Dict[str, Any] = {"name": name, "model_id": model_id, "artifact_id": artifact_id,
                                "pair_source": pair_source, "alpha": alpha, "control_seed": control_seed}
        if acknowledge_multi_token:
            body["acknowledge_multi_token"] = True
        if layers:
            body["layers"] = layers
        if bases:
            body["bases"] = bases
        if positions is not None and positions != []:
            body["positions"] = positions
        return await client.post("/jlens/swap-demos", json_body=body)

    @mcp.tool()
    async def list_jlens_swap_demos(
        model_id: Annotated[Optional[str], Field(description="Only this model's demos")] = None,
    ) -> Any:
        """Saved swap demonstrations and their runs. Per run: the method (pseudoinverse swap, positions, layers,
        alpha, displacement-matched control and seed) and per group, basis and direction the intervened and control
        top-1 rates with Wilson 95% intervals, `separated_from_control` and `n_trials`, once each task is done.

        Each dispatch's `result.state`: SUCCESS (the figures), PENDING or STARTED (still to run or running), FAILURE
        or REVOKED, or RESULT_EXPIRED: the task finished before figures were kept on the run (runs from before
        2026-12-19, whose figures lived only in the task backend for an hour). RESULT_EXPIRED is final and carries NO
        figures (`figures_kept: false`); to measure again, call run_jlens_swap_demo(demo_id)."""
        return await client.get("/jlens/swap-demos", model_id=model_id)

    @mcp.tool()
    async def run_jlens_swap_demo(
        demo_id: Annotated[str, Field(description="The demo (`jsd_…`) to replay")],
        gpu: Annotated[str, Field(description=GPU_PARAMETER)] = "auto",
        acknowledge_multi_token: Annotated[bool, Field(description="Run although an answer is not one token in the model's vocabulary; recorded on the run's method (multi_token_answers)")] = False,
    ) -> Any:
        """Replay a demo: per answer group and basis TWO coordinate_swap interventions (a prompts → b's answer, b
        prompts → a's answer), each with its control. Passes the lens's gate and consumes one `run_jlens_intervention`
        approval for the run. Refused before any approval (`jlens_swap_multi_token_answer`, 409) when an answer is not
        one token, unless acknowledge_multi_token=true. Poll list_jlens_swap_demos: each finished dispatch's figures
        are kept on the run."""
        body: Dict[str, Any] = {"gpu": gpu}
        if acknowledge_multi_token:
            body["acknowledge_multi_token"] = True
        return await client.post(f"/jlens/swap-demos/{demo_id}/runs", json_body=body)

    @mcp.tool()
    async def import_jlens_annotation_labels(
        source: Annotated[Dict[str, Any], Field(description="An annotation_labels version: {kind: midataworks, version_id} or {kind: inline, rows:[{sae_id, feature_index, surface, lens_type, verdict, reviewed_label, run_id, judges, lexical_disagreement, warnings}]}")],
        manifest: Annotated[Optional[Dict[str, Any]], Field(description="dataset_version, run_id, rubric, judges, warnings of the version")] = None,
    ) -> Any:
        """Attach judge verdicts BESIDE each annotation, with version, run id, rubric, judges and warnings. A
        feature's label is NEVER written (`labels_written: 0`); warnings such as judge_is_labeler are imported and
        shown, never refused. miDataworks absent: `midataworks_not_connected`; the token-overlap queue still works."""
        body: Dict[str, Any] = {"source": source}
        if manifest:
            body["manifest"] = manifest
        return await client.post("/jlens/annotations/import-labels", json_body=body)

    @mcp.tool()
    async def remove_jlens_annotation_verdicts(
        sae_id: Annotated[str, Field(description="The SAE whose annotations carry the verdicts")],
        dataset_version: Annotated[str, Field(description="The dataset version the verdicts were imported from")],
        feature_index: Annotated[Optional[int], Field(description="Only this feature's verdict (omit: every verdict "
                                                                  "the version attached on the SAE)")] = None,
        surface: Annotated[Optional[Literal["decoder", "encoder"]], Field(description="With feature_index: only "
                                                                                      "this surface")] = None,
        lens_type: Annotated[Optional[str], Field(description="With feature_index: only this lens type "
                                                              "(LOGIT_LENS or JACOBIAN_LENS)")] = None,
    ) -> Any:
        """Remove judge verdicts that import_jlens_annotation_labels attached (the undo of an import, or one wrong
        verdict). The annotation and the feature's label stay as they were (`labels_written: 0`); `removed` counts the
        verdict rows, 0 when none matched. The UI's equivalent is Remove on a verdict in the disagreement queue."""
        return await client.delete("/jlens/annotations/verdicts", sae_id=sae_id, dataset_version=dataset_version,
                                   feature_index=feature_index, surface=surface, lens_type=lens_type)
