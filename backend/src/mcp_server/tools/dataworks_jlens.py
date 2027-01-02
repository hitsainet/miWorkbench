"""miDataworks relays for J-Lens data (category: dataworks; 052 FR-052.13, PD-052-8, PD-052-9; FTID IC-3, §3.6).

The tools an agent working on a lens in miWorkbench needs from miDataworks, in the same session: minimal pairs,
calibration sets, leakage, review queues and judges (the 13 existing-tool relays), and miDataworks 026's J-Lens set
tools. Each relay is ONE miDataworks call with the same arguments miDataworks' own tool takes, so an agent can use
either server's name. The rules of `dataworks.py` hold: miDataworks holds every approval (an answer comes back
unchanged); "who" is the header; no credentials; arguments are checked before the gate; when miDataworks is down,
`{"unavailable": "dataworks", "reason": ...}`.

THE 026 TOOLS APPEAR WHEN THEY ARE PUBLISHED. A relay to a miDataworks 026 tool is registered only when its route is an
entry of the vendored answers contract (`vendored/midataworks-answers-v1.json`, re-vendored from miDataworks'
`origin/main`), so a relay never calls a route miDataworks does not serve
(`test_dataworks_jlens_absent_until_published.py`).

NOT RELAYED (recorded in the route-parity exemptions, FPRD Q9): `dataworks_send_fit_corpus` and
`dataworks_run_jlens_token_check`. Both are miDataworks asking miWorkbench (to download a corpus; to tokenize
strings); relaying them back from miWorkbench is a loop. Here, `download_dataset` and `jlens_token_check` do that work
directly.
"""

from __future__ import annotations

import functools
import json
from pathlib import Path
from typing import Annotated, Any, Dict, List, Literal, Optional

from mcp.server.mcpserver import MCPServer
from pydantic import Field

from ..context import ExternalContext
from ..dataworks_client import DataworksClient
from ..health_gate import HealthGate, gated
from .dataworks import PRODUCT

CONTRACT = Path(__file__).resolve().parents[1] / "vendored" / "midataworks-answers-v1.json"
ID = r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}$"

#: The 13 relays to miDataworks tools that existed before 026 (FPRD Q9): always registered.
EXISTING_RELAYS = (
    "dataworks_plan_minimal_pairs", "dataworks_start_minimal_pairs", "dataworks_get_minimal_pair_chain",
    "dataworks_list_calibration_sets", "dataworks_get_calibration_set", "dataworks_compute_calibration",
    "dataworks_run_leakage_check", "dataworks_get_leakage_report", "dataworks_get_leakage_pairs",
    "dataworks_create_review_queue", "dataworks_get_review_decisions", "dataworks_aggregate_judges",
    "dataworks_check_judge_independence",
)

#: miDataworks 026's J-Lens tools (FPRD Q9) -> the contract route each calls. Registered only when the route is in
#: the vendored contract. A tool miDataworks has not published yet maps to the route its FTDD names.
RELAYS_026: Dict[str, str] = {
    "dataworks_plan_fit_corpus": "POST /api/v1/jlens/fit-corpus/plan",
    "dataworks_build_fit_corpus": "POST /api/v1/jlens/fit-corpus",
    "dataworks_run_jlens_overlap": "POST /api/v1/jlens/overlap",
    "dataworks_get_jlens_overlap": "GET /api/v1/jlens/overlap",
    "dataworks_list_jlens_sets": "GET /api/v1/jlens/sets",
    "dataworks_get_jlens_set": "GET /api/v1/jlens/sets/{version_id}",
    "dataworks_get_jlens_token_check": "GET /api/v1/jlens/sets/{version_id}/token-check",
    "dataworks_build_watchlist_calibration_set": "POST /api/v1/jlens/watchlist-calibration-sets",
    "dataworks_build_control_vocabulary": "POST /api/v1/jlens/control-vocabularies",
    "dataworks_import_annotation_features": "POST /api/v1/jlens/annotation-features",
    "dataworks_start_annotation_judging": "POST /api/v1/jlens/annotation-runs",
    "dataworks_create_annotation_queues": "POST /api/v1/jlens/annotation-queues",
    "dataworks_build_annotation_labels": "POST /api/v1/jlens/annotation-labels",
}

#: Not relayed, with the reason (FPRD Q9); the route-parity test reads this table.
NOT_RELAYED: Dict[str, str] = {
    "dataworks_send_fit_corpus": "miDataworks asking miWorkbench to download a corpus; from miWorkbench that is a "
                                 "loop. Use download_dataset with the version's repo and commit.",
    "dataworks_run_jlens_token_check": "miDataworks asking miWorkbench to tokenize strings; from miWorkbench that is "
                                       "a loop. Use jlens_token_check.",
}


@functools.cache
def contract_routes() -> frozenset[str]:
    return frozenset(json.loads(CONTRACT.read_text(encoding="utf-8"))["responses"])


def published_026() -> List[str]:
    """The 026 relays whose route is in the vendored contract, in table order."""
    routes = contract_routes()
    return [name for name, route in RELAYS_026.items() if route in routes]


def _compact(body: Dict[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in body.items() if v is not None}


VersionId = Annotated[str, Field(description="A miDataworks version id", pattern=ID)]
DatasetId = Annotated[str, Field(description="The miDataworks dataset", pattern=ID)]
Page = Annotated[int, Field(description="Page number, from 1", ge=1)]
Limit = Annotated[int, Field(description="Items per page", ge=1, le=200)]
FitModel = Annotated[str, Field(description="The model the corpus fits: a repository id with a built-in recipe "
                                            "in miDataworks, e.g. meta-llama/Llama-3.1-8B-Instruct", min_length=3,
                                pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$")]
InputRefs = Annotated[List[Dict[str, str]], Field(
    description='The inputs: {"kind": "source", "source_id": ...} or {"kind": "version", "version_id": ...} (1-16)',
    min_length=1, max_length=16)]
FitN = Annotated[Optional[int], Field(description="Rows in the corpus (at least 100; default the recipe's)", ge=1)]
FitSeed = Annotated[Optional[int], Field(description="The sample's seed (default the recipe's)", ge=0)]
FitCap = Annotated[Optional[float], Field(description="The cap on concept rows, 0-1 (default 0.10)", ge=0, le=1)]
FitBand = Annotated[Optional[Dict[str, Any]], Field(
    description="The operator's band, used only when miWorkbench serves none: {min_chars, max_chars, reason, "
                "reference, tokenizer_revision?}")]
OverlapWith = Annotated[Optional[List[str]], Field(description="Evaluation versions the overlap check will name "
                                                               "(0-15)", max_length=15)]


def register(mcp: MCPServer, dw: DataworksClient, gate: HealthGate, ctx: ExternalContext) -> None:
    _register_existing(mcp, dw, gate)
    _register_026(mcp, dw, gate, set(published_026()))


def _chain_body(**kw: Any) -> Dict[str, Any]:
    return _compact(kw)


def _register_existing(mcp: MCPServer, dw: DataworksClient, gate: HealthGate) -> None:
    # ── minimal pairs ─────────────────────────────────────────────────────────────────────────────────────────────

    @mcp.tool()
    @gated(gate, PRODUCT)
    async def dataworks_plan_minimal_pairs(
        input_version_id: Annotated[str, Field(description="Version holding the seed rows", pattern=ID)],
        text_column: Annotated[str, Field(description="The text column each seed is edited in", min_length=1)],
        seed_splits: Annotated[List[str], Field(description="Splits to draw seeds from (never held out)",
                                                min_length=1)],
        sample_size: Annotated[int, Field(description="Seed rows to edit", ge=1, le=100_000)],
        respond_template_id: Annotated[str, Field(description="A respond template asking for the minimal flip "
                                                              "(clone minimal-pair-v1)", pattern=ID)],
        rubric_id: Annotated[str, Field(description="The judge's rubric, pinned by id", pattern=ID)],
        flip_from: Annotated[str, Field(description="The verdict the judge must give the seed")],
        flip_to: Annotated[str, Field(description="The verdict the judge must give the counterpart")],
        seed: Annotated[Optional[int], Field(description="Seed for the seed draw", ge=0)] = None,
        generator_setting: Annotated[Optional[Dict[str, Any]], Field(
            description='Generator steering: {"kind": "none"} (default), a profile or inline')] = None,
        judge_field: Annotated[Optional[str], Field(description="Rubric input field for the text")] = None,
        judge_seed: Annotated[Optional[int], Field(description="Sampling seed for the judge", ge=0)] = None,
        max_edit_chars: Annotated[Optional[int], Field(description="Largest edit, in characters", ge=1)] = None,
        max_edit_words: Annotated[Optional[int], Field(description="Largest edit, in words", ge=1)] = None,
    ) -> Any:
        """miDataworks: dry run of a minimal-pair chain (the J-Lens swap demonstration's pairs, 054): every refusal,
        the generation plan and the judge. Writes nothing."""
        body = _chain_body(input_version_id=input_version_id, text_column=text_column, seed_splits=seed_splits,
                           sample_size=sample_size, respond_template_id=respond_template_id, rubric_id=rubric_id,
                           flip_from=flip_from, flip_to=flip_to, seed=seed, generator_setting=generator_setting,
                           judge_field=judge_field, judge_seed=judge_seed, max_edit_chars=max_edit_chars,
                           max_edit_words=max_edit_words)
        return await dw.post("/api/v1/minimal-pair-chains/plan", json_body=body)

    @mcp.tool()
    @gated(gate, PRODUCT)
    async def dataworks_start_minimal_pairs(
        input_version_id: Annotated[str, Field(description="Version holding the seed rows", pattern=ID)],
        text_column: Annotated[str, Field(description="The text column each seed is edited in", min_length=1)],
        seed_splits: Annotated[List[str], Field(description="Splits to draw seeds from (never held out)",
                                                min_length=1)],
        sample_size: Annotated[int, Field(description="Seed rows to edit", ge=1, le=100_000)],
        respond_template_id: Annotated[str, Field(description="A respond template asking for the minimal flip",
                                                  pattern=ID)],
        rubric_id: Annotated[str, Field(description="The judge's rubric, pinned by id", pattern=ID)],
        flip_from: Annotated[str, Field(description="The verdict the judge must give the seed")],
        flip_to: Annotated[str, Field(description="The verdict the judge must give the counterpart")],
        seed: Annotated[Optional[int], Field(description="Seed for the seed draw", ge=0)] = None,
        generator_setting: Annotated[Optional[Dict[str, Any]], Field(
            description='Generator steering: {"kind": "none"} (default), a profile or inline')] = None,
        judge_field: Annotated[Optional[str], Field(description="Rubric input field for the text")] = None,
        judge_seed: Annotated[Optional[int], Field(description="Sampling seed for the judge", ge=0)] = None,
        max_edit_chars: Annotated[Optional[int], Field(description="Largest edit, in characters", ge=1)] = None,
        max_edit_words: Annotated[Optional[int], Field(description="Largest edit, in words", ge=1)] = None,
    ) -> Any:
        """miDataworks: start a minimal-pair chain (generate, build, judge with the pinned rubric, keep verified
        flips). Answers the chain with each stage's run, job and version id; follow it with
        dataworks_get_minimal_pair_chain."""
        body = _chain_body(input_version_id=input_version_id, text_column=text_column, seed_splits=seed_splits,
                           sample_size=sample_size, respond_template_id=respond_template_id, rubric_id=rubric_id,
                           flip_from=flip_from, flip_to=flip_to, seed=seed, generator_setting=generator_setting,
                           judge_field=judge_field, judge_seed=judge_seed, max_edit_chars=max_edit_chars,
                           max_edit_words=max_edit_words)
        # miDataworks does not gate this route (its contract), so there is no pending approval to relay.
        return await dw.post("/api/v1/minimal-pair-chains", json_body=body)

    @mcp.tool()
    @gated(gate, PRODUCT)
    async def dataworks_get_minimal_pair_chain(
        chain_id: Annotated[str, Field(description="Minimal-pair chain id, mpc_...", pattern=ID)],
    ) -> Any:
        """miDataworks: one minimal-pair chain: its state, the stage it stands at (or failed at, and why), each
        stage's ids, and the counts of verified and unverified pairs."""
        return await dw.get(f"/api/v1/minimal-pair-chains/{chain_id}")

    # ── calibration ───────────────────────────────────────────────────────────────────────────────────────────────

    @mcp.tool()
    @gated(gate, PRODUCT)
    async def dataworks_list_calibration_sets(
        version_id: Annotated[Optional[str], Field(description="Only sets on this version", pattern=ID)] = None,
        page: Page = 1,
        limit: Limit = 50,
    ) -> Any:
        """miDataworks: calibration sets with their counts, licence class and provenance."""
        return await dw.get("/api/v1/calibration-sets", version_id=version_id, page=page, limit=limit)

    @mcp.tool()
    @gated(gate, PRODUCT)
    async def dataworks_get_calibration_set(
        set_id: Annotated[str, Field(description="Calibration set id, cs_...", pattern=ID)],
    ) -> Any:
        """miDataworks: one calibration set. Its rows are never shipped by any export."""
        return await dw.get(f"/api/v1/calibration-sets/{set_id}")

    @mcp.tool()
    @gated(gate, PRODUCT)
    async def dataworks_compute_calibration(
        label_run_id: Annotated[str, Field(description="A completed label run on the set's version", pattern=ID)],
        calibration_set_id: Annotated[str, Field(description="Calibration set id, cs_...", pattern=ID)],
    ) -> Any:
        """miDataworks: start a calibration job (AUROC with its 95% CI, the held-out rater ceiling, reliability,
        checks and the gate verdict). Answers 202 with the job id; follow it with dataworks_job_status."""
        return await dw.post("/api/v1/calibration-records",
                             json_body={"label_run_id": label_run_id, "calibration_set_id": calibration_set_id})

    # ── leakage ───────────────────────────────────────────────────────────────────────────────────────────────────

    @mcp.tool()
    @gated(gate, PRODUCT)
    async def dataworks_run_leakage_check(
        version_id: VersionId,
        group_column: Annotated[Optional[str], Field(description="A column name", min_length=1,
                                                     max_length=255)] = None,
        threshold: Annotated[Optional[float], Field(description="Near-duplicate Jaccard threshold", gt=0,
                                                    le=1)] = None,
        against_version_ids: Annotated[Optional[List[Annotated[str, Field(pattern=ID)]]], Field(
            description="Also check this version's splits against these versions' splits (1-15)", min_length=1,
            max_length=15)] = None,
    ) -> Any:
        """miDataworks: find exact, near (MinHash) and group leakage across the version's splits, and with
        against_version_ids against other versions' splits. 202 while it runs as a job."""
        body: Dict[str, Any] = {"group_column": group_column, "threshold": threshold}
        if against_version_ids:
            body["against_version_ids"] = against_version_ids
        return await dw.post(f"/api/v1/versions/{version_id}/leakage", json_body=body)

    @mcp.tool()
    @gated(gate, PRODUCT)
    async def dataworks_get_leakage_report(version_id: VersionId) -> Any:
        """miDataworks: the newest stored leakage report of a version: crossing pairs counted per split pair."""
        return await dw.get(f"/api/v1/versions/{version_id}/leakage")

    @mcp.tool()
    @gated(gate, PRODUCT)
    async def dataworks_get_leakage_pairs(
        version_id: VersionId,
        page: Annotated[int, Field(description="Page number, from 0", ge=0, le=1_000_000)] = 0,
        limit: Annotated[int, Field(description="Rows per page, at most 100", ge=1, le=100)] = 50,
    ) -> Any:
        """miDataworks: one page of the leakage report's crossing pairs, with excerpts."""
        return await dw.get(f"/api/v1/versions/{version_id}/leakage/pairs", page=page, limit=limit)

    # ── review queues and judges ──────────────────────────────────────────────────────────────────────────────────

    @mcp.tool()
    @gated(gate, PRODUCT)
    async def dataworks_create_review_queue(
        kind: Annotated[Literal["label_review", "calibration_labeling"], Field(
            description="label_review: a run's labels; calibration_labeling: rows for people to label")],
        label_run_id: Annotated[Optional[str], Field(description="The label run (label_review)", pattern=ID)] = None,
        row_keys: Annotated[Optional[List[str]], Field(description="Explicit row keys (label_review)",
                                                       max_length=5000)] = None,
        version_id: Annotated[Optional[str], Field(description="Version (calibration_labeling)", pattern=ID)] = None,
        question: Annotated[Optional[str], Field(description="Question (calibration_labeling)",
                                                 max_length=4096)] = None,
        label_set: Annotated[Optional[List[str]], Field(description="Labels, positive first "
                                                                    "(calibration_labeling)")] = None,
        size: Annotated[Optional[int], Field(description="Rows to sample", ge=1, le=5000)] = None,
        behaviour_key: Annotated[Optional[str], Field(description="The behaviour the queue judges (default: the "
                                                                  "label run's)", min_length=1,
                                                      max_length=128)] = None,
    ) -> Any:
        """miDataworks: create a label-review or calibration-labeling queue with its sampled items. Agents cannot
        create external queues or show model output to labelers."""
        body = _compact({"kind": kind, "label_run_id": label_run_id, "row_keys": row_keys, "version_id": version_id,
                         "question": question, "label_set": label_set, "size": size,
                         "behaviour_key": behaviour_key})
        return await dw.post("/api/v1/review-queues", json_body=body)

    @mcp.tool()
    @gated(gate, PRODUCT)
    async def dataworks_get_review_decisions(
        item_id: Annotated[str, Field(description="Review item id, ri_...", pattern=ID)],
    ) -> Any:
        """miDataworks: a review item's decision history, oldest first, with who decided and why."""
        return await dw.get(f"/api/v1/review-items/{item_id}/decisions")

    @mcp.tool()
    @gated(gate, PRODUCT)
    async def dataworks_aggregate_judges(
        run_ids: Annotated[List[str], Field(description="Label runs to combine, 2 to 16", min_length=2,
                                            max_length=16)],
    ) -> Any:
        """miDataworks: combine several judge runs on one version into one verdict per row."""
        return await dw.post("/api/v1/label-runs/aggregate", json_body={"run_ids": run_ids})

    @mcp.tool()
    @gated(gate, PRODUCT)
    async def dataworks_check_judge_independence(
        mode: Annotated[Literal["standard", "steered_pairs"], Field(description="Run mode to check")] = "standard",
        generator_setting: Annotated[Optional[Dict[str, Any]], Field(description="Standard mode steering")] = None,
        setting_a: Annotated[Optional[Dict[str, Any]], Field(description="Steered side A")] = None,
        setting_b: Annotated[Optional[Dict[str, Any]], Field(description="Steered side B")] = None,
        role: Annotated[Literal["judge", "classifier"], Field(
            description="judge (default) or classifier: the second-opinion classifier against the generators of "
                        "generator_run_ids")] = "judge",
        generator_run_ids: Annotated[Optional[List[str]], Field(
            description="role classifier: the generation runs whose recorded generators are compared",
            min_length=1, max_length=64)] = None,
    ) -> Any:
        """miDataworks: compare the judge's identity with the generator's (model, revision, steering hash); an
        endpoint that does not disclose its model reads "not reported", never independent."""
        body = _compact({"mode": mode, "generator_setting": generator_setting, "setting_a": setting_a,
                         "setting_b": setting_b, "role": role, "generator_run_ids": generator_run_ids})
        return await dw.post("/api/v1/generation-runs/independence-check", json_body=body)


def _register_026(mcp: MCPServer, dw: DataworksClient, gate: HealthGate, published: set) -> None:
    """Each 026 relay inside `if name in published`: registered only when its route is in the vendored contract."""

    def _fit_body(model_id, inputs, n, seed, concept_share_cap, band, overlap_with) -> Dict[str, Any]:
        return _compact({"model_id": model_id, "inputs": inputs, "n": n, "seed": seed,
                         "concept_share_cap": concept_share_cap, "band": band, "overlap_with": overlap_with})

    if "dataworks_plan_fit_corpus" in published:
        @mcp.tool()
        @gated(gate, PRODUCT)
        async def dataworks_plan_fit_corpus(
            model_id: FitModel, inputs: InputRefs, n: FitN = None, seed: FitSeed = None,
            concept_share_cap: FitCap = None, band: FitBand = None, overlap_with: OverlapWith = None,
        ) -> Any:
            """miDataworks: dry run of a J-Lens fitting corpus from the model's built-in recipe: the character band
            and its basis, the rows inside it against the 100-row floor, and every refusal a build would meet
            (`buildable`). Writes nothing."""
            return await dw.post("/api/v1/jlens/fit-corpus/plan",
                                 json_body=_fit_body(model_id, inputs, n, seed, concept_share_cap, band,
                                                     overlap_with))

    if "dataworks_build_fit_corpus" in published:
        @mcp.tool()
        @gated(gate, PRODUCT)
        async def dataworks_build_fit_corpus(
            model_id: FitModel, inputs: InputRefs,
            dataset_id: Annotated[str, Field(description="The miDataworks dataset to build into", pattern=ID)],
            n: FitN = None, seed: FitSeed = None, concept_share_cap: FitCap = None, band: FitBand = None,
            overlap_with: OverlapWith = None,
        ) -> Any:
            """miDataworks: build a J-Lens fitting corpus (saves the model's built-in recipe with these parameters,
            then builds; 202 with the job, 200 with the version an identical request built). Poll
            dataworks_job_status; publish it in miDataworks, download its `fit` split here at the publish commit
            (download_dataset), then fit_jlens_artifact(dataset_version_id=...)."""
            body = {**_fit_body(model_id, inputs, n, seed, concept_share_cap, band, overlap_with),
                    "dataset_id": dataset_id}
            # miDataworks does not gate this route (its contract): no pending approval to relay.
            return await dw.post("/api/v1/jlens/fit-corpus", json_body=body)

    if "dataworks_run_jlens_overlap" in published:
        @mcp.tool()
        @gated(gate, PRODUCT)
        async def dataworks_run_jlens_overlap(
            fit_version_id: VersionId,
            eval_version_ids: Annotated[List[str], Field(description="The evaluation versions (1-15)", min_length=1,
                                                         max_length=15)],
            near_threshold: Annotated[Optional[float], Field(description="Near-duplicate similarity, 0-1", gt=0,
                                                             le=1)] = None,
            n: Annotated[Optional[int], Field(description="Word n-gram size", ge=3, le=50)] = None,
            n_min: Annotated[Optional[int], Field(description="Shortest evaluation row measured at its own length",
                                                  ge=3, le=50)] = None,
        ) -> Any:
            """miDataworks: its fitting/evaluation overlap check (exact, near, containment). In miDataworks these are
            caveats; miWorkbench's own check (run_jlens_overlap_check) is what refuses a replication run."""
            body = {"fit_version_id": fit_version_id, "eval_version_ids": eval_version_ids,
                    "near_threshold": near_threshold, "n": n, "n_min": n_min}
            return await dw.post("/api/v1/jlens/overlap", json_body=body)

    if "dataworks_get_jlens_overlap" in published:
        @mcp.tool()
        @gated(gate, PRODUCT)
        async def dataworks_get_jlens_overlap(
            fit_version_id: VersionId,
            eval_version_ids: Annotated[Optional[List[str]], Field(
                description="Evaluation versions (default: those the fitting recipe declared)", max_length=15)] = None,
        ) -> Any:
            """miDataworks: the overlap block of a fitting version (`checked` with counts, or `not_checked`)."""
            return await dw.get("/api/v1/jlens/overlap", fit_version_id=fit_version_id,
                                eval_version_ids=eval_version_ids)

    if "dataworks_list_jlens_sets" in published:
        @mcp.tool()
        @gated(gate, PRODUCT)
        async def dataworks_list_jlens_sets(
            model_id: Annotated[Optional[str], Field(description="Only sets for this model", min_length=1)] = None,
            set_kind: Annotated[Optional[str], Field(
                description="Only this kind: fit_corpus, minimal_pairs, watchlist_calibration, control_vocabulary, "
                            "annotation_features, annotation_labels or replication_eval", min_length=1)] = None,
            page: Page = 1,
            limit: Limit = 50,
        ) -> Any:
            """miDataworks: the J-Lens sets on its shelf (versions whose splits carry a J-Lens mark), newest
            first."""
            return await dw.get("/api/v1/jlens/sets", model_id=model_id, set_kind=set_kind, page=page, limit=limit)

    if "dataworks_get_jlens_set" in published:
        @mcp.tool()
        @gated(gate, PRODUCT)
        async def dataworks_get_jlens_set(version_id: VersionId) -> Any:
            """miDataworks: one J-Lens set: its mark per split, the overlap state, the caveats a publish would carry,
            its latest publish, and the decontaminate steps that would remove an overlap."""
            return await dw.get(f"/api/v1/jlens/sets/{version_id}")

    # ── miDataworks 026 phases 3-5 (answers contract revision 15): token-check read, calibration sets, control
    # vocabularies, annotation sets. miDataworks gates none of these (FR-026.41), so no approval is relayed.

    if "dataworks_get_jlens_token_check" in published:
        @mcp.tool()
        @gated(gate, PRODUCT)
        async def dataworks_get_jlens_token_check(version_id: VersionId) -> Any:
            """miDataworks: the newest stored token check of a set (per string: single token or not, and its id).
            Reads only; running the check is miDataworks asking miWorkbench, so from here use jlens_token_check."""
            return await dw.get(f"/api/v1/jlens/sets/{version_id}/token-check")

    if "dataworks_build_watchlist_calibration_set" in published:
        @mcp.tool()
        @gated(gate, PRODUCT)
        async def dataworks_build_watchlist_calibration_set(
            dataset_id: DatasetId, input_version_id: VersionId, model_id: FitModel,
            watchlist: Annotated[Optional[Dict[str, Any]], Field(
                description="The miWorkbench watchlist document (mistudio.jspace-watchlist/v1)")] = None,
            watchlist_name: Annotated[Optional[str], Field(description="The watchlist's name, when not a document",
                                                           min_length=1)] = None,
            scoring_definition: Annotated[Optional[str], Field(description="Its scoring definition, with the name",
                                                               min_length=1)] = None,
            subject_model: Annotated[Optional[str], Field(description="The model the rows are about",
                                                          min_length=1)] = None,
            judge_label_run_ids: Annotated[Optional[List[str]], Field(description="Judge label runs to record (0-8)",
                                                                      max_length=8)] = None,
            held_out_fraction: Annotated[Optional[float], Field(description="The held-out share (default 0.3)", gt=0,
                                                                lt=1)] = None,
            seed: Annotated[Optional[int], Field(description="The split's seed", ge=0)] = None,
        ) -> Any:
            """miDataworks: build a watchlist calibration set from a labelled version (splits threshold_fit,
            held_out and the real-usage splits). Answers the build (202 with the job); poll dataworks_job_status."""
            body = _compact({"dataset_id": dataset_id, "input_version_id": input_version_id, "model_id": model_id,
                             "watchlist": watchlist, "watchlist_name": watchlist_name,
                             "scoring_definition": scoring_definition, "subject_model": subject_model,
                             "judge_label_run_ids": judge_label_run_ids, "held_out_fraction": held_out_fraction,
                             "seed": seed})
            return await dw.post("/api/v1/jlens/watchlist-calibration-sets", json_body=body)

    if "dataworks_build_control_vocabulary" in published:
        @mcp.tool()
        @gated(gate, PRODUCT)
        async def dataworks_build_control_vocabulary(
            dataset_id: DatasetId, model_id: FitModel,
            strings: Annotated[Optional[List[str]], Field(description="A typed list of strings",
                                                          max_length=100_000)] = None,
            source_id: Annotated[Optional[str], Field(description="An uploaded source with `token`",
                                                      pattern=ID)] = None,
            watchlist: Annotated[Optional[Dict[str, Any]], Field(
                description="A watchlist document (its concepts' tokens)")] = None,
        ) -> Any:
            """miDataworks: build a control vocabulary (one split `control`) from exactly one of a typed list, an
            uploaded source or a watchlist document."""
            body = _compact({"dataset_id": dataset_id, "model_id": model_id, "strings": strings,
                             "source_id": source_id, "watchlist": watchlist})
            return await dw.post("/api/v1/jlens/control-vocabularies", json_body=body)

    if "dataworks_import_annotation_features" in published:
        @mcp.tool()
        @gated(gate, PRODUCT)
        async def dataworks_import_annotation_features(
            dataset_id: DatasetId,
            rows: Annotated[Optional[List[Dict[str, Any]]], Field(
                description="Upload: the feature rows, every one of the sixteen columns", min_length=1,
                max_length=100_000)] = None,
            sae_id: Annotated[Optional[str], Field(description="Pull: the SAE whose rows miWorkbench serves",
                                                   min_length=1)] = None,
            model_id: Annotated[Optional[str], Field(description="Refuse rows for any other model",
                                                     min_length=1)] = None,
            subject_model: Annotated[Optional[str], Field(description="The model the labels describe",
                                                          min_length=1)] = None,
        ) -> Any:
            """miDataworks: build an annotation features set (one split `features`) from uploaded `rows` or by
            pulling `sae_id` from miWorkbench. Rows with no J-lens are skipped and counted in `skipped`."""
            body = _compact({"dataset_id": dataset_id, "rows": rows, "sae_id": sae_id, "model_id": model_id,
                             "subject_model": subject_model})
            return await dw.post("/api/v1/jlens/annotation-features", json_body=body)

    if "dataworks_start_annotation_judging" in published:
        @mcp.tool()
        @gated(gate, PRODUCT)
        async def dataworks_start_annotation_judging(
            features_version_id: VersionId,
            judge_label_run_ids: Annotated[List[str], Field(description="Completed judge runs (2-8)", min_length=2,
                                                            max_length=8)],
            families: Annotated[List[str], Field(description="Each judge's model family, in order", min_length=2,
                                                 max_length=8)],
        ) -> Any:
            """miDataworks: bind two or more completed judge label runs over one features version and aggregate
            them. The families must differ; answers the aggregate run and the independence warnings."""
            body = {"features_version_id": features_version_id, "judge_label_run_ids": judge_label_run_ids,
                    "families": families}
            return await dw.post("/api/v1/jlens/annotation-runs", json_body=body)

    if "dataworks_create_annotation_queues" in published:
        @mcp.tool()
        @gated(gate, PRODUCT)
        async def dataworks_create_annotation_queues(
            labels_version_id: VersionId,
            label_run_id: Annotated[str, Field(description="The run whose labels are reviewed", pattern=ID)],
            sample: Annotated[Optional[int], Field(description="Rows per class and gold rows (25)", ge=1,
                                                   le=5000)] = None,
            seed: Annotated[Optional[int], Field(description="The draw's seed", ge=0)] = None,
            question: Annotated[Optional[str], Field(description="The gold queue's question", min_length=1)] = None,
            label_set: Annotated[Optional[List[str]], Field(description="Gold labels", min_length=2,
                                                            max_length=64)] = None,
        ) -> Any:
            """miDataworks: create four review queues over an annotation labels set in one call (judges disagree,
            lexical disagree, stratified by workspace class, gold)."""
            body = _compact({"labels_version_id": labels_version_id, "label_run_id": label_run_id, "sample": sample,
                             "seed": seed, "question": question, "label_set": label_set})
            return await dw.post("/api/v1/jlens/annotation-queues", json_body=body)

    if "dataworks_build_annotation_labels" in published:
        @mcp.tool()
        @gated(gate, PRODUCT)
        async def dataworks_build_annotation_labels(
            dataset_id: DatasetId, features_version_id: VersionId,
            judge_label_run_ids: Annotated[List[str], Field(description="The judge runs (1-8)", min_length=1,
                                                            max_length=8)],
            aggregate_run_id: Annotated[Optional[str], Field(description="The aggregate run, if any",
                                                             pattern=ID)] = None,
        ) -> Any:
            """miDataworks: build the annotation labels set (one split `labels`): each judge's verdict, the
            aggregate (else the majority), the reviewed label and the four gate columns."""
            body = _compact({"dataset_id": dataset_id, "features_version_id": features_version_id,
                             "judge_label_run_ids": judge_label_run_ids, "aggregate_run_id": aggregate_run_id})
            return await dw.post("/api/v1/jlens/annotation-labels", json_body=body)
