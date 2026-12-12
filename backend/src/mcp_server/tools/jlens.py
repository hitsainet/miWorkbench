"""J-space lens tools (category: jlens) — BR-027 full MCP parity.

Every J-space capability reachable in the workbench must be reachable by an
agent, and the tools ship WITH the feature that creates them rather than being
batched into a final one. That sequencing is not a preference: this server once
shipped 16 tools that were fully implemented, unit-tested and documented in the
contract while registered nowhere, and every test passed by importing the module
directly. `tests/unit/test_reachability.py` is the harness that now guards it.

Scope here is what EXISTS as a route. A tool calling a route that does not
exist is the same defect in a new place, so tools land as their endpoints do.
"""

from typing import Annotated, Any, Dict, List, Literal, Optional

from mcp.server.mcpserver import MCPServer
from pydantic import Field

from src.core import approval_payload

from .. import family
from ..client import MiWorkbenchClient
from ..config import MCPSettings

#: The `gpu` parameter every GPU-bound J-space tool takes. Sent on every call,
#: "auto" included, so the request says which card was asked for.
#:
#: TWO WORDINGS, because the tools differ (multi-GPU Phase 2). Readouts, band
#: reports, interventions and acquisitions run a model split across cards when
#: no single card holds it; a fit never does. An agent cannot infer that from a
#: string-typed field, and one told nothing would ask a fit for "all" and learn
#: only from the failed task.
GPU_PARAMETER = (
    '"auto" (the default) runs on the GPU with the most free memory when the job '
    "starts, and splits a model no single GPU can hold across GPUs. \"all\" splits "
    "the model across every GPU. A GPU UUID (or index) from /api/v1/system/gpu-list "
    "runs on that card; a named card, or a split, that cannot take the job is "
    "refused, never swapped for another. The card the job ran on is recorded as "
    "gpu_uuid on its task row, and every card of a split as gpu_uuids"
)

FIT_GPU_PARAMETER = (
    '"auto" (the default) runs on the GPU with the most free memory when the job '
    "starts. A GPU UUID (or index) from /api/v1/system/gpu-list runs on that card; "
    "a named card that cannot take the job is refused, never swapped for another. "
    'A fit always runs on ONE card: a model no single GPU can hold, and "all", are '
    "refused. The card the job ran on is recorded as gpu_uuid on its task row"
)


def register(mcp: MCPServer, client: MiWorkbenchClient, settings: MCPSettings) -> None:
    @mcp.tool()
    async def cancel_jlens_task(
        task_id: Annotated[str, Field(description="Celery task id returned by fit_jlens_artifact or acquire_jlens_artifact (NOT the tq_ row id)")],
    ) -> Any:
        """Stop a running or queued J-space task.

        COOPERATIVE, BECAUSE REVOKE DOES NOT WORK HERE. The GPU worker runs
        `--pool=solo` (CUDA and fork do not mix), and Celery's
        `revoke(terminate=True)` only signals a pool child — solo has none.
        A solo worker busy in a task is not reading the control queue either,
        so the revoke is never delivered: it returns cleanly, changes nothing,
        and the worker does not appear in `inspect()`. Verified on hardware
        against a running gemma-4-12B fit, which needed a SIGKILL on the PID.

        So this writes the request to the task's row and the task stops itself
        at its next checkpoint — ONE PROMPT for a fit, which is seconds on a
        small model and MINUTES on a large one. `was_running: false` means it
        had not started and never will, which is immediate.

        Anything already completed/failed/cancelled returns `cancelled: false`
        with the reason, rather than pretending to act.
        """
        return await client.post(f"/jlens/tasks/{task_id}/cancel")

    @mcp.tool()
    async def list_jlens_artifacts() -> Any:
        """List J-lens artifacts present in the mounted registry.

        PRESENCE, NOT VALIDITY. An artifact appearing here has not been
        validated — run validate_jlens_artifact before trusting one. The
        consumer's lens loading fails at request time WITHOUT RAISING, so an
        unvalidated artifact presents as a feature that quietly returns
        nothing rather than as an error.
        """
        return await client.get("/jlens/artifacts")

    @mcp.tool()
    async def validate_jlens_artifact(
        slug: Annotated[str, Field(description="Artifact slug from list_jlens_artifacts")],
        d_model: Annotated[int, Field(description="Model hidden size the artifact was fitted for")],
        n_layers: Annotated[int, Field(description="Layer count the artifact should cover")],
        n_vocab: Annotated[int, Field(description="Model vocabulary size — the envelope bound is derived from it, so a wrong value makes the check meaningless")],
    ) -> Any:
        """Run the BR-030 validation suite against one artifact.

        Reports all six classes individually. `passed` is FAIL-CLOSED: the
        three checks needing a loaded model or a running consumer report
        NOT_RUN from here, so `passed` is False and that is the honest answer,
        not a defect — "we did not check" must never read like "we checked and
        it was fine".

        The model's dimensions are required rather than looked up because the
        envelope bound must come from the model the artifact was fitted for.
        The required-vs-materialised ratio scales with vocabulary, so a bound
        derived from the wrong model passes while missing a real
        materialisation.
        """
        return await client.post(
            f"/jlens/artifacts/{slug}/validate",
            d_model=d_model,
            n_layers=n_layers,
            n_vocab=n_vocab,
        )

    @mcp.tool()
    async def get_jlens_band_report(
        slug: Annotated[str, Field(description="Artifact slug from list_jlens_artifacts")],
    ) -> Any:
        """This model's OWN sensory / workspace / motor boundaries, or null.

        A null result means no band report has been computed for this model,
        and NOTHING should be inferred about where its bands lie. The published
        boundaries in the literature were measured on one specific model and do
        not transfer — miWorkbench has no default and will not supply one.

        The report also carries the per-layer profile, including next-token
        agreement. That figure is DESCRIPTIVE. Do not rank or gate on it: the
        J-lens is deliberately worse than the logit lens on agreement through
        most of the network (BR-004).
        """
        return await client.get(f"/jlens/artifacts/{slug}/band-report")

    @mcp.tool()
    async def list_jlens_publications(
        slug: Annotated[str, Field(description="Artifact slug from list_jlens_artifacts")],
    ) -> Any:
        """The lens's Hub publications, oldest first; empty when it was never published from here.

        Each record names the Hub `repo`, the commit (`revision`), `path_in_repo`, the `files` actually uploaded, and
        two digests: `local_lens_sha256` (this installation's lens file) and `shipped_lens_sha256` (the bytes on the
        Hub, which miServer verifies a mounted lens against), with `published_at` and `published_by`.
        """
        return await client.get(f"/jlens/artifacts/{slug}/publications")

    @mcp.tool()
    async def get_jlens_gate(
        slug: Annotated[str, Field(description="Artifact slug from list_jlens_artifacts")],
    ) -> Any:
        """The recorded gate decision with `gate`, the block every result of this lens carries; null when none is recorded.

        Null means no decision is recorded (state `none`); every lens's block, that case included, is also on
        `list_jlens_artifacts` (`gate`).

        `gate.state` says whether the lens may be used for interventions, decomposition, annotation and export:
        `go` or `go_at_larger_scale` open them (the latter's results carry a note that a larger model is
        indicated); `none` (nothing recorded, or a gate written before gates were bound to a lens), `stale` (the lens,
        its band report or its weights changed since; `stale_reason` says which) and `no_go` block them, as does
        `identity_check: not_checked`. Readouts stay open in every state. NO_GO is a complete, publishable outcome
        rather than a failure: the workspace claim set did not replicate at this scale (BR-003).
        """
        return await client.get(f"/jlens/artifacts/{slug}/gate")

    @mcp.tool()
    async def jlens_readout(
        model_id: Annotated[str, Field(description="miWorkbench model id (m_xxxxxxxx)")],
        prompt: Annotated[str, Field(description="Text to read out, max 8000 characters")],
        types: Annotated[Optional[List[str]], Field(description="LOGIT_LENS and/or JACOBIAN_LENS. Defaults to LOGIT_LENS, which needs no artifact")] = None,
        layers: Annotated[Optional[List[int]], Field(description="Absolute layer indices; omit for every layer")] = None,
        top_n: Annotated[int, Field(description="Readout depth per cell")] = 8,
        artifact_id: Annotated[Optional[str], Field(description="Required for JACOBIAN_LENS; must be the artifact fitted for THIS model's weights")] = None,
        gpu: Annotated[str, Field(description=GPU_PARAMETER)] = "auto",
        unload_after: Annotated[bool, Field(description="False (the default) keeps the model loaded on its card, so the next readout of that model skips the load; a later Auto readout reuses that copy. True frees the card when the readout finishes, e.g. for miServer or another job. A failed readout frees the card either way. Readouts only: probe, band-report and intervention jobs always free the card")] = False,
    ) -> Any:
        """QUEUE a readout of what a model is poised to say per layer and position.

        Returns a TASK ID, not a readout. Poll `get_jlens_readout(task_id)`.
        The readout is asynchronous because it needs the whole model resident
        for a forward pass — bound synchronously it exceeded the ingress
        timeout on a real model — so the first readout for a model takes about
        a minute. Later readouts of the same model are fast while it stays
        loaded, which it does unless `unload_after` is set.

        RUNG 0. A concept appearing in a readout is NOT a causal claim — it says
        the direction was present, not that the model used it. Raising the rung
        takes a coordinate swap with a matched control.

        Three limits worth stating before interpreting a result: readouts only
        surface concepts with SINGLE-TOKEN names; a readout that resists
        interpretation is not a null result; and absence of a signal is not
        evidence that the computation did not occur.

        The logit lens needs no artifact and works on any downloaded model.
        JACOBIAN_LENS requires a validated artifact fitted for these exact
        weights and is REFUSED without one — it is never silently answered with
        logit data under a Jacobian label.

        COST: `jlens_cost_estimate(operation="readout", ...)` prices it first;
        positions x layers is what scales it.
        """
        body: dict[str, Any] = {
            "model_id": model_id,
            "prompt": prompt,
            "top_n": top_n,
            "gpu": gpu,
            # Sent on every call, False included, so the request says what it
            # asked for rather than leaning on the server's default.
            "unload_after": unload_after,
        }
        if types:
            body["types"] = types
        if layers:
            body["layers"] = layers
        if artifact_id:
            body["artifact_id"] = artifact_id
        return await client.post("/jlens/readout", json_body=body)

    @mcp.tool()
    async def get_jlens_readout(
        task_id: Annotated[str, Field(description="Task id returned by jlens_readout")],
    ) -> Any:
        """Poll a queued readout.

        `readout` is null until `status` is SUCCESS — a PENDING or PROGRESS
        task is NOT an empty readout, and reading it as one is exactly the
        confusion this feature exists to prevent. A FAILURE reports its reason.
        """
        return await client.get(f"/jlens/readout/{task_id}")

    @mcp.tool()
    async def jlens_decompose(
        model_id: Annotated[str, Field(description="miWorkbench model id (m_xxxxxxxx)")],
        prompt: Annotated[str, Field(description="Text whose residual is decomposed, max 8000 characters")],
        layers: Annotated[List[int], Field(description="Absolute layer indices to decompose at (1-64)")],
        positions: Annotated[Optional[List[int]], Field(description="Token positions; omit for the LAST position only. Negative counts from the end")] = None,
        k: Annotated[int, Field(description="Sparsity: at most k lens directions (1-64)")] = 8,
        control_seed: Annotated[Optional[int], Field(description="Seed of the size-matched random-direction control. Omit and one is drawn and RETURNED; keep it to reproduce the result")] = None,
        artifact_id: Annotated[Optional[str], Field(description="A validated Jacobian-lens artifact fitted for THIS model's weights; omit for the logit lens")] = None,
        gpu: Annotated[str, Field(description=GPU_PARAMETER)] = "auto",
    ) -> Any:
        """QUEUE a sparse decomposition of the residual into lens directions.

        Returns a TASK ID and the control seed. Poll `get_jlens_decomposition`.
        Gradient pursuit, NON-NEGATIVE, at most k atoms — NOT the top k tokens by
        inner product, which on a correlated vocabulary spends the budget on
        near-duplicates of one concept. The solution is non-unique: reproduce it
        from the recorded provenance (k, solver, parameters, iterations, control
        seed), never from the math alone.

        Read `excess_fve`, not `fve`: on a dictionary this overcomplete a RANDOM
        vector of the same norm is also partly "explained", and the excess over
        that size-matched control is the figure that means anything. RUNG 0 —
        membership in a decomposition is not a causal claim.

        COST: every cell is two pursuits over the whole vocabulary. Call
        `jlens_cost_estimate(operation="decomposition", n_vocab=..., k=...)`
        before decomposing many layers or positions.
        """
        body: dict[str, Any] = {
            "model_id": model_id,
            "prompt": prompt,
            "layers": layers,
            "k": k,
            "gpu": gpu,
        }
        if positions:
            body["positions"] = positions
        if control_seed is not None:
            body["control_seed"] = control_seed
        if artifact_id:
            body["artifact_id"] = artifact_id
        return await client.post("/jlens/decompose", json_body=body)

    @mcp.tool()
    async def build_jlens_template_lens(
        model_id: Annotated[str, Field(description="miWorkbench model id (m_xxxxxxxx)")],
        vocabulary: Annotated[Dict[str, List[str]], Field(description="phrase -> contexts in which that phrase is the NATURAL CONTINUATION (the context should end right before it). Up to 32 phrases, 256 contexts each")],
        baseline_contexts: Annotated[List[str], Field(description="8-512 ordinary contexts the phrases are measured against (mean-centring and whitening come from these)")],
        layers: Annotated[List[int], Field(description="Absolute layer indices, 1-8; phrases x layers <= 64")],
        ridge: Annotated[float, Field(description="Whitening ridge, relative to the baseline covariance's mean diagonal")] = 0.1,
        filter_words: Annotated[Optional[List[str]], Field(description="Spurious words to REFUSE as phrases (the source paper's third failure mode)")] = None,
        gpu: Annotated[str, Field(description=GPU_PARAMETER)] = "auto",
    ) -> Any:
        """QUEUE a template-lens build: directions for MULTI-TOKEN concepts (BR-023).

        Forward passes only. Each direction is (Σ+λI)^-1 (μ_phrase − μ_baseline) over
        final-position residuals, unit norm, usable like a lens direction. Poll
        `get_jlens_template_lens`. The result carries three documented
        LIMITATIONS: early layers skip ahead to the eventual answer; final-layer
        next-word agreement is unreliable; some words appear spuriously everywhere.
        RUNG 0.

        COST: `jlens_cost_estimate(operation="template_lens_build", n_prompts=<all
        contexts>, ...)`.
        """
        body: dict[str, Any] = {
            "model_id": model_id,
            "vocabulary": vocabulary,
            "baseline_contexts": baseline_contexts,
            "layers": layers,
            "ridge": ridge,
            "gpu": gpu,
        }
        if filter_words:
            body["filter_words"] = filter_words
        return await client.post("/jlens/template-lens", json_body=body)

    @mcp.tool()
    async def get_jlens_template_lens(
        task_id: Annotated[str, Field(description="Task id returned by build_jlens_template_lens")],
    ) -> Any:
        """Poll a template-lens build. FAILURE reports its reason."""
        return await client.get(f"/jlens/template-lens/{task_id}")

    @mcp.tool()
    async def get_jlens_decomposition(
        task_id: Annotated[str, Field(description="Task id returned by jlens_decompose")],
    ) -> Any:
        """Poll a queued decomposition. `decompositions` is null until `status` is
        SUCCESS; a FAILURE reports its reason, never an empty list."""
        return await client.get(f"/jlens/decompose/{task_id}")

    @mcp.tool()
    async def annotate_jlens_feature(
        model_id: Annotated[str, Field(description="miWorkbench model id")],
        sae_id: Annotated[str, Field(description="SAE the feature belongs to")],
        feature_id: Annotated[str, Field(description="Feature id being annotated")],
        layer: Annotated[int, Field(description="Layer the feature lives at")],
        label_tokens: Annotated[Optional[List[str]], Field(description="The feature's existing label, to compare the readout against. Omit and no disagreement is computed")] = None,
        top_k: Annotated[int, Field(description="How many readout tokens to return")] = 8,
        direction: Annotated[Optional[List[float]], Field(description="Explicit d_model decoder direction. OMIT IT and the server resolves this feature's decoder column from sae_id — which is what makes this callable without shipping thousands of floats")] = None,
        surface: Annotated[str, Field(description="'decoder' (what the feature WRITES — the default) or 'encoder' (what it READS). Read both to see the transformation a feature performs; for a transcoder they sit on opposite sides of the MLP")] = "decoder",
    ) -> Any:
        """Describe an SAE feature in J-space: what it pushes TOWARD.

        The result is PERSISTED (one row per feature, surface and lens), so it
        joins the label-disagreement queue — `list_jlens_disagreements`.

        TWO INDEPENDENT FIELDS, and the second one matters. `lens_kurtosis` is
        geometric; `workspace_class` is behavioural. High kurtosis ALONE is not
        workspace alignment — a MOTOR feature is sharp too, so classifying on
        kurtosis would call every motor feature a workspace feature.

        `workspace_class` is UNKNOWN unless a band report exists for this
        model. That is a real answer, not a failure: without boundaries
        measured here there is no principled middle of the stack.

        RUNG 0. An annotation is an observation about a direction, not a claim
        that the feature causes anything.
        """
        body: dict[str, Any] = {
            "model_id": model_id,
            "sae_id": sae_id,
            "feature_id": feature_id,
            "layer": layer,
            "top_k": top_k,
            "surface": surface,
        }
        if direction:
            body["direction"] = direction
        if label_tokens:
            body["label_tokens"] = label_tokens
        return await client.post("/jlens/annotate", json_body=body)

    @mcp.tool()
    async def jlens_attention_readout(
        model_id: Annotated[str, Field(description="miWorkbench model id (m_xxxxxxxx)")],
        layer: Annotated[int, Field(description="Absolute layer index; it must have ATTENTION (a conv/state-space mixer has no Q/K/V/O)")],
        heads: Annotated[Optional[List[int]], Field(description="Head indices; omit for all")] = None,
        matrices: Annotated[Optional[List[str]], Field(description="Projection names as the model calls them (q_proj, k_proj, v_proj, o_proj, ...); omit for all")] = None,
        components: Annotated[int, Field(description="Top singular directions per head, 1-3")] = 1,
        top_k: Annotated[int, Field(description="Tokens per end")] = 8,
    ) -> Any:
        """Read a layer's attention Q/K/V/O PER HEAD through the logit lens (BR-015).

        Weights only — no forward pass, no GPU. Q/K/V READ from the residual stream,
        O WRITES to it; each head's top singular directions on the residual side are
        read out as tokens. A singular vector has no sign, so BOTH ends are returned
        (`toward_tokens`, `away_tokens`); do not read meaning into which end is
        which. RUNG 0: a component interpretation, not behaviour.
        """
        body: dict[str, Any] = {"model_id": model_id, "layer": layer,
                                "components": components, "top_k": top_k}
        if heads is not None:
            body["heads"] = heads
        if matrices:
            body["matrices"] = matrices
        return await client.post("/jlens/attention-readout", json_body=body)

    @mcp.tool()
    async def start_jlens_annotation_sweep(
        sae_id: Annotated[str, Field(description="SAE whose features to annotate")],
        surface: Annotated[str, Field(description="'decoder' (what each feature writes) or 'encoder' (what it reads)")] = "decoder",
        offset: Annotated[int, Field(description="First feature index of this sweep")] = 0,
        max_features: Annotated[int, Field(description="Features in this sweep, 1-4096. A whole dictionary is several sweeps: continue from the result's `next_offset`")] = 1024,
    ) -> Any:
        """QUEUE a bounded J-space annotation sweep over one SAE's features.

        CPU only — no forward pass, no GPU. Each feature's readout is persisted and
        compared with its label, filling the disagreement queue
        (`list_jlens_disagreements`). The result reports the distribution SHAPE
        check (BR-014) as a finding: `distribution_plausible: false` means the
        sweep called most features workspace, which is a mis-scaled threshold, not
        a discovery. RUNG 0 throughout; nothing is relabelled.

        COST FIRST: `jlens_cost_estimate(operation="annotation_sweep",
        n_features=..., n_vocab=..., d_model=..., n_layers=1)`.
        """
        return await client.post(
            "/jlens/annotation-sweeps",
            json_body={
                "sae_id": sae_id,
                "surface": surface,
                "offset": offset,
                "max_features": max_features,
            },
        )

    @mcp.tool()
    async def list_jlens_disagreements(
        sae_id: Annotated[str, Field(description="SAE whose annotations to list")],
        surface: Annotated[Optional[str], Field(description="'decoder' or 'encoder'; omit for both")] = None,
        only_disagreements: Annotated[bool, Field(description="True (default) = the queue: features whose lens readout disagrees with their label")] = True,
        limit: Annotated[int, Field(description="Page size, 1-500")] = 50,
        offset: Annotated[int, Field(description="Rows to skip")] = 0,
    ) -> Any:
        """The label-disagreement QUEUE, worst first (BR-013).

        An example-driven label names what a feature fires ON; the lens readout
        names what it pushes TOWARD. Where they diverge is a review candidate —
        never an automatic relabel: the lens is rung 0 and does not overrule a
        label. Compare the row count with `total` before concluding the queue is
        short: it is paged.
        """
        params: dict[str, Any] = {"sae_id": sae_id, "limit": limit, "offset": offset}
        if surface:
            params["surface"] = surface
        if only_disagreements:
            params["has_disagreement"] = True
        return await client.get("/jlens/annotations", **params)

    @mcp.tool()
    async def create_jlens_watchlist(
        name: Annotated[str, Field(description="Watchlist name")],
        artifact_ref: Annotated[str, Field(description="The artifact its directions live in. Lens coordinates are artifact-specific and mean nothing elsewhere")],
        scoring_definition: Annotated[str, Field(description="HOW the score is computed. REQUIRED: a threshold applied to a differently computed score is a different detector, and the consumer cannot notice")],
        concepts: Annotated[List[Dict[str, Any]], Field(description="[{token, threshold}] pairs")],
        control_set: Annotated[Optional[List[str]], Field(description="Unrelated concrete nouns the score is measured against")] = None,
    ) -> Any:
        """Author a watchlist for miServer to evaluate per token at inference.

        miWorkbench EMITS; runtime evaluation is miServer's plane.

        A watchlist is a detector definition, not a list of words: directions,
        thresholds and the scoring definition travel together or none of them
        mean anything. Missing either the scoring definition or the artifact
        reference is refused rather than exported and discovered later.
        """
        body: dict[str, Any] = {
            "name": name,
            "artifact_ref": artifact_ref,
            "scoring_definition": scoring_definition,
            "concepts": concepts,
        }
        if control_set:
            body["control_set"] = control_set
        return await client.post("/jlens/watchlists", json_body=body)

    @mcp.tool()
    async def jlens_cost_estimate(
        operation: Annotated[str, Field(description="artifact_construction (a fit) | readout | intervention_run | decomposition | annotation_sweep | template_lens_build")],
        d_model: Annotated[int, Field(description="Model hidden size")],
        n_layers: Annotated[int, Field(description="Layer count")],
        n_positions: Annotated[int, Field(description="Prompt length in tokens")] = 1,
        n_prompts: Annotated[int, Field(description="Corpus size, for a fit")] = 1,
        n_vocab: Annotated[int, Field(description="Vocabulary size, REQUIRED for a decomposition: every pursuit iteration is a pass over the whole vocabulary")] = 0,
        k: Annotated[int, Field(description="Decomposition sparsity k")] = 8,
        n_features: Annotated[int, Field(description="Features in an annotation sweep, REQUIRED for annotation_sweep")] = 0,
        weights_bytes: Annotated[int, Field(description="Resident model size in bytes, for a FIT. It dominates a fit's peak — 12.79 of 16.6 GiB on the one measured run — and cannot be inferred from d_model. Omitted, the reported peak excludes the weights and the basis says so")] = 0,
        layers_to_target: Annotated[int, Field(description="For a FIT: blocks from the first up to the deepest fitted layer (0-based index + 1). Gives the depth term and, with intermediate, heads and n_vocab, the fitter's own backward bound; omitted, a depth factor of 1.0 and the flat cap")] = 0,
        intermediate: Annotated[int, Field(description="For a FIT: the MLP width (intermediate_size)")] = 0,
        heads: Annotated[int, Field(description="For a FIT: attention heads (num_attention_heads)")] = 0,
        group_layers: Annotated[int, Field(description="For a FIT run as LAYER GROUPS (fit_jlens_artifact with part_label per group, then merge_jlens_parts): the most layers per group. The peak is then ONE group's and the time the sum of the groups'. 0 (the default) prices one fit of every layer")] = 0,
    ) -> Any:
        """Estimate an operation's cost BEFORE committing to it.

        CALL THIS FIRST for anything larger than a single readout. A lens fit
        and one readout differ by orders of magnitude (a fit is hours on a
        large model), and there is no way to tell them apart from the request
        alone. Only operations the product can actually run are priced.

        Estimates are ORDER-OF-MAGNITUDE and carry their basis. An unknown
        operation is an error rather than a cheap default — a small number would
        invite exactly the run it should warn about.
        """
        return await client.get(
            "/jlens/cost-estimate",
            operation=operation,
            d_model=d_model,
            n_layers=n_layers,
            n_positions=n_positions,
            n_prompts=n_prompts,
            weights_bytes=weights_bytes,
            n_vocab=n_vocab,
            k=k,
            n_features=n_features,
            layers_to_target=layers_to_target,
            intermediate=intermediate,
            heads=heads,
            group_layers=group_layers,
        )

    @mcp.tool()
    async def get_jlens_replication_report(
        slug: Annotated[str, Field(description="Artifact slug")],
        report_id: Annotated[Optional[str], Field(description="The stored report to read (`rr_…`, from list_jlens_replication_reports or a run's result). Omit for the newest; `legacy-unbound` reads a pre-050 report, which can be read but never cited")] = None,
    ) -> Any:
        """A recorded replication report, or null when the lens has none (BR-001).

        With `report_id`, that report (an id this lens has no report under is a 404); without, the newest stored
        report, else the pre-050 one. Published whether favourable or not. A partial run reports as partial —
        `complete: false` with the missing evaluation sets named, and each failed set kept in `sets` with its
        reason — rather than as a clean table over whatever happened to finish.
        """
        # A query in `params` (W-6 review F1); a None report_id is dropped by the client, so the newest is read.
        return await client.get("/jlens/reports/replication", slug=slug, report_id=report_id)

    @mcp.tool()
    async def list_jlens_replication_reports(
        slug: Annotated[str, Field(description="Artifact slug")],
    ) -> Any:
        """Every replication report of a lens, newest first, each whole (FR-050.26). A pre-050 report is listed last
        as `legacy-unbound`: readable, never citable by a gate record. No filter: unfavourable reports are listed
        like favourable ones (BR-001)."""
        return await client.get(f"/jlens/artifacts/{slug}/replication-reports")

    @mcp.tool()
    async def start_jlens_replication_run(
        slug: Annotated[str, Field(description="The lens (artifact slug) to measure; a model row must name it")],
        sets: Annotated[List[Dict[str, str]], Field(description="The evaluation sets, each {name, dataset_id}: name is one of multihop, multilingual, order_ops, poetry, typo, association; dataset_id a miWorkbench dataset downloaded at a recorded commit, with `prompt` and `intermediates` columns")],
        reference_commit: Annotated[str, Field(description="REQUIRED. The reference implementation's commit (hex, 7-40) whose formulas the run follows. A figure without it cannot be compared to anything later")],
        k_max: Annotated[int, Field(description="pass@k is read for k = 1..k_max")] = 100,
        gpu: Annotated[str, Field(description=GPU_PARAMETER)] = "auto",
    ) -> Any:
        """Measure a lens against the reference's evaluation sets: pass@k AUC per set, for the logit lens and this
        lens (FR-050.24). Writes ONE stored report whatever its figures; a set that fails is recorded with its reason,
        never dropped. Ablation KL and the swap test are not measured over these sets (the report's notes say so).

        REFUSES before queuing: a set name outside the six, a set named twice, a dataset that does not exist or was
        downloaded without a recorded commit (`jlens_replication_set_unknown`, `jlens_replication_set_unpinned`,
        naming the set). Long-running and model-bound; poll get_task_status, then list_jlens_replication_reports.
        """
        body: dict[str, Any] = {"slug": slug, "sets": sets, "reference_commit": reference_commit, "k_max": k_max,
                                "gpu": gpu}
        return await client.post("/jlens/replication-runs", json_body=body)

    @mcp.tool()
    async def run_jlens_intervention(
        model_id: Annotated[str, Field(description="miWorkbench model id")],
        prompt: Annotated[str, Field(description="Text to intervene on")],
        primitive: Annotated[str, Field(description="additive (steer along a direction) | projective_ablation (remove a direction's component) | coordinate_swap (EXCHANGE two tokens' coordinates; needs target_token). dynamic_topk_ablation is REFUSED — it needs lens coordinates this path does not compute, and it used to run an additive steer under its own name")],
        layers: Annotated[List[int], Field(description="Absolute layer indices to act at. DISTINCT — a repeat registers a second hook that perturbs the output of the first, so [9,9,9] at strength 1.0 applies 3.0 while the recorded recipe still says 1.0. Above a quarter of the stack the result carries `over_layer_budget`: swaps and steers oversteer easily at that width on small models (BR-017 v0.2). It is a warning, not a refusal — a deliberate whole-stack intervention is a legitimate experiment")],
        control_seed: Annotated[int, Field(description="REQUIRED in practice. 'A random direction' is not a control; 'k random directions from seed s' is, and a control nobody can reconstruct is not one")],
        prompts: Annotated[Optional[List[str]], Field(description="MORE PROMPTS, one TRIAL each. BELOW FOUR TRIALS NO OUTCOME SEPARATES: a perfect intervened arm against a perfect null control still produces overlapping Wilson intervals, so a run this small can only report `separated_from_control: false` and that says nothing about the direction. The result carries `separation_attainable` and `min_trials_for_separation` so you can tell the two apart. Tens of prompts is the useful scale")] = None,
        target_token: Annotated[Optional[str], Field(description="The token whose RANK is scored in the model's output. Defaults to direction_token. REQUIRED and must DIFFER for coordinate_swap: a swap exchanges two coordinates, and one token would be an additive steer wearing a swap's name A string the tokenizer SPLITS is scored on its FIRST piece only, because a rank is defined over one position — weaker evidence than a single token, and the result says so in `caveat`.")] = None,
        direction: Annotated[Optional[List[float]], Field(description="Explicit d_model vector to act along")] = None,
        direction_token: Annotated[Optional[str], Field(description="Resolve the direction from a token's unembedding row instead of passing d_model floats. A string the tokenizer SPLITS is usable: the direction becomes the MEAN of its pieces' rows, which is not any single token's direction. A single token is the stronger form, and a leading space usually decides which you get")] = None,
        strength: Annotated[float, Field(description="How far to move the residual, in ABSOLUTE units: the direction is scaled to unit norm at the point of use, so the same number means the same displacement for every token. It did not before — a raw unembedding row carries the token's own norm, which varies several-fold, so a sweep on two tokens was two different experiments wearing the same numbers, and the unit-norm control was not matched to it. IGNORED by projective_ablation and coordinate_swap, which take no strength; the result reports null for those rather than echoing your value")] = 1.0,
        k: Annotated[int, Field(description="Control size, matched to the intervention")] = 1,
        positions: Annotated[Optional[List[int]], Field(description="Token positions; defaults to the last")] = None,
        artifact_id: Annotated[Optional[str], Field(description="PROVENANCE, NOT A DIFFERENT MEASUREMENT. The perturbation always happens in the residual stream inside the running model; naming an artifact runs its publish gate (so an unvalidated lens cannot justify a finding) and FILES the result beside that lens in interventions.json, where it travels to HuggingFace and into a serving runtime. Name it only when the direction came from that lens — crediting it for a finding it played no part in is what the file exists to prevent. It also CONSTRAINS THE LAYERS: crediting a lens means layers it was not fitted at are refused with a 400, so omit it to run the same intervention exploratorily at any layer")] = None,
        gpu: Annotated[str, Field(description=GPU_PARAMETER)] = "auto",
        clamp_tokens: Annotated[Optional[List[str]], Field(description="MEDIATION: lens coordinates (tokens' unembedding directions, first piece each) HELD at their clean-pass values at EVERY position of `clamp_layers`, in the intervened and control arms. Without a clamp an intervention's effect and its downstream consequences are indistinguishable; with one, an effect that survives did not route through these coordinates there. Requires clamp_layers")] = None,
        clamp_layers: Annotated[Optional[List[int]], Field(description="Layers at which clamp_tokens are held. Requires clamp_tokens. At a layer you also intervene at, the clamp runs AFTER the perturbation, so it undoes the perturbation along the clamped coordinates there")] = None,
    ) -> Any:
        """Run an intervention AND its size-matched control in one pass.

        COST: `jlens_cost_estimate(operation="intervention_run", ...)` — priced
        WITH the mandatory control, so the figure is never half the run.

        THE FINDING IS `excess_over_control`, NOT `intervened_outcome`. An
        intervention that moves the output says nothing until compared with what
        a random direction of the same size does — so this tool will not run one
        without the other, and the result reports both figures alongside their
        difference so you can see the control actually ran (BR-018).

        RUNG 2. The perturbation is applied to the residual stream at
        `layers` and the forward pass CONTINUES, so what is scored is the rank
        of `target_token` in the model's own next-token distribution — its
        behaviour, not the lens's geometry. This replaced a lens-space
        displacement measure that could not see the prompt at all: the transport
        is linear, so the activation cancelled and two unrelated prompts
        returned the same number to seven significant figures.

        REPORTED AS RATES WITH INTERVALS. `intervened_top1` / `control_top1` /
        `baseline_top1` each carry hits, n and a Wilson 95% interval.
        `separated_from_control` requires the intervened and control intervals
        to be DISJOINT — a bigger rate is not a finding, and 6/10 against 5/10
        is noise. The baseline arm matters as much: an intervention that
        "achieves" what the model already did has moved nothing.

        CHECK `separation_attainable` BEFORE READING A NULL. It is false when no
        outcome at that trial count COULD have separated the intervals — below
        four trials, always. The two readings are opposite: `false` with
        `separation_attainable: true` means no effect was demonstrated; `false`
        with `separation_attainable: false` means nothing could have been, and
        the answer is more prompts rather than a different direction.

        THE CONTROL IS NORM-MATCHED BY CONSTRUCTION. Both arms move the residual
        the same distance, because the named direction is scaled to unit norm
        and the control directions already are. Records carrying
        `direction_scaling: "unit"` were produced under that rule; older ones
        without it were not, and their `strength` was multiplied by an
        unembedding row norm that nobody wrote down.

        WHEN AN ARTIFACT IS NAMED the result is recorded beside the lens in
        `interventions.json`, with the steering recipe that produced it, so the
        evidence travels with the artifact rather than living only here.

        Long-running and model-bound; poll get_task_status.
        """
        body: dict[str, Any] = {
            "model_id": model_id,
            "prompt": prompt,
            "primitive": primitive,
            "layers": layers,
            "control_seed": control_seed,
            "strength": strength,
            "k": k,
            "gpu": gpu,
        }
        if prompts:
            body["prompts"] = prompts
        if target_token:
            body["target_token"] = target_token
        if direction:
            body["direction"] = direction
        if direction_token:
            body["direction_token"] = direction_token
        if positions:
            body["positions"] = positions
        if artifact_id:
            body["artifact_id"] = artifact_id
        if clamp_tokens:
            body["clamp_tokens"] = clamp_tokens
        if clamp_layers:
            body["clamp_layers"] = clamp_layers
        return await client.post("/jlens/interventions", json_body=body)

    @mcp.tool()
    async def get_jlens_interventions(
        slug: Annotated[str, Field(description="Artifact slug from list_jlens_artifacts")],
    ) -> Any:
        """What this lens has been MEASURED to do, recorded beside the weights.

        Each record carries a `steering_recipe` — primitive, direction token,
        target token, layers, positions, strength and hook target — next to the
        rates that justify it. That is deliberate: a score alone says something
        happened without saying what to apply, so a caller can take a record
        whose intervened rate separated from its matched control and reproduce
        exactly what was tested rather than inferring a recipe from a number.

        BOUND TO THE WEIGHTS THAT WERE TESTED. Records are dropped on read if
        the lens file's digest no longer matches — a refit replaces the
        matrices, and a record describing the previous lens would attribute one
        artifact's measured behaviour to another.

        AN EMPTY LIST IS AN ANSWER: no intervention has been run against this
        lens. That is NOT the same as one that was run and moved nothing, which
        appears here with overlapping intervals.
        """
        return await client.get(f"/jlens/artifacts/{slug}/interventions")

    @mcp.tool()
    async def restore_jlens_artifact(
        slug: Annotated[str, Field(description="Artifact slug from list_jlens_artifacts")],
    ) -> Any:
        """Promote the archived artifact back into service.

        A SWAP, not a move, so this is its own undo: call it twice and you are
        back where you started, and nothing is deleted at any point.

        Publishing is otherwise last-writer-wins, and "last" means finished
        last, not best — a 400-prompt fit that never converged once published
        over a 1097-prompt fit that did, because the weaker job had been queued
        hours earlier and only got a worker once the queue drained. The publish
        guard now refuses that, but an artifact already displaced needed a shell
        rename inside the pod to recover.

        The archive is not privileged: its recorded verdict is verified against
        the file it describes before promotion, and a mismatch is refused rather
        than served.
        """
        return await client.post(f"/jlens/artifacts/{slug}/restore-superseded")

    @mcp.tool()
    async def compute_jlens_band_report(
        model_id: Annotated[str, Field(description="miWorkbench model id to profile")],
        prompts: Annotated[List[str], Field(description="Corpus to measure the per-layer profile over")],
        control_seed: Annotated[int, Field(description="REQUIRED. The autocorrelation null is drawn from it; a report whose control cannot be reproduced is not evidence")],
        layers: Annotated[Optional[List[int]], Field(description="Absolute layer indices; omit to use the artifact's layers, or every layer when no artifact is used")] = None,
        use_artifact: Annotated[bool, Field(description="Use the fitted lens dictionary. Effective dimensionality is a property of that dictionary; for the logit lens it is the identity and is recorded ABSENT rather than as a number")] = True,
        gpu: Annotated[str, Field(description=GPU_PARAMETER)] = "auto",
    ) -> Any:
        """Measure this model's band profile and derive ITS OWN boundaries.

        THE ONLY THING THAT CAN MAKE BANDS APPEAR. Until this runs for a model,
        every band surface renders nothing and `annotate_jlens_feature` returns
        workspace_class UNKNOWN — the honest answer, because the published
        sensory/workspace/motor boundaries were measured on ONE specific model
        and do not transfer to another.

        There is no way to supply boundaries and there never will be. The result
        carries `has_bands: false` and `boundaries: null` when this model's
        kurtosis profile does not support a three-way split, and that null is a
        finding, not a missing value (BR-002).

        Long-running and model-bound; poll get_task_status.
        """
        body: dict[str, Any] = {
            "model_id": model_id,
            "prompts": prompts,
            "control_seed": control_seed,
            "use_artifact": use_artifact,
            "gpu": gpu,
        }
        if layers:
            body["layers"] = layers
        return await client.post("/jlens/band-report", json_body=body)

    @mcp.tool()
    async def record_jlens_gate(
        model_id: Annotated[str, Field(description="miWorkbench model id the gate decision is about")],
        claim_set_replicated: Annotated[bool, Field(description="Whether the FULL workspace claim set replicated. This is the question BR-003 asks — a finding you supply, not a score computed here")],
        rationale: Annotated[str, Field(description="MANDATORY. A recorded decision without its reasoning is not a record")],
        larger_scale_indicated: Annotated[bool, Field(description="Whether the evidence suggests retrying at a larger scale. Produces GO_AT_LARGER_SCALE, which opens use like GO (D18); every result made under it carries the note that a larger model is indicated")] = False,
        replication_report_id: Annotated[Optional[str], Field(description="Replication report this decision rests on. A GO or GO-AT-LARGER-SCALE must cite one measured on this same lens file")] = None,
        approval_request_id: Annotated[Optional[str], Field(description="The id the first call answered, once the operator approved it; send it with the SAME arguments to record (once)")] = None,
    ) -> Any:
        """Record the Phase-0 GO / NO-GO decision (BR-003). WAITS FOR THE OPERATOR (FR-050.7): the first call files
        `record_jlens_gate` and answers pending, recording nothing; once the operator approves in miWorkbench's
        approvals banner, call again with the SAME arguments plus `approval_request_id`, and the record names you and
        the approval (`decided_by`, `approval_id`).

        REFUSES, before anything is filed: no band report to weigh (or one without its control seed), a lens whose
        weights identity is unrecorded or stale, and a GO or GO-AT-LARGER-SCALE that cites no replication report
        measured on this lens file. A gate decision with no evidence behind it is what this gate exists to prevent.

        There is deliberately NO numeric criterion. A threshold on any single
        metric would become the definition of the gate, and the metric most
        likely to be reached for is next-token agreement, which BR-004 forbids
        being scored on at all. NO_GO is a complete, publishable outcome and
        persists exactly like GO.
        """
        headers = None
        if approval_request_id is not None:
            headers = {approval_payload.APPROVAL_REQUEST_HEADER: approval_request_id}
        return family.relay_route_pending(await client.post(
            "/jlens/gate-requests",
            json_body={
                "model_id": model_id,
                "claim_set_replicated": claim_set_replicated,
                "larger_scale_indicated": larger_scale_indicated,
                "rationale": rationale,
                "replication_report_id": replication_report_id,
            },
            headers=headers,
        ))

    @mcp.tool()
    async def request_jlens_override(
        slug: Annotated[str, Field(description="The lens (artifact slug from list_jlens_artifacts) whose gate blocks the use")],
        path_class: Annotated[Literal["intervention", "watchlist", "annotation", "decomposition", "export_miserver", "export_hf"], Field(description="The use the override covers. One approval stands per lens FILE and use (D20): an override for `intervention` does not open `decomposition`")],
        reason: Annotated[str, Field(description="Why this lens may be used while its gate blocks it. The operator reads it before deciding, and every result made under the override carries it", min_length=1, max_length=2000)],
    ) -> Any:
        """Ask the operator to let BR-104 work (interventions, watchlists, annotation, decomposition, exports) run on a
        lens whose gate blocks it (`none`, `stale` band report, `no_go`, or an unrecorded weights identity).

        YOU CANNOT APPROVE IT. The first call files `acknowledge_jlens_ungated` and answers pending; the operator
        decides in miWorkbench's approvals banner (poll get_approval_status). Once approved the override STANDS: send the
        J-lens request that was refused `jlens_ungated` again, unchanged; no approval id is sent or spent, and later runs
        of the same use on the same lens file need no new approval. Calling this again answers `standing`.

        `not_needed`: the gate does not block this use. A lens that is STALE against the loaded weights is refused, not
        overridable: refit it. An override never makes a lens gated: the gate route, miServer's handoff and miForge do
        not accept it as a gate. A changed lens file has no standing override; ask again.
        """
        return family.relay_route_pending(await client.post(
            "/jlens/overrides", json_body={"slug": slug, "path_class": path_class, "reason": reason}))

    @mcp.tool()
    async def revoke_jlens_override(
        approval_id: Annotated[str, Field(description="The override's approval_id, from list_jlens_overrides", min_length=1)],
        reason: Annotated[str, Field(description="Why the override ends", min_length=1, max_length=2000)],
    ) -> Any:
        """Ask the operator to revoke a standing J-lens override. YOU CANNOT APPROVE IT: this files
        `revoke_jlens_override` and answers pending; the operator decides in miWorkbench's approvals banner (poll
        get_approval_status). Once approved the revocation is recorded and nothing is called again.

        A revocation stops NEW runs only: results already made under the override keep the record they ran under, and
        list_jlens_overrides shows `revoked_at`."""
        return family.relay_route_pending(await client.post(
            f"/jlens/overrides/{approval_id}/revoke", json_body={"reason": reason}))

    @mcp.tool()
    async def list_jlens_overrides(
        slug: Annotated[Optional[str], Field(description="Only this lens's overrides (artifact slug); omit for every lens")] = None,
    ) -> Any:
        """Every J-lens override grant, newest first: the lens file (`lens_sha256`) and use (`path_class`) it covers,
        the reason, who asked, `approved_at`, `revoked_at` (null while it has not been revoked) and `standing` (whether
        it is the one that covers that lens file and use now). Read-only."""
        return await client.get("/jlens/overrides", slug=slug)  # a None query is dropped by the client

    @mcp.tool()
    async def preview_jlens_repo(
        repo_id: Annotated[str, Field(description="HuggingFace repo holding one or more lenses, e.g. 'neuronpedia/jacobian-lens'")],
        model_id: Annotated[Optional[str], Field(description="miWorkbench model this would be attached to. Supply it: the response then carries a per-file envelope verdict for THAT model's dimensions, which is the difference between choosing a path and guessing one")] = None,
        revision: Annotated[Optional[str], Field(description="Commit, branch or tag. Omit and the response reports the sha `main` currently resolves to — pass THAT to acquire, or the acquisition names a moving target")] = None,
        access_token: Annotated[Optional[str], Field(description="For a private repo. Falls back to the configured token, then the stored one")] = None,
    ) -> Any:
        """List the files in a repo that could be a J-lens, with sizes.

        READ-ONLY, AND SPENDING A REQUEST INSTEAD OF A DOWNLOAD. A mistyped path
        otherwise costs a multi-gigabyte fetch and a slot on the single-GPU
        queue before anything notices.

        It lists every `*.pt` / `*.safetensors`, not only conformant
        `*_jacobian_lens.pt` names: community repos publish `qwen3_8b_lens.pt`
        and `gemma2_9b_jlens.pt`, and filtering to the conformant name would
        hide exactly the repos this exists to reach.

        `has_config` is the field to read first. A file beside a `config.yaml`
        declares which weights it was fitted for, so its weight identity can be
        CHECKED; one without leaves the pairing resting on your assertion, and
        the artifact records that it does.
        """
        body: dict[str, Any] = {"repo_id": repo_id}
        if model_id:
            body["model_id"] = model_id
        if revision:
            body["revision"] = revision
        if access_token:
            body["access_token"] = access_token
        return await client.post("/jlens/acquire/preview", json_body=body)

    @mcp.tool()
    async def publish_jlens_artifact(
        model_id: Annotated[str, Field(description="miWorkbench model whose PUBLISHED lens to upload. A staged artifact is not published and is refused")],
        target_repo: Annotated[str, Field(description="HuggingFace repo to publish into, e.g. 'you/jacobian-lenses'")],
        access_token: Annotated[Optional[str], Field(description="A token with WRITE access. Required — the read path may run anonymously, an upload cannot, and it is refused rather than attempted with an empty credential")] = None,
        dataset: Annotated[str, Field(description="Corpus segment of the published path, per the conformance layout <model>/jlens/<dataset>/. Name the corpus the fit was drawn from; 'mistudio' is the honest default for an ad-hoc one")] = "mistudio",
        create_repo: Annotated[bool, Field(description="Create the repo if it does not exist")] = False,
        private: Annotated[bool, Field(description="Make a newly created repo private")] = False,
    ) -> Any:
        """Publish a validated lens so others can mount it. Poll get_task_status.

        WHAT TRAVELS: the checkpoint in the conformant wrapper shape, its
        `config.yaml`, and a README stating the recipe and what was checked.

        WHAT DOES NOT: `validation.json` and `acquisition.json`. The first is
        this installation's verdict on its own copy — including two classes
        recorded as DEFERRED because they need a live external consumer and have
        never been run anywhere — and shipping it invites a reader to take a
        local verdict for the lens's own. The README says so in words instead.

        Band boundaries are never included and must not be inferred from
        anything here: the published figures were measured on one specific model
        and porting them is the error this project forbids by construction.
        """
        body: dict[str, Any] = {
            "model_id": model_id,
            "target_repo": target_repo,
            "dataset": dataset,
            "create_repo": create_repo,
            "private": private,
        }
        if access_token:
            body["access_token"] = access_token
        return await client.post("/jlens/publish", json_body=body)

    @mcp.tool()
    async def acquire_jlens_artifact(
        model_id: Annotated[str, Field(description="miWorkbench model to attach the lens to. Its WEIGHTS MUST BE DOWNLOADED — validating an acquired lens means reading out through it, which runs a real forward pass. Refused synchronously otherwise")],
        repo_id: Annotated[str, Field(description="HuggingFace repo to take it from")],
        path_in_repo: Annotated[str, Field(description="Exact file path inside the repo. Use preview_jlens_repo to find it rather than guessing — a wrong path costs a multi-gigabyte download")],
        revision: Annotated[Optional[str], Field(description="Commit to pin. Omit and the resolved sha of `main` is used AND RECORDED, so the acquisition stays reproducible either way")] = None,
        access_token: Annotated[Optional[str], Field(description="For a private repo. Falls back to the configured token, then the stored one")] = None,
        allow_coverage_loss: Annotated[bool, Field(description="Publish even though the artifact this REPLACES covers layers the downloaded one does not. Off by default")] = False,
        allow_quality_regression: Annotated[bool, Field(description="Publish even when this lens is weaker evidence than the one it replaces. Off by default — and note the gate cannot fire when the downloaded lens declares no prompt count, so read `displaced` in the result rather than trusting silence")] = False,
        gpu: Annotated[str, Field(description=GPU_PARAMETER)] = "auto",
    ) -> Any:
        """Adopt a lens someone else fitted. GPU-bound; poll get_task_status.

        FITTING REMAINS THE PRIMARY PATH — published lenses exist for a limited
        model set, and most models this workbench runs are not in it. This is
        the cheaper route when one does exist: minutes and a download instead of
        a GPU hour.

        WHAT IS AND IS NOT CHECKED. The artifact is validated exactly as a local
        fit is, including a real SEMANTIC readout on the same fixture, so it can
        only publish if it actually discriminates. Beyond that:

        * `weight_identity` is `verified` when the publisher's own config names
          these weights, `unverified` when they named none, and a MISMATCH is
          refused outright — a lens fitted for different weights produces a
          complete, plausible readout that is wrong.
        * `bytes_identical` says whether what we serve is bit-for-bit what they
          published.
        * the layer indexing convention and the target layer are read OFF THE
          TENSORS, because a semantic check scans every fitted layer and so
          cannot catch a foreign convention.

        It does NOT reproduce the fit. `n_prompts` and `converged` in the
        resulting recipe are the publisher's figures, marked as such.
        """
        body: dict[str, Any] = {
            "model_id": model_id,
            "repo_id": repo_id,
            "path_in_repo": path_in_repo,
            "allow_coverage_loss": allow_coverage_loss,
            "allow_quality_regression": allow_quality_regression,
            "gpu": gpu,
        }
        if revision:
            body["revision"] = revision
        if access_token:
            body["access_token"] = access_token
        return await client.post("/jlens/acquire", json_body=body)

    @mcp.tool()
    async def fit_jlens_artifact(
        model_id: Annotated[str, Field(description="miWorkbench model id to fit a lens for")],
        prompts: Annotated[List[str], Field(description="Fitting corpus. The fitter REFUSES fewer than 100 — an under-fitted lens is indistinguishable from a fitted one by inspection")],
        layers: Annotated[Optional[List[int]], Field(description="Absolute layer indices; omit for every layer")] = None,
        freeze_qk: Annotated[bool, Field(description="Freeze attention patterns. OFF by default — the paper treats freezing as an ABLATION, not the standard recipe. It slightly reduces readout quality while tending to produce directions that respond MORE strongly to intervention — an association reported by the source paper, not a validated claim about this artifact, and the reason frozen-Q/K is the suggested variant when the lens is built for intervention work rather than reading. INAPPLICABLE on layers that do not attend, and recorded per layer rather than claimed wholesale")] = False,
        corpus_name: Annotated[str, Field(description="Recorded in the artifact's recipe (BR-007) — name the corpus, do not leave it unspecified")] = "unspecified",
        convergence_delta: Annotated[Optional[float], Field(description="Relative Frobenius change in J below which the fit is settled. Omit for the fitter default (1e-3). A LOOSER value converges sooner without more corpus; the artifact records whichever was used, so two fits are never compared as though they met the same criterion")] = None,
        freeze_norms: Annotated[bool, Field(description="Freeze normalisation statistics too. Off by default: freezing makes the map exactly AFFINE, which is convenient and is not what the paper computes — its J is a local linearisation whose departure is reported rather than engineered away")] = False,
        target_layer: Annotated[str, Field(description="'penultimate' (default) or 'final'. The last block is specialised for next-token calibration and adds noise, per BRD A.2. Layers ABOVE the target are REFUSED — their gradient to it is zero by causality, and a zero lens reads out as confident uniform noise")] = "penultimate",
        allow_coverage_loss: Annotated[bool, Field(description="Publish even though the EXISTING artifact covers layers this fit does not. Off by default and refused otherwise — a 16-layer lens was once destroyed by a 9-layer refit with no warning. Losing coverage must be a decision")] = False,
        allow_quality_regression: Annotated[bool, Field(description="Publish even when this fit is WEAKER evidence than the artifact it replaces — fewer prompts, or not converged where the published one converged. OFF by default: publishing is otherwise last-writer-wins, and a stale job that finishes last is still last. A 400-prompt non-converged fit once published over a 1097-prompt converged one this way")] = False,
        semantic_probe: Annotated[Optional[Dict[str, Any]], Field(description="Fixture for the SEMANTIC check: {prompt, expected_intermediate, control_prompt?, layer?, top_k?}. WITHOUT IT NOTHING IS PUBLISHED — the check cannot run and the suite fails closed. The intermediate must NOT appear in the prompt, or a lens encoding nothing would pass. Omit `layer` to SCAN every fitted layer (the default: which depth carries an intermediate is a property of the model, not something to assert); naming a layer pins the check to it. `control_prompt` is an unrelated prompt for which the intermediate would be absurd — if it surfaces there too the check FAILS, because a lens that answers the same thing to everything has shown nothing")] = None,
        gpu: Annotated[str, Field(description=FIT_GPU_PARAMETER)] = "auto",
        part_label: Annotated[Optional[str], Field(description="Keep this fit as a LAYER-GROUP PART under this label (1-64 of a-z 0-9 . _ -) instead of publishing it. For a model whose full-layer fit does not fit one card: fit each group of `layers` with its own label and the SAME corpus and recipe, then merge_jlens_parts. Price it first with jlens_cost_estimate(group_layers=...)")] = None,
        replace_part: Annotated[bool, Field(description="Overwrite a part already kept under part_label. Off by default: a part is completed GPU work")] = False,
    ) -> Any:
        """Queue a J-lens fit. GPU-bound and long-running; poll get_task_status.

        COST FIRST: call `jlens_cost_estimate(operation="artifact_construction",
        d_model=..., n_layers=<layers you will fit>, n_positions=128,
        n_prompts=..., weights_bytes=...)`. A fit is HOURS on a large model (the
        one measured gemma-4-12B fit took ~7), and fitting fewer layers is the
        lever — it cuts both the count and the depth of every pass.

        Fitting is the PRIMARY path, not a fallback: pre-fitted lenses exist
        for a limited model set and most models this workbench runs are not in
        it.

        SUPPLY `semantic_probe` OR NOTHING IS PUBLISHED. The SEMANTIC class
        needs a loaded model and a fixture, and an artifact validated without
        it can never be published — by design, since publishing on an unrun
        check is the failure the suite exists to prevent. A fit without it
        succeeds, validates partially, and is discarded; the result says so in
        `unpublished_reason`.

        The result carries a per-check validation report. An artifact that is
        `serviceable` can be read out locally; `passed` additionally requires
        the two consumer-interop checks, which need a live external consumer
        and are deferred until handover.
        """
        body: dict[str, Any] = {
            "model_id": model_id,
            "prompts": prompts,
            "freeze_qk": freeze_qk,
            "corpus_name": corpus_name,
            "allow_coverage_loss": allow_coverage_loss,
            "allow_quality_regression": allow_quality_regression,
            "freeze_norms": freeze_norms,
            "target_layer": target_layer,
            "gpu": gpu,
            **({"convergence_delta": convergence_delta} if convergence_delta else {}),
        }
        if layers:
            body["layers"] = layers
        if semantic_probe:
            body["semantic_probe"] = semantic_probe
        if part_label:
            body["part_label"] = part_label
            body["replace_part"] = replace_part
        return await client.post("/jlens/fit", json_body=body)

    @mcp.tool()
    async def list_jlens_fit_parts(
        model_id: Annotated[str, Field(description="miWorkbench model id whose layer-group parts to list")],
    ) -> Any:
        """The layer-group fit parts kept for a model (fits started with `part_label`): each part's label, layers,
        lens SHA-256, corpus, prompt count and when it was written. Empty when none are kept. CPU only."""
        return await client.get("/jlens/parts", model_id=model_id)

    @mcp.tool()
    async def merge_jlens_parts(
        model_id: Annotated[str, Field(description="miWorkbench model id whose parts to merge")],
        parts: Annotated[Optional[List[str]], Field(description="Part labels to merge (at least two), from list_jlens_fit_parts; omit to merge every kept part")] = None,
        replace_staged: Annotated[bool, Field(description="Overwrite a fit already in the model's staging directory. Off by default: it may be completed work a gate refused")] = False,
    ) -> Any:
        """Merge J-lens parts fitted on DISJOINT layer groups of the same model into one artifact. CPU only.

        REFUSED, naming the field (`jlens_merge_mismatch`: `field` and each part's value in `values`), when the parts
        disagree on the weights identity, d_model, target_layer, freeze_qk, freeze_norms, the fitter's library
        versions, the corpus, the convergence threshold or the dtype, or overlap in layers.

        The merged artifact records each part's provenance (`merged_from` in its config.yaml), has a FRESH lens
        SHA-256, and passes NAMING, STRUCTURAL and ENVELOPE before it is kept. It is STAGED, not served: publish it
        with `revalidate_jlens_artifact` (a semantic_probe is needed), then record its gate with `record_jlens_gate`.
        Its gate starts at `none`: the parts' gates never carry over.
        """
        body: dict[str, Any] = {"model_id": model_id, "replace_staged": replace_staged}
        if parts is not None:
            body["parts"] = list(parts)
        return await client.post("/jlens/parts/merge", json_body=body)

    # ── 2026-10-19 (MCP gap closure): probe mode, token check, staged re-validation, documents ──

    @mcp.tool()
    async def jlens_probe(
        model_id: Annotated[str, Field(description="miWorkbench model id (m_xxxxxxxx)")],
        prompt: Annotated[str, Field(description="Text to probe, max 8000 characters")],
        tokens: Annotated[List[str], Field(description="Named directions to score (1-256). Each must be ONE token in this model's vocabulary — check with jlens_token_check first", min_length=1, max_length=256)],
        layers: Annotated[Optional[List[int]], Field(description="Absolute layer indices; omit for every layer")] = None,
        artifact_id: Annotated[Optional[str], Field(description="A validated artifact fitted for THIS model's weights, for the Jacobian lens; omit for the logit lens")] = None,
        gpu: Annotated[str, Field(description=GPU_PARAMETER)] = "auto",
    ) -> Any:
        """QUEUE probe mode: score NAMED directions per layer without ranking the vocabulary.
        Returns a task id; poll `get_jlens_probe(task_id)`.

        Distinct from `jlens_readout`: the readout ranks the whole vocabulary under a
        data-dependent normalisation this does not apply, so the two CAN disagree, and the result
        records which mode produced it. RUNG 0, like a readout: a direction's score says it was
        present, not that the model used it.
        """
        body: dict[str, Any] = {"model_id": model_id, "prompt": prompt,
                                "tokens": list(tokens), "gpu": gpu}
        if layers is not None:
            body["layers"] = list(layers)
        if artifact_id is not None:
            body["artifact_id"] = artifact_id
        return await client.post("/jlens/probe", json_body=body)

    @mcp.tool()
    async def get_jlens_probe(
        task_id: Annotated[str, Field(description="Task id from jlens_probe")],
    ) -> Any:
        """Poll a probe. A FAILURE carries its reason, never an empty score list — an empty
        list on a failed task would read as "the probe found nothing"."""
        return await client.get(f"/jlens/probe/{task_id}")

    @mcp.tool()
    async def jlens_token_check(
        model_id: Annotated[str, Field(description="miWorkbench model id (m_xxxxxxxx) whose tokenizer to use")],
        tokens: Annotated[List[str], Field(description="Hand-typed strings to check, 1-32. Leading spaces matter (' Paris' vs 'Paris')", min_length=1, max_length=32)],
    ) -> Any:
        """Is each string a SINGLE token in this model's vocabulary? A lens direction is one
        unembedding row, so a multi-token name has no direction. Returns the ids each string
        encodes to, `usable`, and the pieces a multi-token string split into. CPU only."""
        return await client.post(
            "/jlens/token-check", json_body={"model_id": model_id, "tokens": list(tokens)}
        )

    @mcp.tool()
    async def revalidate_jlens_artifact(
        model_id: Annotated[str, Field(description="Model whose STAGED artifact (a fit that validation refused) to re-validate")],
        semantic_probe: Annotated[Optional[Dict[str, Any]], Field(description="The fixture the SEMANTIC check needs — usually the point: the previous refusal was a bad probe, not a bad lens")] = None,
        allow_coverage_loss: Annotated[bool, Field(description="Commit even if coverage dropped against the artifact it replaces")] = False,
        allow_quality_regression: Annotated[bool, Field(description="Commit even if quality regressed against the artifact it replaces")] = False,
        gpu: Annotated[str, Field(description=GPU_PARAMETER)] = "auto",
    ) -> Any:
        """Re-validate a STAGED J-lens artifact — work a fit already did — and commit it if it
        passes, without paying for the fit again. Returns a task id (GPU: SEMANTIC runs a real
        forward pass). Refused up front when the model is unknown or nothing is staged.

        Use this after `fit_jlens_artifact` ended in a validation refusal. A COMMITTED artifact
        is re-checked with `validate_jlens_artifact` instead."""
        body: dict[str, Any] = {
            "model_id": model_id,
            "allow_coverage_loss": allow_coverage_loss,
            "allow_quality_regression": allow_quality_regression,
            "gpu": gpu,
        }
        if semantic_probe is not None:
            body["semantic_probe"] = semantic_probe
        return await client.post("/jlens/artifacts/revalidate", json_body=body)

    @mcp.tool()
    async def get_jlens_artifact_document(
        slug: Annotated[str, Field(description="Committed artifact slug from list_jlens_artifacts")],
    ) -> Any:
        """The artifact as a portable `mistudio.jlens-artifact/v1` document — for a consumer
        that MOUNTS the lens directory. Carries no weights. 409 when the artifact's own config
        lacks a fact the document must state (refusing beats inventing provenance)."""
        return await client.get(f"/jlens/artifacts/{slug}/document")

    @mcp.tool()
    async def validate_jlens_document(
        document: Annotated[Dict[str, Any], Field(description="A J-space interchange document (one of the four versioned kinds)")],
    ) -> Any:
        """Validate a J-space interchange document by its versioned `kind`. Stores NOTHING.
        An unknown kind — including a NEWER version of a known one — is a 422, never read as
        the older version with fields missing."""
        return await client.post("/jlens/documents/validate", json_body=document)
