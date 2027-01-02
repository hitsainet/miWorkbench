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

from typing import Annotated, Any, Dict, List, Literal, Optional, Union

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
        task_id: Annotated[str, Field(description="Celery task id a J-space tool returned (fit, acquire, readout, probe, band report, intervention; NOT the tq_ row id)")],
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
        """List J-lens artifacts present in the mounted registry: EVERY lens of every model (ENH-016 B5).

        Each entry carries `lens_id` (= `slug`, the directory name), `model_slug`, `variant` and `is_default`: a
        model's default lens is `<model-slug>`, its other lenses `<model-slug>@<variant>`. Every tool that names a
        lens (`slug`, `artifact_id`, `lens_id`) takes a lens id; a bare model slug means the default lens.
        `set_default_jlens` makes another lens the default. `size_bytes` is each lens's size on disk.

        PRESENCE, NOT VALIDITY. An artifact appearing here has not been
        validated — run validate_jlens_artifact before trusting one. The
        consumer's lens loading fails at request time WITHOUT RAISING, so an
        unvalidated artifact presents as a feature that quietly returns
        nothing rather than as an error.
        """
        return await client.get("/jlens/artifacts")

    @mcp.tool()
    async def validate_jlens_artifact(
        slug: Annotated[str, Field(description="Lens id (slug) from list_jlens_artifacts: <model-slug> for the default lens, <model-slug>@<variant> for another")],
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
        slug: Annotated[str, Field(description="Lens id (slug) from list_jlens_artifacts: <model-slug> for the default lens, <model-slug>@<variant> for another")],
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
        slug: Annotated[str, Field(description="Lens id (slug) from list_jlens_artifacts: <model-slug> for the default lens, <model-slug>@<variant> for another")],
    ) -> Any:
        """The lens's Hub publications, oldest first; empty when it was never published from here.

        Each record names the Hub `repo`, the commit (`revision`), `path_in_repo`, the `files` actually uploaded, and
        two digests: `local_lens_sha256` (this installation's lens file) and `shipped_lens_sha256` (the bytes on the
        Hub, which miServer verifies a mounted lens against), with `published_at` and `published_by`.
        """
        return await client.get(f"/jlens/artifacts/{slug}/publications")

    @mcp.tool()
    async def export_jlens_handoff(
        model_id: Annotated[str, Field(description="miWorkbench model whose lens to export")],
        lens_id: Annotated[Optional[str], Field(description="Lens id (`<model-slug>` or `<model-slug>@<variant>`, from list_jlens_artifacts); omit for the model's default lens")] = None,
        watchlist_ids: Annotated[Optional[List[str]], Field(description="Saved watchlists (054) to carry, each with a complete scoring block and test vectors")] = None,
        profile_record_keys: Annotated[Optional[List[str]], Field(description="Intervention records to carry as profiles: `record_key` values from list_jlens_handoffs (readiness.profiles)")] = None,
        acknowledge_unvalidated: Annotated[Optional[Dict[str, str]], Field(description="record_key -> reason, for a record below rung 2 or not separated from control (needs_acknowledgement); the profile carries the acknowledgement")] = None,
        positions_scope: Annotated[Optional[Dict[str, Literal["all", "prompt", "generated"]]], Field(description="record_key -> where miServer applies the profile when serving; absent means all")] = None,
        profile_names: Annotated[Optional[Dict[str, str]], Field(description="record_key -> the name miServer gives the imported profile (1 to 128 characters); absent means miServer's generated `pr_…`. Kept beside the stored handoff (not in its document) and applied by send_jlens_handoff_to_miserver with miServer's rename")] = None,
        test_vector_tolerance: Annotated[Optional[float], Field(description="A floor for the test vectors' absolute tolerance, above the measured float32-vs-served difference")] = None,
        acknowledge_ungated: Annotated[bool, Field(description="Export although the lens's gate blocks it (no gate, stale, NO-GO): asks the operator for an override (request waits for the operator)")] = False,
        override_reason: Annotated[Optional[str], Field(description="Why, with acknowledge_ungated")] = None,
        gpu: Annotated[str, Field(description=GPU_PARAMETER)] = "auto",
    ) -> Any:
        """QUEUE a handoff export: one `miworkbench.jlens-handoff/v1` document carrying everything miServer needs to
        mount the lens, arm its watchlists and activate its intervention profiles (ENH-016 051-B). Poll
        get_task_status; the completed row names the handoff: send it to miServer by id with
        send_jlens_handoff_to_miserver (lens, and on request its watchlists and profiles).

        REFUSED (nothing queued): an ungated lens (`jlens_ungated`; record a gate or ask for an override), a stale or
        unrecorded weights identity (`jlens_stale_lens`, `jlens_identity_unrecorded`: refit), a lens never published
        or published as another file (`jlens_not_published`, `jlens_publication_stale`: publish_jlens_artifact
        first), an unknown record key (`jlens_profile_unknown`), a weak record without a reason
        (`jlens_profile_unvalidated`), and a watchlist missing a field (`jlens_watchlist_incomplete`, `field`).
        The document is validated against the contract's rules R1 to R7 before it is written (`jlens_handoff_invalid`).

        Loads the model on a card (directions, test vectors). From this server the export QUEUES AT ONCE, with no
        approval step (045 FR-13: the MCP pod is exempt from the REST GPU gates, as for fit_jlens_artifact and
        start_jlens_pass_at_k); another agent calling the REST route directly files an `export_jlens_handoff`
        approval and waits for the operator. The lens's gate still applies (`acknowledge_ungated` files an override).
        """
        body: dict[str, Any] = {"model_id": model_id, "gpu": gpu,
                                "watchlist_ids": list(watchlist_ids or []),
                                "profile_record_keys": list(profile_record_keys or []),
                                "acknowledge_unvalidated": dict(acknowledge_unvalidated or {}),
                                "positions_scope": dict(positions_scope or {})}
        if profile_names:
            body["profile_names"] = dict(profile_names)
        if lens_id is not None:
            body["lens_id"] = lens_id
        if test_vector_tolerance is not None:
            body["test_vector_tolerance"] = test_vector_tolerance
        if acknowledge_ungated:
            body["acknowledge_ungated"] = True
        if override_reason is not None:
            body["override_reason"] = override_reason
        return await client.post("/jlens/handoffs", json_body=body, timeout=180.0)

    @mcp.tool()
    async def list_jlens_handoffs(
        slug: Annotated[str, Field(description="Lens id (artifact slug) from list_jlens_artifacts")],
    ) -> Any:
        """A lens's stored handoffs, newest first (each re-validated; `stale` when the lens file changed or was
        published again since), and `readiness`: whether the publication is current (`refusal` names the code an
        export would meet now), the intervention records as profile candidates (`record_key`, `eligible`,
        `needs_acknowledgement`, `reason`), and whether saved watchlists are on this build.
        """
        return await client.get(f"/jlens/artifacts/{slug}/handoffs")

    @mcp.tool()
    async def get_jlens_handoff(
        handoff_id: Annotated[str, Field(description="Handoff id (ho_...) from list_jlens_handoffs or the export's task")],
    ) -> Any:
        """One stored handoff document (`document`), re-validated on read: `violations` lists any rule it breaks as
        it reads now; a `stale` one (lens changed or republished) carries a `warning` and must not be imported as
        current. To import it into miServer, prefer send_jlens_handoff_to_miserver (by id: a handoff with profiles is
        too large to pass through a tool call); passing `document` to miserver_import_jlens_lens as `handoff` also works
        for a small one.
        """
        return await client.get(f"/jlens/handoffs/{handoff_id}")

    @mcp.tool()
    async def send_jlens_handoff_to_miserver(
        handoff_id: Annotated[str, Field(description="Handoff id (ho_...) from list_jlens_handoffs or the export's task")],
        include_watchlists: Annotated[bool, Field(description="Also import each watchlist entry the handoff carries")] = False,
        include_profiles: Annotated[bool, Field(description="Also import each intervention profile the handoff carries")] = False,
        on_conflict: Annotated[Literal["rename", "fail"], Field(description="A watchlist name miServer already holds: add a suffix (rename) or refuse that entry")] = "rename",
        profile_scope: Annotated[Optional[Literal["block_output", "write"]], Field(description="Where each imported profile acts in miServer: block_output (default) or write (the block's attention and MLP write matrices, which a weight edit reproduces exactly; projective_ablation and coordinate_swap only). Change it later with miserver_set_jlens_profile_scope")] = None,
    ) -> Any:
        """Import a stored handoff into miServer BY ID: miWorkbench reads the document itself and posts it to miServer,
        so nothing large passes through this call. Imports the lens, and with the flags each watchlist entry and each
        intervention profile; answers one report per item (`lens`, `watchlists[]`, `profiles[]`, each `imported` or
        `refused` with miServer's code), `not_sent` for entries not asked for, and `next` (poll
        miserver_get_jlens_lens while the lens reads `importing`). One refused item does not stop the others; a
        profile refused `JLENS_NOT_FOUND` because its lens was refused can be sent again once the lens is in.

        REFUSED, nothing sent: an unknown handoff (404), a stale one (`jlens_handoff_stale`: export again), one that
        breaks the contract now (`jlens_handoff_invalid`), miServer not connected (`miserver_not_configured`) or not
        answering (`miserver_unreachable`). Not gated: miServer's imports mount, arm and serve nothing; mounting,
        arming and activating stay miServer's own approvals.
        """
        body: dict[str, Any] = {"include_watchlists": include_watchlists, "include_profiles": include_profiles,
                                "on_conflict": on_conflict}
        if profile_scope:
            body["profile_scope"] = profile_scope
        return await client.post(f"/jlens/handoffs/{handoff_id}/send-to-miserver", json_body=body, timeout=180.0)

    @mcp.tool()
    async def set_sent_jlens_profile_scope(
        profile_id: Annotated[str, Field(description="miServer's profile id (`jp_…`), from send_jlens_handoff_to_miserver's report", min_length=1, max_length=32)],
        scope: Annotated[Literal["block_output", "write"], Field(description="block_output (the block's output) or write (the block's attention and MLP write matrices, which a weight edit reproduces exactly)")],
    ) -> Any:
        """Set where an INACTIVE miServer profile acts, through miWorkbench (the route the J-Lens handoff card uses;
        miServer v1.51). Same effect as miserver_set_jlens_profile_scope. Answers {profile_id, name, scope, active,
        primitive}. Refused: `miserver_refused` with miServer's `miserver_code` (`JLENS_PROFILE_ACTIVE` 409: deactivate
        it first; `JLENS_WRITE_SCOPE_UNSUPPORTED` 422; `JLENS_PROFILE_NOT_FOUND` 404), `miserver_not_configured`,
        `miserver_unreachable`. Not gated."""
        return await client.post(f"/jlens/miserver-profiles/{profile_id}/scope", json_body={"scope": scope})

    @mcp.tool()
    async def rename_sent_jlens_profile(
        profile_id: Annotated[str, Field(description="miServer's profile id (`jp_…`), from send_jlens_handoff_to_miserver's report", min_length=1, max_length=32)],
        name: Annotated[str, Field(description="The new name, 1 to 128 characters after trimming", min_length=1, max_length=128)],
    ) -> Any:
        """Rename a miServer intervention profile through miWorkbench (the route the J-Lens handoff card uses; demo gap
        G1). Same effect as miserver_rename_jlens_profile. Answers {profile_id, name, scope, active, primitive}.
        Refused: `miserver_refused` with miServer's `miserver_code` (`JLENS_PROFILE_NOT_FOUND` 404, 422 for a bad
        name), `miserver_not_configured`, `miserver_unreachable`. Not gated: a name changes nothing served."""
        return await client.patch(f"/jlens/miserver-profiles/{profile_id}", json_body={"name": name})

    @mcp.tool()
    async def publish_jlens_handoff_to_hub(
        handoff_id: Annotated[str, Field(description="Handoff id (ho_...) from list_jlens_handoffs; it must be current, not stale")],
        access_token: Annotated[Optional[str], Field(description="A token with WRITE access to the lens's Hub repository. Omit to use the configured one; an upload is refused rather than attempted with no credential. Used for the upload only: never logged, stored or returned")] = None,
        include_profiles: Annotated[bool, Field(description="Upload the handoff's intervention profiles")] = True,
        include_watchlists: Annotated[bool, Field(description="Upload the handoff's watchlist entries too")] = False,
    ) -> Any:
        """Publish a handoff's intervention profiles (and optionally watchlists) to the Hub beside its lens, so
        miServer can import them from there (miserver_list_jlens_hub_documents, miserver_import_jlens_hub_document).

        Uploads, in ONE Hub commit under the lens's published directory: `profiles/<profile_id>.json`,
        `watchlists/<name>.json` and `documents-index.json` (each file's SHA-256 and the shipped lens digest it binds).
        Answers the recorded publication {repo, revision, path_in_repo, handoff_id, lens_sha256, files, index_sha256}.

        Refused before anything is uploaded: a stale handoff (`jlens_publication_stale`: export a new one), nothing to
        publish (`jlens_hub_nothing_to_publish`), no token (`jlens_hub_token_missing`), and a Hub lens file that is
        absent or not the bytes the handoff binds (`jlens_hub_lens_mismatch`: publish_jlens_artifact, then export).
        """
        body: dict[str, Any] = {"include_profiles": include_profiles, "include_watchlists": include_watchlists}
        if access_token:
            body["access_token"] = access_token
        return await client.post(f"/jlens/handoffs/{handoff_id}/hub-documents", json_body=body)

    @mcp.tool()
    async def list_jlens_hub_documents_publications(
        handoff_id: Annotated[str, Field(description="Handoff id (ho_...)")],
    ) -> Any:
        """A handoff's recorded Hub publications of its documents, oldest first: repo, revision, files and digests."""
        return await client.get(f"/jlens/handoffs/{handoff_id}/hub-documents")

    @mcp.tool()
    async def get_jlens_gate(
        slug: Annotated[str, Field(description="Lens id (slug) from list_jlens_artifacts: <model-slug> for the default lens, <model-slug>@<variant> for another")],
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
        artifact_id: Annotated[Optional[str], Field(description="Required for JACOBIAN_LENS; a lens id of THIS model from list_jlens_artifacts (<model-slug> = its default lens, <model-slug>@<variant> another lens; ENH-016 B5)")] = None,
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
        detail: Annotated[Literal["summary", "full"], Field(description="summary (the default here): per position asked, per lens type, per layer, the top-k tokens and the ranks of `tokens`, a few KB. full: the stored readout (300-750 KB whole); page it with position_offset/position_limit or positions")] = "summary",
        top_k: Annotated[int, Field(description="summary: tokens kept per layer (1-100)", ge=1, le=100)] = 5,
        tokens: Annotated[Optional[List[str]], Field(description="summary: tokens whose 0-based rank to report at every layer (null = not within the readout's top_n there)")] = None,
        positions: Annotated[Optional[List[int]], Field(description="Token positions, negative from the end. summary default: the last position; full default: all")] = None,
        position_offset: Annotated[int, Field(description="full: first position of the page", ge=0)] = 0,
        position_limit: Annotated[Optional[int], Field(description="full: positions per page; omit for all", ge=1)] = None,
    ) -> Any:
        """Poll a queued readout.

        `status` is authoritative: a PENDING or PROGRESS task is NOT an empty readout, and reading it
        as one is exactly the confusion this feature exists to prevent. A FAILURE reports its reason.

        PENDING means STILL QUEUED, usually behind other GPU work on the same worker, and it will run when its turn
        comes: your own wait running out does not end it. If you stop waiting, call `cancel_jlens_task(task_id)`,
        or the readout runs later and its row stays in Active Operations until then.

        Part C gap 8: a whole readout is too large for an answer, so this tool defaults to
        `detail="summary"`: `summary` carries, per position asked (the last by default), per lens type
        and per absolute layer, the top-k tokens with their probabilities and each requested token's
        rank; `readout` is null then. `detail="full"` answers the stored readout under `readout`; with
        `position_offset`/`position_limit` (or `positions`) one page of it, its bounds under `page`.
        The panel reads the full readout.
        """
        params: dict[str, Any] = {"detail": detail}
        if detail == "summary":
            params["top_k"] = top_k
            if tokens:
                params["tokens"] = tokens
        else:
            if position_offset:
                params["position_offset"] = position_offset
            if position_limit is not None:
                params["position_limit"] = position_limit
        if positions:
            params["positions"] = positions
        return await client.get(f"/jlens/readout/{task_id}", **params)

    @mcp.tool()
    async def jlens_decompose(
        model_id: Annotated[str, Field(description="miWorkbench model id (m_xxxxxxxx)")],
        prompt: Annotated[str, Field(description="Text whose residual is decomposed, max 8000 characters")],
        layers: Annotated[List[int], Field(description="Absolute layer indices to decompose at (1-64)")],
        positions: Annotated[Optional[List[int]], Field(description="Token positions; omit for the LAST position only. Negative counts from the end")] = None,
        k: Annotated[int, Field(description="Sparsity: at most k lens directions (1-64)")] = 8,
        control_seed: Annotated[Optional[int], Field(description="Seed of the size-matched random-direction control. Omit and one is drawn and RETURNED; keep it to reproduce the result")] = None,
        artifact_id: Annotated[Optional[str], Field(description="A validated Jacobian-lens artifact of THIS model: a lens id from list_jlens_artifacts (<model-slug> = its default lens, <model-slug>@<variant> another); omit for the logit lens")] = None,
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

        COST: every cell is two pursuits over the whole vocabulary. PRICED BEFORE IT
        QUEUES (055 FR-2): over the runtime budget (`jlens_decomposition_budget_seconds`)
        it answers `{"code": "jlens_over_budget", "price_seconds", "budget_seconds",
        "setting", "next"}` and nothing is queued or spent; a model whose shape is
        unknown answers `jlens_unpriced`. Read the price first with
        `jlens_price_check(operation="decomposition", request=<this body>)`.
        The time estimate alone is `jlens_cost_estimate(operation="decomposition")`.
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

        COST: PRICED BEFORE IT QUEUES (055 FR-2): over the runtime budget
        (`jlens_template_lens_budget_seconds`) it answers `jlens_over_budget` with the
        price, the budget and the setting, and nothing is queued or spent;
        `jlens_unpriced` when the model's shape is unknown. Read the price first with
        `jlens_price_check(operation="template_lens_build", request=<this body>)`.
        The time estimate alone is `jlens_cost_estimate(operation="template_lens_build")`.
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

    # ── ENH-016 055: price check, corpus band, steering comparison ──────────────────────────────────────────────

    @mcp.tool()
    async def jlens_price_check(
        operation: Annotated[Literal["decomposition", "template_lens_build"], Field(description="The operation to price")],
        request: Annotated[Dict[str, Any], Field(description="The body you would send: jlens_decompose's arguments (model_id, prompt, layers, positions, k, artifact_id) or build_jlens_template_lens's (model_id, vocabulary, baseline_contexts, layers)")],
    ) -> Any:
        """Price a decomposition or a template-lens build against its runtime budget, starting NOTHING (055 FR-2).

        Answers price_seconds, budget_seconds, the setting that holds the budget, the basis and within_budget. The
        start tools refuse `jlens_over_budget` exactly when within_budget is false; only the operator changes the
        budget (Settings → Environment → J-Lens). `jlens_unpriced` when the model's shape cannot be read.
        """
        return await client.post("/jlens/price-check", json_body={"operation": operation, "request": request})

    @mcp.tool()
    async def measure_jlens_corpus_band(
        reference_model_id: Annotated[str, Field(description="miWorkbench model id of the reference, whose band is known")],
        target_model_id: Annotated[str, Field(description="miWorkbench model id of the target")],
        dataset_id: Annotated[str, Field(description="The miWorkbench dataset whose texts both tokenizers read")],
        reference_band: Annotated[Optional[List[int]], Field(description="[low, high] characters known to suit the reference. Omit for the fit's own min_chars/max_chars defaults")] = None,
        column: Annotated[Optional[str], Field(description="Text column; omit for `text`, else the first column")] = None,
        n_texts: Annotated[int, Field(description="Texts to measure on (1-20000), a deterministic stride sample")] = 500,
        sample_seed: Annotated[int, Field(description="Offset seed of the stride sample")] = 0,
    ) -> Any:
        """Measure a target model's fit-corpus CHARACTER band (055 FR-1; CPU, tokenizers only, no approval).

        Characters per token for both tokenizers on the same texts (each cut to the reference band's upper bound);
        target band = reference band x ratio_target / ratio_reference. Stores and returns the row with both
        tokenizers' revisions. Refused `jlens_corpus_band_revision_missing` when a revision cannot be read.
        miDataworks reads the stored bands with list_jlens_corpus_bands' route.
        """
        body: dict[str, Any] = {"reference_model_id": reference_model_id, "target_model_id": target_model_id,
                                "dataset_id": dataset_id, "n_texts": n_texts, "sample_seed": sample_seed}
        if reference_band is not None:
            body["reference_band"] = reference_band
        if column is not None:
            body["column"] = column
        return await client.post("/jlens/corpus-bands", json_body=body)

    @mcp.tool()
    async def list_jlens_corpus_bands(
        target_model: Annotated[Optional[str], Field(description="Hugging Face repository id of the target; omit for all")] = None,
    ) -> Any:
        """Stored fit-corpus character bands, newest first (`items`), filtered by target model."""
        params = {"target_model": target_model} if target_model else {}
        return await client.get("/jlens/corpus-bands", **params)

    @mcp.tool()
    async def run_jlens_steering_comparison(
        model_id: Annotated[str, Field(description="miWorkbench model id")],
        sae_id: Annotated[str, Field(description="The SAE (list_saes); its layer is the layer every arm is applied at")],
        prompts: Annotated[List[str], Field(description="Prompts whose next token is scored, 4-512 (below four no outcome separates)")],
        neutral_dataset_id: Annotated[str, Field(description="Dataset of neutral texts the fluency cost (CE increase) is read on")],
        concepts: Annotated[List[Dict[str, Any]], Field(description="[{token, feature_index}]: the concept token and the SAE feature to compare; propose_jlens_steering_concepts offers pairs")],
        grid: Annotated[List[float], Field(description="Strengths as multiples of the mean residual norm at the layer, each > 0, e.g. [0.5, 1, 2, 4]")],
        control_seed: Annotated[int, Field(description="Seed of the norm-matched random control direction")],
        artifact_id: Annotated[Optional[str], Field(description="The Jacobian lens (slug or lens id) for the J-lens arm. OMIT and that arm is missing, so no comparison is stated")] = None,
        layer: Annotated[Optional[int], Field(description="Must equal the SAE's layer; omit to use it")] = None,
        neutral_column: Annotated[Optional[str], Field(description="Text column of the neutral dataset")] = None,
        n_neutral: Annotated[int, Field(description="Neutral texts to read (1-4096)")] = 64,
        neutral_seed: Annotated[Optional[int], Field(description="Seed of the neutral-text draw (omit: 0, the route's default)", ge=0)] = None,
        acknowledge_ungated: Annotated[bool, Field(description="Run while the lens's gate blocks interventions: an agent's request waits for the operator as an override")] = False,
        override_reason: Annotated[Optional[str], Field(description="Why, with acknowledge_ungated")] = None,
        gpu: Annotated[str, Field(description=GPU_PARAMETER)] = "auto",
    ) -> Any:
        """QUEUE a J-lens against SAE steering comparison (055 FR-4, GPU; approval class
        `run_jlens_steering_comparison`, filed and spent by the route as start_jlens_pass_at_k's is). The lens's gate
        applies as for run_jlens_intervention (a blocked gate refuses, or files an override with acknowledge_ungated).

        Per concept, three arms on ONE footing: the J-lens direction (J_L^T u, the corrected pullback), the SAE
        feature's DECODER row, and the unembedding row (logit-lens reference); each added at the same hook
        (resid_post of the SAE's layer) at every position, over one grid of residual-norm multiples, each against a
        norm-matched random control. Effect = the token's top-1/top-5 rate with Wilson intervals; fluency = CE increase
        on the neutral texts. The comparison is stated only when all three arms ran (else `comparison: null`,
        `reason: "arm_missing:<arm>"`). Poll get_jlens_steering_comparison.
        """
        body: dict[str, Any] = {"model_id": model_id, "sae_id": sae_id, "prompts": prompts,
                                "neutral_dataset_id": neutral_dataset_id, "concepts": concepts, "grid": grid,
                                "control_seed": control_seed, "n_neutral": n_neutral, "gpu": gpu}
        for key, value in (("artifact_id", artifact_id), ("layer", layer), ("neutral_column", neutral_column),
                           ("neutral_seed", neutral_seed), ("override_reason", override_reason)):
            if value is not None:
                body[key] = value
        if acknowledge_ungated:
            body["acknowledge_ungated"] = True
        return await client.post("/jlens/steering-comparisons", json_body=body)

    @mcp.tool()
    async def get_jlens_steering_comparison(
        comparison_id: Annotated[str, Field(description="The comparison id (jsc_...) run_jlens_steering_comparison returned")],
    ) -> Any:
        """One comparison: status, and once complete `results.concepts[*]` with every arm's per-strength effect,
        control, excess, separation and CE increase, the first separating strength, and `comparison` (or null with
        the missing arm). A failure carries `error`."""
        return await client.get(f"/jlens/steering-comparisons/{comparison_id}")

    @mcp.tool()
    async def list_jlens_steering_comparisons(
        model_id: Annotated[Optional[str], Field(description="Filter by model id")] = None,
    ) -> Any:
        """Steering comparisons, newest first (`items`)."""
        params = {"model_id": model_id} if model_id else {}
        return await client.get("/jlens/steering-comparisons", **params)

    @mcp.tool()
    async def propose_jlens_steering_concepts(
        sae_id: Annotated[str, Field(description="The SAE")],
        layer: Annotated[Optional[int], Field(description="Only annotations at this layer")] = None,
        limit: Annotated[int, Field(description="At most this many (1-200)")] = 20,
        artifact_id: Annotated[Optional[str], Field(description="Only rows made through this J-lens (a lens_id from list_jlens_artifacts: <model-slug> or <model-slug>@<variant>). Omit for every Jacobian lens")] = None,
        min_score: Annotated[Optional[float], Field(ge=0.0, le=1.0, description="Only proposals scoring at least this (0-1); a RELATIVE cut, since concentration ranks the candidates against each other")] = None,
    ) -> Any:
        """Propose (token, feature_index) concepts for run_jlens_steering_comparison from the SAE's stored annotations
        of its DECODER surface through a Jacobian lens (start_jlens_annotation_sweep first), RANKED best first.
        Each item has `score` (0-1), `rank` and `evidence` naming every component with its value; `ranking`
        {method, components, uses_bands, tie_break} states the method. Without bands the score is a weighted mean of
        concentration (lens-kurtosis percentile, 0.5), lens_agreement (overlap with the logit-lens readout, 0.25) and
        label_agreement (0.25), halved for a multi-token concept. Concentration is relative (the most concentrated
        candidate gets 1.0), so score and min_score are relative; `evidence_coverage` counts the components present; with bands, workspace features come first. Ties
        break by feature_index. `single_token` says whether the token is one vocabulary token of the SAE's model. An
        empty `items` carries `reason` {kind, message, next, counts}: sae_unknown, no_annotations, logit_lens_only
        (rows exist but came from the logit lens), no_rows_for_filter, no_top_tokens or below_min_score.
        `workspace_class_all_unknown` true means the lens has no band report (compute_jlens_band_report)."""
        params: dict[str, Any] = {"sae_id": sae_id, "limit": limit}
        if min_score is not None:
            params["min_score"] = min_score
        if layer is not None:
            params["layer"] = layer
        if artifact_id:
            params["artifact_id"] = artifact_id
        return await client.get("/jlens/steering-comparisons/proposals", **params)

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
        artifact_id: Annotated[Optional[str], Field(description="The J-lens to read through: a lens_id from list_jlens_artifacts. Omit for the model's DEFAULT lens. No usable lens is refused jlens_sweep_no_lens; never the logit lens")] = None,
        acknowledge_ungated: Annotated[bool, Field(description="Run although the lens's gate blocks annotation: uses a standing override, or asks the operator for one")] = False,
        override_reason: Annotated[Optional[str], Field(description="Why, with acknowledge_ungated")] = None,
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
        if artifact_id:
            body["artifact_id"] = artifact_id
        if acknowledge_ungated:
            body["acknowledge_ungated"] = True
            body["override_reason"] = override_reason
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
        artifact_id: Annotated[Optional[str], Field(description="The J-lens to read through: a lens_id from list_jlens_artifacts (<model-slug> or <model-slug>@<variant>). Omit for the model's DEFAULT lens")] = None,
        acknowledge_ungated: Annotated[bool, Field(description="Run although the lens's gate blocks annotation (no gate, stale, NO-GO): uses a standing override, or asks the operator for one")] = False,
        override_reason: Annotated[Optional[str], Field(description="Why, with acknowledge_ungated")] = None,
    ) -> Any:
        """QUEUE a bounded J-space annotation sweep over one SAE's features.

        CPU only — no forward pass, no GPU. Each feature's readout is persisted and
        compared with its label, filling the disagreement queue
        (`list_jlens_disagreements`). The result reports the distribution SHAPE
        check (BR-014) as a finding: `distribution_plausible: false` means the
        sweep called most features workspace, which is a mis-scaled threshold, not
        a discovery. `kappa_null` is the geometric gate the classes used (BRD A.6:
        1.5x the max lens kurtosis of random directions matched to this dictionary's
        covariance; a feature below it is `outside`). RUNG 0 throughout; nothing is
        relabelled.

        THROUGH A JACOBIAN LENS, NEVER THE LOGIT LENS: `artifact_id`, else the
        model's default lens. No usable lens (none fitted, no serviceable
        validation, not fitted at the SAE's layer) is refused
        `jlens_sweep_no_lens` with a `next`; an unknown lens id is refused
        `jlens_artifact_unknown`. The answer names `lens_id` and `has_bands`:
        without a band report every `workspace_class` is `unknown`.

        COST FIRST: `jlens_cost_estimate(operation="annotation_sweep",
        n_features=..., n_vocab=..., d_model=..., n_layers=1)`.
        """
        body: dict[str, Any] = {
            "sae_id": sae_id,
            "surface": surface,
            "offset": offset,
            "max_features": max_features,
        }
        if artifact_id:
            body["artifact_id"] = artifact_id
        if acknowledge_ungated:
            body["acknowledge_ungated"] = True
            body["override_reason"] = override_reason
        return await client.post("/jlens/annotation-sweeps", json_body=body)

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
        short: it is paged. Each row carries the existing label and labeler, the
        lens binding (`lens_ref`), the gate block, and any judge `verdicts`
        imported by `import_jlens_annotation_labels` with their warnings (054).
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
        validate_only: Annotated[bool, Field(description="True: validate and echo only (nothing saved). False (default): also SAVE version 1, bound to the lens's current digest (054)")] = False,
        layers: Annotated[Optional[List[int]], Field(description="Watched layers (0-based)")] = None,
        window_aggregation: Annotated[Literal["mean", "max"], Field(description="How a window's per-position scores aggregate")] = "mean",
        concept_selection: Annotated[Optional[Dict[str, Any]], Field(description="Where the concepts came from: {kind: typed_by_hand} (default) or {kind: dataset_version, version, row_ids}; calibration refuses overlapping rows")] = None,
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
        body["validate_only"] = validate_only
        body["window_aggregation"] = window_aggregation
        if layers:
            body["layers"] = layers
        if concept_selection:
            body["concept_selection"] = concept_selection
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
        layers_to_target: Annotated[int, Field(description="For a FIT: blocks from the first up to the deepest fitted layer (0-based index + 1). With intermediate, heads and n_vocab, gives the fitter's own backward bound; omitted, the flat cap")] = 0,
        intermediate: Annotated[int, Field(description="For a FIT: the MLP width (intermediate_size)")] = 0,
        heads: Annotated[int, Field(description="For a FIT: attention heads (num_attention_heads)")] = 0,
        group_layers: Annotated[int, Field(description="For a FIT run as LAYER GROUPS (fit_jlens_artifact with part_label per group, then merge_jlens_parts): the most layers per group. The peak is then ONE group's and the time the sum of the groups'. 0 (the default) prices one fit of every layer")] = 0,
        blocks_to_target: Annotated[int, Field(description="For a FIT: blocks the backward traverses, from the FIRST fitted layer to the target (n_blocks - min(layers) for target final). The fit's time grows linearly with it (shallow ranges are the slow ones); omitted, derived from model_id and layers, else a depth factor of 1.0")] = 0,
        model_id: Annotated[Optional[str], Field(description="For a FIT: the miWorkbench model; the answer then carries `plan`, the capacity plan against the cards and host memory detected NOW (one_pass | groups | does_not_fit | unknown), which fit_jlens_artifact refuses on (jlens_fit_does_not_fit)")] = None,
        layers: Annotated[Optional[List[int]], Field(description="For the plan: the layers to fit (0-based); omit for every layer through the target")] = None,
        target_layer: Annotated[Literal["final", "penultimate"], Field(description="For the plan: the fit's target block")] = "final",
        max_seq_len: Annotated[int, Field(description="For the plan: tokens per prompt (the fit's token cap)")] = 128,
        gpu: Annotated[str, Field(description="For the plan: 'auto' (every card) or a card UUID; 'all' is refused (a fit pass runs on one card)")] = "auto",
        lens_type: Annotated[Optional[Literal["jacobian", "logit", "template"]], Field(description="For a DECOMPOSITION: jacobian adds the Jacobian lens's atom norms (n_vocab x d_model^2 per layer), which dominate a few cells on a large vocabulary; omit or logit for the logit lens")] = None,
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
            blocks_to_target=blocks_to_target,
            model_id=model_id,
            layers=layers,
            target_layer=target_layer,
            max_seq_len=max_seq_len,
            gpu=gpu,
            **({"lens_type": lens_type} if lens_type else {}),
        )

    @mcp.tool()
    async def get_jlens_replication_report(
        slug: Annotated[str, Field(description="Lens id (slug) from list_jlens_artifacts; a bare model slug is the default lens")],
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
        slug: Annotated[str, Field(description="Lens id (slug) from list_jlens_artifacts; a bare model slug is the default lens")],
    ) -> Any:
        """Every replication report of a lens, newest first, each whole (FR-050.26). A pre-050 report is listed last
        as `legacy-unbound`: readable, never citable by a gate record. No filter: unfavourable reports are listed
        like favourable ones (BR-001)."""
        return await client.get(f"/jlens/artifacts/{slug}/replication-reports")

    @mcp.tool()
    async def start_jlens_replication_run(
        slug: Annotated[str, Field(description="The lens to measure: a lens id from list_jlens_artifacts (<model-slug> = the default lens, <model-slug>@<variant> another); a model row must name its model")],
        sets: Annotated[Optional[List[Dict[str, str]]], Field(description="The evaluation sets, each {name, dataset_id? | version_id?}: name is one of multihop, multilingual, order_ops, poetry, typo, association; version_id a miDataworks `replication_eval` version for that set (052; needs miDataworks, published and downloaded at its commit); dataset_id a miWorkbench dataset downloaded at a recorded commit, with `prompt` and `intermediates` columns (refused while miDataworks is connected: name a version). OMIT both for the vendored copy at its pinned commit; omit `sets` for all six vendored")] = None,
        reference_commit: Annotated[Optional[str], Field(description="The reference implementation's commit (hex, 7-40) whose formulas the run follows. Omitted: the vendored sets' commit. A figure without a commit cannot be compared to anything later, so one is always recorded")] = None,
        k_max: Annotated[int, Field(description="pass@k is read for k = 1..k_max")] = 100,
        gpu: Annotated[str, Field(description=GPU_PARAMETER)] = "auto",
        acknowledge_overlap: Annotated[bool, Field(description="052: run although evaluation rows appear in the lens's fitting corpus, or the corpus cannot be checked (a lens fitted before 052 stores no fitting-row hashes). Needs overlap_reason; the overlap report records both. Check first with run_jlens_overlap_check")] = False,
        overlap_reason: Annotated[Optional[str], Field(description="Why the overlap is acceptable (required with acknowledge_overlap)", max_length=2000)] = None,
    ) -> Any:
        """Measure a lens against the reference's evaluation sets: pass@k AUC per set, for the logit lens and this
        lens (FR-050.24). Writes ONE stored report whatever its figures; a set that fails is recorded with its reason,
        never dropped. Ablation KL and the swap test are not measured over these sets (the report's notes say so).
        The six sets are vendored (docs/schemas/jlens-eval-sets, anthropics/jacobian-lens at a pinned commit, each
        file's SHA-256 recorded), so a run needs no download: call with just `slug`.

        REFUSES before queuing: a set name outside the six, a set named twice, a dataset that does not exist or was
        downloaded without a recorded commit (`jlens_replication_set_unknown`, `jlens_replication_set_unpinned`,
        naming the set). Long-running and model-bound; poll get_task_status, then list_jlens_replication_reports.

        THE OVERLAP CHECK (052) runs before queuing: an evaluation row whose normalised text is in the lens's fitting
        corpus, or a fitting corpus that cannot be checked, refuses `jlens_eval_overlap` (counts and up to ten row
        ids per set) unless acknowledge_overlap with overlap_reason is sent.
        """
        body: dict[str, Any] = {"slug": slug, "k_max": k_max, "gpu": gpu}
        if sets is not None:
            body["sets"] = sets
        if reference_commit is not None:
            body["reference_commit"] = reference_commit
        if acknowledge_overlap:
            body["acknowledge_overlap"] = True
            body["overlap_reason"] = overlap_reason
        return await client.post("/jlens/replication-runs", json_body=body)

    @mcp.tool()
    async def run_jlens_overlap_check(
        slug: Annotated[str, Field(description="The lens (artifact slug) whose fitting corpus to check")],
        sets: Annotated[Optional[List[Dict[str, str]]], Field(description="Evaluation sets as start_jlens_replication_run names them, each {name, dataset_id? | version_id?}; omit for all six vendored")] = None,
    ) -> Any:
        """Check a lens's fitting corpus against evaluation sets for overlapping rows (052 FR-052.11): per set, the
        rows whose normalised text (NFKC, casefold, whitespace collapsed) equals a fitting row's, with up to ten row
        ids; hashes only, no text. `blocked: true` means a replication run would refuse until acknowledged;
        `fit_hashes: not_checked` means the lens stores no fitting-row hashes (fitted before 052). When the lens was
        fitted from a miDataworks version, miDataworks' own overlap block is recorded beside it (never a refusal
        here). CPU only, no approval; the report is stored (list_jlens_overlap_checks)."""
        body: dict[str, Any] = {"slug": slug}
        if sets is not None:
            body["sets"] = sets
        return await client.post("/jlens/overlap-checks", json_body=body)

    @mcp.tool()
    async def list_jlens_overlap_checks(
        slug: Annotated[str, Field(description="The lens (artifact slug)")],
    ) -> Any:
        """Every stored overlap check of a lens, newest first (052): per set the overlap count and sample row ids, the
        fitting-row source (stored, rederived, not_checked), any acknowledgement and miDataworks' block."""
        return await client.get(f"/jlens/artifacts/{slug}/overlap-checks")

    @mcp.tool()
    async def list_midataworks_jlens_sets(
        model_id: Annotated[Optional[str], Field(description="Only sets for this model (its repo id, e.g. meta-llama/Llama-3.1-8B-Instruct)")] = None,
        set_kind: Annotated[Optional[str], Field(description="Only this kind: fit_corpus, minimal_pairs, watchlist_calibration, control_vocabulary, annotation_features, annotation_labels or replication_eval")] = None,
        page: Annotated[int, Field(description="Page number, from 1", ge=1)] = 1,
        limit: Annotated[int, Field(description="Items per page", ge=1, le=200)] = 50,
    ) -> Any:
        """miDataworks' J-Lens sets as miWorkbench's fit and replication pickers see them (052 FR-052.15; the
        backend route, distinct from the relay dataworks_list_jlens_sets that calls miDataworks directly). A
        `fit_corpus` version's id goes to fit_jlens_artifact(dataset_version_id=...); a `replication_eval` version's
        to start_jlens_replication_run's sets. Without miDataworks: refused midataworks_not_connected."""
        return await client.get("/jlens/midataworks/sets", model_id=model_id, set_kind=set_kind, page=page,
                                limit=limit)

    @mcp.tool()
    async def get_midataworks_jlens_set(
        version_id: Annotated[str, Field(description="The miDataworks version id (from list_midataworks_jlens_sets)", min_length=1)],
    ) -> Any:
        """One miDataworks J-Lens set as miWorkbench's version picker shows it (052 FR-052.15): its marks per split
        with rows and band (min_chars, max_chars, n, seed), the overlap state, the caveats a publish would carry and
        the latest publish's repository and commit. Without miDataworks: refused midataworks_not_connected."""
        return await client.get(f"/jlens/midataworks/sets/{version_id}")

    @mcp.tool()
    async def run_jlens_consumer_checks(
        slug: Annotated[str, Field(description="The lens (artifact slug) whose consumer checks to run; miServer must hold and mount the same bytes")],
        gpu: Annotated[str, Field(description=GPU_PARAMETER)] = "auto",
    ) -> Any:
        """Run the two consumer checks of a lens against miServer (053; GPU, under approval).

        miServer validates a lens AT MOUNT itself (multihop pass@10 ACCEPTANCE and its own ROUND_TRIP). This runs
        what only miWorkbench can: CROSS_IMPLEMENTATION, miWorkbench's readout of each case beside miServer's readout
        of the same text through the same lens bytes, top-5 per layer in Jacobian and logit modes (any disagreement is
        FAIL), and ROUND_TRIP on what miServer served. The result rewrites those two classes in the lens's
        validation.json with miServer's version and its mount-time verdicts beside.

        miServer is located first, on the CPU: absent, without these bytes, or not mounting them, the answer is
        `status: not_run` with `reason` and `next` (e.g. miserver_mount_jlens_lens); nothing is queued and both classes
        stay DEFERRED. Otherwise `status: queued` with a `task_id`: poll get_task_status.
        """
        return await client.post(f"/jlens/artifacts/{slug}/consumer-checks", json_body={"gpu": gpu})

    @mcp.tool()
    async def start_jlens_pass_at_k(
        slug: Annotated[str, Field(description="The lens to measure: a lens id from list_jlens_artifacts (<model-slug> = the default lens, <model-slug>@<variant> another); a model row must name its model")],
        sets: Annotated[Optional[List[str]], Field(description="Vendored sets to measure: multihop, multilingual, order_ops, poetry, typo, association. Omit for all six")] = None,
        gpu: Annotated[str, Field(description=GPU_PARAMETER)] = "auto",
    ) -> Any:
        """Measure pass@1, pass@5, pass@10 and the pass@k AUC of a lens AND the logit-lens baseline on the reference's
        evaluation sets (ENH-016 B3). pass@k = the mean over items of the fraction of `intermediates` whose
        min-over-layers rank is <= k, read at each set's own position; both lenses over the lens's fitted layers.
        The report (with the multihop gate verdict) is stored beside the lens whatever its figures.

        THE ACCEPTANCE GATE is the same measure on multihop (057 FR-057.27): a lens publishes only when the LOWER BOUND
        of the 95% paired percentile bootstrap interval (2000 resamples, seed 0) of the per-item multihop pass@10
        difference, lens minus logit lens, is above 0 (recorded in validation.json with the interval, method and rule).
        The report's gate also carries `six_sets`: each set's pass@10 for both lenses and its interval, for reading
        beside the verdict. This tool measures all six.
        Long-running and model-bound; poll get_task_status, then get_jlens_pass_at_k.
        """
        body: dict[str, Any] = {"slug": slug, "gpu": gpu}
        if sets is not None:
            body["sets"] = sets
        return await client.post("/jlens/pass-at-k", json_body=body)

    @mcp.tool()
    async def get_jlens_pass_at_k(
        slug: Annotated[str, Field(description="Lens id (slug) from list_jlens_artifacts; a bare model slug is the default lens")],
    ) -> Any:
        """A lens's pass@k table (pass@1/5/10 and AUC per set, for jlens = JACOBIAN_LENS and logit = LOGIT_LENS) and
        its recorded acceptance gate (rule, both multihop pass@10 numbers, verdict). `report` is null when no
        start_jlens_pass_at_k run describes this lens file; `acceptance` is null for a lens validated before the gate.
        """
        return await client.get(f"/jlens/artifacts/{slug}/pass-at-k")

    @mcp.tool()
    async def run_jlens_intervention(
        model_id: Annotated[str, Field(description="miWorkbench model id")],
        prompt: Annotated[str, Field(description="Text to intervene on")],
        primitive: Annotated[str, Field(description="additive (steer along a direction) | projective_ablation (remove a direction's component) | coordinate_swap (EXCHANGE two tokens' coordinates; needs target_token). dynamic_topk_ablation is REFUSED — it needs lens coordinates this path does not compute, and it used to run an additive steer under its own name")],
        control_seed: Annotated[int, Field(description="REQUIRED in practice. 'A random direction' is not a control; 'k random directions from seed s' is, and a control nobody can reconstruct is not one")],
        layers: Annotated[Optional[List[int]], Field(description="Absolute layer indices to act at. OMIT to use the lens's WORKSPACE BAND ([workspace_start, motor_start) from its band report, within the fitted layers) — the paper swaps across a band of workspace layers; without artifact_id, or for a lens with no band, layers are REQUIRED. DISTINCT — a repeat registers a second hook that perturbs the output of the first, so [9,9,9] at strength 1.0 applies 3.0 while the recorded recipe still says 1.0. Above a quarter of the stack the result carries `over_layer_budget`: swaps and steers oversteer easily at that width on small models (BR-017 v0.2). It is a warning, not a refusal — a deliberate whole-stack intervention is a legitimate experiment")] = None,
        prompts: Annotated[Optional[List[str]], Field(description="MORE PROMPTS, one TRIAL each. BELOW FOUR TRIALS NO OUTCOME SEPARATES: a perfect intervened arm against a perfect null control still produces overlapping Wilson intervals, so a run this small can only report `separated_from_control: false` and that says nothing about the direction. The result carries `separation_attainable` and `min_trials_for_separation` so you can tell the two apart. Tens of prompts is the useful scale")] = None,
        target_token: Annotated[Optional[str], Field(description="The token whose RANK is scored in the model's output. Defaults to direction_token. REQUIRED and must DIFFER for coordinate_swap: a swap exchanges two coordinates, and one token would be an additive steer wearing a swap's name A string the tokenizer SPLITS is scored on its FIRST piece only, because a rank is defined over one position — weaker evidence than a single token, and the result says so in `caveat`.")] = None,
        direction: Annotated[Optional[List[float]], Field(description="Explicit d_model vector to act along")] = None,
        direction_token: Annotated[Optional[str], Field(description="Resolve the direction from a token's unembedding row instead of passing d_model floats. A string the tokenizer SPLITS is usable: the direction becomes the MEAN of its pieces' rows, which is not any single token's direction. A single token is the stronger form, and a leading space usually decides which you get")] = None,
        strength: Annotated[float, Field(description="How far to move the residual, in ABSOLUTE units: the direction is scaled to unit norm at the point of use, so the same number means the same displacement for every token. It did not before — a raw unembedding row carries the token's own norm, which varies several-fold, so a sweep on two tokens was two different experiments wearing the same numbers, and the unit-norm control was not matched to it. IGNORED by projective_ablation and coordinate_swap, which take no strength; the result reports null for those rather than echoing your value")] = 1.0,
        k: Annotated[int, Field(description="Control size, matched to the intervention")] = 1,
        positions: Annotated[Optional[Union[Literal["all", "prompt", "last"], List[int]]], Field(description="Where the residual is perturbed. \"all\" (DEFAULT, the paper's setting: every token position), \"prompt\" (the caller's text only, no special tokens such as BOS), \"last\" (the final position only — the old default), or explicit indices (negative counts from the end). The SCORED position is always the last; the result records both")] = None,
        direction_basis: Annotated[Optional[Literal["jacobian_pullback", "unembedding"]], Field(description="How a token becomes a direction. jacobian_pullback: the paper's lens vector v = J_lᵀu/‖J_lᵀu‖, one per layer, from the named lens (u = mean unembedding row over the token's pieces, the same u miServer's profiles use). unembedding: u/‖u‖, the logit-lens direction, the same at every layer. DEFAULT: jacobian_pullback when artifact_id is named, unembedding when not; jacobian_pullback without artifact_id is refused")] = None,
        artifact_id: Annotated[Optional[str], Field(description="A lens id of THIS model from list_jlens_artifacts (<model-slug> = its default lens, <model-slug>@<variant> another; ENH-016 B5). PROVENANCE, NOT A DIFFERENT MEASUREMENT. The perturbation always happens in the residual stream inside the running model; naming an artifact runs its publish gate (so an unvalidated lens cannot justify a finding) and FILES the result beside that lens in interventions.json, where it travels to HuggingFace and into a serving runtime. Name it only when the direction came from that lens — crediting it for a finding it played no part in is what the file exists to prevent. It also CONSTRAINS THE LAYERS: crediting a lens means layers it was not fitted at are refused with a 400, so omit it to run the same intervention exploratorily at any layer")] = None,
        gpu: Annotated[str, Field(description=GPU_PARAMETER)] = "auto",
        clamp_tokens: Annotated[Optional[List[str]], Field(description="MEDIATION: lens coordinates (tokens' unembedding directions, first piece each) HELD at their clean-pass values at EVERY position of `clamp_layers`, in the intervened and control arms. Without a clamp an intervention's effect and its downstream consequences are indistinguishable; with one, an effect that survives did not route through these coordinates there. Requires clamp_layers")] = None,
        clamp_layers: Annotated[Optional[List[int]], Field(description="Layers at which clamp_tokens are held. Requires clamp_tokens. At a layer you also intervene at, the clamp runs AFTER the perturbation, so it undoes the perturbation along the clamped coordinates there")] = None,
        prompts_from_record_key: Annotated[Optional[str], Field(description="Reuse a credited run's prompts: its record key (`ir_…`, from get_jlens_interventions or list_jlens_handoffs). The run's kept prompts come first, in order, then `prompts` appended (512 in all); `prompt` is still required and ignored. 404 jlens_intervention_prompts_unknown for a run whose prompts were not kept", pattern=r"^ir_[0-9a-f]{16}$")] = None,
    ) -> Any:
        """Run an intervention AND its size-matched control in one pass.

        COST: `jlens_cost_estimate(operation="intervention_run", ...)` — priced
        WITH the mandatory control, so the figure is never half the run.

        THE FINDING IS `excess_over_control`, NOT `intervened_outcome`. An
        intervention that moves the output says nothing until compared with what
        a random direction of the same size does — so this tool will not run one
        without the other, and the result reports both figures alongside their
        difference so you can see the control actually ran (BR-018).

        TWO CONTROL SEEDS (057 FR-057.29): the control runs under `control_seed` and `control_seed + 1` (0 and 1 by
        default), each k orthonormal random directions (`qr_gaussian/1`); `control.arms` reports both, and
        `control.separated_from_control_all_seeds` is the claim that survives both draws. Four passes per trial.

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

        THE PAPER'S METHOD (ENH-016; 'Verbalizable Representations Form a Global
        Workspace'). Directions are lens vectors v = J_lᵀu per layer when a lens
        is named (`direction_basis`); a coordinate_swap is the PSEUDOINVERSE
        exchange — V = [v_a v_b], c = V⁺h, h' = h + V(σ(c) − c) with σ swapping
        the two coordinates — exact for non-orthogonal pairs and leaving the
        orthogonal complement of span(V) untouched (`swap_formula:
        "pseudoinverse"` in the recipe); it acts at ALL positions by default and
        across the lens's workspace band when `layers` is omitted.

        THE CONTROL IS NORM-MATCHED BY CONSTRUCTION, under every primitive and
        basis: at each layer and position the control arm moves the residual
        along a seeded random unit direction by exactly the distance the
        intervention would have moved that same hidden state. Records carrying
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
        if layers:
            body["layers"] = layers
        if positions is not None and positions != []:
            body["positions"] = positions
        if direction_basis:
            body["direction_basis"] = direction_basis
        if artifact_id:
            body["artifact_id"] = artifact_id
        if clamp_tokens:
            body["clamp_tokens"] = clamp_tokens
        if clamp_layers:
            body["clamp_layers"] = clamp_layers
        if prompts_from_record_key:
            body["prompts_from_record_key"] = prompts_from_record_key
        return await client.post("/jlens/interventions", json_body=body)

    @mcp.tool()
    async def get_jlens_intervention_prompts(
        record_key: Annotated[str, Field(description="A credited run's record key (`ir_…`), from get_jlens_interventions or list_jlens_handoffs", min_length=1, max_length=64)],
        offset: Annotated[int, Field(description="First prompt (0-based)", ge=0)] = 0,
        limit: Annotated[int, Field(description="How many prompts", ge=1, le=512)] = 100,
    ) -> Any:
        """Each prompt of a credited intervention run, in run order: its text, each arm's rank of the target
        (baseline, intervened, control; 0 = top-1, null = outside the 50 examined; `control_ranks` per seed), each
        arm's top-1 token, and the top-1 / top-5 hit flags the aggregate counts. A read. The prompts are kept beside
        the lens, never in its published interventions.json. `stale`: the lens changed since the run. 404
        `jlens_intervention_prompts_unknown` for a run made before prompts were kept or whose prompts were deleted.
        Re-run on the same prompts with run_jlens_intervention(prompts_from_record_key=...)."""
        return await client.get(f"/jlens/interventions/{record_key}/prompts", offset=offset, limit=limit)

    @mcp.tool()
    async def delete_jlens_intervention_prompts(
        record_key: Annotated[str, Field(description="A credited run's record key (`ir_…`)", min_length=1, max_length=64)],
        acknowledge_permanent: Annotated[bool, Field(description="Remove the run's kept prompt text and per-prompt rows; they cannot be recovered (the record and its figures stay)")] = False,
    ) -> Any:
        """Delete the prompts kept with a credited run (its record in interventions.json, which never carried them,
        stays). Refuses unless `acknowledge_permanent=true` (`{"refused": "delete_not_acknowledged"}`, nothing sent).
        404 `jlens_intervention_prompts_unknown` when none are kept."""
        if not acknowledge_permanent:
            return {"refused": "delete_not_acknowledged", "record_key": record_key,
                    "reason": "Deleting removes the run's kept prompt text and per-prompt results for good; the run "
                              "can then not be reused with prompts_from_record_key. Pass acknowledge_permanent=true.",
                    "argument": "acknowledge_permanent"}
        return await client.delete(f"/jlens/interventions/{record_key}/prompts")

    @mcp.tool()
    async def get_jlens_interventions(
        slug: Annotated[str, Field(description="Lens id (slug) from list_jlens_artifacts: <model-slug> for the default lens, <model-slug>@<variant> for another")],
        offset: Annotated[int, Field(description="Skip this many records", ge=0)] = 0,
        limit: Annotated[int, Field(description="At most this many records (1-1000)", ge=1, le=1000)] = 100,
    ) -> Any:
        """What this lens has been MEASURED to do, recorded beside the weights: ONE COMPACT ROW PER RECORD.

        Each row names the record by `record_key` (`ir_…`) with its recipe (primitive, direction and target token,
        layers, basis, strength), `n_trials`, the intervened / control / baseline top-1 rates, `evidence_rung`,
        `separated_from_control`, whether it can be a handoff profile (`eligible`, `needs_acknowledgement`,
        `reason`) and `rerun` (the run_jlens_intervention arguments that repeat it). `total` counts every record;
        page with `offset` and `limit`. Read one record WHOLE (per-seed control arms, the gate block, every
        Wilson interval) with get_jlens_intervention_record(record_key); its prompts with
        get_jlens_intervention_prompts. A whole record is the full `steering_recipe` beside the rates that justify
        it, so a caller can reproduce exactly what was tested rather than infer a recipe from a number.

        BOUND TO THE WEIGHTS THAT WERE TESTED. Records are dropped on read if
        the lens file's digest no longer matches — a refit replaces the
        matrices, and a record describing the previous lens would attribute one
        artifact's measured behaviour to another.

        AN EMPTY LIST IS AN ANSWER: no intervention has been run against this
        lens. That is NOT the same as one that was run and moved nothing, which
        appears here with overlapping intervals.
        """
        return await client.get(f"/jlens/artifacts/{slug}/interventions", view="summary", offset=offset, limit=limit)

    @mcp.tool()
    async def get_jlens_intervention_record(
        record_key: Annotated[str, Field(description="A record key (`ir_…`) from get_jlens_interventions or list_jlens_handoffs", min_length=1, max_length=64)],
    ) -> Any:
        """One intervention record WHOLE: `record` (steering_recipe, evidence with every arm's Wilson intervals,
        per-seed control arms, gate block, n_trials, evidence_rung), with the lens `slug` and `lens_sha256` it
        describes. Only records of a lens's current file are found; 404 `jlens_intervention_record_unknown`
        otherwise (a refit drops a lens's earlier records)."""
        return await client.get(f"/jlens/interventions/{record_key}")

    @mcp.tool()
    async def restore_jlens_artifact(
        slug: Annotated[str, Field(description="Lens id (slug) from list_jlens_artifacts: <model-slug> for the default lens, <model-slug>@<variant> for another")],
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
    async def set_default_jlens(
        lens_id: Annotated[str, Field(description="The lens to make its model's default: a <model-slug>@<variant> lens_id from list_jlens_artifacts")],
    ) -> Any:
        """Make a lens its model's DEFAULT (ENH-016 B5): `<model-slug>@<variant>` and `<model-slug>` swap places.

        A THREE-WAY RENAME, so it is its own undo and deletes nothing: the previous default takes the promoted
        lens's id (answered as `displaced_to`), and calling this again with the same id swaps them back. Each lens
        keeps its own verdict, gate, band report, interventions and replication reports, which move with it;
        overrides follow the lens file (by SHA-256). Tools that name the bare model slug, or no lens, then use the new
        default.

        REFUSED `jlens_lens_in_use` (409, `task_ids`) while any J-lens task of the model is queued or running; 404 for
        no such lens; 400 for a default lens id; 409 for a lens whose verdict does not match its file. CPU only, not
        gated by the approval queue (it changes which lens is default, never a lens's bytes); the UI's "Make default"
        on the J-Lens page is the same route.
        """
        return await client.post(f"/jlens/artifacts/{lens_id}/make-default")

    @mcp.tool()
    async def compute_jlens_band_report(
        model_id: Annotated[str, Field(description="miWorkbench model id to profile, or a lens_id from list_jlens_artifacts (<model-slug> or <model-slug>@<variant>, any case); a variant lens id also names the lens when lens_id is omitted")],
        control_seed: Annotated[int, Field(description="REQUIRED. The autocorrelation null is drawn from it; a report whose control cannot be reproduced is not evidence")],
        prompts: Annotated[Optional[List[str]], Field(description="Corpus to measure the per-layer profile over, inline. Exactly one of prompts, dataset_id or dataset_version_id")] = None,
        dataset_id: Annotated[Optional[str], Field(description="A registered miWorkbench dataset (list_datasets) to sample the prompts from: n_prompts of at least min_chars characters, cut to max_chars, by a deterministic stride from sample_seed (the fit's sampler)")] = None,
        split: Annotated[Optional[str], Field(description="dataset_id: the split, when the dataset has several")] = None,
        column: Annotated[Optional[str], Field(description="dataset_id: the text column, when it has no `text` column")] = None,
        dataset_version_id: Annotated[Optional[str], Field(description="A published miDataworks fit_corpus version id to sample the prompts from (the fit's path; needs miDataworks). Its mark supplies the count unless n_prompts is given")] = None,
        n_prompts: Annotated[Optional[int], Field(description="dataset_id/dataset_version_id: how many prompts to draw (default 100 for a dataset)", ge=1, le=20000)] = None,
        min_chars: Annotated[Optional[int], Field(description="dataset: skip prompts shorter than this (default 0)", ge=0, le=8000)] = None,
        max_chars: Annotated[Optional[int], Field(description="dataset: cut prompts to this many characters (default 2000)", ge=50, le=8000)] = None,
        sample_seed: Annotated[Optional[int], Field(description="dataset: the sampler's seed (default 0), recorded with the report")] = None,
        layers: Annotated[Optional[List[int]], Field(description="Absolute layer indices; omit to use the artifact's layers, or every layer when no artifact is used")] = None,
        use_artifact: Annotated[bool, Field(description="Use the fitted lens dictionary. Effective dimensionality is a property of that dictionary; for the logit lens it is the identity and is recorded ABSENT rather than as a number")] = True,
        gpu: Annotated[str, Field(description=GPU_PARAMETER)] = "auto",
        lens_id: Annotated[Optional[str], Field(description="ENH-016 B5: which of the model's lenses (a lens_id from list_jlens_artifacts: <model-slug> or <model-slug>@<variant>). Omit for the model's DEFAULT lens. The report is stored beside that lens")] = None,
        prompts_source: Annotated[Optional[str], Field(description="Where the prompts came from (an eval set, free text); stored with the report. Omit: 'free text' for inline prompts, the sample's own name for a dataset or version")] = None,
        disjoint_from_fit_corpus: Annotated[Union[bool, Literal["unknown"]], Field(description="Are the prompts disjoint from the lens's fit corpus? true, false, or 'unknown' (the default) when not checked")] = "unknown",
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

        TWO LABELLED SETS (053): `layer_sets.every_layer` (boundaries from every analysed layer, the top-level
        `boundaries`) and `layer_sets.paper_25_point` (the paper's 25 evenly spaced points, depth 0-100), or null with
        `coincide: true` at 25 layers or fewer.

        Long-running and model-bound; poll get_task_status.
        """
        body: dict[str, Any] = {
            "model_id": model_id,
            "control_seed": control_seed,
            "use_artifact": use_artifact,
            "gpu": gpu,
            "disjoint_from_fit_corpus": disjoint_from_fit_corpus,
        }
        # Part C gap 6: a dataset or miDataworks version instead of pasted prompts. A sampled source names itself as
        # `prompts_source` unless one is given.
        if prompts:
            body["prompts"] = prompts
        if dataset_id:
            body["dataset_id"] = dataset_id
        if dataset_version_id:
            body["dataset_version"] = {"version_id": dataset_version_id}
        for key, value in (("split", split), ("column", column), ("n_prompts", n_prompts),
                           ("min_chars", min_chars), ("max_chars", max_chars), ("sample_seed", sample_seed)):
            if value is not None:
                body[key] = value
        if prompts_source is not None:
            body["prompts_source"] = prompts_source
        if layers:
            body["layers"] = layers
        if lens_id:
            body["lens_id"] = lens_id
        return await client.post("/jlens/band-report", json_body=body)

    @mcp.tool()
    async def record_jlens_gate(
        model_id: Annotated[str, Field(description="miWorkbench model id the gate decision is about")],
        claim_set_replicated: Annotated[bool, Field(description="Whether the FULL workspace claim set replicated. This is the question BR-003 asks — a finding you supply, not a score computed here")],
        rationale: Annotated[str, Field(description="MANDATORY. A recorded decision without its reasoning is not a record")],
        larger_scale_indicated: Annotated[bool, Field(description="Whether the evidence suggests retrying at a larger scale. Produces GO_AT_LARGER_SCALE, which opens use like GO (D18); every result made under it carries the note that a larger model is indicated")] = False,
        replication_report_id: Annotated[Optional[str], Field(description="Replication report this decision rests on. A GO or GO-AT-LARGER-SCALE must cite one measured on this same lens file")] = None,
        approval_request_id: Annotated[Optional[str], Field(description="The id the first call answered, once the operator approved it; send it with the SAME arguments to record (once)")] = None,
        lens_id: Annotated[Optional[str], Field(description="ENH-016 B5: which of the model's lenses (a lens_id from list_jlens_artifacts: <model-slug> or <model-slug>@<variant>). Omit for the model's DEFAULT lens. The gate is recorded beside that lens and judges its file only")] = None,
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
                **({"lens_id": lens_id} if lens_id else {}),
            },
            headers=headers,
        ))

    @mcp.tool()
    async def record_jlens_identity(
        slug: Annotated[str, Field(description="The ACQUIRED lens (a lens_id from list_jlens_artifacts, e.g. <model-slug>@neuronpedia) whose identity check reads not_checked")],
        reason: Annotated[str, Field(description="MANDATORY. Why these are the weights the lens was fitted on (its publisher's model card, a readout that agrees, ...). Recorded beside the identity", min_length=1, max_length=2000)],
        revision: Annotated[Optional[str], Field(description="The Hub commit (40 hex) the lens's publisher states it was fitted on. Omit to state the commit of the weights the model row names now. A commit other than the loaded one is recorded as given, and the check then reads stale naming revision")] = None,
        approval_request_id: Annotated[Optional[str], Field(description="The id the first call answered, once the operator approved it; send it with the SAME arguments to record (once)")] = None,
    ) -> Any:
        """Record the weights identity of an ACQUIRED J-lens (gap G-M). An acquired lens records none of its own, so
        its identity reads `not_checked` (warning `identity_unrecorded`) and it cannot be gated, exported or folded
        (D50); `revalidate_jlens_artifact` only re-checks STAGED fits. WAITS FOR THE OPERATOR: the first call files
        `record_jlens_identity` and answers pending, recording nothing; once approved in miWorkbench's approvals
        banner, call again with the SAME arguments plus `approval_request_id`.

        Records the model row's current identity (at `revision` when given) in the lens's config, marked as STATED
        (`attestation.basis: operator_recorded`, who, why, the approval). Answers the check it now reads: `match`, or
        `stale` with `changed`. Then `record_jlens_gate` can weigh the lens.

        REFUSES, before anything is filed: an unknown lens (404); a lens that already records an identity
        (`jlens_identity_recorded`: a fitted lens's measured identity is never overwritten); a lens whose model is
        not registered or not downloaded here, or whose weights record no commit and none was given
        (`jlens_identity_unreadable`)."""
        headers = None
        if approval_request_id is not None:
            headers = {approval_payload.APPROVAL_REQUEST_HEADER: approval_request_id}
        body: dict[str, Any] = {"slug": slug, "reason": reason}
        if revision:
            body["revision"] = revision
        return family.relay_route_pending(await client.post("/jlens/identity-records", json_body=body,
                                                            headers=headers))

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
        lens_id: Annotated[Optional[str], Field(description="ENH-016 B5: which of the model's lenses (a lens_id from list_jlens_artifacts: <model-slug> or <model-slug>@<variant>). Omit for the model's DEFAULT lens")] = None,
        target_layer: Annotated[Optional[Literal["final", "penultimate"]], Field(description="057 FR-057.26: the block the lens's Jacobian was taken to, ONLY for a lens whose config does not record one (recorded as stated_by_operator). Without it such a lens is refused recipe_field_missing; a value contradicting the recorded target is refused. Never defaulted")] = None,
    ) -> Any:
        """Publish a validated lens so others can mount it. Poll get_task_status.

        REFUSED `recipe_field_missing` (409, `field: target_layer`) when the lens config records no target block and
        `target_layer` is not given: the document used to state `penultimate` by default (finding N9).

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
        if lens_id:
            body["lens_id"] = lens_id
        if target_layer:
            body["target_layer"] = target_layer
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
        as_variant: Annotated[bool, Field(description="ENH-016 B5: keep the result as a NEW lens of the model (<model-slug>@<variant>) beside its default instead of replacing it. The variant name is DERIVED, never typed (operator D1): fit-<YYYYMMDD>, merge-<YYYYMMDD>, or the Hub owner for an acquisition, with -2, -3... when taken. The answer names it as lens_id; make it the default with set_default_jlens")] = False,
        target_layer: Annotated[Optional[Literal["final", "penultimate"]], Field(description="057 FR-057.26: the target block, used ONLY when the downloaded tensors do not decide it (recorded as stated_by_operator); a statement the tensors contradict fails the acquisition. Without it such a lens records no target and is later refused recipe_field_missing at publish and handoff")] = None,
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
        if as_variant:
            body["as_variant"] = True
        if target_layer:
            body["target_layer"] = target_layer
        if revision:
            body["revision"] = revision
        if access_token:
            body["access_token"] = access_token
        return await client.post("/jlens/acquire", json_body=body)

    @mcp.tool()
    async def fit_jlens_artifact(
        model_id: Annotated[str, Field(description="miWorkbench model id to fit a lens for")],
        prompts: Annotated[Optional[List[str]], Field(description="Fitting corpus inline. Omit for the DEFAULT corpus the reference fits on: n_prompts (1000) prompts the worker builds from WikiText-103 as corpus_construction says (default: consecutive max_chars chunks), named in the recipe. The fitter REFUSES fewer than 100 — an under-fitted lens is indistinguishable from a fitted one by inspection")] = None,
        layers: Annotated[Optional[List[int]], Field(description="Absolute layer indices; omit for every layer")] = None,
        freeze_qk: Annotated[bool, Field(description="Freeze attention patterns. OFF by default — the paper treats freezing as an ABLATION, not the standard recipe. It slightly reduces readout quality while tending to produce directions that respond MORE strongly to intervention — an association reported by the source paper, not a validated claim about this artifact, and the reason frozen-Q/K is the suggested variant when the lens is built for intervention work rather than reading. INAPPLICABLE on layers that do not attend, and recorded per layer rather than claimed wholesale")] = False,
        corpus_name: Annotated[str, Field(description="Recorded in the artifact's recipe (BR-007) — name the corpus, do not leave it unspecified")] = "unspecified",
        convergence_delta: Annotated[Optional[float], Field(description="The RUNNING-MEAN threshold (the reference recipe's stop_at_delta). The per-prompt change is the reference's mean_rel_change: the MEAN over the fitted source layers (target layer excluded) of ||mean_n - mean_{n-1}|| / ||mean_n||. window_mean stops when the mean of the last stop_window of those falls under it; running_mean when one such change over stop_window prompts (||mean_n - mean_{n-W}|| / ||mean_n||, same mean over source layers) does. Omit for the default 0.002. Split-half agreement is recorded beside it as a diagnostic and does not stop the fit. The artifact records whichever was used")] = None,
        stop_rule: Annotated[Optional[str], Field(description="'window_mean' (default, the standard recipe): after each prompt the running mean's change (the MEAN over source layers of ||mean_n - mean_{n-1}|| / ||mean_n||, the reference's mean_rel_change; the largest single layer's is recorded only as a diagnostic) is recorded, and the fit stops once 100 prompts are counted and the MEAN of the last stop_window (10) changes is under convergence_delta (0.002). Alternatives: 'running_mean' (one change over stop_window prompts under the threshold) and 'fixed_count' (fit max_prompts or the whole corpus; `converged` still says whether the rule was met). An automatic layer-group fit always runs fixed_count, so its merge equals a one-pass fit. Omit: window_mean, or for resume_from_part the part's own")] = None,
        stop_window: Annotated[Optional[int], Field(description="W in the stop rule: window_mean averages the last W per-prompt changes; running_mean measures one change over W prompts. Omit: 10, or for resume_from_part the part's own")] = None,
        max_prompts: Annotated[Optional[int], Field(description="Cap on the prompts this run counts; omit for the whole corpus")] = None,
        skip_first_positions: Annotated[int, Field(description="Leading positions excluded from the source mean and the target sum (the reference's 16; attention sinks). The last position is always excluded. A prompt keeping no position is skipped and not counted")] = 16,
        max_seq_len: Annotated[int, Field(description="Tokens each prompt is truncated to (the reference's and the paper's 128)")] = 128,
        n_prompts: Annotated[Optional[int], Field(description="Records drawn for the DEFAULT corpus or from dataset_id (omit: 1000, the paper's default). With dataset_version_id: omit for the version's own n; fewer is a recorded subsample, more is refused", ge=100, le=20000)] = None,
        dataset_id: Annotated[Optional[str], Field(description="Sample the corpus from this registered miWorkbench dataset (list_datasets) instead of the default corpus. Name `split` and `column` when it has several splits or no `text` column")] = None,
        split: Annotated[Optional[str], Field(description="With dataset_id: the split to sample (needed when the dataset has several)")] = None,
        column: Annotated[Optional[str], Field(description="With dataset_id: the text column (needed when there is no `text` column)")] = None,
        dataset_version_id: Annotated[Optional[str], Field(description="052: fit on a published, non-sensitive miDataworks `fit_corpus` version (dataworks_list_jlens_sets set_kind=fit_corpus, or list_midataworks_jlens_sets), read WHOLE at its publish commit; its J-Lens mark gives n, band and seed. Needs miDataworks (refused midataworks_not_connected without it) and the version's `fit` split downloaded at that commit (the refusal's next names download_dataset). Refusals come before anything is queued")] = None,
        sample_seed: Annotated[Optional[int], Field(description="Sampling seed for dataset_id (omit: 0) or dataset_version_id (omit: the mark's)")] = None,
        min_chars: Annotated[Optional[int], Field(description="Skip documents shorter than this (omit: 600, or the version mark's). corpus_construction 'records' and versions only: with 'chunks' (the default) it does not apply and a value other than 600 is refused. A version refuses a value above its mark's", ge=0, le=8000)] = None,
        max_chars: Annotated[Optional[int], Field(description="Transport cap per document in characters (omit: 2000, or the version mark's). A version refuses a value below its mark's", ge=50, le=8000)] = None,
        corpus_offset: Annotated[Optional[int], Field(description="Skip this many prompts (chunks, or qualifying records with corpus_construction='records') of the default corpus, or of dataset_id's chunks, first. Omit: 0, or for resume_from_part the prompts the part already consumed")] = None,
        corpus_construction: Annotated[str, Field(description="How the DEFAULT corpus or dataset_id becomes prompts (the standard recipe). 'chunks' (default): the rows' stripped texts from the start (blank rows and '=' headers skipped) joined by a space and cut into consecutive max_chars-character chunks crossing record boundaries, the leftover kept if >= 200 characters; min_chars and sample_seed do not apply and corpus_offset counts chunks. 'records': one prompt per row of at least min_chars characters. Not with prompts or dataset_version_id (fitted as given). A resume_from_part must use the part's construction (refused jlens_fit_state_mismatch otherwise) and continues after the chunks already consumed")] = "chunks",
        freeze_norms: Annotated[bool, Field(description="Freeze normalisation statistics too. Off by default: freezing makes the map exactly AFFINE, which is convenient and is not what the paper computes — its J is a local linearisation whose departure is reported rather than engineered away")] = False,
        target_layer: Annotated[str, Field(description="'final' (default; matches the reference fitter and the Neuronpedia public lenses, operator 2026-12-13) or 'penultimate'. Layers ABOVE the target are REFUSED — their gradient to it is zero by causality, and a zero lens reads out as confident uniform noise")] = "final",
        allow_coverage_loss: Annotated[bool, Field(description="Publish even though the EXISTING artifact covers layers this fit does not. Off by default and refused otherwise — a 16-layer lens was once destroyed by a 9-layer refit with no warning. Losing coverage must be a decision")] = False,
        allow_quality_regression: Annotated[bool, Field(description="Publish even when this fit is WEAKER evidence than the artifact it replaces — fewer prompts, or not converged where the published one converged. OFF by default: publishing is otherwise last-writer-wins, and a stale job that finishes last is still last. A 400-prompt non-converged fit once published over a 1097-prompt converged one this way")] = False,
        semantic_probe: Annotated[Optional[Dict[str, Any]], Field(description="Fixture for the SEMANTIC check: {prompt, expected_intermediate, control_prompt?, layer?, top_k?}. WITHOUT IT NOTHING IS PUBLISHED — the check cannot run and the suite fails closed. The intermediate must NOT appear in the prompt, or a lens encoding nothing would pass. Omit `layer` to SCAN every fitted layer (the default: which depth carries an intermediate is a property of the model, not something to assert); naming a layer pins the check to it. `control_prompt` is an unrelated prompt for which the intermediate would be absurd — if it surfaces there too the check FAILS, because a lens that answers the same thing to everything has shown nothing")] = None,
        gpu: Annotated[str, Field(description=FIT_GPU_PARAMETER)] = "auto",
        part_label: Annotated[Optional[str], Field(description="Keep this fit as a LAYER-GROUP PART under this label (1-64 of a-z 0-9 . _ -) instead of publishing it. For a model whose full-layer fit does not fit one card: fit each group of `layers` with its own label and the SAME corpus and recipe, then merge_jlens_parts. Price it first with jlens_cost_estimate(group_layers=...)")] = None,
        replace_part: Annotated[bool, Field(description="Overwrite a part already kept under part_label. Off by default: a part is completed GPU work")] = False,
        resume_from_part: Annotated[Optional[str], Field(description="CONTINUE this kept part (from list_jlens_fit_parts, `resumable: true`) with more prompts: its saved fp32 state is loaded and the new prompts are added, so no GPU hour is spent twice. Refused naming the field when the weights, layers, target layer, freeze flags, dtype, positions, token cap, stop rule, threshold or fitter libraries differ, or when a prompt was already consumed. With the default corpus the draw continues after the records already used. Pair with max_prompts (e.g. 200) to fit in steps; price it first with jlens_cost_estimate. A PUBLISHED lens is continued through the part its fit kept, `pub-<lens id>` (the answer's state_part.part_label); the result is that part, grown (never the served lens): stage it with merge_jlens_parts(parts=[label], as_variant=true), then revalidate_jlens_artifact")] = None,
        checkpoint_every: Annotated[Optional[int], Field(description="Checkpoint a part fit's state every N counted prompts (default 50), so a killed job resumes from there")] = None,
        acknowledge_fitter_change: Annotated[bool, Field(description="With resume_from_part: continue the part although its saved state was fitted by other fitter source (refused jlens_fit_state_mismatch, field fitter_code, otherwise). Every other provenance field is still compared. The continuation then spans two fitter versions, and the part records both digests in order with the prompts each produced (fitter_code_chain; list_jlens_fit_parts shows spans_fitter_versions). Off by default")] = False,
        as_variant: Annotated[bool, Field(description="ENH-016 B5: keep the result as a NEW lens of the model (<model-slug>@<variant>) beside its default instead of replacing it. The variant name is DERIVED, never typed (operator D1): fit-<YYYYMMDD>, merge-<YYYYMMDD>, or the Hub owner for an acquisition, with -2, -3... when taken. The answer names it as lens_id; make it the default with set_default_jlens. Ignored for a part fit (part_label), which is never published")] = False,
        measure_only: Annotated[bool, Field(description="MEASURE, do not publish (053): the fit runs exactly as asked, under the same approval, and records its wall time, card peak and host peak beside the plan's quote (list_jlens_fit_measurements); no artifact or part is written. Not with part_label or resume_from_part")] = False,
        chunk_n_inputs: Annotated[Optional[int], Field(description="For a LAYER-GROUP part: the one-pass layer count, so the group's backward runs the one-pass chunk widths and the merged parts equal a one-pass fit bit for bit. Omit for this fit's own count")] = None,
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
        the two consumer-interop checks, which need a live miServer holding the
        mounted lens: run them with run_jlens_consumer_checks (053).

        CAPACITY PLAN (053): the fit is planned against the cards and host memory
        detected now (jlens_cost_estimate(model_id=...) answers the same `plan`);
        when nothing fits, the call is refused `jlens_fit_does_not_fit` with the
        figures.

        AUTOMATIC LAYER GROUPS (053, D-053-A): when the plan answers `groups`,
        THIS ONE CALL dispatches every group as its own GPU task and the last
        group to finish merges the parts (exclusive claim) into the staged
        artifact merge_jlens_parts would make. The answer has `grouped: true`,
        `task_id` = the PARENT (poll it with get_task_status: its progress is
        the groups' mean; cancel_jlens_task on it cancels every group) and
        `groups` [{index, label, layers, task_id}] (each group's progress:
        get_jlens_fit_groups(task_id)). A failed group keeps its
        part/checkpoint and the parent fails naming it (re-run that group with
        its part_label, then merge_jlens_parts). The merged lens is STAGED:
        publish it with revalidate_jlens_artifact. Fitting in steps (part_label,
        resume_from_part) still works and is refused with the group plan when
        the plan groups.
        """
        sampling = {k: v for k, v in (("n_prompts", n_prompts), ("sample_seed", sample_seed),
                                      ("min_chars", min_chars), ("max_chars", max_chars)) if v is not None}
        # EVERY NAMED SOURCE IS SENT (review 052): choosing one here would fit on a corpus the caller did not mean
        # while dropping the other silently; the backend refuses two sources and names both.
        source: dict[str, Any] = {}
        if prompts:
            source["prompts"] = prompts
        if dataset_version_id:
            source["dataset_version"] = {"version_id": dataset_version_id, "split": "fit"}
        if dataset_id:
            source["dataset_id"] = dataset_id
        source.update({k: v for k, v in (("split", split), ("column", column)) if v})
        if not prompts:
            source.update(sampling)
            if corpus_offset and (not (dataset_id or dataset_version_id)
                                  or (dataset_id and corpus_construction == "chunks")):
                source["corpus_offset"] = corpus_offset
        if corpus_construction != "chunks":
            source["corpus_construction"] = corpus_construction
        body: dict[str, Any] = {
            "model_id": model_id,
            **source,
            "skip_first_positions": skip_first_positions,
            "max_seq_len": max_seq_len,
            **({"max_prompts": max_prompts} if max_prompts else {}),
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
        # Sent only when given: a continuation then inherits its part's stop rule (route, review 2026-12-14).
        body.update({k: v for k, v in (("stop_rule", stop_rule), ("stop_window", stop_window)) if v is not None})
        if resume_from_part:
            body["resume_from_part"] = resume_from_part
        if checkpoint_every:
            body["checkpoint_every"] = checkpoint_every
        if acknowledge_fitter_change:
            body["acknowledge_fitter_change"] = True
        if as_variant:
            body["as_variant"] = True
        if measure_only:
            body["measure_only"] = True
        if chunk_n_inputs:
            body["chunk_n_inputs"] = chunk_n_inputs
        return await client.post("/jlens/fit", json_body=body)

    @mcp.tool()
    async def get_jlens_fit_groups(
        task_id: Annotated[str, Field(description="The `task_id` fit_jlens_artifact answered with `grouped: true` (the PARENT of an automatic grouped fit)")],
    ) -> Any:
        """An automatic grouped J-lens fit (053, D-053-A): the parent's status and mean progress, and each layer
        group's label (the part it is kept as), layers, task id, status and progress. Once the last group has merged
        the parts, `result` names the STAGED artifact (publish it with revalidate_jlens_artifact). A failed parent's
        `error_message` names the group that failed and how to resume it. Cancel every group with
        cancel_jlens_task(task_id). Read only."""
        return await client.get(f"/jlens/fit-groups/{task_id}")

    @mcp.tool()
    async def list_jlens_fit_measurements(
        model_id: Annotated[Optional[str], Field(description="Only this model's fits; omit for every model")] = None,
        kind: Annotated[Optional[Literal["fit", "measure_only"]], Field(description="Only `fit` (fits that wrote a lens or part) or `measure_only` fits; omit for both")] = None,
        limit: Annotated[int, Field(description="Most rows, newest first (1-500)")] = 50,
    ) -> Any:
        """Measured J-lens fits (053), newest first: each row's wall time, seconds per prompt, card peak (allocated
        and reserved), host peak RSS, card name and UUID, layers and recipe, BESIDE what the plan quoted (`quoted`:
        plan_mode, card_peak_bytes, host_peak_bytes, seconds). Every fit that finishes writes one; a
        fit_jlens_artifact(measure_only=true) writes only this. CPU only."""
        return await client.get("/jlens/fit-measurements", model_id=model_id, kind=kind, limit=limit)

    @mcp.tool()
    async def list_jlens_fit_parts(
        model_id: Annotated[str, Field(description="miWorkbench model id whose layer-group parts to list, or a lens id from list_jlens_artifacts (<model-slug> or <model-slug>@<variant>), resolved to its model; refused model_ambiguous when several models share it")],
    ) -> Any:
        """The layer-group fit parts kept for a model (fits started with `part_label`): each part's label, layers,
        lens SHA-256, corpus, prompt count and when it was written, plus (ENH-016 B4) `resumable` (a saved fit state lets
        fit_jlens_artifact(resume_from_part=...) continue it), `prompts_total`, `last_delta` (the stop rule's value
        at its last check: the running-mean change averaged over source layers), `delta_statistic` (which
        statistic that is: `mean_source_layers_rel_new_mean`, or null for a part saved before 2026-12-16, whose
        deltas are the old max over layers), `delta_statistic_since_prompt` (the prompt count where a continued
        legacy part switched; earlier trajectory points use the old statistic), `last_delta_kind` (`corrected`, or
        `legacy_max_over_layers` for a part never continued since 2026-12-16: no corrected figure exists for it, so do
        not read that number as the corrected statistic) and `state_bytes`. A fit that PUBLISHES keeps its state too, as the part `pub-<lens id>`
        (`published_lens_id` names the lens), so a published lens can be continued: fit_jlens_artifact(
        resume_from_part="pub-...", max_prompts=N) grows that part, then merge_jlens_parts(parts=["pub-..."],
        as_variant=true) stages it as a new lens and revalidate_jlens_artifact publishes it. Empty when none are kept.
        CPU only."""
        return await client.get("/jlens/parts", model_id=model_id)

    @mcp.tool()
    async def merge_jlens_parts(
        model_id: Annotated[str, Field(description="miWorkbench model id whose parts to merge, or a lens id from list_jlens_artifacts, resolved to its model")],
        parts: Annotated[Optional[List[str]], Field(description="Part labels to merge (at least two), from list_jlens_fit_parts; omit to merge every kept part. ONE label stages that single part as a new lens, and needs as_variant=true; the part itself is untouched and stays resumable")] = None,
        replace_staged: Annotated[bool, Field(description="Overwrite a fit already in the model's staging directory. Off by default: it may be completed work a gate refused")] = False,
        as_variant: Annotated[bool, Field(description="ENH-016 B5: keep the result as a NEW lens of the model (<model-slug>@<variant>) beside its default instead of replacing it. The variant name is DERIVED, never typed (operator D1): fit-<YYYYMMDD>, merge-<YYYYMMDD>, or the Hub owner for an acquisition, with -2, -3... when taken. The answer names it as lens_id; make it the default with set_default_jlens. Pass the answered lens_id to revalidate_jlens_artifact")] = False,
    ) -> Any:
        """Merge J-lens parts fitted on DISJOINT layer groups of the same model into one artifact. CPU only.

        REFUSED, naming the field (`jlens_merge_mismatch`: `field` and each part's value in `values`), when the parts
        disagree on the weights identity, d_model, target_layer, freeze_qk, freeze_norms, the fitter's library
        versions (not the build: parts fitted across a deploy merge) or its source digest `fitter_code`, the corpus,
        the convergence threshold or the dtype, or overlap in layers. REFUSED `jlens_part_being_written` (`parts`,
        `task_ids`) while a queued or running fit writes or continues a named part: wait for it or cancel it.

        The merged artifact records each part's provenance (`merged_from` in its config.yaml), has a FRESH lens
        SHA-256, and passes NAMING, STRUCTURAL and ENVELOPE before it is kept. It is STAGED, not served: publish it
        with `revalidate_jlens_artifact` (a semantic_probe is needed), then record its gate with `record_jlens_gate`.
        Its gate starts at `none`: the parts' gates never carry over.
        """
        body: dict[str, Any] = {"model_id": model_id, "replace_staged": replace_staged}
        if as_variant:
            body["as_variant"] = True
        if parts is not None:
            body["parts"] = list(parts)
        return await client.post("/jlens/parts/merge", json_body=body)

    @mcp.tool()
    async def compare_jlens_lenses(
        model_id: Annotated[str, Field(description="miWorkbench model id both lenses belong to")],
        lens_a: Annotated[str, Field(description="First lens id from list_jlens_artifacts (<model-slug> or <model-slug>@<variant>)")],
        lens_b: Annotated[str, Field(description="Reference lens id (relative_frobenius = ||J_a - J_b|| / ||J_b||); must differ from lens_a")],
        layers: Annotated[Optional[List[int]], Field(description="Absolute layers to compare; omit for every layer both lenses cover")] = None,
        top_k: Annotated[int, Field(description="k of the top singular subspaces compared (subspace_overlap)", ge=1, le=256)] = 16,
    ) -> Any:
        """QUEUE a comparison of two lenses' J matrices, layer by layer: cosine of the flattened matrices,
        relative Frobenius norm of the difference, and top-`top_k` singular-subspace overlap. Layers present in only one
        lens are listed as only_in_a / only_in_b. CPU only. Answers a task_id: poll get_jlens_lens_comparison."""
        body: dict[str, Any] = {"model_id": model_id, "lens_a": lens_a, "lens_b": lens_b, "top_k": top_k}
        if layers is not None:
            body["layers"] = list(layers)
        return await client.post("/jlens/lens-comparisons", json_body=body)

    @mcp.tool()
    async def get_jlens_lens_comparison(
        task_id: Annotated[str, Field(description="task_id answered by compare_jlens_lenses")],
    ) -> Any:
        """The result of compare_jlens_lenses: status, and when done the per-layer rows (cosine, rel_frobenius,
        subspace_overlap), the means, and each lens's id and SHA-256."""
        return await client.get(f"/jlens/lens-comparisons/{task_id}")

    # ── 2026-10-19 (MCP gap closure): probe mode, token check, staged re-validation, documents ──

    @mcp.tool()
    async def jlens_probe(
        model_id: Annotated[str, Field(description="miWorkbench model id (m_xxxxxxxx)")],
        prompt: Annotated[str, Field(description="Text to probe, max 8000 characters")],
        tokens: Annotated[List[str], Field(description="Named directions to score (1-256). Each must be ONE token in this model's vocabulary — check with jlens_token_check first", min_length=1, max_length=256)],
        layers: Annotated[Optional[List[int]], Field(description="Absolute layer indices; omit for every layer")] = None,
        artifact_id: Annotated[Optional[str], Field(description="A validated artifact of THIS model, for the Jacobian lens: a lens id from list_jlens_artifacts (<model-slug> = its default lens, <model-slug>@<variant> another); omit for the logit lens")] = None,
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
        lens_id: Annotated[Optional[str], Field(description="ENH-016 B5: the lens slot whose STAGED artifact to re-validate (the lens_id a fit, merge or acquisition with as_variant answered). Omit for the model's default slot")] = None,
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
        if lens_id:
            body["lens_id"] = lens_id
        return await client.post("/jlens/artifacts/revalidate", json_body=body)

    @mcp.tool()
    async def get_jlens_artifact_document(
        slug: Annotated[str, Field(description="Committed artifact slug from list_jlens_artifacts")],
    ) -> Any:
        """The artifact as a portable J-lens artifact document — for a consumer that MOUNTS the lens
        directory. Carries no weights. `mistudio.jlens-artifact/v1` when the artifact records every
        recipe fact; `mistudio.jlens-artifact/v2` when its source does not (an ACQUIRED lens whose
        publisher recorded no corpus or sequence length): each unknown fact is null and named in
        `recipe.unrecorded`, never invented, and `acquired_from` names the source repo, path and
        revision. 409 only when the config lacks the model or its dimensions."""
        from ..client import BackendError

        try:
            return await client.get(f"/jlens/artifacts/{slug}/document")
        except BackendError as exc:
            if exc.status_code != 409:
                raise
        # Part C gap 4: v1 refused an unrecorded recipe fact; v2 states what is known and names the rest.
        return await client.get(f"/jlens/artifacts/{slug}/document-v2")

    @mcp.tool()
    async def validate_jlens_document(
        document: Annotated[Dict[str, Any], Field(description="A J-space interchange document (one of the four versioned kinds)")],
    ) -> Any:
        """Validate a J-space interchange document by its versioned `kind`. Stores NOTHING.
        An unknown kind — including a NEWER version of a known one — is a 422, never read as
        the older version with fields missing. A `mistudio.jlens-artifact/v2` document (an acquired
        lens's, from get_jlens_artifact_document) is read by its own route, the rest by the v1 one."""
        if isinstance(document, dict) and document.get("kind") == "mistudio.jlens-artifact/v2":
            return await client.post("/jlens/documents/validate-v2", json_body=document)
        return await client.post("/jlens/documents/validate", json_body=document)
