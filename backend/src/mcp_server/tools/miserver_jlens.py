"""miServer J-Lens tools (category: miserver_jlens) — ENH-016 051 task 5.0, FR-051.15 to FR-051.16a; ledger rows 047-2
(watchlists) and 048-2 (intervention profiles).

**Contract:** miServer `docs/mcp-contract.md` §4 `miserver_jlens`: v1.37 (046, J-Lens mount and readout, nine tools),
v1.38 (047, nine watchlist tools), v1.39 (048, six intervention-profile tools) and v1.51 (the profile scope), all over `/api/jlens`. The
registered set equals the contract's set (`test_miserver_jlens_relays.py`).

No watch result, event or answer carries text (concepts are named by `concept_index`); only `miserver_get_watchlist`
returns the stored entry with its concept tokens. The relays log nothing of what they send or receive.

A **lens** is a set of matrices fitted in miWorkbench for one model, one per layer; through a mounted lens miServer
reads what the served model is poised to say at each layer and position. A readout is a read, not a cause. Every
lens answer carries `lens_gate` (miWorkbench's gate for the lens's bytes: `go`, `go_at_larger_scale`, `no_go`, or
`ungated`) and `lens_gate_note`.

Every relay routes a miServer `BackendError` through `miserver_send.refusal()` (FR-051.16a, R4): a `409
MODEL_NOT_RESIDENT` answers `{"refused": "model_not_resident", "next": "miserver_load_model"}` and a `409
JLENS_NOT_MOUNTED` answers `{"refused": "jlens_not_mounted", "next": "miserver_mount_jlens_lens"}`, in either casing.
Five tools wait for the operator in miServer's own Approvals page (`jlens_mount`, `jlens_ungated_use` for the override
request and for an agent's arm on a blocking lens, `jlens_override_revoke`, `jlens_intervention_activate`): they answer
miServer's pending answer plus `"decide_in": "miserver"`. Nothing here approves.
"""
from __future__ import annotations

from datetime import datetime
from typing import Annotated, Any, Literal, Optional

from mcp.server.mcpserver import MCPServer
from pydantic import BaseModel, ConfigDict, Field

from ..client import BackendError
from ..context import ExternalContext
from ..health_gate import HealthGate, gated
from ..miserver_client import MiServerClient
from ..miserver_send import refusal
from ..products import MISERVER
from .miserver_approvals import RELAYED_ACTIONS, ApprovalQueueCheck, relayed

LensId = Annotated[str, Field(description="miServer's lens id (`jl_…`), from miserver_list_jlens_lenses",
                              min_length=1, max_length=64)]
WatchlistId = Annotated[str, Field(description="miServer's watchlist id (`jw_…`), from miserver_list_watchlists",
                                   min_length=1, max_length=24)]
ProfileId = Annotated[str, Field(description="miServer's profile id (`jp_…`), from miserver_list_jlens_profiles",
                                 min_length=1, max_length=32)]
Window = Literal["all", "prompt", "response", "last_user"]
ProfileScope = Literal["block_output", "write"]


class HubSource(BaseModel):
    """A Hub import: the revision is resolved to a commit and that commit downloaded."""

    model_config = ConfigDict(extra="forbid")

    repo_id: str = Field(..., min_length=1)
    revision: Optional[str] = None
    path_in_repo: str = Field(..., min_length=1)


def _refused(exc: BackendError) -> Any:
    """A load or mount refusal (either casing) as its structured answer; anything else re-raised."""
    refused = refusal(exc)
    if refused is not None:
        return refused
    raise exc


def register(mcp: MCPServer, miserver: MiServerClient, gate: HealthGate, ctx: ExternalContext) -> None:  # noqa: ARG001
    queue = ApprovalQueueCheck(miserver, gate)

    @mcp.tool()
    @gated(gate, MISERVER.name)
    async def miserver_list_jlens_lenses() -> Any:
        """Every lens imported into miServer, newest first (`JLensList`): per lens its `id`, `slug`, `lens_sha256`
        (the received file's SHA-256), `workbench_lens_sha256` (miWorkbench's local digest), `model_id`,
        `fitted_layers` (0-based), `lens_gate`, `lens_gate_note`, `identity`, `validation` per class,
        `import_status`, `mounted`, `placed` per card UUID, `stale` and `stale_reason`. A read."""
        try:
            return await miserver.get("/api/jlens/lenses")
        except BackendError as exc:
            return _refused(exc)

    @mcp.tool()
    @gated(gate, MISERVER.name)
    async def miserver_import_jlens_lens(
        hub: Annotated[Optional[HubSource], Field(description="Import from the Hub: {repo_id, revision?, path_in_repo}")] = None,
        local_path: Annotated[Optional[str], Field(description="A directory under miServer's JLENS_ROOT holding <slug>_jacobian_lens.pt and config.yaml")] = None,
        handoff: Annotated[Optional[dict[str, Any]], Field(description="miWorkbench's miworkbench.jlens-handoff/v1 document; the received file must match the shipped digest it names")] = None,
    ) -> Any:
        """Import a lens into miServer from EXACTLY ONE of `hub`, `local_path` or `handoff` (miServer refuses
        `JLENS_IMPORT_SOURCE` otherwise). Answers the lens (`JLensDetail`); a Hub or handoff import runs in the
        background (`import_status: importing`): poll `miserver_get_jlens_lens` until `imported` or `failed`. One
        import per SHA-256 (the same bytes again answer the lens already there). Places nothing on a card and changes
        nothing served. Refusals: `JLENS_PATH_OUTSIDE_ROOT`, `JLENS_UNSAFE_FILE`, `JLENS_SHA256_MISMATCH`,
        `JLENS_VALIDATION_FAILED`. For a miWorkbench handoff prefer `send_jlens_handoff_to_miserver(handoff_id)`:
        miWorkbench sends the stored document itself (a handoff with profiles is too large for a tool call) and can
        bring its watchlists and profiles in the same call."""
        body: dict[str, Any] = {}
        if hub is not None:
            body["hub"] = hub.model_dump(exclude_none=True)
        if local_path is not None:
            body["local_path"] = local_path
        if handoff is not None:
            body["handoff"] = handoff
        try:
            return await miserver.post("/api/jlens/lenses/import", json_body=body)
        except BackendError as exc:
            return _refused(exc)

    @mcp.tool()
    @gated(gate, MISERVER.name)
    async def miserver_get_jlens_lens(lens_id: LensId) -> Any:
        """One lens (`JLensDetail`, as in the list; for a mounted lens `stale` is the stale rule read now).
        `404 JLENS_NOT_FOUND`. A read."""
        try:
            return await miserver.get(f"/api/jlens/lenses/{lens_id}")
        except BackendError as exc:
            return _refused(exc)

    @mcp.tool()
    @gated(gate, MISERVER.name)
    async def miserver_delete_jlens_lens(
        lens_id: LensId,
        acknowledge_permanent: Annotated[bool, Field(description="Delete the lens row, its validation results and its managed file. Irreversible: getting it back is a new import")] = False,
    ) -> Any:
        """Delete an imported lens permanently: the row, its validation results and its managed file (the override
        history stays). Refuses unless `acknowledge_permanent=true` (`{"refused": "delete_not_acknowledged"}`, nothing
        sent). miServer refuses `409 JLENS_IN_USE` while the lens is mounted: unmount it first
        (`miserver_unmount_jlens_lens`). `404 JLENS_NOT_FOUND`. Not gated by the approval queue."""
        if not acknowledge_permanent:
            return {"refused": "delete_not_acknowledged", "lens_id": lens_id,
                    "reason": "Deleting a lens removes its row, validation results and file; getting it back is a new "
                              "import. Confirm this is the right lens, then pass acknowledge_permanent=true.",
                    "argument": "acknowledge_permanent"}
        try:
            return await miserver.delete(f"/api/jlens/lenses/{lens_id}")
        except BackendError as exc:
            return _refused(exc)

    @mcp.tool()
    @gated(gate, MISERVER.name)
    async def miserver_mount_jlens_lens(
        lens_id: LensId,
        place_all: Annotated[bool, Field(description="Place every fitted layer on its card now (each card checked for room); default: place nothing until a use needs a layer")] = False,
    ) -> Any:
        """Mount a lens on the served model. Waits for the operator in miServer's Approvals page as `jlens_mount`:
        returns miServer's pending answer plus `"decide_in": "miserver"`; poll `miserver_get_approval_status`. Once
        approved it runs once and its result is the mounted lens. Refusals, in order: `JLENS_ENGINE_UNSUPPORTED`,
        `MODEL_NOT_RESIDENT` (answered `{"refused": "model_not_resident", "next": "miserver_load_model"}`),
        `JLENS_SHA256_MISMATCH`, `JLENS_IDENTITY_MISMATCH`, `JLENS_NOT_BASE_WEIGHTS`, `JLENS_VALIDATION_FAILED`
        (`details.class`), and with `place_all` `507 INSUFFICIENT_MEMORY` naming the card's UUID."""
        refused = await queue.refusal(RELAYED_ACTIONS["miserver_mount_jlens_lens"])
        if refused is not None:
            return refused
        try:
            response = await miserver.post(f"/api/jlens/lenses/{lens_id}/mount", json_body={"place_all": place_all}, full=True)
        except BackendError as exc:
            return _refused(exc)
        return relayed(response) or response.body

    @mcp.tool()
    @gated(gate, MISERVER.name)
    async def miserver_unmount_jlens_lens(lens_id: LensId) -> Any:
        """Release every placed layer and the host copy (`JLensUnmounted` `{lens_id, uses_stopped}`). Refused `409
        JLENS_IN_USE` while a watchlist or profile uses the lens (`details.uses`); `409 JLENS_NOT_MOUNTED` when it is
        not mounted. Not gated."""
        try:
            return await miserver.post(f"/api/jlens/lenses/{lens_id}/unmount")
        except BackendError as exc:
            return _refused(exc)

    @mcp.tool()
    @gated(gate, MISERVER.name)
    async def miserver_request_jlens_ungated_override(
        lens_id: LensId,
        use_class: Annotated[Literal["watch", "intervene"], Field(description="The use this lens may serve although miWorkbench's gate does not open it")],
        reason: Annotated[str, Field(description="Why, for the operator who decides", min_length=1)],
    ) -> Any:
        """Ask the operator to let this lens serve one use class although miWorkbench's gate does not open it, bound
        to the lens's current SHA-256. Waits in miServer's Approvals page as `jlens_ungated_use` (pending answer plus
        `"decide_in": "miserver"`); once approved its result is the standing override (`JLensOverride`). A request
        while one stands answers it. Refused `409 JLENS_OVERRIDE_NOT_NEEDED` when the gate already opens use. An
        override miWorkbench recorded is shown as `workbench_override` and never taken as approval in miServer."""
        refused = await queue.refusal(RELAYED_ACTIONS["miserver_request_jlens_ungated_override"])
        if refused is not None:
            return refused
        try:
            response = await miserver.post(f"/api/jlens/lenses/{lens_id}/override", json_body={"use_class": use_class, "reason": reason}, full=True)
        except BackendError as exc:
            return _refused(exc)
        return relayed(response) or response.body

    @mcp.tool()
    @gated(gate, MISERVER.name)
    async def miserver_revoke_jlens_ungated_override(
        lens_id: LensId,
        use_class: Annotated[Literal["watch", "intervene"], Field(description="The use class whose standing override ends")],
    ) -> Any:
        """End a standing override. Waits in miServer's Approvals page as `jlens_override_revoke` (pending answer plus
        `"decide_in": "miserver"`); once approved every use it allowed stops at once (`JLensOverrideRevoked`:
        `override`, `uses_stopped`, `failures`). `404 JLENS_OVERRIDE_NOT_FOUND` when none stands."""
        refused = await queue.refusal(RELAYED_ACTIONS["miserver_revoke_jlens_ungated_override"])
        if refused is not None:
            return refused
        try:
            response = await miserver.delete(f"/api/jlens/lenses/{lens_id}/override/{use_class}", full=True)
        except BackendError as exc:
            return _refused(exc)
        return relayed(response) or response.body

    @mcp.tool()
    @gated(gate, MISERVER.name)
    async def miserver_jlens_readout(
        lens_id: LensId,
        text: Annotated[Optional[str], Field(description="Text, tokenized with no chat template (exactly one of text or token_ids)")] = None,
        token_ids: Annotated[Optional[list[int]], Field(description="Token ids (exactly one of text or token_ids)")] = None,
        layers: Annotated[Optional[list[int]], Field(description="0-based layers; default every fitted layer")] = None,
        top_n: Annotated[Optional[int], Field(description="Top tokens per position, 1 to 64; default 8", ge=1, le=64)] = None,
        types: Annotated[Optional[list[Literal["jacobian", "logit"]]], Field(description="`jacobian` (through the lens, then the final norm and unembedding) and/or `logit` (no lens); default both")] = None,
    ) -> Any:
        """Read what the served model is poised to say, per layer and position, through a mounted lens
        (`JLensReadout`: `positions`, `lens_gate`, `lens_gate_note`, `ungated_override`, `identity_check`, `stale`).
        A read, not a cause. Never loads a model; the text and the answer are not stored or logged. Refusals:
        `JLENS_NOT_MOUNTED` (answered `{"refused": "jlens_not_mounted", "next": "miserver_mount_jlens_lens"}`),
        `MODEL_NOT_RESIDENT` (`next: miserver_load_model`), `JLENS_READOUT_INPUT`, `JLENS_LAYER_NOT_FITTED`,
        `JLENS_FINAL_NORM_UNRESOLVED`, `507 INSUFFICIENT_MEMORY`."""
        body: dict[str, Any] = {"lens_id": lens_id}
        for key, value in (("text", text), ("token_ids", token_ids), ("layers", layers), ("top_n", top_n),
                           ("types", types)):
            if value is not None:
                body[key] = value
        try:
            return await miserver.post("/api/jlens/readout", json_body=body)
        except BackendError as exc:
            return _refused(exc)

    # ── watchlists (miServer contract v1.38, 047; ledger row 047-2) ─────────────────────────────────────────────

    @mcp.tool()
    @gated(gate, MISERVER.name)
    async def miserver_import_watchlist(
        entry: Annotated[dict[str, Any], Field(description="One watchlist entry of a miWorkbench J-Lens handoff, `{document, scoring}` (a bare watchlist document is refused: it carries no token ids)")],
        on_conflict: Annotated[Optional[Literal["rename", "fail"]], Field(description="`rename` (default: a suffix is added to a taken name) or `fail`")] = None,
    ) -> Any:
        """Import one watchlist entry (`WatchlistSummary`, id `jw_…`). Arms nothing and needs no lens. Refusals:
        `422 WATCHLIST_UNSCORABLE` (`details.missing`, `details.unsupported`, `details.mismatch`),
        `422 WATCHLIST_DEFINITION_UNKNOWN`, `409 WATCHLIST_CONFLICT`. Not gated."""
        try:
            return await miserver.post("/api/jlens/watchlists/import", json_body=entry, on_conflict=on_conflict)
        except BackendError as exc:
            return _refused(exc)

    @mcp.tool()
    @gated(gate, MISERVER.name)
    async def miserver_list_watchlists(
        armed: Annotated[Optional[bool], Field(description="Only armed (true) or only not armed (false)")] = None,
        lens_sha256: Annotated[Optional[str], Field(description="Only watchlists on this shipped lens digest", pattern="^[0-9a-f]{64}$")] = None,
        cursor: Annotated[Optional[str], Field(description="The cursor of the next page", max_length=2048)] = None,
        limit: Annotated[Optional[int], Field(description="1 to 500, default 100", ge=1, le=500)] = None,
    ) -> Any:
        """One page of watchlists (`WatchlistListItem`: the summary plus `stale`, `stale_reason`, `disarmed_reason`,
        `results_total`, `results_fired`, `last_result_at`). No concept text. A read."""
        try:
            return await miserver.get("/api/jlens/watchlists", armed=armed, lens_sha256=lens_sha256, cursor=cursor,
                                      limit=limit)
        except BackendError as exc:
            return _refused(exc)

    @mcp.tool()
    @gated(gate, MISERVER.name)
    async def miserver_get_watchlist(watchlist_id: WatchlistId) -> Any:
        """One watchlist (`WatchlistDetail`): the list item plus the stored `entry` (its concept tokens: the one surface
        that carries them), arming facts, `lens_gate`, `identity_check`, `last_cost`, `parity`.
        `404 WATCHLIST_NOT_FOUND`. A read."""
        try:
            return await miserver.get(f"/api/jlens/watchlists/{watchlist_id}")
        except BackendError as exc:
            return _refused(exc)

    @mcp.tool()
    @gated(gate, MISERVER.name)
    async def miserver_arm_watchlist(
        watchlist_id: WatchlistId,
        windows: Annotated[Optional[list[Window]], Field(description="Windows to report; default `all`, `prompt`, `response`")] = None,
        acknowledge_ungated: Annotated[Optional[bool], Field(description="Arm on a NO-GO or ungated lens, recording a standing `watch` override (needs `reason`)")] = None,
        reason: Annotated[Optional[str], Field(description="Why, recorded with the override")] = None,
    ) -> Any:
        """Arm a watchlist on live traffic (`WatchlistArmed`). Gates in order, nothing hooked until all pass, each
        refusal naming `details.gate`: `budget` (`WATCHLIST_OVER_BUDGET`), `identity` (`JLENS_NOT_MOUNTED`, answered
        `{"refused": "jlens_not_mounted", "next": "miserver_mount_jlens_lens"}`; `JLENS_IDENTITY_MISMATCH`,
        `JLENS_LENS_STALE`, `JLENS_ENGINE_UNSUPPORTED`, `WATCHLIST_UNSCORABLE`), `lens_gate` (`JLENS_UNGATED`,
        `JLENS_NO_GO`), `parity` (`WATCHLIST_PARITY_FAILED`), then `MODEL_CHANGED` and `507 INSUFFICIENT_MEMORY`. An
        agent's arm on a blocking lens with no standing `watch` override waits for the operator in miServer's
        Approvals page as `jlens_ungated_use` (pending answer plus `"decide_in": "miserver"`; poll
        `miserver_get_approval_status`); on an open gate it runs at once."""
        refused = await queue.refusal(RELAYED_ACTIONS["miserver_arm_watchlist"])
        if refused is not None:
            return refused
        body: dict[str, Any] = {}
        for key, value in (("windows", windows), ("acknowledge_ungated", acknowledge_ungated), ("reason", reason)):
            if value is not None:
                body[key] = value
        try:
            response = await miserver.post(f"/api/jlens/watchlists/{watchlist_id}/arm", json_body=body, full=True)
        except BackendError as exc:
            return _refused(exc)
        return relayed(response) or response.body

    @mcp.tool()
    @gated(gate, MISERVER.name)
    async def miserver_disarm_watchlist(watchlist_id: WatchlistId) -> Any:
        """Disarm a watchlist (`WatchlistSummary`): its hooks go and lens layers nothing else needs are released;
        recorded results stay. `404 WATCHLIST_NOT_FOUND`. Not gated."""
        try:
            return await miserver.post(f"/api/jlens/watchlists/{watchlist_id}/disarm")
        except BackendError as exc:
            return _refused(exc)

    @mcp.tool()
    @gated(gate, MISERVER.name)
    async def miserver_delete_watchlist(
        watchlist_id: WatchlistId,
        acknowledge_permanent: Annotated[bool, Field(description="Delete the watchlist and every result it recorded. Irreversible")] = False,
    ) -> Any:
        """Delete a watchlist and its recorded results (`WatchlistDeleted` `{watchlist_id, events_removed}`). Refuses
        unless `acknowledge_permanent=true` (`{"refused": "delete_not_acknowledged"}`, nothing sent). Refused `409
        JLENS_IN_USE` while armed (disarm it first); `404 WATCHLIST_NOT_FOUND`. Not gated by the approval queue."""
        if not acknowledge_permanent:
            return {"refused": "delete_not_acknowledged", "watchlist_id": watchlist_id,
                    "reason": "Deleting a watchlist removes it and every result it recorded. Confirm this is the "
                              "right watchlist, then pass acknowledge_permanent=true.",
                    "argument": "acknowledge_permanent"}
        try:
            return await miserver.delete(f"/api/jlens/watchlists/{watchlist_id}")
        except BackendError as exc:
            return _refused(exc)

    @mcp.tool()
    @gated(gate, MISERVER.name)
    async def miserver_watchlist_events(
        watchlist_id: Annotated[Optional[str], Field(description="Only this watchlist's results", max_length=24)] = None,
        since: Annotated[Optional[datetime], Field(description="ISO 8601")] = None,
        until: Annotated[Optional[datetime], Field(description="ISO 8601")] = None,
        fired_only: Annotated[Optional[bool], Field(description="Only results where a concept fired")] = None,
        cursor: Annotated[Optional[str], Field(description="The cursor of the next page", max_length=2048)] = None,
        limit: Annotated[Optional[int], Field(description="1 to 1000, default 100", ge=1, le=1000)] = None,
    ) -> Any:
        """One page, newest first, of recorded watch results (each the stored `mi.probe.result/v1` object, `kind:
        "jlens"`, plus `id` and `created_at`). No text: no concept token, no prompt, no reply. A read."""
        try:
            return await miserver.get("/api/jlens/watch-events", watchlist_id=watchlist_id,
                                      since=since.isoformat() if since else None,
                                      until=until.isoformat() if until else None,
                                      fired_only=fired_only, cursor=cursor, limit=limit)
        except BackendError as exc:
            return _refused(exc)

    @mcp.tool()
    @gated(gate, MISERVER.name)
    async def miserver_get_watchlist_event(
        event_id: Annotated[int, Field(description="The recorded result's id, from miserver_watchlist_events", ge=1)],
    ) -> Any:
        """One recorded watch result, exactly as stored, plus its `id`. `404 WATCH_EVENT_NOT_FOUND`. No text. A read."""
        try:
            return await miserver.get(f"/api/jlens/watch-events/{event_id}")
        except BackendError as exc:
            return _refused(exc)

    @mcp.tool()
    @gated(gate, MISERVER.name)
    async def miserver_clear_watchlist_events(
        watchlist_id: Annotated[Optional[str], Field(description="Clear this watchlist's results", max_length=24)] = None,
        all: Annotated[bool, Field(description="Clear every watchlist's results (required when no watchlist_id)")] = False,  # noqa: A002
    ) -> Any:
        """Remove recorded watch results (`WatchEventsCleared` `{removed, watchlist_id}`); the watchlists stay. A scope
        is required: with neither `watchlist_id` nor `all=true` it refuses (`{"refused": "scope_required"}`) and
        nothing is sent. Not gated."""
        if watchlist_id is None and not all:
            return {"refused": "scope_required", "argument": "watchlist_id",
                    "reason": "Name a watchlist_id, or pass all=true to clear every watchlist's results."}
        try:
            return await miserver.delete("/api/jlens/watch-events", watchlist_id=watchlist_id,
                                         all="true" if all else None)
        except BackendError as exc:
            return _refused(exc)

    # ── intervention profiles (miServer contract v1.39, 048; ledger row 048-2) ─────────────────────────────────

    @mcp.tool()
    @gated(gate, MISERVER.name)
    async def miserver_import_jlens_profile(
        document: Annotated[dict[str, Any], Field(description="One miworkbench.jlens-intervention-profile/v1 document, as export gives it")],
        scope: Annotated[Optional[ProfileScope], Field(description="Where the profile acts: `block_output` (default, the block's output) or `write` (the output of the block's attention and MLP write matrices, before the residual add; what a weight edit of those matrices reproduces exactly; `projective_ablation` and `coordinate_swap` only)")] = None,
    ) -> Any:
        """Import an intervention profile (`JLensProfileDetail`, id `jp_…`, with its `scope`); the same document again
        answers the profile already there. Its lens must be imported. Changes nothing served. Refusals:
        `JLENS_WRITE_SCOPE_UNSUPPORTED`, `JLENS_NOT_FOUND`, `JLENS_SHA256_MISMATCH`, `JLENS_PRIMITIVE_UNSUPPORTED`,
        `JLENS_DIRECTION_BASIS_UNSUPPORTED`, `JLENS_DIRECTION_MISMATCH`, `JLENS_SWAP_DIRECTIONS_TOO_SIMILAR`, `422`
        validation. Not gated."""
        try:
            return await miserver.post("/api/jlens/profiles/import", json_body=document, scope=scope)
        except BackendError as exc:
            return _refused(exc)

    @mcp.tool()
    @gated(gate, MISERVER.name)
    async def miserver_list_jlens_hub_documents(
        repo_id: Annotated[str, Field(description="The Hub repository holding the lens", min_length=1, max_length=200)],
        path_in_repo: Annotated[str, Field(description="The lens's directory in it, e.g. <model>/jlens/<dataset>", min_length=1, max_length=500)],
        revision: Annotated[Optional[str], Field(description="Branch, tag or commit; default main (resolved to a commit first)", max_length=200)] = None,
    ) -> Any:
        """The profiles and watchlists miWorkbench published beside a lens (`JLensHubDocumentIndex`: `revision` (the
        commit read), `lens_sha256`, `lens_held`, `documents` [{file, kind, id, sha256, lens_sha256}]). Refusal:
        `422 JLENS_HUB_INDEX_INVALID`. A read."""
        try:
            return await miserver.get("/api/jlens/hub-documents", repo_id=repo_id, path_in_repo=path_in_repo,
                                      revision=revision)
        except BackendError as exc:
            return _refused(exc)

    @mcp.tool()
    @gated(gate, MISERVER.name)
    async def miserver_import_jlens_hub_document(
        repo_id: Annotated[str, Field(description="The Hub repository holding the lens", min_length=1, max_length=200)],
        path_in_repo: Annotated[str, Field(description="The lens's directory in it", min_length=1, max_length=500)],
        file: Annotated[str, Field(description="A listed file: profiles/<name>.json or watchlists/<name>.json", min_length=1, max_length=200)],
        revision: Annotated[Optional[str], Field(description="Branch, tag or commit; pass the `revision` the listing answered to import exactly what it listed", max_length=200)] = None,
        on_conflict: Annotated[Optional[Literal["rename", "fail"]], Field(description="A watchlist whose name is taken: `rename` (default) or `fail`")] = None,
    ) -> Any:
        """Import one profile or watchlist published beside a lens (`JLensHubDocumentImported`: `kind`, `profile_id`
        or `watchlist_id`). Stays inactive: nothing is activated or armed. Refusals: `422 JLENS_HUB_INDEX_INVALID`
        (not listed), `422 JLENS_SHA256_MISMATCH` (not the listed bytes), `409 JLENS_HUB_LENS_NOT_HELD` (import the
        lens first with miserver_import_jlens_lens), then the profile or watchlist import's own. Not gated."""
        body: dict[str, Any] = {"repo_id": repo_id, "path_in_repo": path_in_repo, "file": file}
        if revision:
            body["revision"] = revision
        if on_conflict:
            body["on_conflict"] = on_conflict
        try:
            return await miserver.post("/api/jlens/hub-documents/import", json_body=body)
        except BackendError as exc:
            return _refused(exc)

    @mcp.tool()
    @gated(gate, MISERVER.name)
    async def miserver_list_jlens_profiles() -> Any:
        """Every intervention profile (`JLensProfileSummary`: `id`, `name`, `lens_id`, `primitive`, `layers` (0-based),
        `lens_gate`, `direction_check`, `active`, `deactivated_reason`, `requests_served`, …). A read."""
        try:
            return await miserver.get("/api/jlens/profiles")
        except BackendError as exc:
            return _refused(exc)

    @mcp.tool()
    @gated(gate, MISERVER.name)
    async def miserver_get_jlens_profile(profile_id: ProfileId) -> Any:
        """One profile (`JLensProfileDetail`: the summary plus `strength`, `tokens`, `evidence`, `budget`, `claims`,
        activation facts, `identity_check`; v1.52 `counters` `{requests_steered, positions_changed}` since activation, null
        when inactive; never a vector), passed through whole. `404 JLENS_PROFILE_NOT_FOUND`. A read."""
        try:
            return await miserver.get(f"/api/jlens/profiles/{profile_id}")
        except BackendError as exc:
            return _refused(exc)

    @mcp.tool()
    @gated(gate, MISERVER.name)
    async def miserver_rename_jlens_profile(
        profile_id: ProfileId,
        name: Annotated[str, Field(description="The new name, 1 to 128 characters (trimmed by miServer)", min_length=1, max_length=128)],
    ) -> Any:
        """Rename an intervention profile (`JLensProfileDetail`), active or not: a name changes nothing served (demo gap
        G1, 2026-12-19; an export names nothing, so an import carries the generated `pr_…` name). Refusals: `404
        JLENS_PROFILE_NOT_FOUND`, `422` for a blank or over-long name. Not gated."""
        try:
            return await miserver.patch(f"/api/jlens/profiles/{profile_id}", json_body={"name": name})
        except BackendError as exc:
            return _refused(exc)

    @mcp.tool()
    @gated(gate, MISERVER.name)
    async def miserver_set_jlens_profile_scope(
        profile_id: ProfileId,
        scope: Annotated[ProfileScope, Field(description="`block_output` (the block's output) or `write` (the output of the block's attention and MLP write matrices, before the residual add, which a weight edit of those matrices reproduces exactly)")],
    ) -> Any:
        """Set where an INACTIVE profile acts (`JLensProfileDetail`). `write` serves `projective_ablation` and
        `coordinate_swap` only. Refusals: `409 JLENS_PROFILE_ACTIVE` (deactivate first with
        miserver_deactivate_jlens_profile), `422 JLENS_WRITE_SCOPE_UNSUPPORTED` (`details.reason`), `404
        JLENS_PROFILE_NOT_FOUND`. Not gated."""
        try:
            return await miserver.post(f"/api/jlens/profiles/{profile_id}/scope", json_body={"scope": scope})
        except BackendError as exc:
            return _refused(exc)

    @mcp.tool()
    @gated(gate, MISERVER.name)
    async def miserver_activate_jlens_profile(
        profile_id: ProfileId,
        acknowledge_layer_budget: Annotated[Optional[bool], Field(description="Activate although the profile's layer count exceeds the budget max(1, n_layers // 4); echoed and stored")] = None,
        reason: Annotated[Optional[str], Field(description="Why, kept with the activation", max_length=500)] = None,
    ) -> Any:
        """Activate a profile on the served model: it changes what the model writes on its layers for every request
        until deactivated. Waits for the operator in miServer's Approvals page as `jlens_intervention_activate`
        (pending answer plus `"decide_in": "miserver"`; poll `miserver_get_approval_status`); the checks run first,
        so a refused activation answers the refusal. Refusals: `MODEL_NOT_RESIDENT` (answered `{"refused":
        "model_not_resident", "next": "miserver_load_model"}`), `JLENS_ENGINE_UNSUPPORTED`, `JLENS_NOT_MOUNTED`
        (`next: miserver_mount_jlens_lens`), `JLENS_IDENTITY_MISMATCH`, `JLENS_LENS_STALE`, `JLENS_UNGATED`,
        `JLENS_NO_GO`, `JLENS_LAYER_CONTENTION` (naming the holder), `JLENS_LAYER_BUDGET`, `JLENS_DIRECTION_MISMATCH`,
        `507 INSUFFICIENT_MEMORY`."""
        refused = await queue.refusal(RELAYED_ACTIONS["miserver_activate_jlens_profile"])
        if refused is not None:
            return refused
        body: dict[str, Any] = {}
        if acknowledge_layer_budget is not None:
            body["acknowledge_layer_budget"] = acknowledge_layer_budget
        if reason is not None:
            body["reason"] = reason
        try:
            response = await miserver.post(f"/api/jlens/profiles/{profile_id}/activate", json_body=body, full=True)
        except BackendError as exc:
            return _refused(exc)
        return relayed(response) or response.body

    @mcp.tool()
    @gated(gate, MISERVER.name)
    async def miserver_deactivate_jlens_profile(profile_id: ProfileId) -> Any:
        """Deactivate a profile (`JLensProfileDeactivation`): its hooks stop at once and its claims are released.
        `404 JLENS_PROFILE_NOT_FOUND`. Never gated."""
        try:
            return await miserver.post(f"/api/jlens/profiles/{profile_id}/deactivate")
        except BackendError as exc:
            return _refused(exc)

    @mcp.tool()
    @gated(gate, MISERVER.name)
    async def miserver_delete_jlens_profile(
        profile_id: ProfileId,
        acknowledge_permanent: Annotated[bool, Field(description="Remove the imported document (an active profile is deactivated first). Irreversible: getting it back is a new import")] = False,
    ) -> Any:
        """Delete a profile (`{deleted, deactivated}`). Refuses unless `acknowledge_permanent=true` (`{"refused":
        "delete_not_acknowledged"}`, nothing sent). `404 JLENS_PROFILE_NOT_FOUND`. Not gated by the approval queue."""
        if not acknowledge_permanent:
            return {"refused": "delete_not_acknowledged", "profile_id": profile_id,
                    "reason": "Deleting a profile removes its imported document and deactivates it if active; getting "
                              "it back is a new import. Pass acknowledge_permanent=true.",
                    "argument": "acknowledge_permanent"}
        try:
            return await miserver.delete(f"/api/jlens/profiles/{profile_id}")
        except BackendError as exc:
            return _refused(exc)
