"""Cluster-profile tools (category: profiles) — Feature 014, IDL-30.

Read/save/export access to durable cluster profiles and the portable
`mistudio.cluster-definition/v1` interchange format. The agent's loop:
discover a promising cluster (groups tools) → tune it (compute_cluster_allocation
+ steer_combined) → save_cluster_profile with narrative → export_cluster_definition
to move it toward miServer / other consumers.
"""

from typing import Annotated, Any, Literal, Optional

from mcp.server.mcpserver import MCPServer
from pydantic import Field

from src.core import approval_payload

from .. import family
from ..tool_classes import action_specs
from ..client import MiWorkbenchClient
from ..config import MCPSettings


def register(mcp: MCPServer, client: MiWorkbenchClient, settings: MCPSettings) -> None:
    @mcp.tool()
    async def list_cluster_profiles(
        sae_id: Annotated[Optional[str], Field(description="miWorkbench SAE id (sae_xxxxxxxx). NOTE: a circuit-definition's mistudio_sae_id is miServer's DIFFERENT id form; no tool translates")] = None, search: Annotated[Optional[str], Field(description="Free-text filter over labels and descriptions")] = None
    ) -> Any:
        """List saved cluster profiles (newest first), optionally filtered by SAE
        or a name/display-token substring. Profiles are durable snapshots —
        they survive grouping-index recomputes."""
        params: dict[str, Any] = {}
        if sae_id:
            params["sae_id"] = sae_id
        if search:
            params["search"] = search
        return await client.get("/cluster-profiles", **params)

    @mcp.tool()
    async def get_cluster_profile(profile_id: Annotated[str, Field(description="Cluster-profile id from list_cluster_profiles")]) -> Any:
        """Get one cluster profile: members with tuned strengths, budget
        snapshot (013 allocation), narrative, provenance."""
        return await client.get(f"/cluster-profiles/{profile_id}")

    @mcp.tool()
    async def save_cluster_profile(
        name: Annotated[str, Field(description="Human-readable name")],
        members: Annotated[list[dict[str, Any]], Field(description="[{feature_idx, strength, sign?, similarity?, ...}] — strength is what STEERS. Keep the total modest: ~0.15 x the feature's real max_activation each, total ~3")],
        sae_id: Annotated[Optional[str], Field(description="miWorkbench SAE id (sae_xxxxxxxx). NOTE: a circuit-definition's mistudio_sae_id is miServer's DIFFERENT id form; no tool translates")] = None,
        narrative: Annotated[Optional[str], Field(description="Free-text account of what this is claimed to do")] = None,
        display_token: Annotated[Optional[str], Field(description="Token shown as the cluster's headline")] = None,
        source_group_id: Annotated[Optional[str], Field(description="Feature group this profile was derived from")] = None,
        budget: Annotated[Optional[dict[str, Any]], Field(description="{intensity, intensity_range:[lo,hi]} — the dial envelope")] = None,
    ) -> Any:
        """Save a cluster profile (durable, decoupled from recomputable groups).

        members: [{feature_idx, strength, sign?, similarity?, activation_frequency?,
        label?, pinned?}] — max 20, strengths are the TUNED values you validated.
        budget: optional 013 allocation snapshot {B, B_dir, G, formula_id, constants,
        intensity}. Include your steering evidence in narrative (markdown OK)."""
        return await client.post(
            "/cluster-profiles",
            json_body={
                "name": name,
                "members": members,
                "sae_id": sae_id,
                "narrative": narrative,
                "display_token": display_token,
                "source_group_id": source_group_id,
                "budget": budget,
            },
        )

    @mcp.tool()
    async def export_cluster_definition(
        profile_id: Annotated[str, Field(description="Cluster-profile id from list_cluster_profiles")],
        version: Annotated[Optional[Literal["1", "2"]], Field(description=(
            "Document version (057): 1, or 2 with its steering block. Default: 2 when the setting "
            "steering_v2_export_enabled is on, else 1. A profile with scope generated cannot be written as 1"))] = None,
    ) -> Any:
        """Export a profile as a portable cluster-definition document (v1 or v2) —
        the consumer-neutral artifact (never contains secrets or local paths). Refuses
        steering_strength_out_of_range when a member's |strength| x intensity_range[1] exceeds 300."""
        return await client.get(f"/cluster-profiles/{profile_id}/export", version=version)

    # ── ENH-014 PW3b (FR-3b.6; sweep rows A 36 to A 41): edit, delete and import a stored profile ────────────────

    profile_specs = action_specs("manage_cluster_profile")  # its rows in `tool_classes.ACTION_CLASSES` (item A)

    @mcp.tool()
    async def manage_cluster_profile(
        action: Annotated[Literal["update", "delete", "import"], Field(description=(
            "update (any of name, narrative, members, budget, sae_id), delete (waits for the operator's approval), "
            "or import a mistudio.cluster-definition/v1 document (or bundle)"))],
        profile_id: Annotated[Optional[str], Field(description="update, delete: the profile id from list_cluster_profiles")] = None,
        name: Annotated[Optional[str], Field(description="update: the new name")] = None,
        narrative: Annotated[Optional[str], Field(description="update: the new narrative (markdown)")] = None,
        members: Annotated[Optional[list[dict]], Field(description=(
            "update: the WHOLE member list, each {feature_idx, strength, label?}; it replaces the stored one"))] = None,
        budget: Annotated[Optional[dict], Field(description="update: the 013 allocation snapshot {B, B_dir, G, formula_id, constants, intensity}")] = None,
        sae_id: Annotated[Optional[str], Field(description=(
            "update: re-bind the stored profile to this SAE (it must exist, and every member index must fit it)"))] = None,
        unbind_sae: Annotated[Optional[bool], Field(description=(
            "update: true to unbind the profile from its SAE (it is then bound only when loaded)"))] = None,
        steering_scope: Annotated[Optional[Literal["all", "generated"]], Field(description=(
            "update: the positions the profile steers (057): all, or generated (only the tokens after the prompt). "
            "A generated profile exports as version 2 only"))] = None,
        definition: Annotated[Optional[dict], Field(description="import: the cluster definition (version 1 or 2) or bundle document, unchanged")] = None,
        bind_sae_id: Annotated[Optional[str], Field(description=(
            "import: bind to this local SAE; omit to let the compatibility check bind, warn or import unbound"))] = None,
        approval_request_id: Annotated[Optional[str], Field(description=(
            "delete: the id the first call answered, once the operator approved it"))] = None,
    ) -> Any:
        """Edit, delete or import a miWorkbench cluster profile (ProfilesMenu's edit, delete and import).

        `update` sends ONLY the fields given (at least one). `delete` removes the authored profile — its tuned
        strengths exist nowhere else unless it was exported — so the first call answers a pending approval and
        nothing is deleted; re-call with `approval_request_id` once the operator approves (D14 class 2). `import`
        answers per definition: bound, warn-bound, unbound or blocked (feature count mismatch)."""
        refusal = family.check("manage_cluster_profile", action, {
            "profile_id": profile_id, "name": name, "narrative": narrative, "members": members, "budget": budget,
            "sae_id": sae_id, "unbind_sae": unbind_sae, "steering_scope": steering_scope,
            "definition": definition, "bind_sae_id": bind_sae_id,
            "approval_request_id": approval_request_id}, profile_specs)
        if refusal is not None:
            return refusal
        if action == "update":
            body: dict = {k: v for k, v in (("name", name), ("narrative", narrative), ("members", members),
                                            ("budget", budget), ("sae_id", sae_id),
                                            ("steering_scope", steering_scope)) if v is not None}
            if unbind_sae:
                if sae_id is not None:
                    return {"refused": "argument_conflict", "action": action, "argument": "unbind_sae",
                            "message": "pass sae_id to re-bind or unbind_sae=true to unbind, not both. Nothing was sent."}
                body["sae_id"] = None
            if not body:
                return {"refused": "nothing_to_change", "action": action, "argument": "name",
                        "message": "update needs at least one of name, narrative, members, budget, sae_id, "
                                   "steering_scope or unbind_sae. Nothing was sent."}
            return await client.patch(f"/cluster-profiles/{profile_id}", json_body=body)
        if action == "delete":
            headers = None
            if approval_request_id is not None:
                headers = {approval_payload.APPROVAL_REQUEST_HEADER: approval_request_id}
            return family.relay_route_pending(await client.delete(f"/cluster-profiles/{profile_id}", headers=headers))
        return await client.post("/cluster-profiles/import",
                                 json_body={"payload": definition, "bind_sae_id": bind_sae_id})
