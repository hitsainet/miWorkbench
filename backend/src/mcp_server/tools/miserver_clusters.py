"""
miServer cluster tools (category: miserver_clusters) — Feature 9, Unified MCP.

The cross-product loop this enables (SERVER_INSTRUCTIONS reference):
miWorkbench export_cluster_definition → miserver_import_cluster(activate=True) →
miserver_set_intensity / miserver_sensing_enable.
"""

from typing import Annotated, Any, Optional

from mcp.server.mcpserver import MCPServer
from pydantic import Field

from ..context import ExternalContext
from ..health_gate import HealthGate, gated
from ..miserver_client import MiServerClient
from ..products import MISERVER


def register(
    mcp: MCPServer, miserver: MiServerClient, gate: HealthGate, ctx: ExternalContext
) -> None:
    @mcp.tool()
    @gated(gate, MISERVER.name)
    async def miserver_list_clusters() -> Any:
        """List clusters imported into miServer: bound state, warnings, current
        lambda intensity, active flag."""
        return await miserver.get("/api/clusters")

    @mcp.tool()
    async def miserver_import_cluster(
        definition: Annotated[Optional[dict], Field(description="A portable definition document. `kind` carries NO /v1 suffix")] = None,
        repo_id: Annotated[Optional[str], Field(description="HuggingFace repo id to import from")] = None,
        filename: Annotated[Optional[str], Field(description="File within the repo")] = None,
        revision: Annotated[Optional[str], Field(description="Git revision/branch/tag; defaults to the repo default branch")] = None,
        activate: Annotated[bool, Field(description="Activate immediately after import")] = False,
        on_conflict: Annotated[Optional[str], Field(description="'rename' (default — keep both) | 'fail' (refuse if the name exists)")] = None,
    ) -> Any:
        """Import a mistudio.cluster-definition/v1 into miServer.

        Provide EXACTLY ONE source: `definition` (the inline document — e.g.
        the result of miWorkbench's export_cluster_definition) OR
        `repo_id`+`filename` (a public Hugging Face cluster pack).
        Incompatible definitions import as UNBOUND and refuse only at
        activation. Caps: 1 MB, 20 members/definition. on_conflict:
        'rename' (default — dedupes the name) or 'fail'."""
        # Presence checks, not truthiness: an empty-dict definition should
        # reach miServer's validator for a real contract error (009 R1).
        if (definition is not None) == (repo_id is not None):
            return {"error": "provide exactly one source: `definition` OR "
                             "`repo_id`+`filename`"}
        if repo_id is not None and not filename:
            return {"error": "`filename` is required with `repo_id`"}
        if on_conflict not in (None, "rename", "fail"):
            return {"error": "`on_conflict` must be 'rename' or 'fail'"}
        ok, reason = await gate.check(MISERVER.name)
        if not ok:
            return {"unavailable": MISERVER.name, "reason": reason}
        if definition is not None:
            return await miserver.post("/api/clusters/import",
                                    json_body=definition,
                                    activate=str(bool(activate)).lower(),
                                    on_conflict=on_conflict)
        body: dict[str, Any] = {"repo_id": repo_id, "filename": filename,
                                "activate": bool(activate)}
        if revision:
            body["revision"] = revision
        if on_conflict:
            # Supported by miServer's hub route since the 009 R2 contract
            # amendment — silently dropping it ignored agents' dedupe guard.
            body["on_conflict"] = on_conflict
        return await miserver.post("/api/clusters/hub/import", json_body=body)

    @mcp.tool()
    @gated(gate, MISERVER.name)
    async def miserver_hub_search(q: Annotated[Optional[str], Field(description="Free-text hub search query")] = None,
                               base_model: Annotated[Optional[str], Field(description="Filter hub results to artifacts trained on this base model")] = None,
                               limit: Annotated[int, Field(description="Max rows to return")] = 20) -> Any:
        """Search public Hugging Face cluster packs (repos tagged
        mistudio-cluster-definition), optionally narrowed to a base model."""
        return await miserver.get("/api/clusters/hub/search",
                               q=q, base_model=base_model, limit=limit)

    @mcp.tool()
    @gated(gate, MISERVER.name)
    async def miserver_cluster_hub_definitions(
        repo_id: Annotated[str, Field(description="Hugging Face repo id (owner/name) from miserver_hub_search")],
        revision: Annotated[Optional[str], Field(description="Hub revision; defaults to main")] = None,
    ) -> Any:
        """The cluster definitions a Hub repo publishes (2026-10-19) — the `filename` values
        miserver_import_cluster(repo_id=…, filename=…) needs, which before this an agent had to
        guess."""
        return await miserver.get(f"/api/clusters/hub/{repo_id}/definitions", revision=revision)

    @mcp.tool()
    @gated(gate, MISERVER.name)
    async def miserver_activate_cluster(cluster_id: Annotated[str, Field(description="miServer cluster id from miserver_list_clusters")]) -> Any:
        """Activate an imported cluster (applies all members at
        sign x strength x lambda; hard compatibility gate server-side).

        The gate includes the SAE weights. A TOOL ERROR `VALIDATION_ERROR`
        naming both hashes (`declared_weights_sha256`, `attached_weights_sha256`,
        `attached_sae_id` in `details`) means the SAE it would steer has weights
        other than the definition records, and nothing compared them: the
        cluster was imported unbound, or the SAE its bind compared has since
        been replaced (another SAE, or the same id with another weights file),
        or it was bound by an edit of its `sae_id`. It is judged against the
        DEFINITION's hash (miServer decision LATE-BIND-SWAP-READING); an unknown
        hash is not compared. A replaced or edited bind's details also carry
        `import_sae_id` and `import_weights_sha256`; `import_sae_id` is `null`
        when the row was bound by an edit and never by an import that compared.
        A retry will not help: attach the SAE the cluster was built on."""
        return await miserver.post(f"/api/clusters/{cluster_id}/activate")

    @mcp.tool()
    @gated(gate, MISERVER.name)
    async def miserver_deactivate_cluster(cluster_id: Annotated[str, Field(description="miServer cluster id from miserver_list_clusters")]) -> Any:
        """Deactivate a cluster (clears its live steering)."""
        return await miserver.post(f"/api/clusters/{cluster_id}/deactivate")

    @mcp.tool()
    async def miserver_delete_cluster(
        cluster_id: Annotated[str, Field(description="miServer cluster id from miserver_list_clusters")],
        acknowledge_permanent: Annotated[bool, Field(description="Deleting removes the cluster and its sensing events. Required, and irreversible")] = False,
    ) -> Any:
        """Delete an imported cluster and its sensing events permanently (miServer contract v1.34, train W-6;
        operator decision UI-MCP-PARITY). An ACTIVE cluster is deactivated first: live steering cleared, sensing
        disarmed (`was_active` in the answer). Export it first (miserver_export_cluster) if you may need it back.
        Refused here unless `acknowledge_permanent=true`; nothing is sent. A manual profile is refused by miServer
        here (`VALIDATION_ERROR`): use miserver_delete_profile."""
        if not acknowledge_permanent:
            return {"refused": "delete_not_acknowledged", "cluster_id": cluster_id,
                    "message": "Deleting a cluster removes it and its sensing events, and clears its live steering if "
                               "it is active. Re-call with acknowledge_permanent=true if that is intended. Nothing "
                               "was sent."}
        ok, reason = await gate.check(MISERVER.name)
        if not ok:
            return {"unavailable": MISERVER.name, "reason": reason}
        return await miserver.delete(f"/api/clusters/{cluster_id}")

    @mcp.tool()
    @gated(gate, MISERVER.name)
    async def miserver_export_cluster(cluster_id: Annotated[str, Field(description="miServer cluster id from miserver_list_clusters")]) -> Any:
        """Re-export a cluster's lossless original v1 document (byte-honest —
        survives unknown additive fields)."""
        return await miserver.raw_get(f"/api/clusters/{cluster_id}/export")
