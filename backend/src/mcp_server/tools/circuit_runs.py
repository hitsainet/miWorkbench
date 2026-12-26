"""Deleting a circuit capture or discovery run (category `circuits`; ENH-014 PW3a FR-3a.11; sweep rows A 5, 10).

A run's activations, candidates and attribution scores are GPU-produced evidence that exists nowhere else, so both
kinds are D14 class 2: the ROUTE waits for the operator (Q-C1 (a)). The first call answers `pending_approval` and
nothing is deleted; the re-call with the same arguments and `approval_request_id` deletes it once.
"""
from __future__ import annotations

from typing import Annotated, Any, Literal, Optional

from mcp.server.mcpserver import MCPServer
from pydantic import Field

from .. import families
from ..client import BackendError, MiWorkbenchClient
from ..config import MCPSettings


def register(mcp: MCPServer, client: MiWorkbenchClient, settings: MCPSettings) -> None:
    @mcp.tool()
    async def delete_circuit_run(
        kind: Annotated[Literal["capture", "discovery"], Field(description="Which run: a capture or a discovery")],
        run_id: Annotated[str, Field(description="The run's id (list_circuit_captures; get_discovery_results)")],
        approval_request_id: Annotated[Optional[str], Field(description=families.APPROVAL_ID_DESCRIPTION)] = None,
    ) -> Any:
        """Delete a circuit capture run or a discovery run and everything it recorded. Waits for the operator's
        approval: the first call answers `pending_approval`; re-call with the same arguments and the id."""
        refused = families.check("delete_circuit_run", kind, {"run_id": run_id,
                                                             "approval_request_id": approval_request_id})
        if refused:
            return refused
        h = families.headers(approval_request_id)
        try:
            if kind == "capture":
                answer = await client.delete(f"/circuit-capture/{run_id}", headers=h)
            else:
                answer = await client.delete(f"/circuit-discovery/{run_id}", headers=h)
        except BackendError as exc:
            return families.refused_recall("delete_circuit_run", approval_request_id, exc)
        return families.relayed("delete_circuit_run", answer)
