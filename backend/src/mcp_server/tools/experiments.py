"""Saved-experiment tools (category: experiments) — persist steering evidence.

`delete_experiment` joined from the retired `admin` category (ENH-014 D11, train W-7), behind an operator approval on
every call (D14 rule 2, `mcp_server/unrecoverable.py`)."""

from typing import Annotated, Any, Dict, Optional

from mcp.server.mcpserver import MCPServer
from pydantic import Field

from ..client import BackendError, MiWorkbenchClient
from ..config import MCPSettings
from ..unrecoverable import APPROVAL_ID_DESCRIPTION, consume_refusal, delete_payload, pending_answer


def register(mcp: MCPServer, client: MiWorkbenchClient, settings: MCPSettings) -> None:

    async def _wait_for_operator(tool_name: str, payload: Dict[str, Any], approval_request_id: Optional[str],
                                 what: str) -> Optional[Dict[str, Any]]:
        """ENH-014 D14 rule 2 (`mcp_server/unrecoverable.py`): `None` once the approval is consumed, else the answer.
        Always on: no setting is read."""
        if approval_request_id is None:
            created = await client.post("/mcp/approvals", json_body={"tool_name": tool_name, "payload": payload})
            return pending_answer(tool_name, created["id"], what)
        try:
            await client.post(f"/mcp/approvals/{approval_request_id}/consume",
                              json_body={"tool_name": tool_name, "payload": payload})
        except BackendError as exc:
            return consume_refusal(tool_name, approval_request_id, exc)
        return None
    @mcp.tool()
    async def save_experiment(
        name: Annotated[str, Field(description="Human-readable name")],
        comparison_id: Annotated[str, Field(description="Comparison id lifted out of a get_steering_result payload")],
        result: Annotated[dict[str, Any], Field(description="The full payload returned by get_steering_result")],
        description: Annotated[Optional[str], Field(description="Longer free-text description")] = None,
        tags: Annotated[Optional[list[str]], Field(description="Free-form tags for filtering")] = None,
    ) -> Any:
        """Save a steering result as a persistent experiment record.

        comparison_id: unique id of the run being saved (e.g. the sweep_id or
        comparison_id from the steering result) — duplicates are rejected (409).
        result: the full steering result payload plus your findings/conclusion.
        Reference the returned experiment id in feature notes as evidence:
        '[MCP <date>] evidence: experiment <id> — <summary>'."""
        return await client.post(
            "/steering/experiments",
            json_body={
                "name": name,
                "comparison_id": comparison_id,
                "result": result,
                "description": description,
                "tags": tags,
            },
        )

    @mcp.tool()
    async def list_experiments(limit: Annotated[int, Field(description="Max rows to return")] = 50, offset: Annotated[int, Field(description="Rows to skip, for paging")] = 0) -> Any:
        """List saved steering experiments (paginated, limit ≤ 100)."""
        return await client.get("/steering/experiments", limit=min(limit, 100), skip=offset)

    @mcp.tool()
    async def get_experiment(experiment_id: Annotated[str, Field(description="Saved experiment id from list_experiments")]) -> Any:
        """Get one saved experiment with its full stored data."""
        return await client.get(f"/steering/experiments/{experiment_id}")

    @mcp.tool()
    async def delete_experiment(
        experiment_id: Annotated[str, Field(description="Saved experiment id from list_experiments")],
        approval_request_id: Annotated[Optional[str], Field(description=APPROVAL_ID_DESCRIPTION)] = None,
    ) -> Any:
        """DESTRUCTIVE: permanently delete a saved steering experiment (its stored result and findings).
        Irreversible: re-running the steering samples again and does not give the record back.

        ALWAYS waits for the operator (an unrecoverable delete): the first call files an approval in
        miWorkbench and returns `{approval_request_id, status: "pending_approval"}` — nothing is deleted. Poll
        `get_approval_status`; once it is approved, re-call with the SAME arguments plus `approval_request_id`: the
        approval is spent once, for exactly this id, and the delete is sent. Denied, expired or spent approvals need
        a new first call."""
        held = await _wait_for_operator("delete_experiment",
                                    delete_payload("/steering/experiments/{experiment_id}",
                                                   {"experiment_id": experiment_id}),
                                    approval_request_id, what=f"saved experiment {experiment_id}")
        if held is not None:
            return held
        return await client.delete(f"/steering/experiments/{experiment_id}")
