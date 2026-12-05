"""Deleting a spot-check and an unused behaviour (category `probe_monitors`; ENH-014 PW3a FR-3a.13, FR-3a.14, D7).

`delete_probe_spot_check` removes recorded users' text, which exists nowhere else (D14 class 2): the ROUTE waits for
the operator. `delete_behaviour` removes a catalogue key no record uses (class 3: `acknowledge_permanent=true`); the
route still answers 409 while any record uses the key. Pinning a spot-check (keeping users' text longer) is the
operator's alone (D7, Q-E4 (a)): its route refuses every agent, and there is no tool for it.
"""
from __future__ import annotations

from typing import Annotated, Any, Optional

from mcp.server.mcpserver import MCPServer
from pydantic import Field

from .. import families
from ..client import BackendError, MiWorkbenchClient
from ..config import MCPSettings


def register(mcp: MCPServer, client: MiWorkbenchClient, settings: MCPSettings) -> None:
    @mcp.tool()
    async def delete_probe_spot_check(
        check_id: Annotated[str, Field(description="The spot-check (list_probe_spot_checks)")],
        approval_request_id: Annotated[Optional[str], Field(description=families.APPROVAL_ID_DESCRIPTION)] = None,
    ) -> Any:
        """Delete a spot-check and the users' text it recorded. Waits for the operator's approval (first call:
        `pending_approval`; re-call with the same arguments and the id). A running check answers 409 `running`."""
        try:
            answer = await client.delete(f"/probe-monitors/spot-checks/{check_id}",
                                         headers=families.headers(approval_request_id))
        except BackendError as exc:
            return families.refused_recall("delete_probe_spot_check", approval_request_id, exc)
        return families.relayed("delete_probe_spot_check", answer)

    @mcp.tool()
    async def delete_behaviour(
        key: Annotated[str, Field(description="The behaviour's key (list_behaviours)")],
        acknowledge_permanent: Annotated[bool, Field(description="Must be true: the key and its versions are deleted")] = False,
    ) -> Any:
        """Delete a behaviour from the catalogue. Only a key no probe, judge prompt, family or view uses can go: the
        route answers 409 otherwise and nothing changes. Needs `acknowledge_permanent=true`; there is no undo."""
        if acknowledge_permanent is not True:
            return {"refused": "not_acknowledged", "tool": "delete_behaviour", "argument": "acknowledge_permanent",
                    "message": f"Deleting behaviour {key!r} cannot be undone. Confirm it is the right key, then pass "
                               "acknowledge_permanent=true. " + families.NOTHING_SENT}
        return await client.delete(f"/probe-monitors/behaviours/{key}")
