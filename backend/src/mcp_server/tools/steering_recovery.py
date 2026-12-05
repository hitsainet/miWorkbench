"""Steering recovery (category `steering`; ENH-014 PW3a FR-3a.15; sweep rows B 108, 116; D7).

`free_gpu` unloads the steering worker's cached models and SAEs; `reset` closes the steering circuit breaker. Both
change what is running now (D14 class 3, a live change): `acknowledge_live_change=true`, checked before anything is sent.
"""
from __future__ import annotations

from typing import Annotated, Any, Literal, Optional

from mcp.server.mcpserver import MCPServer
from pydantic import Field

from .. import families
from ..client import MiWorkbenchClient
from ..config import MCPSettings


def register(mcp: MCPServer, client: MiWorkbenchClient, settings: MCPSettings) -> None:
    @mcp.tool()
    async def manage_steering_recovery(
        action: Annotated[Literal["free_gpu", "reset"], Field(
            description="free_gpu (unload the steering worker's cached models and SAEs), reset (close the steering "
                        "circuit breaker after repeated failures)")],
        acknowledge_live_change: Annotated[Optional[bool], Field(description="Must be true: a live change to the steering worker")] = None,
    ) -> Any:
        """Recover steering: free the GPU memory the steering worker holds, or reset its circuit breaker so requests
        are accepted again. A running steering task may fail when its model is unloaded; the next one reloads it."""
        refused = families.check("manage_steering_recovery", action, {"acknowledge_live_change": acknowledge_live_change})
        if refused:
            return refused
        if action == "free_gpu":
            return await client.post("/steering/cleanup")
        return await client.post("/steering/reset")
