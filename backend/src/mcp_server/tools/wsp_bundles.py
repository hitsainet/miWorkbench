"""Building a WSP bundle (category `wsp`; ENH-014 PW3a FR-3a.18, sweep row B 140; D16b, after the board check of
2026-11-30).

A bundle is the CPU-built package of a probe's held-out captures that a miForge experiment edits against. Building one
spends no held-out use (D14 class 4); the route's own refusals reach the agent with their codes: `capture_not_ready`
(capture the held-out sets first, `capture_wsp_heldout`), `heldout_reused` (a set miForge already scored) and
`bundle_kind_unsupported` (a probe over SAE features).
"""
from __future__ import annotations

from typing import Annotated, Any, Optional

from mcp.server.mcpserver import MCPServer
from pydantic import Field

from ..client import MiWorkbenchClient
from ..config import MCPSettings


def register(mcp: MCPServer, client: MiWorkbenchClient, settings: MCPSettings) -> None:
    @mcp.tool()
    async def build_wsp_bundle(
        probe_id: Annotated[str, Field(min_length=1, max_length=64, description="The probe (pm_…) whose held-out captures go in")],
        heldout_view_ids: Annotated[Optional[list[str]], Field(min_length=1, max_length=64, description="Exactly these held-out views (each by its newest ready capture); omitted = every held-out set with a ready capture. The calibration capture always goes in")] = None,
        supplement_view_ids: Annotated[Optional[list[str]], Field(min_length=1, max_length=16, description="Views of role `supplement` added as validation-only practice supplements, in this order")] = None,
    ) -> Any:
        """Build a WSP bundle for a probe on the CPU (queue `wsp`), the input of a miForge experiment. Answers
        `{bundle_id, task_id, task_queue_id, status: "building"}`; poll `get_task_status` with the task id. Refused
        before anything is queued with `capture_not_ready`, `heldout_reused` or `bundle_kind_unsupported`."""
        body: dict[str, Any] = {"probe_id": probe_id}
        if heldout_view_ids is not None:
            body["heldout_view_ids"] = heldout_view_ids
        if supplement_view_ids is not None:
            body["supplement_view_ids"] = supplement_view_ids
        return await client.post("/wsp/bundles", json_body=body)
