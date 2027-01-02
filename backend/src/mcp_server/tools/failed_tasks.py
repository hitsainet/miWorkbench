"""The failure queue and the analysis GPU (category `jobs`; ENH-014 PW3a FR-3a.16, FR-3a.17; sweep rows A 3, B 120,
122 to 124; decision Q-E5 (a)).

`manage_failed_tasks` dismisses failed operations from the System Monitor's list (and `undismiss` lists one again,
B 121), deletes a queue row (its error text
is lost: `acknowledge_permanent=true`) or retries one (it restarts the work: the ROUTE waits for the operator).
`release_analysis_gpu` frees the GPU memory the feature analysis holds (logit lens, ablation); it is reloaded on the
next analysis call, as when the UI closes the feature view.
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
    async def manage_failed_tasks(
        action: Annotated[Literal["dismiss", "undismiss", "dismiss_all", "delete", "retry"], Field(
            description="dismiss one failed operation, undismiss one (list it again), dismiss_all, delete a "
                        "task-queue row, retry a task (waits for approval)")],
        task_type: Annotated[Optional[str], Field(description="dismiss, undismiss: the failed operation's type")] = None,
        source_id: Annotated[Optional[str], Field(description="dismiss, undismiss: its source id")] = None,
        task_queue_id: Annotated[Optional[str], Field(description="delete, retry: the task-queue row")] = None,
        param_overrides: Annotated[Optional[dict[str, Any]], Field(description="retry: parameters to change")] = None,
        acknowledge_permanent: Annotated[Optional[bool], Field(description="delete: must be true")] = None,
        approval_request_id: Annotated[Optional[str], Field(description=families.APPROVAL_ID_DESCRIPTION)] = None,
    ) -> Any:
        """The failed-operations queue (list_active_jobs and get_gpu_status show it). Dismissing hides a failure and
        `undismiss` shows it again;
        `delete` removes an ENDED row and its error text (`acknowledge_permanent=true`); a queued or running row is
        refused (409): cancel it first (`cancel_jlens_task`), or its job would stay queued and run unseen; `retry` queues the work again with
        optional `param_overrides`, and waits for the operator."""
        given = {"task_type": task_type, "source_id": source_id, "task_queue_id": task_queue_id,
                 "param_overrides": param_overrides, "acknowledge_permanent": acknowledge_permanent,
                 "approval_request_id": approval_request_id}
        refused = families.check("manage_failed_tasks", action, given)
        if refused:
            return refused
        try:
            if action == "dismiss":
                answer = await client.post(f"/task-queue/failed/{task_type}/{source_id}/dismiss")
            elif action == "undismiss":
                answer = await client.delete(f"/task-queue/failed/{task_type}/{source_id}/dismiss")
            elif action == "dismiss_all":
                answer = await client.post("/task-queue/failed/dismiss-all")
            elif action == "delete":
                answer = await client.delete(f"/task-queue/{task_queue_id}")
            else:
                body = {"param_overrides": param_overrides} if param_overrides is not None else {}
                answer = await client.post(f"/task-queue/{task_queue_id}/retry", json_body=body,
                                           headers=families.headers(approval_request_id))
        except BackendError as exc:
            return families.refused_recall("manage_failed_tasks", approval_request_id, exc)
        return families.relayed("manage_failed_tasks", answer)

    @mcp.tool()
    async def release_analysis_gpu() -> Any:
        """Free the GPU memory miWorkbench's API holds in idle model caches: a J-lens readout's
        resident model and the feature-analysis models (logit lens, ablation). Answers what it
        freed, as the card sees it (reserved memory). Nothing is lost: the next call loads it again."""
        return await client.post("/analysis/cleanup")
