"""Activation extraction and model upkeep as family tools (category `models`; ENH-014 PW3a FR-3a.1, FR-3a.2).

`manage_activation_extraction` and `manage_model` reach routes the UI already uses and no tool reached before PW3a
(sweep rows B 3, 5 to 10). Each action's class is in `tool_classes.ACTION_CLASSES`: a GPU start or an unrecoverable
delete waits for the operator in the ROUTE (D14, Q-C1 (a)): the first call answers `pending_approval`, the re-call with
the same arguments and the id runs it once.
"""
from __future__ import annotations

from typing import Annotated, Any, Literal, Optional

from mcp.server.mcpserver import MCPServer
from pydantic import Field

from .. import families
from ..client import BackendError, MiWorkbenchClient
from ..config import MCPSettings

ApprovalId = Annotated[Optional[str], Field(description=families.APPROVAL_ID_DESCRIPTION)]
Options = Annotated[Optional[dict[str, Any]], Field(description=families.OPTIONS_DESCRIPTION)]


def register(mcp: MCPServer, client: MiWorkbenchClient, settings: MCPSettings) -> None:
    @mcp.tool()
    async def manage_activation_extraction(
        action: Annotated[Literal["estimate", "start", "retry", "cancel", "delete"], Field(
            description="estimate (read-only resource estimate), start (GPU: waits for approval), retry a failed "
                        "extraction (GPU: waits for approval), cancel a running one, delete extractions for good "
                        "(waits for approval)")],
        model_id: Annotated[str, Field(description="Model id (m_xxxxxxxx) from list_models")],
        dataset_id: Annotated[Optional[str], Field(description="estimate, start: the tokenized dataset to read")] = None,
        layer_indices: Annotated[Optional[list[int]], Field(description="estimate, start: decoder layers to capture")] = None,
        hook_types: Annotated[Optional[list[str]], Field(description="estimate, start: e.g. ['residual']")] = None,
        max_samples: Annotated[Optional[int], Field(description="estimate, start: samples to read", ge=1)] = None,
        extraction_id: Annotated[Optional[str], Field(description="retry, cancel: the extraction")] = None,
        extraction_ids: Annotated[Optional[list[str]], Field(description="delete: the extractions to delete")] = None,
        options: Options = None,
        approval_request_id: ApprovalId = None,
    ) -> Any:
        """Activation extraction from a model: estimate its cost, start it, retry a failed one, cancel a running
        one, or delete finished ones.

        `start` and `retry` hold a GPU, and `delete` removes captured activations that exist nowhere else, so each
        waits for the operator: the first call answers `pending_approval` and nothing runs; call again with the same
        arguments and `approval_request_id` once approved. `estimate` and `cancel` run at once. `options` carries the
        route's other fields (batch_size, micro_batch_size, max_seq_length, top_k_examples, gpu; retry: batch_size,
        micro_batch_size, max_samples). An argument the action does not use is refused before anything is sent."""
        given = {"dataset_id": dataset_id, "layer_indices": layer_indices, "hook_types": hook_types,
                 "max_samples": max_samples, "extraction_id": extraction_id, "extraction_ids": extraction_ids,
                 "options": options, "approval_request_id": approval_request_id, "model_id": model_id}
        refused = families.check("manage_activation_extraction", action, given)
        if refused:
            return refused
        h = families.headers(approval_request_id)
        try:
            if action in ("estimate", "start"):
                body = {"dataset_id": dataset_id, "layer_indices": layer_indices, "hook_types": hook_types,
                        "max_samples": max_samples, **(options or {})}
                if action == "estimate":
                    answer = await client.post(f"/models/{model_id}/estimate-extraction", json_body=body)
                else:
                    answer = await client.post(f"/models/{model_id}/extract-activations", json_body=body, headers=h)
            elif action == "retry":
                answer = await client.post(f"/models/{model_id}/extractions/{extraction_id}/retry",
                                           json_body=dict(options or {}), headers=h)
            elif action == "cancel":
                answer = await client.post(f"/models/{model_id}/extractions/{extraction_id}/cancel")
            else:
                answer = await client.delete(f"/models/{model_id}/extractions",
                                             json_body={"extraction_ids": extraction_ids}, headers=h)
        except BackendError as exc:
            return families.refused_recall("manage_activation_extraction", approval_request_id, exc)
        return families.relayed("manage_activation_extraction", answer)

    @mcp.tool()
    async def manage_model(
        action: Annotated[Literal["rename", "redownload"], Field(
            description="rename (its display name), redownload (fetch the checkpoint again: waits for approval)")],
        model_id: Annotated[str, Field(description="Model id (m_xxxxxxxx) from list_models")],
        name: Annotated[Optional[str], Field(description="rename: the new display name", min_length=1)] = None,
        quantization: Annotated[Optional[str], Field(description="redownload: FP32, FP16, Q8, Q4 or Q2")] = None,
        options: Options = None,
        approval_request_id: ApprovalId = None,
    ) -> Any:
        """Rename a model in miWorkbench's catalogue, or download its checkpoint again (for example at another
        quantization). `redownload` loads the model once on a GPU, so it waits for the operator: re-call with the same
        arguments and `approval_request_id` once approved. `options` (redownload): trust_remote_code, gpu. The Hub is
        read anonymously: no token is accepted. `download_model` and `delete_model` are unchanged."""
        given = {"name": name, "quantization": quantization, "options": options,
                 "approval_request_id": approval_request_id, "model_id": model_id}
        refused = families.check("manage_model", action, given)
        if refused:
            return refused
        try:
            if action == "rename":
                answer = await client.patch(f"/models/{model_id}", json_body={"name": name})
            else:
                answer = await client.post(f"/models/{model_id}/redownload",
                                           json_body={"quantization": quantization, **(options or {})},
                                           headers=families.headers(approval_request_id))
        except BackendError as exc:
            return families.refused_recall("manage_model", approval_request_id, exc)
        return families.relayed("manage_model", answer)
