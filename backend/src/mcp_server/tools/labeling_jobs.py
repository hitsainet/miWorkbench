"""Labeling jobs, NLP analysis and batch enhanced labeling as family tools (category `labeling`; ENH-014 PW3a
FR-3a.8 to FR-3a.10; sweep rows A 56, 66, 67, 70, 71, 77, 102, 114, 115).

A start that makes judge calls (paid or GPU) waits for the operator IN THE ROUTE (D14, Q-C1 (a)); a cancel runs at
once; deleting a labeling job's record (its labels stay) or clearing NLP results needs `acknowledge_permanent=true`.
A judge key never passes through a tool: `options` refuses one, and the route reads the operator's stored key.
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
Permanent = Annotated[Optional[bool], Field(description="Must be true where the action cannot be undone")]


def register(mcp: MCPServer, client: MiWorkbenchClient, settings: MCPSettings) -> None:
    @mcp.tool()
    async def manage_labeling_job(
        action: Annotated[Literal["start", "cancel", "delete"], Field(
            description="start labeling an extraction's features (judge calls: waits for approval), cancel a running "
                        "job, delete a job's record (its labels stay)")],
        extraction_id: Annotated[Optional[str], Field(description="start: the extraction to label")] = None,
        labeling_method: Annotated[Optional[str], Field(description="start: openai, openai_compatible or local")] = None,
        labeling_job_id: Annotated[Optional[str], Field(description="cancel, delete: the labeling job")] = None,
        options: Options = None,
        acknowledge_permanent: Permanent = None,
        approval_request_id: ApprovalId = None,
    ) -> Any:
        """Bulk feature labeling. `start` (options: openai_model, openai_compatible_endpoint, openai_compatible_model,
        local_model, gpu, prompt_template_id, the token filters, batch_size, skip_adjudicated, max_examples,
        max_tokens, api_timeout; never a key) waits for the operator. `cancel` stops a running job. `delete` removes
        the job's record only, never its labels, and needs `acknowledge_permanent=true`. `resume_labeling` and
        `run_enhanced_labeling` are unchanged."""
        given = {"extraction_id": extraction_id, "labeling_method": labeling_method,
                 "labeling_job_id": labeling_job_id, "options": options,
                 "acknowledge_permanent": acknowledge_permanent, "approval_request_id": approval_request_id}
        refused = families.check("manage_labeling_job", action, given)
        if refused:
            return refused
        try:
            if action == "start":
                answer = await client.post("/labeling", json_body={"extraction_job_id": extraction_id,
                                                                   "labeling_method": labeling_method,
                                                                   **(options or {})},
                                           headers=families.headers(approval_request_id))
            elif action == "cancel":
                answer = await client.post(f"/labeling/{labeling_job_id}/cancel")
            else:
                answer = await client.delete(f"/labeling/{labeling_job_id}")
        except BackendError as exc:
            return families.refused_recall("manage_labeling_job", approval_request_id, exc)
        return families.relayed("manage_labeling_job", answer)

    @mcp.tool()
    async def manage_nlp_analysis(
        action: Annotated[Literal["run", "cancel", "reset"], Field(
            description="run the NLP analysis for a whole extraction (waits for approval) or for one feature (runs at "
                        "once), cancel a running one, reset an extraction's NLP state")],
        extraction_id: Annotated[Optional[str], Field(description="run (whole extraction), cancel, reset")] = None,
        feature_id: Annotated[Optional[str], Field(description="run: one feature only (instead of extraction_id)")] = None,
        clear_feature_analysis: Annotated[Optional[bool], Field(description="reset: also clear the features' NLP results (needs acknowledge_permanent)")] = None,
        options: Options = None,
        acknowledge_permanent: Permanent = None,
        approval_request_id: ApprovalId = None,
    ) -> Any:
        """The NLP analysis of feature examples (token, part-of-speech and context statistics). `run` takes exactly
        one of `extraction_id` (the whole extraction, options: feature_ids, batch_size, force_reprocess; it waits for
        the operator) or `feature_id` (one feature, at once). `reset` with `clear_feature_analysis=true` deletes the
        results (recomputable) and needs `acknowledge_permanent=true`."""
        given = {"extraction_id": extraction_id, "feature_id": feature_id,
                 "clear_feature_analysis": clear_feature_analysis, "options": options,
                 "acknowledge_permanent": acknowledge_permanent, "approval_request_id": approval_request_id}
        refused = families.check("manage_nlp_analysis", action, given)
        if refused:
            return refused
        if action == "run" and (extraction_id is None) == (feature_id is None):
            return {"refused": "argument_missing_for_action", "tool": "manage_nlp_analysis", "action": "run",
                    "argument": "extraction_id",
                    "message": "run takes exactly one of extraction_id and feature_id. " + families.NOTHING_SENT}
        if action == "run" and feature_id is not None and (options is not None or approval_request_id is not None):
            return {"refused": "argument_not_for_action", "tool": "manage_nlp_analysis", "action": "run",
                    "argument": "options" if options is not None else "approval_request_id",
                    "message": "run for one feature takes no options and needs no approval. " + families.NOTHING_SENT}
        try:
            if action == "run" and feature_id is not None:
                answer = await client.post(f"/features/{feature_id}/analyze-nlp")
            elif action == "run":
                answer = await client.post(f"/extractions/{extraction_id}/analyze-nlp", json_body=dict(options or {}),
                                           headers=families.headers(approval_request_id))
            elif action == "cancel":
                answer = await client.post(f"/extractions/{extraction_id}/cancel-nlp")
            else:
                answer = await client.post(f"/extractions/{extraction_id}/reset-nlp",
                                           json_body={"clear_feature_analysis": bool(clear_feature_analysis)})
        except BackendError as exc:
            return families.refused_recall("manage_nlp_analysis", approval_request_id, exc)
        return families.relayed("manage_nlp_analysis", answer)

    @mcp.tool()
    async def manage_enhanced_labeling_job(
        action: Annotated[Literal["start_batch", "cancel"], Field(
            description="start_batch enhanced labeling over many features (judge calls: waits for approval), cancel a "
                        "running enhanced-labeling job")],
        extraction_id: Annotated[Optional[str], Field(description="start_batch: the extraction")] = None,
        feature_ids: Annotated[Optional[list[str]], Field(description="start_batch: these features")] = None,
        starred_only: Annotated[Optional[bool], Field(description="start_batch: only the starred features")] = None,
        job_id: Annotated[Optional[str], Field(description="cancel: the enhanced-labeling job")] = None,
        approval_request_id: ApprovalId = None,
    ) -> Any:
        """Enhanced labeling for a batch of features (`run_enhanced_labeling` stays for one), and the cancel the job
        never had before PW3a. The batch waits for the operator."""
        given = {"extraction_id": extraction_id, "feature_ids": feature_ids, "starred_only": starred_only,
                 "job_id": job_id, "approval_request_id": approval_request_id}
        refused = families.check("manage_enhanced_labeling_job", action, given)
        if refused:
            return refused
        try:
            if action == "start_batch":
                body: dict[str, Any] = {}
                if feature_ids is not None:
                    body["feature_ids"] = feature_ids
                if starred_only is not None:
                    body["starred_only"] = starred_only
                answer = await client.post(f"/extractions/{extraction_id}/label/enhanced/batch", json_body=body,
                                           headers=families.headers(approval_request_id))
            else:
                answer = await client.post(f"/enhanced-labeling/{job_id}/cancel")
        except BackendError as exc:
            return families.refused_recall("manage_enhanced_labeling_job", approval_request_id, exc)
        return families.relayed("manage_enhanced_labeling_job", answer)
