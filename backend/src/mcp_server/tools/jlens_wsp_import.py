"""MCP `wsp` category, ENH-016 056 FR-3: `import_jlens_wsp_candidate` — `POST /jlens/wsp/candidates/import`.

A miForge-repaired J-Lens imported as a NEW lens under a derived id; the operator decides (approval class
`import_jlens_wsp_candidate`), with the same first-call / re-call shape as `import_wsp_candidate` (`wsp.py`, whose
gate pair and candidate resolution this module reuses).
"""
from __future__ import annotations

from typing import Annotated, Any, Dict, List, Optional

from mcp.server.mcpserver import MCPServer
from pydantic import Field

from src.core import approval_payload

from ..client import BackendError, MiWorkbenchClient
from ..config import MCPSettings
from .wsp import (
    APPROVAL_ID_DESCRIPTION,
    CANDIDATE_ID_PATTERN,
    DOCUMENTS,
    EXPERIMENT_ID_PATTERN,
    NO_FORGE,
    ImportAcknowledgement,
    _refused,
    _Stop,
    approval_calls,
    candidate_mismatch,
    experiment_refusal,
    filed_payload,
    resolve_candidate_documents,
    route_recall_refusal,
    with_import_poll,
)

ROUTE = "/jlens/wsp/candidates/import"
TOOL = "import_jlens_wsp_candidate"


def register(mcp: MCPServer, client: MiWorkbenchClient, settings: MCPSettings) -> None:
    _gate, _ = approval_calls(client)

    async def _submit(route: str, body: Dict[str, Any], approval_request_id: str) -> Any:
        """The approved re-call (the route spends the id). A helper of THIS module calling `client.post` with the path
        its caller passes as a literal, so the route walker (`route_map.py`) reads which route the tool calls."""
        try:
            return await client.post(route, json_body=body,
                                     headers={approval_payload.APPROVAL_REQUEST_HEADER: approval_request_id})
        except BackendError as exc:
            refused = route_recall_refusal(TOOL, approval_request_id, exc)
            if refused is None:
                raise
            return refused

    @mcp.tool()
    async def import_jlens_wsp_candidate(
        band_prompts: Annotated[List[str], Field(min_length=1, max_length=512, description="The prompts the edited layers' band rows are re-measured on (on the full path, every layer's). Use the parent lens's band-report corpus, so carried and re-measured rows are measured alike")],
        candidate_id: Annotated[Optional[str], Field(pattern=CANDIDATE_ID_PATTERN, description="miForge's candidate id (`wspc_…`) of a jlens_layers repair. Given alone, miForge's API supplies its run document, patch manifest and `edit.npz`; given beside any of them, each must be the candidate's")] = None,
        experiment_id: Annotated[Optional[str], Field(pattern=EXPERIMENT_ID_PATTERN, description="A verdicted J-Lens experiment (`wsx_…`, manage_wsp_experiment list with lens_slug): miWorkbench reads the verdict THAT experiment evaluated from miForge, and the experiment reads `imported`, naming the new lens, once the import completes. Not with candidate_id, run_document, patch_manifest or edit_npz_b64")] = None,
        run_document: Annotated[Optional[Dict[str, Any]], Field(description="miForge's run document with its verdict (`miforge.wsp-run/v1`), verbatim")] = None,
        patch_manifest: Annotated[Optional[Dict[str, Any]], Field(description="The patch manifest (`miforge.wsp-patch/v1`; tensors `lens_layer.<n>`), verbatim")] = None,
        edit_npz_b64: Annotated[Optional[str], Field(min_length=1, max_length=1_048_576, description="The patch's `edit.npz`, base64, only for a patch under 1 MiB (the request body cap). A dense lens layer is larger: name candidate_id and miWorkbench fetches `edit.npz` from miForge itself")] = None,
        control_seed: Annotated[Optional[int], Field(ge=0, description="The band rows' control seed; defaults to the parent band report's")] = None,
        acknowledgement: Annotated[Optional[ImportAcknowledgement], Field(description="Required when the verdict is not `improved` (an `out_of_scope` verdict is acknowledged by that name), or is `improved_unconfirmed`: the verdict you accept and why")] = None,
        gpu: Annotated[str, Field(description="Which GPU loads the model: `auto`, `all`, or a card's UUID")] = "auto",
        approval_request_id: Annotated[Optional[str], Field(description=APPROVAL_ID_DESCRIPTION)] = None,
    ) -> Any:
        """Import a miForge weight-space repair of a J-Lens (a `jlens_layers` bundle's candidate) as a NEW lens under
        the derived id `<parent lens id>--wsp-<8 hex of the patch>` (ENH-016 056 FR-3). The parent lens and its file
        are never changed; the new lens records `derived_from` (parent lens sha256, patch, provider, verdict, the
        weights it was repaired for).

        The gate: PARTIAL when the parent records a weights identity, the repair names it, and every unedited layer
        is bit-identical to the parent (the bundle's hash list) — only the edited layers' STRUCTURAL and ENVELOPE
        checks and band rows re-run, the rest are carried with the parent's digest, and the parent's gate decision is
        recorded on the new lens as `decided_in: wsp_partial_regate`. Otherwise FULL (every check, every band row,
        and no gate until the operator records one with `record_jlens_gate`), each reason named in
        `full_gate_reasons`. `acquisition` and `out_of_scope` are shown when miForge sets them.

        ALWAYS waits for the operator: the first call files an approval and returns `{approval_request_id, status:
        "pending_approval"}`. Once approved, re-call with the SAME arguments plus `approval_request_id`: the route
        spends it, checks everything, and answers `{task_id, status: "importing", derived_slug, gate_path, …}` (a GPU
        job: poll `get_task_status`), or refuses `{code, message}` (`jlens_wsp_bundle_unknown`,
        `jlens_wsp_parent_changed`, `jlens_wsp_derived_id_taken`, `acknowledgement_required`, `patch_base_mismatch`,
        …).

        By `experiment_id` (a verdicted experiment on a J-Lens bundle, the UI's import): the route fetches the
        verdict's documents itself; give none of candidate_id, run_document, patch_manifest or edit_npz_b64 beside it
        (refused `experiment_excludes_documents`)."""
        docs: Dict[str, Any] = {"run_document": run_document, "patch_manifest": patch_manifest,
                                "edit_npz_b64": edit_npz_b64}
        if experiment_id is not None:
            beside = [name for name, value in (("candidate_id", candidate_id), *docs.items()) if value is not None]
            if beside:
                return _refused("experiment_excludes_documents", f"experiment_id names the candidate and its verdict; "
                                f"do not pass {', '.join(beside)} beside it", experiment_id=experiment_id,
                                arguments=beside)
            if approval_request_id is None:
                try:
                    found = await client.get(f"/wsp/experiments/{experiment_id}")
                except BackendError as exc:
                    if exc.status_code != 404:
                        raise
                    return _refused("experiment_not_found", f"miWorkbench has no experiment {experiment_id}",
                                    experiment_id=experiment_id)
                stop = experiment_refusal(experiment_id, found)
                if stop is not None:
                    return stop
            docs = {}
        elif candidate_id is None:
            missing = [name for name in DOCUMENTS if docs[name] is None]
            if missing:
                return _refused("candidate_or_documents_required", "pass candidate_id, or all of run_document, "
                                f"patch_manifest and edit_npz_b64 (missing: {', '.join(missing)})", missing=missing)
        else:
            if not settings.miforge_api_url:
                return {"unavailable": "miforge", "reason": NO_FORGE, "filed": False}
            try:
                found = await resolve_candidate_documents(settings.miforge_api_url, candidate_id, docs)
            except _Stop as stop:
                return stop.answer
            summary = found.pop("summary")
            docs = found
            mismatch = candidate_mismatch(candidate_id, summary, docs["run_document"], docs["patch_manifest"],
                                          docs["edit_npz_b64"])
            if mismatch is not None:
                return mismatch
        # By candidate id the patch's `edit.npz` is NOT carried (a dense lens layer is far past the 1 MiB body): the
        # route fetches it from miForge. Arrays given inline travel inline.
        body: Dict[str, Any] = {**docs, "band_prompts": list(band_prompts), "gpu": gpu}
        if experiment_id is not None:
            body["experiment_id"] = experiment_id
        elif docs.get("edit_npz_b64") is None:
            body.pop("edit_npz_b64", None)
            body["candidate_id"] = candidate_id
        if control_seed is not None:
            body["control_seed"] = control_seed
        if acknowledgement is not None:
            body["acknowledgement"] = acknowledgement.model_dump()
        held = await _gate(TOOL, filed_payload(ROUTE, body), approval_request_id,
                           reason="registers a new lens from a miForge J-Lens repair and holds a GPU")
        if held is not None:
            return held
        return with_import_poll(await _submit("/jlens/wsp/candidates/import", body, approval_request_id))
