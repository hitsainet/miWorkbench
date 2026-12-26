"""
miServer Batch API tools (category: miserver_inference) — upload a JSON Lines file, run it as a batch,
poll it, cancel it, page through the results (Feature 034, FR-16, FR-22; miServer contract §4f).

For work too large for the synchronous tools: thousands of rows scored or generated through the
same admission slot and service code as the synchronous endpoints. A batch NEVER loads, unloads or
swaps a model; it waits for the model its rows name.

Each tool issues ONE HTTP call (the upload is its own tool so the caller assertion can hold), and
every call sends `X-miLLM-Load-Policy: refuse` and `X-miLLM-Strict: true` — inert on these routes,
sent anyway so one rule covers every inference tool (FR-19).

The module name is the one miServer's own route guard expects for this surface; its calls are
literal paths so that guard can check each against miServer's routers.
"""

import inspect
import json
from typing import Annotated, Any, Literal, Optional

from mcp.server.mcpserver import MCPServer
from pydantic import BaseModel, ConfigDict, Field

from ..context import ExternalContext
from ..health_gate import HealthGate
from ..miserver_client import MiServerClient
from ..miserver_send import send, sent_headers
from ..client import BackendError
from ..miserver_client import error_fields
from ..products import MISERVER
from .miserver_approvals import RELAYED_ACTIONS, ApprovalQueueCheck, relayed

#: Upload caps, checked BEFORE the gate (FTDD §9). miServer's own limits are higher (50,000 lines,
#: 200 MiB); these keep one tool call's argument a size an agent transcript can carry.
MAX_BATCH_ROWS = 10_000
MAX_BATCH_BYTES = 16 * 1024 * 1024
MAX_CUSTOM_ID = 512
#: Rows per `miserver_batch_results` page.
RESULTS_PAGE = 100

#: The endpoints a batch line may name (miServer contract §4f).
BatchEndpoint = Literal[
    "/v1/chat/completions", "/v1/completions", "/v1/embeddings", "/api/probes/score"
]


class BatchRow(BaseModel):
    """One request in a batch: your id for it, and the body the synchronous endpoint takes."""

    model_config = ConfigDict(extra="forbid")

    custom_id: str = Field(min_length=1, max_length=MAX_CUSTOM_ID)
    body: dict[str, Any]


def build_lines(endpoint: str, rows: list[BatchRow]) -> bytes:
    """The JSONL file: `{custom_id, method: "POST", url: <endpoint>, body}` per line
    (miServer FR-26.1.5). `url` IS the batch's endpoint — a line naming another is invalid."""
    return "".join(
        json.dumps({"custom_id": r.custom_id, "method": "POST", "url": endpoint,
                    "body": r.body}, separators=(",", ":"), ensure_ascii=False) + "\n"
        for r in rows
    ).encode("utf-8")


UPLOAD_DESCRIPTION = inspect.cleandoc(f"""
    Upload the rows of a batch to miServer as a JSON Lines file (`purpose: "batch"`), the first of
    two steps: then call miserver_submit_batch with the returned file `id` and the SAME endpoint.

    Each row is `{{custom_id, body}}`; `body` is exactly what the synchronous endpoint takes
    (for `/api/probes/score` it has no `model` — the batch runs on the resident model). The tool
    builds each line as `{{custom_id, method: "POST", url: <endpoint>, body}}`.

    Refused before anything is sent: duplicate `custom_id`s, more than {MAX_BATCH_ROWS:,} rows,
    or a file over {MAX_BATCH_BYTES // (1024 * 1024)} MiB. miServer validates every line strictly
    when the batch starts; invalid lines come back in the error file, not as a failed upload.
""")

SUBMIT_DESCRIPTION = inspect.cleandoc("""
    Run an uploaded file as a batch (`completion_window: "24h"`). Returns the batch object in
    `validating`; poll miserver_batch_status.

    A batch never loads or swaps a model: rows naming a model that is not resident make it wait
    (`millm.waiting_reason`) or fail, never evict. It takes its own lease on the resident model
    unless you pass yours (`lease_id`), in which case it runs under your lease and never
    releases it. `pack: true` runs scoring rows in packed forwards — 2.7x faster, and 0.57% of
    rows changed their top token when measured — so it is off unless you ask; unpacked rows equal
    the synchronous endpoint. `metadata` is stored with the batch.
""")

RESULTS_DESCRIPTION = inspect.cleandoc(f"""
    Page through a finished batch's output (or error) file: `{{rows, total, next_offset}}`,
    {RESULTS_PAGE} rows per page. Each row is `{{id, custom_id, response: {{status_code, body,
    millm: {{headers}}}}, error}}` in input order — match on `custom_id`, never on position.

    Pass the batch's `output_file_id` (or `error_file_id`) from miserver_batch_status. The file is
    read as JSON Lines and REFUSED if miServer answers with any other content type — a proxy page is
    never "zero rows".
""")


def register(
    mcp: MCPServer, miserver: MiServerClient, gate: HealthGate, ctx: ExternalContext
) -> None:
    #: ENH-014 PW1 FR-25: the fail-closed check that this miServer gates `batch_output_delete`.
    queue = ApprovalQueueCheck(miserver, gate)

    @mcp.tool()
    async def miserver_delete_batch_file(
        file_id: Annotated[str, Field(description="The file id (`file-…`, from miserver_upload_batch_file or a batch's output_file_id)", min_length=1, max_length=64)],
        acknowledge_permanent: Annotated[bool, Field(description="The file's bytes are deleted. Required; refused without it and nothing is sent")] = False,
    ) -> Any:
        """Delete a batch file in miServer (`DELETE /v1/files/{file_id}`; miServer contract v1.35, PW1 Q-B5 (a)).
        Refused here unless `acknowledge_permanent=true`; nothing is sent.

        An INPUT file you uploaded (`purpose: batch`) is deleted at once. A batch's OUTPUT file (`batch_output`) holds
        generated text that exists nowhere else, so **it waits for the operator** in miServer's Approvals page: the
        call answers miServer's pending answer plus `"decide_in": "miserver"`; poll `miserver_get_approval_status`.
        A file a live batch still needs is refused by miServer (`millm_refused`, its message names the batch). A
        miServer that does not gate `batch_output_delete` is refused (`millm_has_no_approval_queue`) and nothing is
        sent, because it would delete an output file with nobody approving it."""
        if not acknowledge_permanent:
            return {"refused": "delete_not_acknowledged", "file_id": file_id,
                    "message": ("Deleting a batch file removes its bytes (an output file's generated text exists "
                                "nowhere else). Re-call with acknowledge_permanent=true if that is intended. "
                                "Nothing was sent.")}
        ok, reason = await gate.check(MISERVER.name)
        if not ok:
            return {"unavailable": MISERVER.name, "reason": reason}
        refused = await queue.refusal(RELAYED_ACTIONS["miserver_delete_batch_file"])
        if refused is not None:
            return refused
        try:
            # The plane's headers, as every batch request (`test_miserver_inference_tools.py`); not through `send()`,
            # whose `{result, millm_headers}` wrapping would hide miServer's pending 202 from `relayed()`.
            response = await miserver.delete(f"/v1/files/{file_id}", headers=sent_headers(), full=True)
        except BackendError as exc:
            if 400 <= exc.status_code < 500:
                return {"refused": "millm_refused", "status_code": exc.status_code,
                        **error_fields(exc.status_code, exc.detail)}
            raise
        return relayed(response) or response.body

    @mcp.tool(description=UPLOAD_DESCRIPTION)
    async def miserver_upload_batch_file(
        endpoint: Annotated[BatchEndpoint, Field(description="The endpoint every row is for; pass the same one to miserver_submit_batch")],
        rows: Annotated[list[BatchRow], Field(description="The requests: [{custom_id, body}]", min_length=1)],
        filename: Annotated[Optional[str], Field(description="A name for the file; default batch.jsonl", min_length=1, max_length=255)] = None,
        lease_id: Annotated[Optional[str], Field(description="Your lease id, if you hold miServer's lease; sent as X-miLLM-Lease")] = None,
    ) -> Any:
        """Upload the rows of a batch to miServer as a JSON Lines file."""
        if len(rows) > MAX_BATCH_ROWS:
            return {"error": "too_many_rows",
                    "message": f"{len(rows):,} rows is over the {MAX_BATCH_ROWS:,}-row cap of "
                               "one upload; split the work into several batches."}
        seen: set[str] = set()
        repeated: set[str] = set()
        for row in rows:
            (repeated if row.custom_id in seen else seen).add(row.custom_id)
        duplicates = sorted(repeated)
        if duplicates:
            return {"error": "duplicate_custom_id",
                    "message": f"custom_id must be unique within a batch; repeated: "
                               f"{duplicates[:10]}"}
        content = build_lines(endpoint, rows)
        if len(content) > MAX_BATCH_BYTES:
            return {"error": "file_too_large",
                    "message": f"the file is {len(content):,} bytes, over the "
                               f"{MAX_BATCH_BYTES:,}-byte cap; split it."}
        ok, reason = await gate.check(MISERVER.name)
        if not ok:
            return {"unavailable": MISERVER.name, "reason": reason}
        return await send(gate, miserver.post(
            "/v1/files",
            upload={"filename": filename or "batch.jsonl", "content": content,
                    "purpose": "batch"},
            headers=sent_headers(lease_id), full=True,
        ))

    @mcp.tool(description=SUBMIT_DESCRIPTION)
    async def miserver_submit_batch(
        input_file_id: Annotated[str, Field(description="The id miserver_upload_batch_file returned", min_length=1)],
        endpoint: Annotated[BatchEndpoint, Field(description="The endpoint the file's rows are for")],
        pack: Annotated[Optional[bool], Field(description="Packed scoring forwards (faster, not bit-equal to the synchronous endpoint). Omit for miServer's default (off)")] = None,
        metadata: Annotated[Optional[dict[str, str]], Field(description="Free-form labels stored with the batch")] = None,
        lease_id: Annotated[Optional[str], Field(description="Run under YOUR lease (the batch then never releases it)")] = None,
    ) -> Any:
        """Run an uploaded file as a batch."""
        body: dict[str, Any] = {"input_file_id": input_file_id, "endpoint": endpoint,
                                "completion_window": "24h"}
        if pack is not None:
            body["pack"] = pack
        if metadata is not None:
            body["metadata"] = dict(metadata)
        ok, reason = await gate.check(MISERVER.name)
        if not ok:
            return {"unavailable": MISERVER.name, "reason": reason}
        return await send(gate, miserver.post(
            "/v1/batches", json_body=body, headers=sent_headers(lease_id), full=True,
        ))

    @mcp.tool()
    async def miserver_batch_status(
        batch_id: Annotated[str, Field(description="The batch id miserver_submit_batch returned", min_length=1)],
    ) -> Any:
        """A batch's status, row counts, file ids and why it is waiting, if it is.

        Statuses are OpenAI's: validating, in_progress, finalizing, completed, failed,
        cancelling, cancelled, expired. `millm.waiting_reason` says why a batch is not running
        (model_not_resident, lease_unavailable, weights_torn, queued). Read results with
        miserver_batch_results(output_file_id).
        """
        ok, reason = await gate.check(MISERVER.name)
        if not ok:
            return {"unavailable": MISERVER.name, "reason": reason}
        return await send(gate, miserver.get(
            f"/v1/batches/{batch_id}", headers=sent_headers(), full=True,
        ))

    @mcp.tool()
    async def miserver_cancel_batch(
        batch_id: Annotated[str, Field(description="The batch to cancel", min_length=1)],
    ) -> Any:
        """Cancel a batch. Rows already run keep their results; unrun rows become
        `batch_cancelled` error lines. A terminal batch answers `batch_state_conflict`."""
        ok, reason = await gate.check(MISERVER.name)
        if not ok:
            return {"unavailable": MISERVER.name, "reason": reason}
        return await send(gate, miserver.post(
            f"/v1/batches/{batch_id}/cancel", headers=sent_headers(), full=True,
        ))

    @mcp.tool()
    async def miserver_batch_lease(
        batch_id: Annotated[str, Field(description="A WAITING batch (miserver_batch_status says lease_unavailable)", min_length=1)],
        lease_id: Annotated[str, Field(description="Your live lease id on the batch's model; sent ONLY as the X-miLLM-Lease header", min_length=1)],
    ) -> Any:
        """Hand your live lease to a waiting batch so it runs under it (miServer FR-26.7.7) — the
        remedy when miserver_batch_status reports `waiting_reason: lease_unavailable` because the
        resident model is leased to you. An unknown lease, or a lease on ANOTHER model, answers
        the same 404; a terminal batch answers `batch_state_conflict`. The lease id travels in
        the header only, never a body or a log line."""
        ok, reason = await gate.check(MISERVER.name)
        if not ok:
            return {"unavailable": MISERVER.name, "reason": reason}
        return await send(gate, miserver.post(
            f"/v1/batches/{batch_id}/lease", headers=sent_headers(lease_id), full=True,
        ))

    @mcp.tool(description=RESULTS_DESCRIPTION)
    async def miserver_batch_results(
        file_id: Annotated[str, Field(description="output_file_id or error_file_id from miserver_batch_status", min_length=1)],
        offset: Annotated[int, Field(description="First row to return", ge=0)] = 0,
        limit: Annotated[int, Field(description=f"Rows per page, 1-{RESULTS_PAGE}", ge=1, le=RESULTS_PAGE)] = RESULTS_PAGE,
    ) -> Any:
        """Page through a finished batch's output or error file."""
        ok, reason = await gate.check(MISERVER.name)
        if not ok:
            return {"unavailable": MISERVER.name, "reason": reason}
        result = await send(gate, miserver.get(
            f"/v1/files/{file_id}/content", jsonl=True, headers=sent_headers(), full=True,
        ))
        if "result" not in result:
            return result
        rows = result["result"]
        end = offset + limit
        return {
            "rows": rows[offset:end],
            "total": len(rows),
            "next_offset": end if end < len(rows) else None,
            "millm_headers": result["millm_headers"],
        }
