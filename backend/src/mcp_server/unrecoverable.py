"""Unrecoverable deletes wait for the operator (ENH-014 D11, D14 rule 2; train W-7, 2026-11-30).

`delete_extraction` and `delete_experiment` were the `admin` category, which no deployment enabled: the switched-off
category was their only protection. D11 retired the category and moved each tool into its domain (`read`, beside
`list_extractions`; `experiments`), and D14 rule 2 puts an unrecoverable delete behind an operator approval instead.

ALWAYS ON. Not keyed on any setting (`MCP_PROBE_GPU_APPROVAL`, `MCP_STEERING_APPROVAL`): no switch turns it off.

Caller-executed (`api/v1/endpoints/mcp_approvals.DELETE_ACTIONS`). The two calls are made IN each tool's module
(`_wait_for_operator`), so the route walker (`route_map`, which follows helpers in a tool's own module only) and every
guard reading it see them; this module holds what is pure. The first call files `POST /mcp/approvals
{tool_name, payload}` and answers `{approval_request_id, status: "pending_approval"}`; nothing is deleted. The re-call
with that id CONSUMES it (`POST /mcp/approvals/{id}/consume`: one conditional update, only for this tool and exactly
this payload) and only then sends the DELETE. The payload is the route's canonical payload (`_method`, `_route`, the
path parameter), so the operator's card names the route and the id.

What this does not cover (recorded in `0xcc/reviews/train_w7_2026-11-30.md`): a REST caller other than the MCP pod
reaches both routes ungated, as before. The route-side half of D14 needs the 045 REST gate's design table to carry a
method (it is POST-only) and adds a pending `202` to both routes in the answers contract, which miAssist vendors.
"""
from __future__ import annotations

from typing import Any, Dict, Optional

from src.core import approval_payload

from .client import BackendError

API_PREFIX = "/api/v1"

APPROVAL_ID_DESCRIPTION = ("The id the first call returned with status pending_approval; pass it, with the SAME "
                           "arguments, once the operator approved it in miWorkbench's approvals banner")


def delete_payload(route_template: str, path_params: Dict[str, Any]) -> Dict[str, Any]:
    """The canonical payload of `DELETE /api/v1<route_template>` (`core.approval_payload`): what the operator approves
    and what `/consume` compares."""
    return approval_payload.canonical_payload("DELETE", API_PREFIX + route_template, path_params, {}, None)


def _hint(tool_name: str, status: str) -> str:
    return {
        "pending": "The operator has not decided yet. Re-call later with the same approval_request_id.",
        "consumed": "This approval was already used. Request a new one by calling without approval_request_id.",
    }.get(status, f"Request a new approval by calling {tool_name} without approval_request_id.")


def pending_answer(tool_name: str, approval_request_id: str, what: str) -> Dict[str, Any]:
    """The first call's answer: filed, nothing deleted."""
    return {
        "approval_request_id": approval_request_id,
        "status": "pending_approval",
        "hint": (f"{tool_name} permanently deletes {what}, so it needs operator approval in miWorkbench's approvals "
                 f"banner. Poll get_approval_status; once it is approved, re-call {tool_name} with the same "
                 "arguments and this approval_request_id. Nothing was deleted."),
    }


def consume_refusal(tool_name: str, approval_request_id: str, exc: BackendError) -> Dict[str, Any]:
    """The answer to a re-call `/consume` refused (nothing is deleted); any other error is re-raised."""
    detail = exc.detail if isinstance(exc.detail, dict) else {}
    status = detail.get("status")
    if exc.status_code == 409 and status:
        return {"approval_request_id": approval_request_id, "status": status, "reason": detail.get("reason"),
                "hint": _hint(tool_name, str(status))}
    if exc.status_code == 404:
        return {"approval_request_id": approval_request_id, "status": "not_found",
                "hint": f"No such approval. Call {tool_name} without approval_request_id to request one."}
    if exc.status_code == 422:
        return {"approval_request_id": approval_request_id, "status": "mismatch", "reason": exc.detail,
                "hint": "That approval is for different arguments. An approval covers exactly the payload it names."}
    raise exc
