"""What every family tool does before and after its one route call (ENH-014 PW3 FR-3.0.1 to FR-3.0.3; decisions Q-B1
(a), Q-C1 (a), D14).

A family tool (`manage_<resource>`) names its action with a required selector and calls exactly one route per action;
its rows are `tool_classes.ACTION_CLASSES`. The ROUTE CALLS stay in each tool's own body, as literal paths, so the one
route walker (`route_map`) and every guard reading it see them; this module holds only what is the same for every
family:

* `check`: before anything is sent, an argument the action does not use (`argument_not_for_action`), one it needs and
  lacks (`argument_missing_for_action`), a secret inside `options` (`secret_not_accepted`), or a class 3 action without
  its acknowledgement (`not_acknowledged`) is refused, saying "Nothing was sent";
* `headers`: the approved re-call's id, in the header the route's gate reads (`approval_payload.APPROVAL_REQUEST_HEADER`);
* `relayed`: the route's pending `202` (class 1 and 2 actions gate EVERY agent in the route, the MCP pod included,
  Q-C1 (a)) becomes the tool-side pending answer `{approval_request_id, status: "pending_approval", action, hint}`, so
  the result language builds `approval` with `call_again_with` (this tool, the same arguments, the id);
* `refused_recall`: a re-call whose approval the route would not spend (not approved yet, used, another payload)
  answers its status instead of raising.

Standard library and the package's own leaves only (the MCP pod has no backend; memory
`mcp-server-is-a-separate-deployment`).
"""
from __future__ import annotations

from typing import Any, Optional

from .client import BackendError
from .tool_classes import ACTION_CLASSES, FAMILY_SELECTOR

#: The approval-request header (`src/core/approval_payload.APPROVAL_REQUEST_HEADER`; the steering tools import that
#: leaf, and `test_families.py` pins the two spellings equal).
APPROVAL_REQUEST_HEADER = "X-MiStudio-Approval-Request"  # p9: keep, a 045 wire header fixed by CHAIN_PLAN A37

#: Keys an agent may never pass inside `options`: a token or key travels only from the operator's own settings
#: (D1's rule; IDL-64 A17, A28, A39). The routes refuse the Hub ones for an agent too (`approval_gate.AGENT_TOKEN_KEYS`).
SECRET_KEYS = frozenset({"access_token", "token", "hf_token", "api_key", "openai_api_key", "password", "secret"})

NOTHING_SENT = "Nothing was sent."

#: Keys `options` may not carry: the client verbs' own keyword arguments (an `options` spread into a query would
#: otherwise reach `MiWorkbenchClient.post`'s `headers` or `timeout`).
RESERVED_OPTION_KEYS = frozenset({"headers", "timeout", "json_body", "params", "approval_request_id"})
#: Body keys a tool writes under another name than its argument's: `options` may not override them either.
BODY_ALIASES: dict[str, tuple[str, ...]] = {"manage_labeling_job": ("extraction_job_id",)}

APPROVAL_ID_DESCRIPTION = ("The id a first call answered with status pending_approval; pass it, with the SAME arguments, "
                           "once the operator approved it in miWorkbench's approvals banner")
OPTIONS_DESCRIPTION = ("Further fields of the route's request, by their names in its schema (miWorkbench's OpenAPI); "
                       "never a token or key")


def _refusal(code: str, tool: str, action: str, message: str, **extra: Any) -> dict[str, Any]:
    return {"refused": code, "tool": tool, "action": action, **extra, "message": f"{message} {NOTHING_SENT}"}


def check(tool: str, action: str, given: dict[str, Any]) -> Optional[dict[str, Any]]:
    """The refusal for `action` called with `given` (every argument but the selector, `None` meaning not given), or
    `None` when the call may go out."""
    row = ACTION_CLASSES[tool][action]
    selector = FAMILY_SELECTOR.get(tool, "action")
    allowed = set(row.args)
    if row.acknowledge:
        allowed.add(row.acknowledge)
    if row.approval_action:
        allowed.add("approval_request_id")
    for name, value in sorted(given.items()):
        if value is not None and name not in allowed:
            return _refusal("argument_not_for_action", tool, action,
                            f"{tool}({selector}={action!r}) does not use {name!r}; it takes {sorted(allowed) or 'none'}.",
                            argument=name)
    for name in row.required:
        if given.get(name) is None:
            return _refusal("argument_missing_for_action", tool, action,
                            f"{tool}({selector}={action!r}) needs {name!r}.", argument=name)
    options = given.get("options")
    if isinstance(options, dict):
        named = sorted(k for k in options
                       if k in RESERVED_OPTION_KEYS or k in row.args or k in BODY_ALIASES.get(tool, ()))
        if named:
            return _refusal("argument_not_for_action", tool, action,
                            f"{named[0]!r} cannot travel in options: pass it as its own argument, if the action "
                            "takes it.", argument=f"options.{named[0]}")
        secret = sorted(k for k in options if k.lower() in SECRET_KEYS)
        if secret:
            return _refusal("secret_not_accepted", tool, action,
                            f"{secret[0]!r} cannot be passed by an agent: a token or key comes only from the "
                            "operator's own settings.", argument=f"options.{secret[0]}")
    if row.acknowledge and (row.acknowledge_when is None or given.get(row.acknowledge_when)):
        if given.get(row.acknowledge) is not True:
            what = ("is a live change to what is serving or running" if row.acknowledge == "acknowledge_live_change"
                    else "cannot be undone")
            return _refusal("not_acknowledged", tool, action,
                            f"{tool}({selector}={action!r}) {what}. Confirm it is the right target, then pass "
                            f"{row.acknowledge}=true.", argument=row.acknowledge)
    return None


def headers(approval_request_id: Optional[str]) -> Optional[dict[str, str]]:
    """The approved re-call's header, or `None` for a first call."""
    return {APPROVAL_REQUEST_HEADER: approval_request_id} if approval_request_id else None


def is_pending(answer: Any) -> bool:
    """The route gate's `202` (`core.approval_gate.pending_approval_body`), not a route's own answer."""
    return (isinstance(answer, dict) and answer.get("status") == "pending_approval"
            and "approval_request_id" in answer and "retry_with_header" in answer)


def relayed(tool: str, answer: Any) -> Any:
    """`answer` unchanged, unless it is the route's pending `202`: then the tool-side pending answer, so the result
    language adds `approval` with `call_again_with` (the route's own `approval` cannot name a tool to call)."""
    if not is_pending(answer):
        return answer
    action = answer.get("action")
    return {
        "approval_request_id": answer["approval_request_id"],
        "status": "pending_approval",
        "action": action,
        "hint": (f"{action} waits for the operator's approval in miWorkbench's approvals banner. Poll "
                 f"get_approval_status; once it is approved, call {tool} again with the same arguments and this "
                 "approval_request_id. Nothing has run yet."),
    }


def refused_recall(tool: str, approval_request_id: Optional[str], exc: BackendError) -> dict[str, Any]:
    """The answer to a re-call the route's gate refused to spend (409 with the approval's status, 404, 422 mismatch or
    not applicable); any other error, and every error of a first call, is re-raised unchanged."""
    if not approval_request_id:
        raise exc
    detail = exc.detail if isinstance(exc.detail, dict) else {}
    status = detail.get("status")
    if exc.status_code == 409 and status:
        hint = {"pending": "The operator has not decided yet. Call again later with the same approval_request_id.",
                "consumed": "This approval was already used. Call without approval_request_id to request a new one."
                }.get(str(status), f"Call {tool} without approval_request_id to request a new approval.")
        return {"approval_request_id": approval_request_id, "status": status, "reason": detail.get("reason"),
                "hint": hint}
    if exc.status_code == 404 and approval_request_id in str(exc.detail):  # `_get_or_404` names the id
        return {"approval_request_id": approval_request_id, "status": "not_found",
                "hint": f"No such approval. Call {tool} without approval_request_id to request one."}
    if exc.status_code == 422 and detail.get("code") == "approval_not_applicable":
        # Train W-ENH014c review: the route's arm says this call needs no approval NOW (what it acts on moved on, e.g.
        # an experiment no longer awaiting evaluation); the arguments are not wrong, so do not say they are.
        # ENH-015 helper A, item 7: an approval for exactly this call is closed by the route (`approval_closed`), so it
        # can never run later; one for another call is left as it was.
        if detail.get("approval_closed"):
            spent = ("The approval was for exactly this call, so it is now closed (status failed) and can never run "
                     "later; request a new one if the call needs one again.")
        else:
            spent = "The approval you sent is not for this call, so it was left as it was."
        return {"approval_request_id": approval_request_id, "status": "mismatch", "reason": exc.detail,
                "hint": "This call needs no approval now: what it acts on has moved on, or the call cannot run. Call "
                        f"without approval_request_id to read why. Nothing ran. {spent}"}
    if exc.status_code == 422 and detail.get("code") == "mismatch":
        return {"approval_request_id": approval_request_id, "status": "mismatch", "reason": exc.detail,
                "hint": "That approval is for other arguments or another action: an approval covers exactly the "
                        "payload it names. Call without approval_request_id to request one for these."}
    raise exc
