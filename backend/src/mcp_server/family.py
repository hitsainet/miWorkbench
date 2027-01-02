"""The argument check every family tool runs before it sends anything (ENH-014 PW3 FR-3.0.1; FPRD Q-B1 (a)).

A family tool is one MCP tool per resource family with a required `action` enum (D17 item 1). Its input schema is
flat: the arguments only some actions use are optional at the top level. So the schema cannot say which arguments an
action takes; this check does. An argument the chosen action does not use, or one it needs and was not given, is
refused with nothing sent:

    {"refused": "argument_not_for_action" | "argument_missing_for_action", "action", "argument", "message"}

Each action's route stays a literal at its call site in the tool (the route walker, `route_map.py`, reads it there);
this module holds no paths. Leaf module: standard library only (the MCP pod imports no backend code).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Optional

NOT_FOR_ACTION = "argument_not_for_action"
MISSING_FOR_ACTION = "argument_missing_for_action"
NOT_ACKNOWLEDGED = "not_acknowledged"


@dataclass(frozen=True)
class ActionSpec:
    """The arguments one action takes: `required` must be given, `optional` may be."""

    required: tuple[str, ...] = ()
    optional: tuple[str, ...] = ()

    @property
    def allowed(self) -> frozenset[str]:
        return frozenset(self.required) | frozenset(self.optional)


def spec(*required: str, optional: tuple[str, ...] = ()) -> ActionSpec:
    return ActionSpec(tuple(required), tuple(optional))


def given(arguments: Mapping[str, Any]) -> dict[str, Any]:
    """The arguments a caller actually set: `None` is "not given", and so is a `False` acknowledgement (its default)."""
    return {k: v for k, v in arguments.items() if v is not None and not (k.startswith("acknowledge_") and v is False)}


def check(tool: str, action: str, arguments: Mapping[str, Any],
          specs: Mapping[str, ActionSpec]) -> Optional[dict[str, Any]]:
    """The refusal for `arguments` (every tool argument but `action`) under `action`, or `None` when they fit."""
    action_spec = specs[action]
    sent = given(arguments)
    for name in sorted(sent):
        if name not in action_spec.allowed:
            return {"refused": NOT_FOR_ACTION, "action": action, "argument": name,
                    "message": f"{tool}(action={action!r}) does not use `{name}`. Nothing was sent. It takes: "
                               f"{', '.join(sorted(action_spec.allowed)) or 'no other argument'}."}
    for name in action_spec.required:
        if name not in sent:
            return {"refused": MISSING_FOR_ACTION, "action": action, "argument": name,
                    "message": f"{tool}(action={action!r}) needs `{name}`. Nothing was sent."}
    return None


def not_acknowledged(tool: str, action: str, argument: str, what: str) -> dict[str, Any]:
    """D14 class 3: a recreatable delete or a live change needs its acknowledgement argument; nothing was sent."""
    return {"refused": NOT_ACKNOWLEDGED, "action": action, "argument": argument,
            "message": f"{tool}(action={action!r}) {what}. Nothing was sent. Pass {argument}=true to go ahead."}


def relay_route_pending(value: Any) -> Any:
    """A class 1 or 2 action's route answer, relayed (Q-C1 (a): the ROUTE gates the MCP pod too, files the approval
    and answers 202). The route answers its REST form, whose `approval` names a header re-call
    (`retry_with_header`) and no `call_again_with`; that object is dropped here so the result language
    (`result_language.add_approval`) builds the MCP form, `call_again_with` this tool with its arguments plus
    `approval_request_id`. Any other answer passes through unchanged. Every gated family tool calls this on its gated
    actions (`test_result_language_approval.py::test_the_gated_set_is_derived` reads the calls)."""
    if not isinstance(value, dict) or "approval_request_id" not in value:
        return value
    approval = value.get("approval")
    if not isinstance(approval, dict) or approval.get("then") != "call_again_with" or "call_again_with" in approval:
        return value
    return {k: v for k, v in value.items() if k != "approval"}
