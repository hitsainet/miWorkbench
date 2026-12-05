"""
miWorkbench settings an agent may change (category: settings; ENH-014 PW3b, FR-3b.10; sweep rows B 94, 96, 97, 102).

`manage_setting` writes or deletes ONE non-secret setting — the keys the Settings page's Endpoints, Labeling and
Storage tabs save. Its `key` is an enum of those keys (plus the saved-endpoint pattern), so no secret can be named:
the provider keys, the Hub token, the key's host binding and the PIN are not in the schema, and the backend's
`AGENT_REFUSED_KEYS` refuses them to any agent anyway (D1's rule; `endpoints/settings.py`). Runtime environment
settings are `get_environment_settings`' and the operator's (Feature 036).

**The five checkpoint-pruning keys wait for the operator.** They decide what the daily sweep deletes later, with no
approval of its own (PW3 Q-C2 row 10, D14 class 2), so the ROUTE files an approval for any agent's write or delete of
one and answers it pending (`set_checkpoint_prune_policy`). Re-call with the same arguments plus the
`approval_request_id` once the operator approves; the route spends it once, for exactly that key and value.
"""

from urllib.parse import quote
from typing import Annotated, Any, Literal, Optional, Union

from mcp.server.mcpserver import MCPServer
from pydantic import Field

from src.core import approval_payload

from .. import family
from ..tool_classes import action_specs
from ..client import MiWorkbenchClient
from ..config import MCPSettings

#: Each settable key and the category the Settings page stores it under (`components/panels/SettingsPanel.tsx`:
#: Endpoints `endpoints`, Labeling `labeling`, Storage `general`).
LABELING_KEYS = ("labeling_default_batch_size", "labeling_default_max_examples", "enhanced_labeling_method",
                 "enhanced_labeling_openai_model", "enhanced_labeling_max_workers")
PRUNE_KEYS = ("checkpoint_prune_enabled", "checkpoint_prune_dry_run", "checkpoint_prune_keep_last",
              "checkpoint_prune_keep_best", "checkpoint_prune_min_age_hours")
ENDPOINT_PREFIX = "endpoint:"
CATEGORY_OF = {"openai_compatible_model": "endpoints", **{k: "labeling" for k in LABELING_KEYS},
               **{k: "general" for k in PRUNE_KEYS}}

NamedKey = Literal[
    "openai_compatible_model",
    "labeling_default_batch_size", "labeling_default_max_examples", "enhanced_labeling_method",
    "enhanced_labeling_openai_model", "enhanced_labeling_max_workers",
    "checkpoint_prune_enabled", "checkpoint_prune_dry_run", "checkpoint_prune_keep_last",
    "checkpoint_prune_keep_best", "checkpoint_prune_min_age_hours",
]
EndpointKey = Annotated[str, Field(pattern=r"^endpoint:https?://[^\s]+$", max_length=255)]

#: Derived from the rows in `tool_classes.ACTION_CLASSES` (ENH-015 item A: one table).
SPECS = action_specs("manage_setting")


def stored_value(key: str, value: str) -> str:
    """What the Settings page would store: a saved endpoint is `{"url", "label"}` JSON (`SettingsPanel.tsx`
    `handleAdd`), where `value` is the label; every other key stores `value` as it is."""
    if key.startswith(ENDPOINT_PREFIX):
        import json

        return json.dumps({"url": key[len(ENDPOINT_PREFIX):], "label": value})
    return value


def register(mcp: MCPServer, client: MiWorkbenchClient, settings: MCPSettings) -> None:
    @mcp.tool()
    async def manage_setting(
        action: Annotated[Literal["set", "delete"], Field(description="set (create or replace) or delete (back to the default)")],
        key: Annotated[Optional[Union[NamedKey, EndpointKey]], Field(description=(
            "A non-secret setting: a saved judge endpoint `endpoint:<url>`; `openai_compatible_model`; the labeling "
            "defaults (labeling_default_batch_size, labeling_default_max_examples, enhanced_labeling_method, "
            "enhanced_labeling_openai_model, enhanced_labeling_max_workers); or the checkpoint-pruning policy "
            "(checkpoint_prune_enabled, _dry_run, _keep_last, _keep_best, _min_age_hours: these wait for the "
            "operator's approval). Secrets are not settable here"))] = None,
        value: Annotated[Optional[str], Field(description=(
            "set: the value as the Settings page stores it ('true'/'false' for a switch, a number as text); for "
            "`endpoint:<url>`, the endpoint's label"), min_length=1)] = None,
        approval_request_id: Annotated[Optional[str], Field(description=(
            "A checkpoint-pruning key only: the id the first call answered, once the operator approved it"))] = None,
    ) -> Any:
        """Set or delete one non-secret miWorkbench setting, as the Settings page does. A checkpoint-pruning key's
        first call answers a pending approval (nothing is written); re-call with `approval_request_id` once the
        operator approves. Deleting a key returns it to its default (pruning off, dry run on)."""
        refusal = family.check("manage_setting", action, {
            "key": key, "value": value, "approval_request_id": approval_request_id}, SPECS)
        if refusal is not None:
            return refusal
        headers = None
        if approval_request_id is not None:
            headers = {approval_payload.APPROVAL_REQUEST_HEADER: approval_request_id}
        if action == "set":
            category = "endpoints" if key.startswith(ENDPOINT_PREFIX) else CATEGORY_OF[key]
            body = {"key": key, "value": stored_value(key, value), "is_sensitive": False, "category": category}
            return family.relay_route_pending(await client.put("/settings", json_body=body, headers=headers))
        # PW3B-D2 (train W-ENH014b): the key is percent-encoded as the Settings page encodes it, so a saved endpoint
        # `endpoint:<url>` (its `/`, and any `?` or `#` in the URL) reaches `DELETE /settings/{key:path}` whole.
        return family.relay_route_pending(await client.delete(f"/settings/{quote(key, safe='')}", headers=headers))
