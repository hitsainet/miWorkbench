"""Deprecated routes answer `Deprecation: true` for their last release (PW3 FPRD Q-E3 (a); 047b FTDD TD-10).

Q-E3 (a): a route with no caller is marked first (`deprecated=True` on its decorator: OpenAPI `deprecated: true`, which
miAssist's reference OpenAPI copies), served one more release with this header, and removed in the next miWorkbench
train, as one breaking answers-contract revision with miAssist's re-pin in the same release round. A caller outside
the suite cannot be grepped (BRD R5); the warning release is its notice.

`DEPRECATED_ROUTES` names the routes marked now (none since the ENH-015 train), and `RETIRED_ROUTES` the routes that
went through it and were removed: ENH-014's ten (D4, D13; FR-3b.14, FR-3b.15), each with the route that stays. The
answers-contract writer accepts the removal of exactly the `RETIRED_ROUTES` rows (`contract_tools.Change.breaking`), and
`tests/unit/test_retired_routes_are_gone.py` holds the app to their absence.

This pure ASGI middleware adds the header to every answer of a route so marked, read from the matched route itself, so
the header and the OpenAPI flag cannot disagree. It never blocks, never raises and changes nothing else.
"""
from __future__ import annotations

import logging
from typing import Any, Awaitable, Callable

logger = logging.getLogger(__name__)

Scope = dict[str, Any]
ASGIApp = Callable[[Scope, Callable[..., Awaitable[Any]], Callable[..., Awaitable[Any]]], Awaitable[None]]

#: `(METHOD, full path template)` → the route that stays (or `None`): the routes marked `deprecated=True` now.
DEPRECATED_ROUTES: dict[tuple[str, str], str | None] = {}

#: ENH-014's ten, deprecated by PW3b (2026-11-30) and removed by the ENH-015 train (2026-12-01), per PW3 FR-3b.14 and
#: FR-3b.15: `(METHOD, full path template)` → the route that stays (or `None`).
RETIRED_ROUTES: dict[tuple[str, str], str | None] = {
    ("POST", "/api/v1/datasets"): None,  # A 45 (D4): no UI, tool or sibling; datasets come in by download
    ("POST", "/api/v1/cluster-profiles/export-bundle"): "GET /api/v1/cluster-profiles/{profile_id}/export",  # A 35
    ("DELETE", "/api/v1/datasets/{dataset_id}/tokenization"):
        "DELETE /api/v1/datasets/{dataset_id}/tokenizations/{tokenization_id}",  # A 52
    ("POST", "/api/v1/extractions/{extraction_id}/label"): "POST /api/v1/labeling",  # A 69
    ("POST", "/api/v1/features/{feature_id}/favorite"): "POST /api/v1/features/{feature_id}/star",  # A 78
    ("POST", "/api/v1/saes/delete"): "DELETE /api/v1/saes/{sae_id}",  # B 85
    ("PUT", "/api/v1/settings/bulk"): "PUT /api/v1/settings",  # B 98
    ("POST", "/api/v1/steering/compare"): "POST /api/v1/steering/async/compare",  # B 110
    ("POST", "/api/v1/steering/experiments/delete"): "DELETE /api/v1/steering/experiments/{experiment_id}",  # B 114
    ("POST", "/api/v1/steering/sweep"): "POST /api/v1/steering/async/sweep",  # B 117
}
#: NOT retired, against FR-3b.15's list (finding, 2026-11-30): `DELETE /task-queue/failed/{task_type}/{source_id}/dismiss`
#: (B 121) is not an alias of the POST. It UN-dismisses (`task_queue.undismiss_failed_operation`: "Dismissal must be
#: reversible"). It is `manage_failed_tasks(action="undismiss")` and the System Monitor's "Undo" since train W-ENH014b.

DEPRECATION_HEADER = (b"deprecation", b"true")


def _route_is_deprecated(scope: Scope) -> bool:
    effective = (scope.get("fastapi") or {}).get("effective_route_context")
    for candidate in (getattr(effective, "route", None), scope.get("route")):
        if candidate is not None and getattr(candidate, "deprecated", False):
            return True
    return False


class DeprecationHeaderMiddleware:
    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive, send) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return

        async def marked_send(message: dict[str, Any]) -> None:
            if message.get("type") == "http.response.start":
                try:
                    if _route_is_deprecated(scope):
                        headers = list(message.get("headers") or [])
                        headers.append(DEPRECATION_HEADER)
                        message = {**message, "headers": headers}
                except Exception as exc:  # noqa: BLE001 — a warning header never breaks an answer
                    logger.debug("deprecation middleware: %s", type(exc).__name__)
            await send(message)

        await self.app(scope, receive, marked_send)
