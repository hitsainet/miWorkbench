"""Response handling shared by every product client (Feature 034, FTDD §6.5).

Two defects in this server were the same defect in two clients: a timeout message that said
nothing (F20 R3-18) and a 2xx HTML page read as an empty success (F20 R3-17). Each was fixed in
`MiServerClient` and never carried to its siblings. Three clients now need both behaviours, so they
live here once, and each client calls them (asserted by AST in `test_miserver_client_extensions.py`).
"""

import json
from typing import Any

import httpx
from mcp.server.mcpserver.exceptions import ToolError


def timeout_detail(product_label: str, exc: Exception, method: str, path: str) -> str:
    """An agent-readable timeout message that says WHICH phase timed out.

    `str(exc)` on an httpx timeout is frequently empty. The phase is what matters: a connect
    timeout means the product was never reached, while a READ timeout on a POST means the request
    may already have committed server-side — an agent that retries it can double-apply.
    """
    detail = f"{product_label} request timed out ({type(exc).__name__}) on {method} {path}"
    if str(exc):
        detail += f": {exc}"
    if isinstance(exc, httpx.ReadTimeout):
        detail += (
            " — a read timeout means the request may already have been "
            "applied; check state before retrying."
        )
    return detail


def parse_body(response: httpx.Response) -> tuple[Any, bool]:
    """`(body, unparseable)`.

    `unparseable` separates "no body" from "a body that is not JSON". Collapsing the two is how a
    200 HTML splash page from a misrouted ingress reached an agent as `{}`: a successful, empty
    answer to "what is steering right now?".
    """
    if not response.content:
        return None, False
    try:
        return response.json(), False
    except (json.JSONDecodeError, UnicodeDecodeError):
        return None, True


def non_json_2xx_detail(product_label: str, path: str) -> str:
    """The refusal text for a 2xx whose body is not JSON. Never an empty success."""
    return (
        f"{product_label} returned non-JSON content from {path} — the response did not come "
        "from the API (a misrouted ingress or a proxy error page). This is NOT an empty "
        "result: do not read it as 'nothing is configured'."
    )


def refuse_unsafe_path(product_label: str, method: str, path: str) -> None:
    """Refuse a request path that would not reach the route its tool names (train W-6 review, F1), before anything
    is sent.

    Tools interpolate the ids an agent passes straight into the path (`f"/api/saes/{sae_id}/detach"`), and httpx
    resolves dot segments and splits off a query or a fragment before it sends: `sae_id="../circuits/c/activate#"`
    sent `POST /api/circuits/c/activate`, `cluster_id="../probes/events#"` with an acknowledged delete sent `DELETE
    /api/probes/events`. Any tool with an id in its path was a request to any route of that app, past the tool's own
    checks (an acknowledgement, a scope, a refusal). No id any app issues contains `?` or `#` or is `.` or `..`;
    queries go in `params`. The error is the contract's `invalid_arguments` (`result_language.classify`)."""
    segments = path.split("/")
    if "?" in path or "#" in path or any(seg in (".", "..") for seg in segments):
        error = ToolError(
            f"an argument would change which {product_label} route is called ({method} {path!r}): an id may not be "
            "'.' or '..' or contain '?' or '#'. Nothing was sent.")
        error.code = "invalid_arguments"  # type: ignore[attr-defined]
        raise error
