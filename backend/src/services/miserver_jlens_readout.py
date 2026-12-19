"""miWorkbench's reads of miServer's J-Lens surface, for the consumer checks (ENH-016 053, FR-8; D25; PD-053-7).

miWorkbench PULLS (ENH-005 D16): a GET of miServer's lens list and one lens, and its readout POST, which stores nothing
on miServer's side. Every function answers `Unknown(reason)` on any failure (never an empty answer a caller could read
as "no lens" or "no tokens"), and `NotConfigured` when `MISERVER_API_URL` is unset, a normal and complete state
(standalone first).

⚠ THE ROUTE NAMES ARE miServer's (046 FR-046.14 to FR-046.19), module constants pinned against miServer's own
`app.openapi()` by `tests/unit/test_jlens_consumer_checks.py::test_readout_route_pinned_against_miserver_openapi`
(skips loudly without the sibling checkout; fails under `MIWORKBENCH_REQUIRE_CROSS_REPO_CHECKS=1`).
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Union

import httpx

from .miserver_read import NotConfigured, Unknown, _client, _unwrap, base_url

#: miServer 046 FR-046.19: one readout through a mounted lens (`JLensReadoutRequest` → `JLensReadout`).
READOUT_ROUTE = "/api/jlens/readout"
#: miServer 046 FR-046.3: the lens list (`JLensList`, each a `JLensDetail`).
LENSES_ROUTE = "/api/jlens/lenses"
#: miServer's OpenAPI document (for its version).
OPENAPI_ROUTE = "/openapi.json"

READOUT_TIMEOUT = httpx.Timeout(120.0, connect=5.0)
LIST_TIMEOUT = httpx.Timeout(10.0, connect=3.0)

NOT_CONFIGURED = "miServer is not connected (MISERVER_API_URL is not set on the miWorkbench backend)"


def _get(path: str, timeout: httpx.Timeout = LIST_TIMEOUT, **params: Any) -> Union[Any, Unknown, NotConfigured]:
    client = _client(timeout)
    if client is None:
        return NotConfigured(NOT_CONFIGURED)
    try:
        with client:
            response = client.get(path, params=params or None)
    except httpx.HTTPError as exc:
        return Unknown(f"miServer at {base_url()} could not be reached ({type(exc).__name__})")
    if response.status_code >= 400:
        return Unknown(f"miServer answered {response.status_code} for {path}")
    try:
        return _unwrap(response.json())
    except ValueError:
        return Unknown(f"miServer's answer for {path} was not JSON")


def find_lens(lens_sha256: str) -> Union[Optional[Dict[str, Any]], Unknown, NotConfigured]:
    """miServer's lens holding THESE bytes: the one whose `lens_sha256` (or, for a handoff, `workbench_lens_sha256`)
    equals ours. None when miServer has none."""
    body = _get(LENSES_ROUTE)
    if isinstance(body, (Unknown, NotConfigured)):
        return body
    rows = body.get("lenses") if isinstance(body, dict) else body
    if isinstance(body, dict) and rows is None:
        rows = body.get("items")
    if not isinstance(rows, list):
        return Unknown("miServer's lens list had an unexpected shape")
    for row in rows:
        if isinstance(row, dict) and lens_sha256 in (row.get("lens_sha256"), row.get("workbench_lens_sha256")):
            return row
    return None


def version() -> Optional[str]:
    """miServer's version as its OpenAPI document states it; None when it cannot be read."""
    body = _get(OPENAPI_ROUTE)
    if isinstance(body, dict):
        info = body.get("info")
        if isinstance(info, dict) and info.get("version"):
            return str(info["version"])
    return None


def readout(lens_id: str, text: str, *, layers: Optional[Sequence[int]] = None, top_n: int = 8,
            types: Sequence[str] = ("jacobian", "logit")) -> Union[Dict[str, Any], Unknown, NotConfigured]:
    """One readout through miServer's mounted lens: its `JLensReadout` (meta, positions)."""
    client = _client(READOUT_TIMEOUT)
    if client is None:
        return NotConfigured(NOT_CONFIGURED)
    body: Dict[str, Any] = {"lens_id": lens_id, "text": text, "top_n": int(top_n), "types": list(types)}
    if layers is not None:
        body["layers"] = [int(layer) for layer in layers]
    try:
        with client:
            response = client.post(READOUT_ROUTE, json=body)
    except httpx.HTTPError as exc:
        return Unknown(f"miServer at {base_url()} could not be reached ({type(exc).__name__})")
    if response.status_code >= 400:
        return Unknown(f"miServer answered {response.status_code} to the readout: {response.text[:300]}")
    try:
        answer = _unwrap(response.json())
    except ValueError:
        return Unknown("miServer's readout was not JSON")
    if not isinstance(answer, dict) or "positions" not in answer or "meta" not in answer:
        return Unknown("miServer's readout had an unexpected shape")
    return answer


def last_position_tops(answer: Dict[str, Any]) -> Dict[str, Dict[int, List[str]]]:
    """``{type: {layer: top tokens}}`` at the LAST position of a readout in the shared wire format (miServer's
    `positions` or miWorkbench's `tokens`; both carry `results[type, top_tokens]` per layer in `layers_by_type`
    order)."""
    meta = answer.get("meta") or {}
    positions = answer.get("positions") or answer.get("tokens") or []
    if not positions:
        return {}
    last = positions[-1]
    out: Dict[str, Dict[int, List[str]]] = {}
    for result in last.get("results") or []:
        kind = str(result.get("type"))
        layers = (meta.get("layers_by_type") or {}).get(kind) or []
        out[kind] = {int(layer): list(tokens) for layer, tokens in zip(layers, result.get("top_tokens") or [])}
    return out
