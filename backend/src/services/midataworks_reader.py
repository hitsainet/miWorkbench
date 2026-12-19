"""The backend's reads of miDataworks for J-Lens (052 FTDD TQ3, PD-052-12; FTID IC-2).

STANDALONE FIRST (memory: midataworks-standalone-first). miDataworks is ABSENT when `MIDATAWORKS_API_URL` is unset
(`midataworks_not_connected`, 503), UNREACHABLE when it is set and a call fails (`midataworks_unreachable`, 502), and
PRESENT otherwise. Every `jlens*` module imports this one INSIDE a function, never at module load
(FR-052.12; `test_jlens_standalone_imports.py`), so a standalone install never touches it.

Each read returns parsed JSON or raises `MidataworksUnavailable(code, status, message)`; routes map it with
`to_refusal()`. A 404 from miDataworks is `midataworks_not_found` (the version or set does not exist there), which is
neither "absent" nor "unreachable".
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

import httpx

from urllib.parse import quote

logger = logging.getLogger(__name__)

TIMEOUT_S = 10.0
MANIFEST_ROUTE = "/api/v1/versions/{version_id}/handoff-manifest"
VERSION_ROUTE = "/api/v1/versions/{version_id}"
SETS_ROUTE = "/api/v1/jlens/sets"
OVERLAP_ROUTE = "/api/v1/jlens/overlap"


class MidataworksUnavailable(Exception):
    """miDataworks could not answer this read: absent (503), unreachable (502) or the thing is not there (404)."""

    def __init__(self, code: str, status: int, message: str, facts: Optional[Dict[str, Any]] = None) -> None:
        super().__init__(message)
        self.code, self.status, self.message, self.facts = code, status, message, dict(facts or {})

    def to_refusal(self):
        from .jlens_gate import JLensRefusal

        return JLensRefusal(self.status, self.code, self.message, self.facts)


def base_url() -> Optional[str]:
    """The configured base URL, or None when miDataworks is absent."""
    from ..core.config import settings

    url = (getattr(settings, "midataworks_api_url", None) or "").strip().rstrip("/")
    return url or None


def is_present() -> bool:
    """Configured (the URL is set). Says nothing about reachability; a read decides that."""
    return base_url() is not None


def require_url() -> str:
    url = base_url()
    if url is None:
        raise MidataworksUnavailable(
            "midataworks_not_connected", 503,
            "miDataworks is not connected to this miWorkbench (MIDATAWORKS_API_URL is not set), so a miDataworks "
            "version cannot be read here. Fit from a dataset or inline prompts instead.")
    return url


async def _get(path: str, *, params: Optional[Dict[str, Any]] = None,
               transport: Optional[httpx.AsyncBaseTransport] = None) -> Any:
    base = require_url()
    try:
        async with httpx.AsyncClient(base_url=base, timeout=TIMEOUT_S, transport=transport) as client:
            response = await client.get(path, params={k: v for k, v in (params or {}).items() if v is not None})
    except httpx.HTTPError as exc:
        logger.info("miDataworks read %s failed: %s", path, type(exc).__name__)
        raise MidataworksUnavailable(
            "midataworks_unreachable", 502,
            f"miDataworks did not answer at {base} ({type(exc).__name__}); try again when it is up.") from exc
    if response.status_code == 404:
        raise MidataworksUnavailable("midataworks_not_found", 404, f"miDataworks has nothing at {path}",
                                     {"path": path})
    if response.status_code >= 400:
        raise MidataworksUnavailable(
            "midataworks_unreachable", 502,
            f"miDataworks answered {response.status_code} for {path}", {"status": response.status_code})
    try:
        return response.json()
    except ValueError as exc:
        raise MidataworksUnavailable("midataworks_unreachable", 502,
                                     f"miDataworks answered {path} with something that is not JSON") from exc


def _segment(value: str) -> str:
    """One path segment (review 052): a version id with `/` or `..` must not walk to another miDataworks route."""
    return quote(str(value), safe="")


async def get_manifest(version_id: str, *, transport: Optional[httpx.AsyncBaseTransport] = None) -> Any:
    """The version's handoff manifest (`midataworks.dataset-version/v1`), unvalidated."""
    return await _get(MANIFEST_ROUTE.format(version_id=_segment(version_id)), transport=transport)


async def get_version(version_id: str, *, transport: Optional[httpx.AsyncBaseTransport] = None) -> Any:
    return await _get(VERSION_ROUTE.format(version_id=_segment(version_id)), transport=transport)


async def list_jlens_sets(model_id: Optional[str] = None, set_kind: Optional[str] = None, *, page: int = 1,
                          limit: int = 50, transport: Optional[httpx.AsyncBaseTransport] = None) -> Any:
    """miDataworks' J-Lens sets (`GET /api/v1/jlens/sets`): `{"items": [...], "total", ...}`."""
    return await _get(SETS_ROUTE, params={"model_id": model_id, "set_kind": set_kind, "page": page, "limit": limit},
                      transport=transport)


async def get_jlens_set(version_id: str, *, transport: Optional[httpx.AsyncBaseTransport] = None) -> Any:
    """One J-Lens set (`GET /api/v1/jlens/sets/{id}`): marks per split with rows, overlap, caveats, latest publish."""
    return await _get(f"{SETS_ROUTE}/{_segment(version_id)}", transport=transport)


async def get_jlens_overlap(fit_version_id: str, eval_version_ids: Optional[List[str]] = None, *,
                            transport: Optional[httpx.AsyncBaseTransport] = None) -> Any:
    """miDataworks' overlap block for a fitting version (FR-052.10): `{"fit_version_id", "overlap": {...}}`."""
    return await _get(OVERLAP_ROUTE, params={"fit_version_id": fit_version_id,
                                             "eval_version_ids": eval_version_ids or None}, transport=transport)
