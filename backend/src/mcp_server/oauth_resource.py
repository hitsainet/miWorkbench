"""The MCP pod as an OAuth protected resource (ENH-015 FR-1, FR-2, FR-12, FR-15, FR-18; FTDD 049 §2.4).

`OAuthBearerMiddleware` is what `build_http_app` adds in front of the streamable-HTTP app. Per request:

* `/health` is open (it carries the `legacy_mcp_token` block, FR-18);
* the PRM (`/.well-known/oauth-protected-resource/mcp` and its root alias) is open on an OAuth origin, 404 elsewhere;
* the static `MCP_AUTH_TOKEN` (D5's window, FR-18) is accepted on every host and counted per (peer, User-Agent);
* `mwb_at_…` (access token) and `mwb_ck_…` (per-client key) are checked at the backend's introspection route
  (`/internal/mcp-auth/introspect`, routed by no Ingress) on EVERY request: no positive cache, so a revoke holds at
  the next call (FR-15). The pod sends the token's sha256, never the token. A backend it cannot reach answers 503:
  a check that cannot run lets nothing through;
* anything else is 401 with the contract's exact `WWW-Authenticate` (`www_authenticate`): `no_credential` or
  `invalid_token` naming `{origin}/.well-known/oauth-protected-resource/mcp`, or `Bearer realm="miworkbench"` on a
  Host that is not an OAuth origin.

The origin is the `Host` header looked up in `src.core.mcp_oauth_origins`; `X-Forwarded-*` is never read.
The pod has no database (memory `mcp-server-is-a-separate-deployment`): the legacy counts wait in `LegacyTokenState`
and `/health` pushes them to the backend (`/internal/mcp-auth/legacy-uses`), which persists them and answers the
snapshot `/health` serves, plus what is not pushed yet.
"""
from __future__ import annotations

import asyncio
import hashlib
import hmac
import logging
import re
import threading
from datetime import datetime, timedelta, timezone
from typing import Any, Optional

import httpx
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse

from src.core import mcp_oauth_origins as origins
from src.core.mcp_client_source import client_source

logger = logging.getLogger(__name__)

INTROSPECT_PATH = "/internal/mcp-auth/introspect"
LEGACY_USES_PATH = "/internal/mcp-auth/legacy-uses"
HEALTH_PATH = "/health"
INTROSPECT_TIMEOUT_S = 5.0
PUSH_INTERVAL_S = 60.0
PUSH_TIMEOUT_S = 10.0
LEGACY_IN_USE_HORIZON = timedelta(seconds=2_592_000)
#: D5: 30 days after the last app ships; null until that date is set (BRD P4).
WINDOW_ENDS_ON: Optional[str] = None

ACCESS_RE = re.compile(rf"^{origins.TOKEN_PREFIX}_at_[A-Za-z0-9_-]{{43}}$")
KEY_RE = re.compile(rf"^{origins.TOKEN_PREFIX}_ck_[A-Za-z0-9_-]{{43}}$")


def _iso(t: datetime) -> str:
    return t.astimezone(timezone.utc).isoformat()


def www_authenticate(kind: str, origin: Optional[origins.Origin]) -> str:
    """contract `www_authenticate`: exact strings, parameters in this order."""
    if origin is None:
        return f'Bearer realm="{origins.APP_ID}"'
    if kind == "invalid_token":
        return f'Bearer error="invalid_token", resource_metadata="{origin.prm_url}", scope="full"'
    return f'Bearer resource_metadata="{origin.prm_url}", scope="full"'


def protected_resource_metadata(origin: origins.Origin) -> dict[str, Any]:
    return {"resource": origin.resource, "authorization_servers": [origin.issuer], "scopes_supported": ["full"],
            "bearer_methods_supported": ["header"], "resource_name": "miWorkbench MCP server"}


class BackendAuthClient:
    """The pod's two calls to the backend's internal routes (`MIWORKBENCH_API_URL`, the cluster Service)."""

    def __init__(self, base_url: str, transport: Optional[httpx.AsyncBaseTransport] = None):
        self._client = httpx.AsyncClient(base_url=base_url.rstrip("/"), transport=transport,
                                         timeout=INTROSPECT_TIMEOUT_S)

    async def introspect(self, body: dict[str, Any]) -> dict[str, Any]:
        r = await self._client.post(INTROSPECT_PATH, json=body)
        r.raise_for_status()
        return r.json()

    async def push_legacy(self, body: dict[str, Any]) -> dict[str, Any]:
        r = await self._client.post(LEGACY_USES_PATH, json=body, timeout=PUSH_TIMEOUT_S)
        r.raise_for_status()
        return r.json()

    async def aclose(self) -> None:
        await self._client.aclose()


class LegacyTokenState:
    """FR-18: static-token uses, kept until the backend has them, and the backend's last snapshot."""

    def __init__(self, accepted: bool):
        self.accepted = accepted
        self._lock = threading.Lock()
        self.pending: dict[tuple[str, str], dict[str, Any]] = {}
        self.snapshot: Optional[dict[str, Any]] = None
        self.started = datetime.now(timezone.utc)
        self.client: Optional[BackendAuthClient] = None
        self.last_attempt: Optional[float] = None
        self.task: Optional[asyncio.Task] = None

    def record(self, source: str, user_agent: str) -> None:
        now = datetime.now(timezone.utc)
        key = (source[:64], user_agent[:400])
        with self._lock:
            held = self.pending.get(key)
            if held is None:
                self.pending[key] = {"source_address": key[0], "user_agent": key[1], "count": 1,
                                     "first_used_at": now, "last_used_at": now}
            else:
                held["count"] += 1
                held["last_used_at"] = now

    def health(self) -> dict[str, Any]:
        """`LegacyMcpTokenHealth`: the persisted snapshot plus the uses not pushed yet. Never any part of the token."""
        with self._lock:
            snap = self.snapshot or {"count": 0, "counting_since": _iso(self.started), "last_used_at": None,
                                     "sources": []}
            sources = {(s["source_address"], s["user_agent"]): dict(s) for s in snap.get("sources", [])}
            last = snap.get("last_used_at")
            count = int(snap.get("count", 0))
            for key, use in self.pending.items():
                count += use["count"]
                held = sources.get(key)
                if held is None:
                    sources[key] = {"source_address": key[0], "user_agent": key[1], "count": use["count"],
                                    "first_used_at": _iso(use["first_used_at"]),
                                    "last_used_at": _iso(use["last_used_at"])}
                else:
                    held["count"] += use["count"]
                    held["last_used_at"] = max(held["last_used_at"], _iso(use["last_used_at"]))
                last = max(filter(None, [last, _iso(use["last_used_at"])]))
        in_use = False
        if last is not None:
            in_use = datetime.fromisoformat(last) > datetime.now(timezone.utc) - LEGACY_IN_USE_HORIZON
        ordered = sorted(sources.values(), key=lambda s: s["last_used_at"], reverse=True)[:50]
        return {"accepted": self.accepted, "in_use": in_use, "count": count,
                "counting_since": snap.get("counting_since") or _iso(self.started), "last_used_at": last,
                "window_ends_on": WINDOW_ENDS_ON, "sources": ordered}

    def schedule(self) -> Optional[asyncio.Task]:
        """`/health` calls this: one background push when due (every PUSH_INTERVAL_S, or before the first snapshot)."""
        if self.client is None or (self.task is not None and not self.task.done()):
            return None
        loop = asyncio.get_running_loop()
        if self.snapshot is not None and self.last_attempt is not None \
                and loop.time() - self.last_attempt < PUSH_INTERVAL_S:
            return None
        self.last_attempt = loop.time()
        self.task = asyncio.create_task(self.push(), name="legacy-mcp-token-push")
        return self.task

    async def push(self) -> bool:
        with self._lock:
            sent = {k: dict(v) for k, v in self.pending.items()}
        body = {"uses": [{**u, "first_used_at": _iso(u["first_used_at"]), "last_used_at": _iso(u["last_used_at"])}
                         for u in sent.values()]}
        try:
            snapshot = await self.client.push_legacy(body)  # type: ignore[union-attr]
        except Exception as exc:  # noqa: BLE001 — kept pending, retried at the next due push
            logger.warning("legacy MCP token push failed (%s); %d source(s) kept pending", type(exc).__name__,
                           len(sent))
            return False
        with self._lock:
            # What was sent is now in the snapshot; uses recorded during the push stay pending.
            for key, use in sent.items():
                held = self.pending.get(key)
                if held is None:
                    continue
                held["count"] -= use["count"]
                if held["count"] <= 0:
                    del self.pending[key]
            self.snapshot = snapshot
        return True


class OAuthBearerMiddleware(BaseHTTPMiddleware):
    """ENH-015: the static token, per-client keys and OAuth access tokens; the contract's 401s; the PRM."""

    def __init__(self, app: Any, token: str, state: LegacyTokenState, client: BackendAuthClient,
                 table: Optional[dict[str, origins.Origin]] = None):
        super().__init__(app)
        self._token = token
        self._state = state
        self._client = client
        self._table = origins.load() if table is None else table

    def _deny(self, kind: str, origin: Optional[origins.Origin]) -> JSONResponse:
        return JSONResponse({"detail": "Invalid or missing bearer token"}, status_code=401,
                            headers={"WWW-Authenticate": www_authenticate(kind, origin)})

    async def dispatch(self, request: Request, call_next):
        path = request.url.path
        if path == HEALTH_PATH:
            return await call_next(request)
        origin = origins.origin_for(request.headers.get("host"), self._table)
        if path in (origins.PRM_PATH, origins.PRM_ALIAS_PATH) and request.method in ("GET", "HEAD"):
            if origin is None:
                return JSONResponse({"detail": "not an OAuth origin"}, status_code=404)
            return JSONResponse(protected_resource_metadata(origin))
        header = request.headers.get("authorization", "")
        if not header.lower().startswith("bearer "):
            return self._deny("no_credential", origin)
        provided = header[7:].strip()
        if not provided:
            return self._deny("no_credential", origin)
        # ENH015-F7-CFIP: the same address rule as the OAuth routes ("last seen from", legacy-token sources).
        source = client_source(request.client.host if request.client else None, request.headers)
        user_agent = request.headers.get("user-agent", "")
        # The static token (FR-18): UTF-8 bytes, constant time (MIS-E2E-117: a non-ASCII token must not 500).
        if self._token and hmac.compare_digest(provided.encode("utf-8"), self._token.encode("utf-8")):
            self._state.record(source, user_agent)
            return await call_next(request)
        kind = "access_token" if ACCESS_RE.match(provided) else "client_key" if KEY_RE.match(provided) else None
        if kind is None:
            return self._deny("invalid_token", origin)
        body = {"token_sha256": hashlib.sha256(provided.encode("ascii")).hexdigest(), "kind": kind,
                "resource": origin.resource if origin is not None else None,
                "source_address": source, "user_agent": user_agent[:400]}
        try:
            answer = await self._client.introspect(body)
        except Exception as exc:  # noqa: BLE001 — a check that cannot run lets nothing through
            logger.warning("token introspection failed (%s); refusing the request", type(exc).__name__)
            return JSONResponse({"unavailable": "miworkbench",
                                 "reason": "the credential check could not reach the backend"}, status_code=503)
        if answer.get("active") is not True:
            return self._deny("invalid_token", origin)
        return await call_next(request)
