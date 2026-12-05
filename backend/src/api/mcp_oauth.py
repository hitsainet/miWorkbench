"""ENH-015 (FTDD 049 §2.3; P0 §4): the authorization server's routes, served by the backend at the ROOT of each https
MCP host, plus the two app-internal routes the MCP pod calls.

Client-facing (routed on `mcp-workbench.hitsai.net` only, by `miworkbench-mcp-oauth-ingress` in `k8s/base/mcp.yaml`):
`GET /.well-known/oauth-authorization-server`, `POST /register`, `GET /authorize`, `GET /authorize/status`,
`GET /authorize/continue`, `POST /token`, `POST /revoke`. The origin is the request's `Host` looked up in
`src.core.mcp_oauth_origins`; a Host that is not an OAuth origin answers 404 and nothing runs. `X-Forwarded-*` is never
used to decide anything (the waiting page shows `X-Forwarded-For` as a display hint only).

App-internal (routed by NO Ingress, pinned by `test_mcp_oauth_wiring.py`): `POST /internal/mcp-auth/introspect` and
`POST /internal/mcp-auth/legacy-uses`.

Removing `app.include_router(mcp_oauth.router)` in `src/main.py` fails `test_mcp_oauth_wiring.py` and every
conformance case.
"""
from __future__ import annotations

import html
import json
import logging
from datetime import datetime
from typing import Any, Optional

from fastapi import APIRouter, Depends, Request
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse, Response
from pydantic import BaseModel, Field
from sqlalchemy.ext.asyncio import AsyncSession

from src.core.deps import get_db
from src.core.mcp_client_source import client_source
from src.core.mcp_oauth_origins import APP_ID, Origin, origin_for
from src.services.mcp_client_auth import service
from src.services.mcp_client_auth.service import OAuthError, RedirectError

logger = logging.getLogger(__name__)

router = APIRouter(tags=["mcp-oauth"])

NO_STORE = {"Cache-Control": "no-store", "Pragma": "no-cache"}

PATH_METADATA = "/.well-known/oauth-authorization-server"
PATH_REGISTER = "/register"
PATH_AUTHORIZE = "/authorize"
PATH_POLL = "/authorize/status"
PATH_CONTINUE = "/authorize/continue"
PATH_TOKEN = "/token"
PATH_REVOKE = "/revoke"
PATH_INTROSPECT = "/internal/mcp-auth/introspect"
PATH_LEGACY_USES = "/internal/mcp-auth/legacy-uses"


class NotAnOrigin(Exception):
    pass


def request_origin(request: Request) -> Origin:
    origin = origin_for(request.headers.get("host"))
    if origin is None:
        raise NotAnOrigin()
    return origin


def source_of(request: Request) -> str:
    """The client's address for the per-source limits and the approval card (ENH015-F7-CFIP, operator 2026-12-02):
    the suite rule in `src.core.mcp_client_source` (trusted proxy peer, then X-Real-IP, then CF-Connecting-IP only
    from the tunnel host). No `X-Forwarded-*` header is ever trusted."""
    return client_source(request.client.host if request.client else None, request.headers)


def _error(exc: OAuthError) -> JSONResponse:
    return JSONResponse(exc.body(), status_code=exc.status, headers={**NO_STORE, **exc.headers})


def _not_found() -> JSONResponse:
    return JSONResponse({"error": "invalid_request", "error_description": "this host is not an OAuth origin"},
                        status_code=404)


# ── metadata (FR-3) ──────────────────────────────────────────────────────────────────────────────────────────────

class McpOAuthAuthorizationServerMetadata(BaseModel):
    issuer: str
    authorization_endpoint: str
    token_endpoint: str
    registration_endpoint: str
    revocation_endpoint: str
    scopes_supported: list[str]
    response_types_supported: list[str]
    grant_types_supported: list[str]
    token_endpoint_auth_methods_supported: list[str]
    revocation_endpoint_auth_methods_supported: list[str]
    code_challenge_methods_supported: list[str]
    authorization_response_iss_parameter_supported: bool
    client_id_metadata_document_supported: bool
    service_documentation: str


def metadata_for(origin: Origin) -> dict[str, Any]:
    i = origin.issuer
    return {
        "issuer": i,
        "authorization_endpoint": i + PATH_AUTHORIZE,
        "token_endpoint": i + PATH_TOKEN,
        "registration_endpoint": i + PATH_REGISTER,
        "revocation_endpoint": i + PATH_REVOKE,
        "scopes_supported": ["full"],
        "response_types_supported": ["code"],
        "grant_types_supported": ["authorization_code", "refresh_token"],
        "token_endpoint_auth_methods_supported": ["none"],
        "revocation_endpoint_auth_methods_supported": ["none"],
        "code_challenge_methods_supported": ["S256"],
        "authorization_response_iss_parameter_supported": True,
        "client_id_metadata_document_supported": False,
        "service_documentation": "https://hitsai.net/",
    }


@router.get(PATH_METADATA, response_model=McpOAuthAuthorizationServerMetadata,
            summary="OAuth authorization server metadata (RFC 8414) for this MCP host")
async def authorization_server_metadata(request: Request):
    try:
        origin = request_origin(request)
    except NotAnOrigin:
        return _not_found()
    return JSONResponse(metadata_for(origin))


# ── registration (FR-4, FR-5) ────────────────────────────────────────────────────────────────────────────────────

class McpOAuthRegistrationAnswer(BaseModel):
    client_id: str
    client_id_issued_at: int
    client_name: str
    redirect_uris: list[str]
    grant_types: list[str]
    response_types: list[str]
    token_endpoint_auth_method: str
    scope: str


@router.post(PATH_REGISTER, status_code=201, response_model=McpOAuthRegistrationAnswer,
             summary="Dynamic client registration (RFC 7591): a public client, no secret")
async def register(request: Request, db: AsyncSession = Depends(get_db)):
    try:
        request_origin(request)
    except NotAnOrigin:
        return _not_found()
    try:
        body = json.loads(await request.body() or b"null")
    except (ValueError, UnicodeDecodeError):
        body = None
    try:
        answer = await service.register(db, body, source_of(request))
    except OAuthError as exc:
        return _error(exc)
    return JSONResponse(answer, status_code=201, headers=NO_STORE)


# ── authorize (FR-6 – FR-9) ──────────────────────────────────────────────────────────────────────────────────────

class McpOAuthAuthorizePendingAnswer(BaseModel):
    handle: str
    approval_id: str
    status: str
    expires_at: str
    decide_in: str


class McpOAuthAuthorizeStatusAnswer(BaseModel):
    status: str
    expires_at: str
    decide_in: str


def _wants_json(request: Request) -> bool:
    accept = request.headers.get("accept", "")
    return "application/json" in accept and "text/html" not in accept


@router.get(PATH_AUTHORIZE, status_code=202, response_model=McpOAuthAuthorizePendingAnswer,
            summary="Start an authorization: files one client-connection request in Approvals and waits")
async def authorize(request: Request, db: AsyncSession = Depends(get_db)):
    try:
        origin = request_origin(request)
    except NotAnOrigin:
        return _not_found()
    try:
        filed = await service.authorize(db, origin, list(request.query_params.multi_items()), source_of(request),
                                        request.headers.get("user-agent", ""),
                                        request.headers.get("x-forwarded-for"))
    except OAuthError as exc:
        return _error(exc)
    except RedirectError as exc:
        return RedirectResponse(exc.location(), status_code=302, headers=NO_STORE)
    if _wants_json(request):
        return JSONResponse(filed.answer, status_code=202, headers=NO_STORE)
    return HTMLResponse(waiting_page(origin, filed), status_code=200, headers=NO_STORE)


@router.get(PATH_POLL, response_model=McpOAuthAuthorizeStatusAnswer,
            summary="The waiting page's poll: pending, approved, denied, expired or completed")
async def authorize_status(request: Request, handle: Optional[str] = None, db: AsyncSession = Depends(get_db)):
    try:
        origin = request_origin(request)
    except NotAnOrigin:
        return _not_found()
    try:
        return JSONResponse(await service.status(db, origin, handle), headers=NO_STORE)
    except OAuthError as exc:
        return _error(exc)


@router.get(PATH_CONTINUE, status_code=302, response_class=RedirectResponse,
            summary="After the decision: redirect to the client with a one-time code, or access_denied")
async def authorize_continue(request: Request, handle: Optional[str] = None, db: AsyncSession = Depends(get_db)):
    try:
        origin = request_origin(request)
    except NotAnOrigin:
        return _not_found()
    try:
        location = await service.continue_(db, origin, handle)
    except OAuthError as exc:
        return _error(exc)
    return RedirectResponse(location, status_code=302, headers=NO_STORE)


def waiting_page(origin: Origin, filed: service.Filed) -> str:
    """Q2 (a): the request's details, a live status, a link to Approvals; continues by itself. Never a token."""
    payload = filed.approval.payload
    words = html.escape(service.connect_summary(payload))
    rows = [("Client", payload["client_name"]), ("Redirect address", payload["redirect_uri"]),
            ("From", payload["source_address"]),
            ("Expires", payload["expires_at"])]
    table = "".join(f"<tr><th>{html.escape(k)}</th><td>{html.escape(str(v))}</td></tr>" for k, v in rows)
    warn = "" if payload["redirect_is_loopback"] else (
        '<p class="warn">The redirect address is not on this computer (not a loopback address).</p>')
    handle = json.dumps(filed.handle)
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Waiting for approval</title>
<style>body{{font-family:system-ui,sans-serif;max-width:40rem;margin:2rem auto;padding:0 16px;color:#222;background:#fff}}
th{{text-align:left;padding-right:1rem;vertical-align:top}}td{{word-break:break-all}}.warn{{color:#a40;font-weight:600}}
@media (prefers-color-scheme:dark){{body{{background:#111;color:#eee}}.warn{{color:#fb5}}}}</style></head><body>
<h1>Waiting for approval</h1><p>{words}.</p>{warn}<table>{table}</table>
<p id="status" role="status">Waiting for the operator in miWorkbench &rarr; Approvals.</p>
<p>Approve or deny it in miWorkbench's <strong>Approvals</strong> page. This page continues by itself.</p>
<script>
const handle = {handle};
async function poll() {{
  try {{
    const r = await fetch({json.dumps(PATH_POLL)} + "?handle=" + encodeURIComponent(handle), {{headers: {{Accept: "application/json"}}}});
    const s = await r.json();
    if (["approved", "denied", "expired"].includes(s.status)) {{
      document.getElementById("status").textContent = "Decided: " + s.status + ". Returning to the client.";
      window.location.replace({json.dumps(PATH_CONTINUE)} + "?handle=" + encodeURIComponent(handle));
      return;
    }}
    if (s.status === "completed") {{ document.getElementById("status").textContent = "Done. You can close this page."; return; }}
  }} catch (e) {{}}
  setTimeout(poll, 2000);
}}
poll();
</script></body></html>"""


# ── tokens (FR-10 – FR-13) ───────────────────────────────────────────────────────────────────────────────────────

class McpOAuthTokenAnswer(BaseModel):
    access_token: str
    refresh_token: str
    token_type: str
    expires_in: int
    scope: str


@router.post(PATH_TOKEN, response_model=McpOAuthTokenAnswer,
             summary="Exchange a code (PKCE S256) or a refresh token for an opaque token pair")
async def token(request: Request, db: AsyncSession = Depends(get_db)):
    try:
        origin = request_origin(request)
    except NotAnOrigin:
        return _not_found()
    try:
        answer = await service.token(db, origin, request.headers.get("content-type"), await request.body())
    except OAuthError as exc:
        return _error(exc)
    return JSONResponse(answer, headers=NO_STORE)


@router.post(PATH_REVOKE, summary="Revoke a token (RFC 7009); unknown and foreign tokens answer 200 too")
async def revoke(request: Request, db: AsyncSession = Depends(get_db)):
    try:
        request_origin(request)
    except NotAnOrigin:
        return _not_found()
    try:
        await service.revoke(db, request.headers.get("content-type"), await request.body())
    except OAuthError as exc:
        return _error(exc)
    return Response(status_code=200, headers=NO_STORE)


# ── app-internal: the MCP pod's calls (no Ingress routes these) ──────────────────────────────────────────────────

class McpOAuthIntrospectionRequest(BaseModel):
    token_sha256: str = Field(min_length=64, max_length=64)
    kind: str
    resource: Optional[str] = None
    source_address: Optional[str] = None
    user_agent: Optional[str] = None


class McpOAuthIntrospectionAnswer(BaseModel):
    active: bool
    client_id: Optional[str] = None
    kind: Optional[str] = None
    resource: Optional[str] = None
    scope: Optional[str] = None
    exp: Optional[int] = None


@router.post(PATH_INTROSPECT, response_model=McpOAuthIntrospectionAnswer, response_model_exclude_none=True,
             summary="App-internal: the MCP pod checks a token's hash (no Ingress routes this path)")
async def introspect(body: McpOAuthIntrospectionRequest, db: AsyncSession = Depends(get_db)):
    return JSONResponse(await service.introspect(db, body.model_dump()), headers=NO_STORE)


class McpOAuthLegacyUse(BaseModel):
    source_address: str = Field(max_length=200)
    user_agent: str = Field(max_length=1000)
    count: int = Field(ge=1)
    first_used_at: datetime
    last_used_at: datetime


class McpOAuthLegacyUses(BaseModel):
    uses: list[McpOAuthLegacyUse] = Field(default_factory=list, max_length=1000)


class McpOAuthLegacySnapshot(BaseModel):
    count: int
    counting_since: str
    last_used_at: Optional[str] = None
    sources: list[dict[str, Any]]


@router.post(PATH_LEGACY_USES, response_model=McpOAuthLegacySnapshot,
             summary="App-internal: the MCP pod pushes static-token uses and reads the persisted counts")
async def legacy_uses(body: McpOAuthLegacyUses, db: AsyncSession = Depends(get_db)):
    await service.record_legacy_uses(db, [u.model_dump() for u in body.uses])
    return await service.legacy_snapshot(db)
