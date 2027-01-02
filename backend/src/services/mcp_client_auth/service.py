"""miWorkbench's authorization server for its MCP clients (ENH-015; FTDD 049 §2.3; contract
`mistudio.mcp-client-approval/v1`).

Every function takes the request's OAuth origin (from the Host table, `src.core.mcp_oauth_origins`) and an async
session; the routes in `src/api/mcp_oauth.py` are thin. Times come from `clock.now()` only.

Error answers are `OAuthError` (a JSON body, `OAuthErrorAnswer`) or, at `/authorize` once client and redirect are
proven, `RedirectError` (a 302 to the presented redirect with `error`, `iss` and `state` when sent).
"""
from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, Iterable, Optional
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from sqlalchemy import func, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from src.core.mcp_oauth_origins import APP_ID, Origin
from src.models.agent_approval import AgentApprovalRequest, ApprovalStatus
from src.models.mcp_client_auth import (
    McpAuthorization,
    McpClient,
    McpLegacyTokenMeta,
    McpLegacyTokenUse,
    McpToken,
)

from . import clock, redirects, tokens

logger = logging.getLogger(__name__)

#: The approval action (contract `ClientConnectionApproval.action`).
ACTION = "mcp_client_connect"
SCOPE = "full"
OPERATOR = "operator"
SYSTEM = "system"
FALLBACK_CLIENT_NAME = "Unnamed client"

#: contract `constants.lifetimes` (pinned to the vendored contract by test_mcp_oauth_units.py).
ACCESS_TOKEN_SECONDS = 3600
APPROVAL_PENDING_SECONDS = 600
AUTHORIZATION_CODE_SECONDS = 60
DENY_COOLDOWN_SECONDS = 600
LAST_USED_WRITE_INTERVAL_SECONDS = 60
LEGACY_IN_USE_HORIZON_SECONDS = 2_592_000
REFRESH_TOKEN_IDLE_SECONDS = 7_776_000
UNUSED_REGISTRATION_PRUNE_SECONDS = 86_400
#: contract `constants.rate_limits`.
REGISTRATIONS_PER_SOURCE_PER_HOUR = 20
PENDING_APPROVALS_PER_SOURCE = 5
LEGACY_SOURCES_MAX = 50


# ── errors ───────────────────────────────────────────────────────────────────────────────────────────────────────

class OAuthError(Exception):
    def __init__(self, status: int, error: str, description: str, headers: Optional[dict[str, str]] = None):
        super().__init__(f"{error}: {description}")
        self.status, self.error, self.description = status, error, description
        self.headers = headers or {}

    def body(self) -> dict[str, str]:
        return {"error": self.error, "error_description": self.description}


class RedirectError(Exception):
    def __init__(self, redirect_uri: str, error: str, description: str, issuer: str, state: Optional[str]):
        super().__init__(f"{error}: {description}")
        self.redirect_uri, self.error, self.description = redirect_uri, error, description
        self.issuer, self.state = issuer, state

    def location(self) -> str:
        query = {"error": self.error, "error_description": self.description, "iss": self.issuer}
        if self.state is not None:
            query["state"] = self.state
        return with_query(self.redirect_uri, query)


def with_query(uri: str, params: dict[str, str]) -> str:
    parts = urlsplit(uri)
    query = parts.query + ("&" if parts.query else "") + urlencode(params)
    return urlunsplit((parts.scheme, parts.netloc, parts.path, query, ""))


def iso(t: Optional[datetime]) -> Optional[str]:
    return None if t is None else t.isoformat()


def _single(items: Iterable[tuple[str, str]]) -> tuple[dict[str, str], set[str]]:
    """The parameters as a dict, and the names that were repeated."""
    out: dict[str, str] = {}
    repeated: set[str] = set()
    for key, value in items:
        if key in out:
            repeated.add(key)
        out[key] = value
    return out, repeated


def _resource_matches(value: str, origin: Origin) -> bool:
    """contract `origins.resource_parameter`: `{origin}/mcp` or `{origin}`, scheme and host lower-cased, one trailing
    slash ignored."""
    parts = urlsplit(value)
    path = parts.path[:-1] if parts.path.endswith("/") else parts.path
    normal = f"{parts.scheme.lower()}://{parts.netloc.lower()}{path}"
    if parts.query or parts.fragment:
        return False
    return normal in (origin.resource, origin.issuer)


# ── registration (FR-4, FR-5) ────────────────────────────────────────────────────────────────────────────────────

async def register(db: AsyncSession, body: Any, source: str) -> dict[str, Any]:
    now = clock.now()
    if not isinstance(body, dict):
        raise OAuthError(400, "invalid_client_metadata", "the body is not a JSON object")
    recent = (await db.execute(
        select(func.count()).select_from(McpClient).where(
            McpClient.registered_from == source, McpClient.registered_at > now - timedelta(hours=1))
    )).scalar_one()
    if recent >= REGISTRATIONS_PER_SOURCE_PER_HOUR:
        raise OAuthError(429, "temporarily_unavailable",
                         f"more than {REGISTRATIONS_PER_SOURCE_PER_HOUR} registrations from this address in an hour",
                         {"Retry-After": "3600"})
    uris = body.get("redirect_uris")
    if not isinstance(uris, list) or not uris or len(uris) > redirects.MAX_URIS:
        raise OAuthError(400, "invalid_redirect_uri", "redirect_uris must list 1 to 10 addresses")
    for uri in uris:
        why = redirects.refusal(uri)
        if why is not None:
            raise OAuthError(400, "invalid_redirect_uri",
                             f"a redirect address is refused ({why}): use http://127.0.0.1, http://localhost, "
                             "http://[::1] or https://")
    grants = body.get("grant_types")
    if grants is not None and (not isinstance(grants, list) or "authorization_code" not in grants
                               or not set(grants) <= {"authorization_code", "refresh_token"}):
        raise OAuthError(400, "invalid_client_metadata",
                         "grant_types must include authorization_code and may add only refresh_token")
    responses = body.get("response_types")
    if responses is not None and (not isinstance(responses, list) or set(responses) != {"code"}):
        raise OAuthError(400, "invalid_client_metadata", "response_types may only be code")
    scope = body.get("scope")
    if scope is not None and (not isinstance(scope, str) or not set(scope.split()) <= {SCOPE, "offline_access"}):
        raise OAuthError(400, "invalid_client_metadata", "the only scope is full")
    name = body.get("client_name")
    if not isinstance(name, str) or not name.strip():
        name = FALLBACK_CLIENT_NAME
    name = name.strip()[:200]
    client = McpClient(client_id=tokens.new_client_id(), client_name=name, kind="oauth", redirect_uris=list(uris),
                       registered_at=now, registered_from=source[:64])
    db.add(client)
    await db.commit()
    logger.info("mcp client registered client_id=%s from=%s", client.client_id, source)
    return {
        "client_id": client.client_id,
        "client_id_issued_at": int(now.timestamp()),
        "client_name": client.client_name,
        "redirect_uris": list(uris),
        "grant_types": ["authorization_code", "refresh_token"],
        "response_types": ["code"],
        "token_endpoint_auth_method": "none",
        "scope": SCOPE,
    }


# ── the approval (FR-6 – FR-9) ───────────────────────────────────────────────────────────────────────────────────

async def expire_connect(db: AsyncSession) -> list[str]:
    """Pending `mcp_client_connect` approvals older than 600 s become `expired` (decided by the system).
    Called by `mcp_approvals.expire_stale` (every approvals route) and by every route here."""
    now = clock.now()
    model = AgentApprovalRequest
    stmt = (
        update(model)
        .where(model.tool_name == ACTION, model.status == ApprovalStatus.PENDING.value,
               model.created_at <= now - timedelta(seconds=APPROVAL_PENDING_SECONDS))
        .values(status=ApprovalStatus.EXPIRED.value, resolved_at=now, decided_by=SYSTEM,
                reason=f"expired: unanswered for {APPROVAL_PENDING_SECONDS // 60} minutes")
        .returning(model.id)
        .execution_options(synchronize_session=False)
    )
    expired = list((await db.execute(stmt)).scalars().all())
    if expired:
        await db.commit()
    return expired


async def _known_client(db: AsyncSession, client_id: Optional[str]) -> Optional[McpClient]:
    """A registered OAuth client, revoked or not (a revoked one is refused AFTER its redirect is checked)."""
    if not client_id or not tokens.CLIENT_ID_RE.match(client_id):
        return None
    client = await db.get(McpClient, client_id, populate_existing=True)
    if client is None or client.kind != "oauth":
        return None
    return client


@dataclass
class Filed:
    answer: dict[str, Any]
    handle: str
    approval: AgentApprovalRequest
    client: McpClient
    authorization: McpAuthorization
    extra: dict[str, Any] = field(default_factory=dict)


async def authorize(db: AsyncSession, origin: Origin, items: list[tuple[str, str]], source: str,
                    user_agent: str, forwarded_for: Optional[str] = None) -> Filed:
    """FR-6: check every parameter, then file ONE client-connection request (contract order: client and redirect
    first, never redirected; then the rest, redirected with `iss`)."""
    await expire_connect(db)
    params, repeated = _single(items)
    if "client_id" in repeated or "redirect_uri" in repeated:
        raise OAuthError(400, "invalid_request", "client_id and redirect_uri may be given once")
    client = await _known_client(db, params.get("client_id"))
    if client is None:
        raise OAuthError(400, "invalid_request", "client_id is missing or not a registered client")
    redirect_uri = params.get("redirect_uri")
    if not redirect_uri or not redirects.matches(list(client.redirect_uris or []), redirect_uri):
        raise OAuthError(400, "invalid_request", "redirect_uri is missing or not one this client registered")
    state = params.get("state")

    def refuse(error: str, description: str) -> RedirectError:
        return RedirectError(redirect_uri, error, description, origin.issuer, state)

    # ENH015-REVOKED-REFUSE (contract rev 2): revocation is final for a client_id; nothing reaches the queue.
    if client.revoked_at is not None:
        raise refuse("access_denied", "this client was revoked")
    if params.get("response_type") != "code":
        if "response_type" not in params:
            raise refuse("invalid_request", "response_type is missing")
        raise refuse("unsupported_response_type", "only response_type=code is supported")
    if repeated:
        raise refuse("invalid_request", f"a parameter is repeated: {', '.join(sorted(repeated))}")
    challenge = params.get("code_challenge")
    if not challenge or not tokens.CHALLENGE_RE.match(challenge):
        raise refuse("invalid_request", "code_challenge must be 43 base64url characters (PKCE S256)")
    if params.get("code_challenge_method") != "S256":
        raise refuse("invalid_request", "code_challenge_method must be S256")
    if not state or len(state) > 500:
        raise refuse("invalid_request", "state is required (1 to 500 characters)")
    scope = params.get("scope")
    if scope is not None and not set(scope.split()) <= {SCOPE, "offline_access"}:
        raise refuse("invalid_scope", "the only scope is full")
    resource = params.get("resource")
    if resource is not None and not _resource_matches(resource, origin):
        raise refuse("invalid_target", "resource is not this server's")

    now = clock.now()
    cooldown = (await db.execute(
        select(func.count()).select_from(AgentApprovalRequest).join(
            McpAuthorization, McpAuthorization.approval_id == AgentApprovalRequest.id).where(
            McpAuthorization.client_id == client.client_id,
            AgentApprovalRequest.status == ApprovalStatus.DENIED.value,
            AgentApprovalRequest.resolved_at > now - timedelta(seconds=DENY_COOLDOWN_SECONDS))
    )).scalar_one()
    if cooldown:
        raise refuse("access_denied", "this client was denied in the last 10 minutes")
    pending = (await db.execute(
        select(func.count()).select_from(McpAuthorization).join(
            AgentApprovalRequest, McpAuthorization.approval_id == AgentApprovalRequest.id).where(
            McpAuthorization.source_address == source[:64],
            AgentApprovalRequest.status == ApprovalStatus.PENDING.value)
    )).scalar_one()
    if pending >= PENDING_APPROVALS_PER_SOURCE:
        raise refuse("temporarily_unavailable",
                     f"{PENDING_APPROVALS_PER_SOURCE} requests from this address are already waiting")

    expires = now + timedelta(seconds=APPROVAL_PENDING_SECONDS)
    loopback = redirects.is_loopback(redirect_uri)
    payload: dict[str, Any] = {
        "client_id": client.client_id,
        "client_name": client.client_name,
        "redirect_uri": redirect_uri,
        "redirect_is_loopback": loopback,
        "warnings": [] if loopback else ["non_loopback_redirect"],
        "source_address": source,
        "user_agent": user_agent,
        "scope": SCOPE,
        "resource": origin.resource,
        "issuer": origin.issuer,
        "requested_at": iso(now),
        "expires_at": iso(expires),
    }
    if forwarded_for:
        # Display only, never trusted for anything (the address the proxy says it saw).
        payload["forwarded_for"] = forwarded_for[:200]
    approval = AgentApprovalRequest(id=str(uuid.uuid4()), tool_name=ACTION, payload=payload,
                                    status=ApprovalStatus.PENDING.value, requested_by="mcp_client",
                                    created_at=now)
    handle = tokens.new_handle()
    authorization = McpAuthorization(
        id=str(uuid.uuid4()), handle_hash=tokens.sha256_hex(handle), client_id=client.client_id,
        approval_id=approval.id, issuer=origin.issuer, redirect_uri=redirect_uri, code_challenge=challenge,
        resource=origin.resource, scope=SCOPE, state=state, source_address=source[:64],
        user_agent=(user_agent or "")[:400], requested_at=now, expires_at=expires)
    # ⚠ THE FILING (FR-6): one approval in the operator's queue. Removing this line is a recorded control.
    db.add(approval)
    db.add(authorization)
    await db.commit()
    from src.api.v1.endpoints.mcp_approvals import _emit_approval_event

    _emit_approval_event("created", {"request_id": approval.id, "tool_name": ACTION,
                                     "summary": connect_summary(payload)})
    logger.info("mcp client connection filed approval=%s client_id=%s", approval.id, client.client_id)
    answer = {"handle": handle, "approval_id": approval.id, "status": "pending", "expires_at": iso(expires),
              "decide_in": APP_ID}
    return Filed(answer, handle, approval, client, authorization)


def connect_summary(payload: dict[str, Any]) -> str:
    """FPRD §4's plain words: "Codex on 192.168.x.x wants to use miWorkbench's tools"."""
    where = payload.get("source_address") or "an unknown address"  # never the untrusted forwarded_for (F7-CFIP)
    return f"{payload.get('client_name', FALLBACK_CLIENT_NAME)} on {where} wants to use miWorkbench's tools"


async def _authorization_by_handle(db: AsyncSession, origin: Origin, handle: Optional[str]) -> McpAuthorization:
    if not handle or not tokens.HANDLE_RE.match(handle):
        raise OAuthError(400, "invalid_request", "unknown handle")
    row = (await db.execute(select(McpAuthorization).where(
        McpAuthorization.handle_hash == tokens.sha256_hex(handle)).execution_options(populate_existing=True)
    )).scalar_one_or_none()
    if row is None or row.issuer != origin.issuer:
        raise OAuthError(400, "invalid_request", "unknown handle")
    return row


async def status(db: AsyncSession, origin: Origin, handle: Optional[str]) -> dict[str, Any]:
    await expire_connect(db)
    row = await _authorization_by_handle(db, origin, handle)
    approval = await db.get(AgentApprovalRequest, row.approval_id, populate_existing=True)
    state = "completed" if row.completed_at is not None else (approval.status if approval else "expired")
    if state not in ("pending", "approved", "denied", "expired", "completed"):
        state = "expired"
    return {"status": state, "expires_at": iso(row.expires_at), "decide_in": APP_ID}


async def continue_(db: AsyncSession, origin: Origin, handle: Optional[str]) -> str:
    """The 302 Location after the operator decided (FR-9). Mints the code once; a second continue is refused."""
    await expire_connect(db)
    row = await _authorization_by_handle(db, origin, handle)
    if row.completed_at is not None:
        raise OAuthError(400, "invalid_request", "this request was already completed")
    approval = await db.get(AgentApprovalRequest, row.approval_id, populate_existing=True)
    now = clock.now()
    decided = approval.status if approval is not None else ApprovalStatus.EXPIRED.value
    if decided == ApprovalStatus.PENDING.value:
        raise OAuthError(400, "invalid_request", "the operator has not decided yet")
    row.completed_at = now
    # ENH015-LATE-FINISH (contract rev 2): a continue after the 10-minute window is refused even when approved.
    if row.expires_at is not None and now >= row.expires_at:
        decided = ApprovalStatus.EXPIRED.value
    if decided != ApprovalStatus.APPROVED.value:
        await db.commit()
        reason = "the operator denied the request" if decided == ApprovalStatus.DENIED.value else \
            "the request expired unanswered"
        return RedirectError(row.redirect_uri, "access_denied", reason, origin.issuer, row.state).location()
    minted = tokens.new_token("ac")
    row.code_hash = tokens.sha256_hex(minted)
    row.code_expires_at = now + timedelta(seconds=AUTHORIZATION_CODE_SECONDS)
    client = await db.get(McpClient, row.client_id, populate_existing=True)
    if client is not None and client.approved_at is None:
        client.approved_at = approval.resolved_at or now
        client.approved_by = approval.decided_by or OPERATOR
        client.resource = row.resource
    await db.commit()
    return with_query(row.redirect_uri, dict(code=minted, state=row.state, iss=origin.issuer))


# ── tokens (FR-10 – FR-13) ───────────────────────────────────────────────────────────────────────────────────────

FORM = "application/x-www-form-urlencoded"


def parse_form(content_type: Optional[str], body: bytes) -> tuple[dict[str, str], set[str]]:
    if (content_type or "").split(";", 1)[0].strip().lower() != FORM:
        raise OAuthError(400, "invalid_request", "the body must be application/x-www-form-urlencoded")
    try:
        items = parse_qsl(body.decode("utf-8"), keep_blank_values=True, strict_parsing=bool(body))
    except (UnicodeDecodeError, ValueError):
        raise OAuthError(400, "invalid_request", "the body is not form-urlencoded") from None
    return _single(items)


def _no_store(answer: dict[str, Any]) -> dict[str, Any]:
    return answer


async def _issue(db: AsyncSession, client: McpClient, resource: str, authorization_id: Optional[str],
                 rotated_from: Optional[str] = None) -> dict[str, Any]:
    now = clock.now()
    access, refresh = tokens.new_token("at"), tokens.new_token("rt")
    db.add(McpToken(id=str(uuid.uuid4()), client_id=client.client_id, authorization_id=authorization_id,
                    access_hash=tokens.sha256_hex(access), refresh_hash=tokens.sha256_hex(refresh),
                    resource=resource, issued_at=now,
                    access_expires_at=now + timedelta(seconds=ACCESS_TOKEN_SECONDS), refresh_last_used_at=now,
                    rotated_from=rotated_from))
    return {"access_token": access, "refresh_token": refresh, "token_type": "Bearer",
            "expires_in": ACCESS_TOKEN_SECONDS, "scope": SCOPE}


async def revoke_client(db: AsyncSession, client: McpClient, reason: str, by: str) -> None:
    """End every token of a client at once (FR-11 reuse, FR-9/10 code reuse, FR-15 operator)."""
    now = clock.now()
    if client.revoked_at is None:
        client.revoked_at, client.revoked_by, client.revoked_reason = now, by, reason
    await db.execute(
        update(McpToken).where(McpToken.client_id == client.client_id, McpToken.revoked_at.is_(None))
        .values(revoked_at=now, revoked_reason=reason).execution_options(synchronize_session=False))
    logger.warning("mcp client revoked client_id=%s reason=%s by=%s", client.client_id, reason, by)


async def token(db: AsyncSession, origin: Origin, content_type: Optional[str], body: bytes) -> dict[str, Any]:
    params, repeated = parse_form(content_type, body)
    if repeated:
        raise OAuthError(400, "invalid_request", f"a parameter is repeated: {', '.join(sorted(repeated))}")
    grant = params.get("grant_type")
    if not grant:
        raise OAuthError(400, "invalid_request", "grant_type is missing")
    if grant not in ("authorization_code", "refresh_token"):
        raise OAuthError(400, "unsupported_grant_type", "grant_type must be authorization_code or refresh_token")
    client_id = params.get("client_id")
    client = None
    if client_id and tokens.CLIENT_ID_RE.match(client_id):
        client = await db.get(McpClient, client_id, populate_existing=True)
    if client is None or client.kind != "oauth":
        raise OAuthError(401, "invalid_client", "client_id is missing or unknown")
    # A REVOKED client is known: its code and refresh token answer invalid_grant (cases code-single-use,
    # refresh-reuse-revokes-client), and nothing is issued to it (checked again before every issue).
    if grant == "authorization_code":
        return await _exchange_code(db, origin, client, params)
    return await _refresh(db, origin, client, params)


async def _exchange_code(db: AsyncSession, origin: Origin, client: McpClient, params: dict[str, str]) -> dict:
    for name in ("code", "redirect_uri", "code_verifier"):
        if not params.get(name):
            raise OAuthError(400, "invalid_request", f"{name} is missing")
    verifier = params["code_verifier"]
    if not tokens.VERIFIER_RE.match(verifier):
        raise OAuthError(400, "invalid_request", "code_verifier must be 43 to 128 unreserved characters")
    resource = params.get("resource")
    if resource is not None and not _resource_matches(resource, origin):
        raise OAuthError(400, "invalid_target", "resource is not this server's")
    code = params["code"]
    grant_error = OAuthError(400, "invalid_grant", "the code is not valid for this request")
    if not tokens.TOKEN_RE["ac"].match(code):
        raise grant_error
    row = (await db.execute(select(McpAuthorization).where(
        McpAuthorization.code_hash == tokens.sha256_hex(code)).execution_options(populate_existing=True)
    )).scalar_one_or_none()
    if row is None:
        raise grant_error
    now = clock.now()
    if row.code_used_at is not None:
        # OAuth 2.1 §4.1.3: a reused code revokes what it issued (P0 §6.7).
        issued = (await db.execute(select(func.count()).select_from(McpToken).where(
            McpToken.authorization_id == row.id))).scalar_one()
        owner = await db.get(McpClient, row.client_id, populate_existing=True)
        if issued and owner is not None:
            await revoke_client(db, owner, "authorization_code_reuse", SYSTEM)
            await db.commit()
        raise grant_error
    if row.client_id != client.client_id or row.issuer != origin.issuer:
        raise grant_error
    if row.code_expires_at is None or row.code_expires_at <= now:
        raise grant_error
    if params["redirect_uri"] != row.redirect_uri:
        raise grant_error
    if resource is not None and not _resource_matches(resource, Origin(row.issuer)):
        raise OAuthError(400, "invalid_target", "resource is not the code's")
    # ⚠ PKCE (FR-10): removing this check is a recorded control.
    if not tokens.pkce_matches(verifier, row.code_challenge):
        raise grant_error
    if client.revoked_at is not None:
        raise grant_error
    # Review 2026-12-02: the single use is ONE conditional UPDATE. Two concurrent exchanges of one code both read
    # `code_used_at IS NULL` above; only one row update wins, the other is a reuse (it revokes the client).
    spent = await db.execute(
        update(McpAuthorization).where(McpAuthorization.id == row.id, McpAuthorization.code_used_at.is_(None))
        .values(code_used_at=now).execution_options(synchronize_session=False))
    if spent.rowcount != 1:
        await revoke_client(db, client, "authorization_code_reuse", SYSTEM)
        await db.commit()
        raise grant_error
    answer = await _issue(db, client, row.resource, row.id)
    await db.commit()
    logger.info("mcp tokens issued client_id=%s", client.client_id)
    return answer


async def _refresh(db: AsyncSession, origin: Origin, client: McpClient, params: dict[str, str]) -> dict:
    refresh = params.get("refresh_token")
    if not refresh:
        raise OAuthError(400, "invalid_request", "refresh_token is missing")
    scope = params.get("scope")
    if scope is not None and not set(scope.split()) <= {SCOPE, "offline_access"}:
        raise OAuthError(400, "invalid_scope", "the only scope is full")
    resource = params.get("resource")
    if resource is not None and not _resource_matches(resource, origin):
        raise OAuthError(400, "invalid_target", "resource is not this server's")
    grant_error = OAuthError(400, "invalid_grant", "the refresh token is not valid")
    if not tokens.TOKEN_RE["rt"].match(refresh):
        raise grant_error
    row = (await db.execute(select(McpToken).where(
        McpToken.refresh_hash == tokens.sha256_hex(refresh)).execution_options(populate_existing=True)
    )).scalar_one_or_none()
    if row is None or row.client_id != client.client_id:
        raise grant_error
    if row.revoked_at is not None or client.revoked_at is not None:
        raise grant_error
    now = clock.now()
    if row.rotated_at is not None:
        # ⚠ REFRESH REUSE (FR-11): a rotated-away refresh token presented again revokes every token of the client.
        # Removing this call is a recorded control.
        await revoke_client(db, client, "refresh_token_reuse", SYSTEM)
        await db.commit()
        raise grant_error
    if row.refresh_last_used_at <= now - timedelta(seconds=REFRESH_TOKEN_IDLE_SECONDS):
        raise grant_error
    if row.resource != origin.resource:
        raise grant_error
    # Review 2026-12-02: rotation is ONE conditional UPDATE; a concurrent refresh that loses it is a reuse.
    rotated = await db.execute(
        update(McpToken).where(McpToken.id == row.id, McpToken.rotated_at.is_(None))
        .values(rotated_at=now).execution_options(synchronize_session=False))
    if rotated.rowcount != 1:
        await revoke_client(db, client, "refresh_token_reuse", SYSTEM)
        await db.commit()
        raise grant_error
    answer = await _issue(db, client, row.resource, row.authorization_id, rotated_from=row.id)
    await db.commit()
    return answer


async def revoke(db: AsyncSession, content_type: Optional[str], body: bytes) -> None:
    """RFC 7009: either token of a grant ends the whole grant; unknown and foreign tokens change nothing."""
    params, repeated = parse_form(content_type, body)
    if repeated:
        raise OAuthError(400, "invalid_request", "a parameter is repeated")
    value, client_id = params.get("token"), params.get("client_id")
    if not value or not client_id:
        raise OAuthError(400, "invalid_request", "token and client_id are required")
    client = await db.get(McpClient, client_id, populate_existing=True) if tokens.CLIENT_ID_RE.match(client_id) \
        else None
    if client is None:
        raise OAuthError(401, "invalid_client", "client_id is unknown")
    if not (tokens.TOKEN_RE["at"].match(value) or tokens.TOKEN_RE["rt"].match(value)):
        return
    digest = tokens.sha256_hex(value)
    row = (await db.execute(select(McpToken).where(
        (McpToken.access_hash == digest) | (McpToken.refresh_hash == digest)))).scalar_one_or_none()
    if row is None or row.client_id != client.client_id:
        return
    now = clock.now()
    grant = McpToken.authorization_id == row.authorization_id if row.authorization_id else McpToken.id == row.id
    await db.execute(update(McpToken).where(McpToken.client_id == client.client_id, grant,
                                            McpToken.revoked_at.is_(None))
                     .values(revoked_at=now, revoked_reason="client").execution_options(synchronize_session=False))
    await db.commit()


# ── introspection for the MCP pod (FR-12, FR-15) ─────────────────────────────────────────────────────────────────

async def introspect(db: AsyncSession, body: dict[str, Any]) -> dict[str, Any]:
    digest, kind = body.get("token_sha256"), body.get("kind")
    resource = body.get("resource")
    inactive = {"active": False}
    if not isinstance(digest, str) or len(digest) != 64:
        return inactive
    now = clock.now()
    if kind == "access_token":
        row = (await db.execute(select(McpToken).where(McpToken.access_hash == digest)
                                .execution_options(populate_existing=True))).scalar_one_or_none()
        if row is None or not tokens.equal_hashes(row.access_hash, digest) or row.revoked_at is not None \
                or row.access_expires_at <= now or resource is None or row.resource != resource:
            return inactive
        client = await db.get(McpClient, row.client_id, populate_existing=True)
        if client is None or client.revoked_at is not None:
            return inactive
        await _mark_used(db, client, body, now)
        return {"active": True, "client_id": client.client_id, "kind": "access_token", "resource": row.resource,
                "scope": SCOPE, "exp": int(row.access_expires_at.timestamp())}
    if kind == "client_key":
        client = (await db.execute(select(McpClient).where(McpClient.key_hash == digest)
                                   .execution_options(populate_existing=True))).scalar_one_or_none()
        if client is None or client.kind != "key" or not tokens.equal_hashes(client.key_hash, digest) \
                or client.revoked_at is not None:
            return inactive
        await _mark_used(db, client, body, now)
        return {"active": True, "client_id": client.client_id, "kind": "client_key", "resource": None,
                "scope": SCOPE}
    return inactive


async def _mark_used(db: AsyncSession, client: McpClient, body: dict[str, Any], now: datetime) -> None:
    """FPRD §8: the last-used write is batched, at most once a minute per client."""
    if client.last_used_at is not None and client.last_used_at > now - timedelta(
            seconds=LAST_USED_WRITE_INTERVAL_SECONDS):
        return
    source, agent = body.get("source_address"), body.get("user_agent")
    client.last_used_at = now
    client.last_source_address = source[:64] if isinstance(source, str) else None
    client.last_user_agent = agent[:400] if isinstance(agent, str) else None
    await db.commit()


# ── Connected clients (FR-14 – FR-16) ────────────────────────────────────────────────────────────────────────────

def connected_row(client: McpClient) -> dict[str, Any]:
    return {
        "client_id": client.client_id,
        "client_name": client.client_name,
        "kind": client.kind,
        "redirect_uris": list(client.redirect_uris or []) if client.kind == "oauth" else [],
        "resource": client.resource if client.kind == "oauth" else None,
        "approved_by": client.approved_by or OPERATOR,
        "approved_at": iso(client.approved_at),
        "last_used_at": iso(client.last_used_at),
        "last_source_address": client.last_source_address,
        "last_user_agent": client.last_user_agent,
        "status": "revoked" if client.revoked_at is not None else "active",
        "revoked_at": iso(client.revoked_at),
        "revoked_by": client.revoked_by,
        "revoked_reason": client.revoked_reason,
    }


async def connected_clients(db: AsyncSession) -> list[dict[str, Any]]:
    rows = (await db.execute(select(McpClient).where(McpClient.approved_at.is_not(None))
                             .order_by(McpClient.approved_at.desc(), McpClient.client_id)
                             .execution_options(populate_existing=True))).scalars().all()
    return [connected_row(c) for c in rows]


async def operator_revoke(db: AsyncSession, client_id: str) -> Optional[dict[str, Any]]:
    client = await db.get(McpClient, client_id, populate_existing=True)
    if client is None or client.approved_at is None:
        return None
    await revoke_client(db, client, "operator", OPERATOR)
    await db.commit()
    return connected_row(client)


async def issue_key(db: AsyncSession, client_name: str) -> dict[str, Any]:
    now = clock.now()
    key = tokens.new_token("ck")
    client = McpClient(client_id=tokens.new_client_id(), client_name=client_name, kind="key", redirect_uris=[],
                       key_hash=tokens.sha256_hex(key), registered_at=now, registered_from=None,
                       approved_by=OPERATOR, approved_at=now)
    db.add(client)
    await db.commit()
    logger.info("mcp per-client key issued client_id=%s", client.client_id)
    return {"client_id": client.client_id, "client_name": client.client_name, "kind": "key", "key": key,
            "shown_once": True}


# ── the legacy token's evidence (FR-18) ──────────────────────────────────────────────────────────────────────────

async def _meta(db: AsyncSession) -> McpLegacyTokenMeta:
    row = await db.get(McpLegacyTokenMeta, 1)
    if row is None:
        row = McpLegacyTokenMeta(id=1, counting_since=clock.now())
        db.add(row)
        await db.flush()
    return row


async def record_legacy_uses(db: AsyncSession, uses: list[dict[str, Any]]) -> None:
    for use in uses:
        source, agent = str(use["source_address"])[:64], str(use["user_agent"])[:400]
        count = int(use["count"])
        first, last = use["first_used_at"], use["last_used_at"]
        row = await db.get(McpLegacyTokenUse, (source, agent))
        if row is None:
            db.add(McpLegacyTokenUse(source_address=source, user_agent=agent, count=count, first_used_at=first,
                                     last_used_at=last))
        else:
            row.count += count
            row.first_used_at = min(row.first_used_at, first)
            row.last_used_at = max(row.last_used_at, last)
    await _meta(db)
    await db.commit()


async def legacy_snapshot(db: AsyncSession) -> dict[str, Any]:
    meta = await _meta(db)
    await db.commit()
    rows = (await db.execute(select(McpLegacyTokenUse).order_by(McpLegacyTokenUse.last_used_at.desc())
                             .execution_options(populate_existing=True))).scalars().all()
    total = sum(r.count for r in rows)
    last = rows[0].last_used_at if rows else None
    snapshot = {
        "count": total,
        "counting_since": iso(meta.counting_since),
        "last_used_at": iso(last),
        "sources": [{"source_address": r.source_address, "user_agent": r.user_agent, "count": r.count,
                     "first_used_at": iso(r.first_used_at), "last_used_at": iso(r.last_used_at)}
                    for r in rows[:LEGACY_SOURCES_MAX]],
    }
    # End the read's transaction: left open, its ACCESS SHARE lock on mcp_legacy_token_uses outlives the request
    # until the session closes, and a TRUNCATE (the conformance fixture's) or a migration waits on it (debt2 item 2).
    await db.commit()
    return snapshot
