"""ENH-015 retention (FR-5; FPRD §5; FTDD 049 §2.6): the one pruning entry point, run hourly by the beat
(`prune-mcp-oauth` → `src.workers.mcp_oauth_prune.prune_mcp_oauth`).

* a client registered more than 24 hours ago that never completed an authorization (never approved) is deleted, with
  its authorizations (the ids are returned: the conformance case asserts payload and count);
* an authorization whose code was used or expired, or whose request expired, older than a day, is deleted;
* a token row whose access token expired and whose refresh token idled out (90 days) or was revoked or rotated more
  than a day ago is deleted.

Revoked CLIENTS are kept for the record (their rows answer "revoked" on the Connected clients page). Synchronous
(Celery's session); the conformance harness runs it through `AsyncSession.run_sync`.
"""
from __future__ import annotations

from datetime import datetime, timedelta
from typing import Optional

from sqlalchemy import and_, delete, or_, select
from sqlalchemy.orm import Session

from src.models.mcp_client_auth import McpAuthorization, McpClient, McpToken

from . import clock
from .service import REFRESH_TOKEN_IDLE_SECONDS, UNUSED_REGISTRATION_PRUNE_SECONDS

KEEP_SPENT = timedelta(days=1)


def prune(session: Session, now: Optional[datetime] = None) -> list[str]:
    """Delete what retention allows; return the never-authorized client ids it deleted (sorted). Commits."""
    now = now or clock.now()
    cutoff = now - timedelta(seconds=UNUSED_REGISTRATION_PRUNE_SECONDS)
    unused = sorted(session.execute(
        select(McpClient.client_id).where(McpClient.kind == "oauth", McpClient.approved_at.is_(None),
                                          McpClient.revoked_at.is_(None), McpClient.registered_at < cutoff)
    ).scalars().all())
    if unused:
        session.execute(delete(McpAuthorization).where(McpAuthorization.client_id.in_(unused)))
        session.execute(delete(McpToken).where(McpToken.client_id.in_(unused)))
        session.execute(delete(McpClient).where(McpClient.client_id.in_(unused)))
    spent = now - KEEP_SPENT
    session.execute(delete(McpAuthorization).where(
        McpAuthorization.expires_at < spent,
        or_(McpAuthorization.code_hash.is_(None), McpAuthorization.code_used_at.is_not(None),
            McpAuthorization.code_expires_at < spent)))
    idle = now - timedelta(seconds=REFRESH_TOKEN_IDLE_SECONDS)
    session.execute(delete(McpToken).where(
        McpToken.access_expires_at < spent,
        or_(McpToken.refresh_last_used_at < idle,
            and_(McpToken.revoked_at.is_not(None), McpToken.revoked_at < spent),
            and_(McpToken.rotated_at.is_not(None), McpToken.rotated_at < spent))))
    session.commit()
    return unused
