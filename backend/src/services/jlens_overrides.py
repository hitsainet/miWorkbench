"""The operator's override of a blocked J-lens gate (050 FR-050.13 to FR-050.17; FTDD 4.5, 6.3; FTID 3.9; D20).

An override lets BR-104 work run on a lens whose gate blocks it (none, stale, NO-GO, or an unrecorded identity, D50).
It never makes a lens gated: the gate route, 051's handoff and miForge's fold do not accept it as authorization.

* **One approval stands per lens file and path class (D20).** `standing(lens_sha256, path_class)` reads the latest event
  of the pair; a grant stands, a revocation ends it. The pair is keyed by the lens file's SHA-256, so a changed lens has
  no standing override and the next request asks again.
* **The operator grants at once; an agent asks.** The UI (no agent header) acknowledges and the grant row is written
  with an approval id from the approvals id space (`grant_operator`). An agent's request files the approval
  `acknowledge_jlens_ungated` and answers pending (`file_request`); approving it is a RECORD execution
  (`record_grant`, called by `mcp_approvals`), which re-reads the lens digest and refuses when the lens changed.
* **Revocation** stops new runs only; stored results keep the record they ran under, and the listing shows `revoked_at`.
  The operator revokes at once (`revoke_operator`); an agent's revocation is itself an approval
  (`revoke_jlens_override`, RECORD, `record_revocation`).
* **Append-only** (FR-050.17): `models.jlens_override` refuses updates and deletes in the ORM and the database.
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from ..models.jlens_override import JLensOverrideEvent
from .jlens_gate import JLensRefusal, OverrideNeeded, PathClass

ACKNOWLEDGE_ACTION = "acknowledge_jlens_ungated"
REVOKE_ACTION = "revoke_jlens_override"
DECIDED_IN = "miworkbench"


def _iso(value: Optional[datetime]) -> Optional[str]:
    if value is None:
        return None
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.isoformat()


def record_of(grant: JLensOverrideEvent) -> Dict[str, Any]:
    """The override record a result made under it carries (FR-050.13)."""
    return {"approval_id": grant.approval_id, "approved_at": _iso(grant.decided_at), "reason": grant.reason,
            "lens_sha256": grant.lens_sha256, "path_class": grant.path_class, "slug": grant.slug,
            "requested_by": grant.requested_by, "decided_in": DECIDED_IN}


def reason_required(reason: Optional[str]) -> str:
    text = (reason or "").strip()
    if not text:
        raise JLensRefusal(422, "jlens_override_reason_required",
                           "An override needs a reason: say why this lens may be used while its gate blocks it.",
                           {"argument": "override_reason"})
    return text


# ── the standing state ────────────────────────────────────────────────────────────────────────────────────────


def standing_in(session: Any, lens_sha256: Optional[str], path_class: PathClass | str) -> Optional[Dict[str, Any]]:
    """The standing override of `(lens_sha256, path_class)`, or None: the pair's latest GRANT, unless that grant has
    been revoked. One approval stands per pair (D20): a newer grant supersedes an older one, and revoking an older,
    already ended grant again does not end the newer one (050-1 review; the latest-event rule did)."""
    if not lens_sha256:
        return None
    value = getattr(path_class, "value", path_class)
    pair = (JLensOverrideEvent.lens_sha256 == lens_sha256, JLensOverrideEvent.path_class == value)
    latest = (session.query(JLensOverrideEvent)
              .filter(*pair, JLensOverrideEvent.event == "grant")
              .order_by(JLensOverrideEvent.decided_at.desc())
              .first())
    if latest is None:
        return None
    revoked = (session.query(JLensOverrideEvent)
               .filter(*pair, JLensOverrideEvent.event == "revoke",
                       JLensOverrideEvent.approval_id == latest.approval_id)
               .first())
    return None if revoked is not None else record_of(latest)


def standing(lens_sha256: Optional[str], path_class: PathClass | str) -> Optional[Dict[str, Any]]:
    """`standing_in` on its own sync session: the `standing` callable `jlens_gate.evaluate` and the workers take."""
    from ..core.database import get_sync_db

    with get_sync_db() as session:
        return standing_in(session, lens_sha256, path_class)


# ── granting ──────────────────────────────────────────────────────────────────────────────────────────────────


def request_payload(need: OverrideNeeded) -> Dict[str, Any]:
    """What an agent's request carries, and what the operator approves (FR-050.13)."""
    return {"slug": need.block.slug, "lens_sha256": need.block.lens_sha256, "path_class": need.path_class.value,
            "reason": reason_required(need.reason)}


def grant_operator(need: OverrideNeeded) -> Dict[str, Any]:
    """The operator acknowledged in the UI: an approved approval row (the same id space as every approval) and the
    grant, in one transaction. Returns the record."""
    from ..core.database import get_sync_db
    from ..models.agent_approval import AgentApprovalRequest, ApprovalStatus

    payload = request_payload(need)
    now = datetime.now(timezone.utc)
    with get_sync_db() as session:
        approval = AgentApprovalRequest(tool_name=ACKNOWLEDGE_ACTION, payload=payload,
                                        status=ApprovalStatus.APPROVED.value, requested_by="operator",
                                        decided_by="operator", resolved_at=now)
        session.add(approval)
        session.flush()
        grant = JLensOverrideEvent(event="grant", approval_id=approval.id, lens_sha256=payload["lens_sha256"],
                                   path_class=payload["path_class"], slug=payload["slug"], reason=payload["reason"],
                                   origin="operator", decided_at=now, requested_by="operator")
        session.add(grant)
        session.commit()
        return record_of(grant)


class OverridePending(Exception):
    """An agent's override request was filed (or one for the same lens and path class already waits). Answered 202 by
    the route; the agent calls again, with no header, once the operator approves (the approval is never consumed)."""

    def __init__(self, approval_id: str, action: str, payload: Dict[str, Any], duplicate: bool) -> None:
        super().__init__(approval_id)
        self.approval_id, self.action, self.payload, self.duplicate = approval_id, action, payload, duplicate

    def body(self) -> Dict[str, Any]:
        """The gate's pending answer (`PendingApprovalAnswer`, valid in the result language), with an EMPTY
        `retry_with_header`: an override is recorded, not consumed, so the same request is sent again unchanged (an
        approval header would be spent by the route's own approval gate, for another action)."""
        what = ("run on this lens while its gate blocks it" if self.action == ACKNOWLEDGE_ACTION
                else "revoke this override")
        again = "pending already, filed earlier" if self.duplicate else "filed"
        return {
            "approval_request_id": self.approval_id,
            "status": "pending_approval",
            "action": self.action,
            "retry_with_header": {},
            "approval": {
                "id": self.approval_id, "status": "pending", "decide_in": "miworkbench", "then": "call_again_with",
                "action": self.action,
                "summary": (f"{self.action} ({again}): a request to {what} ({self.payload.get('slug')}, "
                            f"{self.payload.get('path_class')}). Once the operator approves it in miWorkbench, send "
                            "the same request again with no approval header: the override stands.")[:500],
            },
        }

    def to_response(self) -> Any:
        from fastapi.responses import JSONResponse

        return JSONResponse(status_code=202, content=self.body())


async def _file(action: str, payload: Dict[str, Any], requested_by: str, match: Dict[str, Any]) -> OverridePending:
    """File `action` unless a pending one with the same `match` fields waits; return the pending answer."""
    from sqlalchemy import select

    from ..api.v1.endpoints import mcp_approvals
    from ..core.database import AsyncSessionLocal
    from ..models.agent_approval import AgentApprovalRequest, ApprovalStatus

    async with AsyncSessionLocal() as db:
        rows = (await db.execute(select(AgentApprovalRequest).where(
            AgentApprovalRequest.tool_name == action,
            AgentApprovalRequest.status == ApprovalStatus.PENDING.value))).scalars().all()
        for row in rows:
            if all((row.payload or {}).get(k) == v for k, v in match.items()):
                return OverridePending(row.id, action, row.payload, duplicate=True)
    row = await mcp_approvals.file_request(action, payload, requested_by=requested_by)
    return OverridePending(row.id, action, payload, duplicate=False)


async def file_request(need: OverrideNeeded, requested_by: str) -> OverridePending:
    """An agent's override request: filed for the operator (FR-050.13), nothing queued."""
    payload = request_payload(need)
    return await _file(ACKNOWLEDGE_ACTION, payload, requested_by,
                       {"lens_sha256": payload["lens_sha256"], "path_class": payload["path_class"]})


def current_lens_sha256(slug: str) -> Optional[str]:
    """The lens file's SHA-256 now, by slug, or None when no lens has the slug."""
    from ..core.config import settings
    from .jlens_artifact_service import JLensArtifactService
    from .jlens_identity import file_digest

    for ref in JLensArtifactService(settings.jlens_artifacts_dir).list_artifacts():
        if ref.slug == slug:
            return file_digest(ref.lens_path)
    return None


def record_grant(approval: Any) -> JLensOverrideEvent:
    """The RECORD execution of an approved `acknowledge_jlens_ungated` (`mcp_approvals.RECORD_WRITERS`): the grant row
    to add in the transaction that marks the request approved. Re-reads the lens digest: a lens that changed since the
    request is refused, and nothing is recorded (FR-050.14)."""
    payload = approval.payload or {}
    now = current_lens_sha256(str(payload.get("slug")))
    if now is None or now != payload.get("lens_sha256"):
        raise JLensRefusal(
            409, "jlens_override_lens_changed",
            f"The lens {payload.get('slug')!r} changed (or is gone) since this override was requested; the request "
            "cannot be approved. Ask again so the decision is about this lens.",
            {"slug": payload.get("slug"), "requested_lens_sha256": payload.get("lens_sha256"), "lens_sha256": now})
    return JLensOverrideEvent(event="grant", approval_id=approval.id, lens_sha256=payload["lens_sha256"],
                              path_class=payload["path_class"], slug=payload["slug"],
                              reason=reason_required(payload.get("reason")), origin="operator",
                              decided_at=datetime.now(timezone.utc), requested_by=approval.requested_by)


# ── revoking ──────────────────────────────────────────────────────────────────────────────────────────────────


def _grant(session: Any, approval_id: str) -> JLensOverrideEvent:
    grant = (session.query(JLensOverrideEvent)
             .filter(JLensOverrideEvent.approval_id == approval_id, JLensOverrideEvent.event == "grant").first())
    if grant is None:
        raise JLensRefusal(404, "jlens_override_not_found", f"No override grant has the approval id {approval_id!r}.",
                           {"approval_id": approval_id})
    return grant


def revoke_payload(approval_id: str, reason: Optional[str]) -> Dict[str, Any]:
    """What an agent's revocation request carries: the grant it ends, read now, and why."""
    from ..core.database import get_sync_db

    text = reason_required(reason)
    with get_sync_db() as session:
        grant = _grant(session, approval_id)
        return {"approval_id": approval_id, "slug": grant.slug, "lens_sha256": grant.lens_sha256,
                "path_class": grant.path_class, "reason": text}


def _revocation(payload: Dict[str, Any], requested_by: Optional[str]) -> JLensOverrideEvent:
    return JLensOverrideEvent(event="revoke", approval_id=payload["approval_id"], lens_sha256=payload["lens_sha256"],
                              path_class=payload["path_class"], slug=payload["slug"],
                              reason=reason_required(payload.get("reason")), origin="operator",
                              decided_at=datetime.now(timezone.utc), requested_by=requested_by)


def revoke_operator(approval_id: str, reason: Optional[str]) -> Dict[str, Any]:
    """The operator revokes in the UI: the revocation row, at once. Returns the grant's listing entry."""
    from ..core.database import get_sync_db

    payload = revoke_payload(approval_id, reason)
    with get_sync_db() as session:
        session.add(_revocation(payload, "operator"))
        session.commit()
        return next(e for e in list_in(session, slug=payload["slug"]) if e["approval_id"] == approval_id)


async def file_revocation(approval_id: str, reason: Optional[str], requested_by: str) -> OverridePending:
    from starlette.concurrency import run_in_threadpool

    payload = await run_in_threadpool(revoke_payload, approval_id, reason)
    return await _file(REVOKE_ACTION, payload, requested_by, {"approval_id": approval_id})


def record_revocation(approval: Any) -> JLensOverrideEvent:
    """The RECORD execution of an approved `revoke_jlens_override`: the revocation row."""
    return _revocation(dict(approval.payload or {}), approval.requested_by)


# ── reading ───────────────────────────────────────────────────────────────────────────────────────────────────


def list_in(session: Any, *, slug: Optional[str] = None,
            lens_sha256s: Optional[Dict[str, str]] = None) -> List[Dict[str, Any]]:
    """Every grant, newest first, with `revoked_at` (null while it stands) and `standing`.

    ENH-016 B5: `slug` is a LENS ID, and an override follows its lens FILE (it is keyed by `lens_sha256`), which
    `make-default` can move between ids. So the filter is: the events recorded under this id, plus those of the file
    now under it, minus those of a file now under ANOTHER id. `lens_sha256s` maps each live lens id to its file digest
    (read from disk by `list_for`); without it the filter is the recorded id alone, as before.
    """
    from sqlalchemy import or_

    query = session.query(JLensOverrideEvent)
    if slug:
        current = (lens_sha256s or {}).get(slug)
        elsewhere = [sha for lid, sha in (lens_sha256s or {}).items() if lid != slug and sha != current]
        cond = JLensOverrideEvent.slug == slug
        if current:
            cond = or_(cond, JLensOverrideEvent.lens_sha256 == current)
        query = query.filter(cond)
        if elsewhere:
            query = query.filter(JLensOverrideEvent.lens_sha256.notin_(elsewhere))
    rows = query.order_by(JLensOverrideEvent.decided_at.desc()).all()
    revoked: Dict[str, Any] = {}
    for row in rows:
        if row.event == "revoke":
            revoked.setdefault(row.approval_id, row)  # newest first: keep the latest revocation's time
    out = []
    for grant in (r for r in rows if r.event == "grant"):
        revocation = revoked.get(grant.approval_id)
        entry = record_of(grant)
        entry["revoked_at"] = _iso(revocation.decided_at) if revocation is not None else None
        entry["revoke_reason"] = revocation.reason if revocation is not None else None
        now = standing_in(session, grant.lens_sha256, grant.path_class)
        entry["standing"] = now is not None and now["approval_id"] == grant.approval_id
        out.append(entry)
    return out


def list_for(slug: Optional[str] = None) -> List[Dict[str, Any]]:
    from ..core.database import get_sync_db

    lens_sha256s = _live_lens_digests() if slug else None
    with get_sync_db() as session:
        return list_in(session, slug=slug, lens_sha256s=lens_sha256s)


def _live_lens_digests() -> Dict[str, str]:
    """Each live lens id and its file's SHA-256 now (ENH-016 B5)."""
    from ..core.config import settings
    from .jlens_artifact_service import JLensArtifactService
    from .jlens_identity import file_digest

    return {ref.slug: file_digest(ref.lens_path)
            for ref in JLensArtifactService(settings.jlens_artifacts_dir).list_artifacts()}
