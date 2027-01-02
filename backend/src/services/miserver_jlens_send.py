"""Send a stored J-Lens handoff to miServer by its id (acceptance 2026-12-18, gaps G1 and G2).

WHY. A handoff document is large (the 2026-12-18 one was 368 KB, 354 KB of it a profile's directions), too large for an
agent to read through MCP and paste back into `miserver_import_jlens_lens(handoff=…)`. So miWorkbench reads its own
stored document and posts it to miServer itself: the lens (`POST /api/jlens/lenses/import` with `handoff`), and, when
asked, each watchlist entry (`POST /api/jlens/watchlists/import`) and each intervention profile
(`POST /api/jlens/profiles/import`). Every item is reported on its own: one refused entry does not stop the others.

This is the one place miWorkbench WRITES to miServer from the backend; it writes only what miServer's import routes
take from any client (an import is not gated there: it arms nothing, mounts nothing and changes nothing served).
miServer never calls miWorkbench (ENH-005 D16 holds).

⚠ THE ROUTE NAMES ARE miServer's (046 FR-046.3, 047 FR-047.2, 048 FR-048.1), module constants pinned against
miServer's own `app.openapi()` by `tests/unit/test_miserver_jlens_send.py` (skips loudly without the sibling
checkout; fails under `MIWORKBENCH_REQUIRE_CROSS_REPO_CHECKS=1`).

PRIVACY. Nothing here logs a document or an answer; the report carries ids, counts and miServer's codes and messages.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

import httpx

from .miserver_read import _client, _unwrap, base_url

LENS_IMPORT_ROUTE = "/api/jlens/lenses/import"
WATCHLIST_IMPORT_ROUTE = "/api/jlens/watchlists/import"
PROFILE_IMPORT_ROUTE = "/api/jlens/profiles/import"
PROFILE_SCOPE_ROUTE = "/api/jlens/profiles/{profile_id}/scope"  # miServer v1.51
PROFILE_ROUTE = "/api/jlens/profiles/{profile_id}"  # PATCH {name}: the rename (miServer, demo gap G1 2026-12-19)

SEND_TIMEOUT = httpx.Timeout(120.0, connect=5.0)


class NotConfigured(Exception):
    """`MISERVER_API_URL` is unset: miServer is not connected (a normal, complete state)."""


class Unreachable(Exception):
    """miServer did not answer at all (connection refused, timeout)."""


def _error_of(response: httpx.Response) -> Dict[str, Any]:
    """miServer's refusal as `{http_status, code, message, details}` (its `ApiResponse` error, or FastAPI's detail)."""
    try:
        body = response.json()
    except ValueError:
        return {"http_status": response.status_code, "miserver_code": None, "message": response.text[:300], "details": None}
    err = body.get("error") if isinstance(body, dict) else None
    if isinstance(err, dict):
        details = err.get("details")
        return {"http_status": response.status_code, "miserver_code": err.get("code"), "message": err.get("message"),
                "details": details if isinstance(details, dict) else None}
    detail = body.get("detail") if isinstance(body, dict) else body
    if isinstance(detail, dict):
        return {"http_status": response.status_code, "miserver_code": detail.get("code"), "message": detail.get("message"),
                "details": None}
    return {"http_status": response.status_code, "miserver_code": None, "message": str(detail)[:300], "details": None}


def _post(client: httpx.Client, path: str, body: Any, *, method: str = "POST", **params: Any) -> Dict[str, Any]:
    """`{"ok": True, "answer": …}` or `{"ok": False, "error": …}`; raises `Unreachable` when nothing answered."""
    try:
        response = client.request(method, path, json=body, params=params or None)
    except httpx.HTTPError as exc:
        raise Unreachable(f"miServer at {base_url()} could not be reached ({type(exc).__name__})") from exc
    if response.status_code >= 400:
        return {"ok": False, "error": _error_of(response)}
    try:
        return {"ok": True, "answer": _unwrap(response.json())}
    except ValueError:
        return {"ok": False, "error": {"http_status": response.status_code, "miserver_code": None,
                                       "message": "miServer's answer was not JSON", "details": None}}


def send_handoff(document: Dict[str, Any], *, include_watchlists: bool = False, include_profiles: bool = False,
                 on_conflict: str = "rename", profile_scope: Optional[str] = None,
                 profile_names: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
    """Import `document`'s lens into miServer, and with the flags its watchlists and profiles, one report per item.

    The lens goes first: a profile names the lens by its shipped digest, and miServer refuses a profile whose lens it
    does not hold. A lens refused does not stop the entries; each answers for itself. Raises `NotConfigured` or
    `Unreachable` before anything is reported, when miServer cannot be asked at all."""
    client = _client(SEND_TIMEOUT)
    if client is None:
        raise NotConfigured("miServer is not connected (MISERVER_API_URL is not set on the miWorkbench backend)")
    watchlists: List[Dict[str, Any]] = list(document.get("watchlists") or [])
    profiles: List[Dict[str, Any]] = list(document.get("profiles") or [])
    report: Dict[str, Any] = {"handoff_id": document.get("handoff_id"), "lens": None, "watchlists": [], "profiles": [],
                              "not_sent": {"watchlists": 0 if include_watchlists else len(watchlists),
                                           "profiles": 0 if include_profiles else len(profiles)}}
    with client:
        lens = _post(client, LENS_IMPORT_ROUTE, {"handoff": document})
        if lens["ok"]:
            answer = lens["answer"] if isinstance(lens["answer"], dict) else {}
            report["lens"] = {"status": "imported", "lens_id": answer.get("id"),
                              "import_status": answer.get("import_status"), "lens_sha256": answer.get("lens_sha256"),
                              "error": None}
        else:
            report["lens"] = {"status": "refused", "lens_id": None, "import_status": None, "lens_sha256": None,
                              "error": lens["error"]}
        if include_watchlists:
            for index, entry in enumerate(watchlists):
                sent = _post(client, WATCHLIST_IMPORT_ROUTE, entry, on_conflict=on_conflict)
                answer = sent.get("answer") if sent["ok"] and isinstance(sent.get("answer"), dict) else {}
                report["watchlists"].append({
                    "index": index, "status": "imported" if sent["ok"] else "refused",
                    "watchlist_id": answer.get("watchlist_id"), "name": answer.get("name"), "error": sent.get("error"),
                })
        if include_profiles:
            for index, profile in enumerate(profiles):
                params = {"scope": profile_scope} if profile_scope else {}
                sent = _post(client, PROFILE_IMPORT_ROUTE, profile, **params)
                answer = sent.get("answer") if sent["ok"] and isinstance(sent.get("answer"), dict) else {}
                entry = {
                    "index": index, "status": "imported" if sent["ok"] else "refused",
                    "profile_id": answer.get("id"), "name": answer.get("name"), "scope": answer.get("scope"),
                    "error": sent.get("error"), "rename": None,
                }
                # THE NAME CHOSEN AT EXPORT (demo gap G1): the profile document has no name field (the handoff schema
                # is closed), so miServer names an import after its `pr_…` id; the export's `profile_names` are kept
                # beside the stored handoff and applied here with miServer's rename, one PATCH per named profile.
                wanted = (profile_names or {}).get(str((profile.get("evidence") or {}).get("record_key")))
                if sent["ok"] and wanted and answer.get("id") and wanted != answer.get("name"):
                    renamed = _post(client, PROFILE_ROUTE.format(profile_id=answer["id"]), {"name": wanted},
                                    method="PATCH")
                    if renamed["ok"]:
                        got = renamed["answer"] if isinstance(renamed["answer"], dict) else {}
                        entry["name"] = got.get("name") or wanted
                        entry["rename"] = {"status": "renamed", "name": entry["name"], "error": None}
                    else:
                        entry["rename"] = {"status": "refused", "name": wanted, "error": renamed["error"]}
                report["profiles"].append(entry)
    items = [report["lens"], *report["watchlists"], *report["profiles"]]
    report["imported"] = sum(1 for i in items if i["status"] == "imported")
    report["refused"] = sum(1 for i in items if i["status"] == "refused")
    return report


class Refused(Exception):
    """miServer answered an error; `error` is its `{http_status, miserver_code, message, details}`."""

    def __init__(self, error: Dict[str, Any]):
        super().__init__(error.get("message") or error.get("miserver_code") or "refused")
        self.error = error


def set_profile_scope(profile_id: str, scope: str) -> Dict[str, Any]:
    """Set where an inactive miServer profile acts (`POST /api/jlens/profiles/{id}/scope`, miServer v1.51); answers
    `{profile_id, name, scope, active, primitive}`. Raises `NotConfigured`, `Unreachable` or `Refused`."""
    client = _client(SEND_TIMEOUT)
    if client is None:
        raise NotConfigured("miServer is not connected (MISERVER_API_URL is not set on the miWorkbench backend)")
    with client:
        sent = _post(client, PROFILE_SCOPE_ROUTE.format(profile_id=profile_id), {"scope": scope})
    if not sent["ok"]:
        raise Refused(sent["error"])
    answer = sent["answer"] if isinstance(sent["answer"], dict) else {}
    return {"profile_id": answer.get("id") or profile_id, "name": answer.get("name"),
            "scope": answer.get("scope") or scope, "active": answer.get("active"), "primitive": answer.get("primitive")}


def rename_profile(profile_id: str, name: str) -> Dict[str, Any]:
    """Rename a miServer intervention profile (`PATCH /api/jlens/profiles/{id}` `{name}`); answers
    `{profile_id, name, scope, active, primitive}`. Raises `NotConfigured`, `Unreachable` or `Refused`."""
    client = _client(SEND_TIMEOUT)
    if client is None:
        raise NotConfigured("miServer is not connected (MISERVER_API_URL is not set on the miWorkbench backend)")
    with client:
        sent = _post(client, PROFILE_ROUTE.format(profile_id=profile_id), {"name": name}, method="PATCH")
    if not sent["ok"]:
        raise Refused(sent["error"])
    answer = sent["answer"] if isinstance(sent["answer"], dict) else {}
    return {"profile_id": answer.get("id") or profile_id, "name": answer.get("name") or name,
            "scope": answer.get("scope"), "active": answer.get("active"), "primitive": answer.get("primitive")}


def lens_poll_hint(report: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """The next call when the lens is still importing in miServer's background."""
    lens = report.get("lens") or {}
    if lens.get("status") == "imported" and lens.get("import_status") == "importing" and lens.get("lens_id"):
        return {"tool": "miserver_get_jlens_lens", "args": {"lens_id": lens["lens_id"]},
                "why": "miServer downloads the lens in the background; poll until import_status is imported"}
    return None
