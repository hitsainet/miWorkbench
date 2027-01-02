"""miWorkbench's client for miForge's WSP API (ENH-010 044 FR-11, FTASKS 12.1, 12.2; FTDD §6).

Used by the experiment driver (`services/wsp_experiments.py`) and the experiment import (FR-14). The MCP pod has its
own reader (`mcp_server/miforge_client.py`); this one runs in the backend and its `wsp` worker.

* **Not configured or not answering is `Unavailable`**, with a reason in plain words: `MIFORGE_API_URL` empty, a
  refused connection, a timeout, a 5xx, or a 2xx that is not JSON (a misrouted ingress serves an HTML page with 200,
  the `miforge_block` lesson of `mcp_server/tools/gpu_ops.py`). miWorkbench works without miForge (P18): captures,
  bundles, the scorer and the file import never call this module.
* **A 4xx is miForge's own refusal**, raised as `Refused(status, code, message, detail)` from miForge's
  `{"error": {"code", "message", "details"}}` body (miForge `core/errors.py`), so a caller can act on the code (`wsp_bundle_not_imported`) or relay it.
* **Every request carries `X-Miforge-Agent: agent:miworkbench`** (P39, P54, R1B-X2), set once in `MiForgeWsp`'s
  client: without it miForge treats the caller as the operator (`miForge/backend/src/api/agent_origin.py`), and a run
  this app starts would skip the operator's approval in miForge.

Route names are module constants (`ROUTES`), each one of miForge's live routes under `/api/v1`
(`test_miforge_wsp_route_names.py` holds them to miForge's own router when the sibling is present).
"""
from __future__ import annotations

import hashlib
from typing import Any, Dict, List, Optional, Tuple

import httpx

AGENT_HEADER = "X-Miforge-Agent"
#: miForge's agent value for this app (miForge `api/agent_origin.py`: `agent:<name>`).
AGENT_VALUE = "agent:miworkbench"
#: The owner miForge records for this app's bundles (the bundle reference's `owner`; `wsp_heldout_uses.OWNER`).
OWNER = "miworkbench"
TIMEOUT_S = 15.0
#: miForge's `evaluate` scores every head on every held-out set through this app's scorer; the D128 scorer took
#: minutes per call (2026-11-22), so the evaluation's own call waits much longer than a read.
EVALUATE_TIMEOUT_S = 3600.0

#: miForge's WSP routes this module calls, `(method, path under /api/v1)` (miForge `api/v1/endpoints/wsp_*.py`,
#: `approvals.py`).
ROUTES: Dict[str, Tuple[str, str]] = {
    "import_bundle": ("POST", "/wsp/bundles/import"),
    "get_bundle": ("GET", "/wsp/bundles/{bundle_sha256}"),
    "start_run": ("POST", "/wsp/runs"),
    "list_runs": ("GET", "/wsp/runs"),
    "get_run": ("GET", "/wsp/runs/{run_id}"),
    "get_run_record": ("GET", "/wsp/runs/{run_id}/record"),
    "get_approval": ("GET", "/approvals/{approval_id}"),
    # Review W-2 (2026-11-28): before a start is sent, the approvals already filed for this experiment (its
    # `caller_ref` is in the stored start body), so a start whose answer was lost is never filed twice.
    "list_approvals": ("GET", "/approvals"),
    "evaluate": ("POST", "/wsp/candidates/{candidate_id}/evaluate"),
    "get_verdict": ("GET", "/wsp/candidates/{candidate_id}/verdict"),
    "get_run_document": ("GET", "/wsp/candidates/{candidate_id}/run-document"),
    "get_patch": ("GET", "/wsp/candidates/{candidate_id}/patch/{name}"),
    "list_endpoints": ("GET", "/wsp/endpoints"),
    # 2026-12-26 (miForge `feat/wsp-direct-patch-rescore`, run contract revision 10): a candidate re-scored with new
    # evaluation settings (a NEW verdict; the run's own is never replaced), its re-scores, and a hand-written program
    # submitted for a verdict like an editor's (miForge's operator decides an agent's submission: `wsp_session`).
    "rescore": ("POST", "/wsp/candidates/{candidate_id}/rescore"),
    "list_rescores": ("GET", "/wsp/candidates/{candidate_id}/rescores"),
    "submit_program": ("POST", "/wsp/submissions"),
}
API_PREFIX = "/api/v1"


class Unavailable(Exception):
    """miForge cannot be asked: not configured, unreachable, or not answering as miForge (`{"unavailable":
    "miforge", "reason": …}` on the wire)."""

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason

    def answer(self) -> Dict[str, Any]:
        return {"unavailable": "miforge", "reason": self.reason}


class Refused(Exception):
    """miForge refused the call (a 4xx) with its own code."""

    def __init__(self, status: int, code: str, message: str, detail: Optional[Dict[str, Any]] = None):
        super().__init__(f"{code}: {message}")
        self.status, self.code, self.message, self.detail = status, code, message, dict(detail or {})


def base_url() -> str:
    from ..core.config import settings

    return (settings.miforge_api_url or "").strip()


class MiForgeWsp:
    """One connection to miForge. `transport` lets a test hand in a recording transport; every request goes through
    the one `httpx.Client` made here, which carries the agent header."""

    def __init__(self, url: Optional[str] = None, *, transport: Optional[httpx.BaseTransport] = None,
                 timeout: float = TIMEOUT_S):
        url = base_url() if url is None else url
        if not url:
            raise Unavailable("MIFORGE_API_URL is not set on this backend, so miForge cannot be asked; captures, "
                              "bundles, scoring and the file import work without it")
        self.url = url.rstrip("/")
        self._client = httpx.Client(base_url=self.url, timeout=timeout, transport=transport,
                                    headers={AGENT_HEADER: AGENT_VALUE})

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> "MiForgeWsp":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    # ── the one request path ──────────────────────────────────────────────────

    def _send(self, name: str, *, params: Optional[Dict[str, Any]] = None, json: Any = None,
              query: Optional[Dict[str, Any]] = None, timeout: Optional[float] = None) -> httpx.Response:
        method, template = ROUTES[name]
        path = API_PREFIX + template.format(**(params or {}))
        try:
            response = self._client.request(method, path, json=json, params=query,
                                            timeout=timeout if timeout is not None else httpx.USE_CLIENT_DEFAULT)
        except httpx.HTTPError as exc:
            raise Unavailable(f"miForge is unreachable on {self.url}{path}: {type(exc).__name__}: {exc}")
        if 400 <= response.status_code < 500:
            raise _refusal(response, path)
        if response.status_code >= 300:
            raise Unavailable(f"miForge answered {response.status_code} on {path}")
        return response

    def _json(self, name: str, **kwargs: Any) -> Dict[str, Any]:
        response = self._send(name, **kwargs)
        try:
            body = response.json()
        except ValueError:
            body = None
        if not isinstance(body, dict):
            raise Unavailable(f"miForge returned no JSON object from {response.request.url.path} (a misrouted ingress "
                              f"or proxy page), so nothing was read")
        body["_status"] = response.status_code
        return body

    def _bytes(self, name: str, **kwargs: Any) -> Tuple[bytes, str]:
        """A served file and the `X-Content-SHA256` miForge stated, checked against the bytes."""
        response = self._send(name, **kwargs)
        data, stated = response.content, response.headers.get("X-Content-SHA256")
        if stated is None or hashlib.sha256(data).hexdigest() != stated:
            raise Unavailable(f"{response.request.url.path} arrived without a matching X-Content-SHA256 (stated "
                              f"{stated}), so it was not used")
        return data, stated

    # ── the calls (FTDD §6) ───────────────────────────────────────────────────

    def import_bundle(self, bundle_id: str, bundle_sha256: str) -> Dict[str, Any]:
        return self._json("import_bundle", json={"owner": OWNER, "bundle_id": bundle_id,
                                                 "bundle_sha256": bundle_sha256})

    def get_bundle(self, bundle_sha256: str) -> Dict[str, Any]:
        return self._json("get_bundle", params={"bundle_sha256": bundle_sha256})

    def start_run(self, body: Dict[str, Any]) -> Dict[str, Any]:
        """`201 {run_id, request_sha256, status}` (a local inspect runs at once) or `202` miForge's pending approval
        (`wsp_session` / `wsp_session_external`); `_status` says which."""
        return self._json("start_run", json=body)

    def list_runs(self, limit: int = 200, caller_ref: Optional[str] = None) -> List[Dict[str, Any]]:
        """miForge's WSP runs, newest first. `caller_ref` (W-5 debt 5, D2) asks miForge for only the runs whose start
        body carried it (miForge's additive `?caller_ref=`, train CL); a miForge without that filter ignores the
        parameter and answers its newest `limit` runs, so a caller still matches `caller_ref` itself."""
        query: Dict[str, Any] = {"limit": limit}
        if caller_ref is not None:
            query["caller_ref"] = caller_ref
        body = self._json("list_runs", query=query)
        runs = body.get("runs")
        if not isinstance(runs, list):
            raise Unavailable("miForge's run list has no `runs` list")
        return [r for r in runs if isinstance(r, dict)]

    def get_run(self, run_id: str) -> Dict[str, Any]:
        return self._json("get_run", params={"run_id": run_id})

    def get_run_record(self, run_id: str) -> Dict[str, Any]:
        return self._json("get_run_record", params={"run_id": run_id})

    def get_approval(self, approval_id: str) -> Dict[str, Any]:
        return self._json("get_approval", params={"approval_id": approval_id})

    def list_approvals(self, limit: int = 500, caller_ref: Optional[str] = None) -> List[Dict[str, Any]]:
        """miForge's approvals, newest first, each with its stored request (`payload`: the route's value parameters,
        so a start's body is `payload.body`, with its `caller_ref`). `caller_ref`: as `list_runs` (D2)."""
        query: Dict[str, Any] = {"limit": limit}
        if caller_ref is not None:
            query["caller_ref"] = caller_ref
        body = self._json("list_approvals", query=query)
        rows = body.get("approvals")
        if not isinstance(rows, list):
            raise Unavailable("miForge's approval list has no `approvals` list")
        return [r for r in rows if isinstance(r, dict)]

    def evaluate(self, candidate_id: str, request_sha256: str) -> Dict[str, Any]:
        return self._json("evaluate", params={"candidate_id": candidate_id},
                          json={"request_sha256": request_sha256}, timeout=EVALUATE_TIMEOUT_S)

    def get_verdict(self, candidate_id: str) -> Dict[str, Any]:
        return self._json("get_verdict", params={"candidate_id": candidate_id})

    def get_run_document_snapshot(self, candidate_id: str, verdict_id: str) -> Tuple[bytes, str]:
        """FR-016.33a: EXACTLY the bytes stored with that verdict (RFC 8785, without `run_sha256` and
        `program_reruns`); the stated digest is the verdict's `run_sha256`."""
        return self._bytes("get_run_document", params={"candidate_id": candidate_id},
                           query={"verdict_id": verdict_id})

    def get_patch(self, candidate_id: str, name: str) -> bytes:
        if name not in ("patch.json", "edit.npz"):
            raise ValueError(f"no patch file {name!r}")
        return self._bytes("get_patch", params={"candidate_id": candidate_id, "name": name})[0]

    def rescore(self, candidate_id: str, settings: Dict[str, Any]) -> Dict[str, Any]:
        """The candidate and its controls scored again with `settings` (`primary_sets`, `min_gain_pp`, `guards`, `B`;
        a key left out keeps the run's): miForge scores every head through this app's scorer, so it waits as long
        as an evaluation. The same settings again answer the stored re-score."""
        return self._json("rescore", params={"candidate_id": candidate_id}, json=dict(settings),
                          timeout=EVALUATE_TIMEOUT_S)

    def list_rescores(self, candidate_id: str) -> List[Dict[str, Any]]:
        """The candidate's re-scores (verdict documents), newest first."""
        body = self._json("list_rescores", params={"candidate_id": candidate_id})
        items = body.get("items")
        if not isinstance(items, list):
            raise Unavailable("miForge's re-score list has no `items` list")
        return [r for r in items if isinstance(r, dict)]

    def submit_program(self, like_run_id: str, program: str, support_kind: str) -> Dict[str, Any]:
        """`201 {run_id, request_sha256, status, program_sha256, author}`, or `202` miForge's pending approval
        (`wsp_session`: this app's calls are an agent's); `_status` says which."""
        return self._json("submit_program", json={"like_run_id": like_run_id, "program": program,
                                                   "support_set": {"kind": support_kind}})

    def list_endpoints(self) -> List[Dict[str, Any]]:
        body = self._json("list_endpoints")
        rows = body.get("endpoints")
        if not isinstance(rows, list):
            raise Unavailable("miForge's endpoint list has no `endpoints` list")
        return [r for r in rows if isinstance(r, dict)]


def _refusal(response: httpx.Response, path: str) -> Refused:
    try:
        error = (response.json() or {}).get("error") or {}
    except (ValueError, AttributeError):
        error = {}
    if not isinstance(error, dict):
        error = {}
    detail = error.get("details") if isinstance(error.get("details"), dict) else {}
    return Refused(response.status_code, str(error.get("code") or f"miforge_{response.status_code}"),
                   str(error.get("message") or f"miForge refused {path}"), detail)
