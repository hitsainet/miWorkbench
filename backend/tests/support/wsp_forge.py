"""A fake miForge WSP API as an httpx transport (train W-2): bundle import, the gated start, approvals, runs, evaluate,
verdict snapshots and patch files, in miForge's own wire shapes (miForge `api/v1/endpoints/wsp_*.py`,
`approvals.py`, `core/errors.py`). Every request is recorded (method, path, headers, body), so a test asserts payload
and call count. `install(monkeypatch)` makes every `MiForgeWsp()` the code under test builds use it."""
from __future__ import annotations

import hashlib
import json
import re
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

import httpx

URL = "http://miforge.test:8000"


def refusal(status: int, code: str, message: str = "refused", **details: Any) -> httpx.Response:
    return httpx.Response(status, json={"error": {"code": code, "message": message, "details": details}})


class FakeForge:
    def __init__(self) -> None:
        self.requests: List[httpx.Request] = []
        self.bundles: Dict[str, str] = {}          # sha → import_status
        self.import_reads_until_imported = 1        # GETs answering `importing` after the import was asked
        self.not_imported_starts = 0                # starts answering 409 wsp_bundle_not_imported first
        self.start_status = 202                     # 202 pending approval, or 201 (no approval needed)
        self.approval_status = "pending"
        self.approval_result: Optional[Dict[str, Any]] = None
        self.endpoints = [{"id": "ep_local", "model": "qwen", "kind": "openai", "locality": "local",
                           "runs_refused": None, "base_url": "http://secret", "has_key": False},
                          {"id": "ep_external", "model": "claude", "kind": "anthropic", "locality": "external",
                           "runs_refused": None, "base_url": "https://api", "has_key": True}]
        self.runs: Dict[str, Dict[str, Any]] = {}  # run_id → {"row": {...}, "document": {...}}
        self.verdicts: Dict[str, List[Dict[str, Any]]] = {}  # candidate → verdict documents, oldest first
        self.snapshots: Dict[str, bytes] = {}      # verdict_id → snapshot bytes
        self.patch_json: bytes = b"{}"
        self.edit_npz: bytes = b"NPZ"
        self.evaluate_verdict: Optional[Dict[str, Any]] = None
        self.evaluate_refusal: Optional[httpx.Response] = None   # evaluate answers this instead (e.g. a 409 hand-off)
        self.rescores: Dict[str, List[Dict[str, Any]]] = {}  # candidate → re-score verdicts, newest first
        self.submissions: List[Dict[str, Any]] = []  # submitted program bodies, oldest first
        self.filed: List[Dict[str, Any]] = []      # approvals filed by a gated start, oldest first (miForge's rows)
        # miForge's list `limit`s and train CL's additive `?caller_ref=` filter (W-5 D2); False: a miForge without the
        # filter, which ignores the parameter as FastAPI ignores any unknown query parameter.
        self.filters_caller_ref = True

    # ── recording ─────────────────────────────────────────────────────────────

    def calls(self, method: Optional[str] = None, pattern: str = "") -> List[httpx.Request]:
        return [r for r in self.requests if (method is None or r.method == method) and re.search(pattern, r.url.path)]

    def install(self, monkeypatch) -> "FakeForge":
        from src.services import miforge_wsp_client as mc

        real = mc.MiForgeWsp
        transport = httpx.MockTransport(lambda request: self.handler(request))

        def build(url=None, *, transport_=None, timeout=mc.TIMEOUT_S, **_):
            return real(URL, transport=transport, timeout=timeout)

        monkeypatch.setattr(mc, "MiForgeWsp", build)
        monkeypatch.setattr(mc, "base_url", lambda: URL)
        return self

    # ── the routes ────────────────────────────────────────────────────────────

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        path, method = request.url.path, request.method
        body = json.loads(request.content) if request.content else None
        if path == "/api/v1/wsp/endpoints" and method == "GET":
            return httpx.Response(200, json={"endpoints": self.endpoints})
        if path == "/api/v1/wsp/bundles/import" and method == "POST":
            self.bundles[body["bundle_sha256"]] = "importing"
            return httpx.Response(202, json={"bundle_sha256": body["bundle_sha256"], "import_status": "importing",
                                             "queued": True})
        match = re.fullmatch(r"/api/v1/wsp/bundles/([0-9a-f]{64})", path)
        if match and method == "GET":
            sha = match.group(1)
            if sha not in self.bundles:
                return refusal(404, "wsp_bundle_not_found", "No such bundle; import it first.")
            if self.bundles[sha] == "importing":
                if self.import_reads_until_imported <= 0:
                    self.bundles[sha] = "imported"
                self.import_reads_until_imported -= 1
            return httpx.Response(200, json={"bundle_sha256": sha, "import_status": self.bundles[sha],
                                             "import_failure": None})
        if path == "/api/v1/wsp/runs" and method == "POST":
            sha = ((body or {}).get("bundle") or {}).get("bundle_sha256")
            if self.bundles.get(sha) != "imported":   # miForge's `freeze`: never a start on a bundle it does not hold
                return refusal(409, "wsp_bundle_not_imported", "The bundle's import has not completed")
            if self.not_imported_starts > 0:
                self.not_imported_starts -= 1
                return refusal(409, "wsp_bundle_not_imported", "The bundle's import has not completed")
            if self.start_status == 201:
                self.add_run("wsr_direct", status="queued", caller_ref=body.get("caller_ref"))
                return httpx.Response(201, json={"run_id": "wsr_direct", "request_sha256": "d" * 64,
                                                 "status": "queued"})
            # miForge's gate stores the route's value parameters as the approval's payload (`agent_origin.py`):
            # the start body under `body`, with its caller_ref.
            self.filed.append({"approval_id": "ap_1", "action": "wsp_session", "request_digest": "sha256:" + "e" * 64,
                               "expires_at": "2026-11-29T00:00:00+00:00",
                               "payload": {"body": body, "x_miforge_agent": request.headers.get("X-Miforge-Agent")}})
            return httpx.Response(202, json={
                "approval_id": "ap_1", "status": "pending", "action": "wsp_session", "summary": {},
                "request_digest": "sha256:" + "e" * 64, "expires_at": "2026-11-29T00:00:00+00:00",
                "hint": "…", "approval": {"id": "ap_1"}, "next_steps": []})
        if path == "/api/v1/wsp/runs" and method == "GET":
            rows = [dict(r["row"]) for r in self.runs.values()]   # oldest first, as the fake has always answered
            ref = request.url.params.get("caller_ref") if self.filters_caller_ref else None
            if ref is not None:   # miForge `wsp_runs.list_runs`: the stored caller_ref, then the limit
                rows = [r for r in rows if r.get("caller_ref") == ref]
            limit = int(request.url.params.get("limit", 200))
            return httpx.Response(200, json={"runs": rows[-limit:]})   # the newest `limit`
        if path == "/api/v1/approvals" and method == "GET":
            rows = [{**a, "status": self.approval_status, "result": self.approval_result} for a in reversed(self.filed)]
            ref = request.url.params.get("caller_ref") if self.filters_caller_ref else None
            if ref is not None:   # miForge `approval_service.carries_caller_ref`: a value, or an object value's
                rows = [r for r in rows if (r.get("payload") or {}).get("caller_ref") == ref or any(
                    isinstance(v, dict) and v.get("caller_ref") == ref for v in (r.get("payload") or {}).values())]
            limit = int(request.url.params.get("limit", 200))
            rows = rows[:limit]
            return httpx.Response(200, json={"approvals": rows, "count": len(rows),
                                             "pending": sum(r["status"] == "pending" for r in rows), "limit": limit})
        match = re.fullmatch(r"/api/v1/approvals/([^/]+)", path)
        if match and method == "GET":
            return httpx.Response(200, json={"approval_id": match.group(1), "status": self.approval_status,
                                             "result": self.approval_result, "decided_by": "operator",
                                             "decided_at": None, "reason": None, "error": None})
        match = re.fullmatch(r"/api/v1/wsp/runs/([^/]+)/record", path)
        if match and method == "GET":
            run = self.runs.get(match.group(1))
            if run is None:
                return refusal(404, "wsp_run_not_found")
            return httpx.Response(200, json={"run_id": match.group(1), "row": run["row"], "document": run["document"]})
        match = re.fullmatch(r"/api/v1/wsp/runs/([^/]+)", path)
        if match and method == "GET":
            run = self.runs.get(match.group(1))
            return httpx.Response(200, json=run["document"]) if run else refusal(404, "wsp_run_not_found")
        match = re.fullmatch(r"/api/v1/wsp/candidates/([^/]+)/evaluate", path)
        if match and method == "POST":
            if self.evaluate_refusal is not None:
                return self.evaluate_refusal
            verdict = dict(self.evaluate_verdict or verdict_doc("wsv_eval"))
            self.verdicts.setdefault(match.group(1), []).append(verdict)
            return httpx.Response(200, json=verdict)
        match = re.fullmatch(r"/api/v1/wsp/candidates/([^/]+)/run-document", path)
        if match and method == "GET":
            data = self.snapshots.get(request.url.params.get("verdict_id"))
            if data is None:
                return refusal(404, "wsp_verdict_not_found")
            return httpx.Response(200, content=data, headers={"X-Content-SHA256": hashlib.sha256(data).hexdigest()})
        match = re.fullmatch(r"/api/v1/wsp/candidates/([^/]+)/patch/(patch\.json|edit\.npz)", path)
        if match and method == "GET":
            data = self.patch_json if match.group(2) == "patch.json" else self.edit_npz
            return httpx.Response(200, content=data, headers={"X-Content-SHA256": hashlib.sha256(data).hexdigest()})
        # miForge run contract revision 10 (2026-12-26): a candidate's re-score and its list, and a submitted program.
        match = re.fullmatch(r"/api/v1/wsp/candidates/([^/]+)/rescore", path)
        if match and method == "POST":
            verdict = {**verdict_doc("wsv_rescore"), "rescore": {"of_request_sha256": "d" * 64, "settings": body}}
            self.rescores.setdefault(match.group(1), []).insert(0, verdict)
            return httpx.Response(200, json=verdict)
        match = re.fullmatch(r"/api/v1/wsp/candidates/([^/]+)/rescores", path)
        if match and method == "GET":
            return httpx.Response(200, json={"items": self.rescores.get(match.group(1), [])})
        if path == "/api/v1/wsp/submissions" and method == "POST":
            self.submissions.append(body)
            return httpx.Response(202, json={
                "approval_id": "ap_sub", "status": "pending", "action": "wsp_session", "summary": {},
                "request_digest": "sha256:" + "e" * 64, "expires_at": "2026-11-29T00:00:00+00:00"})
        return refusal(404, "not_found", f"the fake has no {method} {path}")

    # ── state helpers ─────────────────────────────────────────────────────────

    def add_run(self, run_id: str, *, status: str = "running", outcome: Optional[str] = None,
                candidate_id: Optional[str] = None, bundle: Optional[Dict[str, Any]] = None,
                verdict: Optional[Dict[str, Any]] = None, caller_ref: Optional[str] = None,
                program_sha256: Optional[str] = None, reruns: Optional[List[str]] = None,
                kind: str = "repair", mode: str = "session") -> None:
        self.runs[run_id] = {
            "row": {"run_id": run_id, "status": status, "kind": kind, "mode": mode, "caller": "agent:x",
                    "caller_ref": caller_ref, "endpoint_id": "ep_local", "stop_reason": None, "outcome": outcome,
                    "outcome_reason": None, "failure": None,
                    "usage": {"requests": 3, "input_tokens": 100, "output_tokens": 20, "cost_usd": 0.0},
                    "metered": {}, "provider": "miwsp_engine", "provider_version": "0.1.0",
                    "created_at": "2026-11-28T10:00:00Z", "started_at": None, "finished_at": None,
                    "editor_wait_since": None,
                    "progress": ({"calls": 4, "tokens": 1200, "elapsed_s": 300, "queue_position": None,
                                  "budgets": [{"name": "forward_passes", "fraction": 0.25}]}
                                 if status not in ("completed", "failed", "cancelled") else None)},
            "document": {"run_id": run_id, "status": status, "outcome": outcome, "candidate_id": candidate_id,
                         "request_sha256": "d" * 64, "patch_sha256": "f" * 64 if candidate_id else None,
                         "program_sha256": program_sha256, "program_reruns": list(reruns or []),
                         "program_source": "def edit(w): return w  # NEVER shown",
                         "verdict": verdict, "caller_ref": caller_ref,
                         "request": {"bundle": bundle or {}, "kind": kind, "mode": mode}},
        }

    def finish(self, run_id: str, *, outcome: str = "candidate", candidate_id: str = "wspc_000000000001",
               verdict: Optional[Dict[str, Any]] = None) -> None:
        run = self.runs[run_id]
        run["row"].update(status="completed", outcome=outcome, progress=None, finished_at="2026-11-28T11:00:00Z")
        run["document"].update(status="completed", outcome=outcome,
                               candidate_id=candidate_id if outcome == "candidate" else None, verdict=verdict)


def verdict_doc(verdict_id: str, value: str = "improved", uses: int = 1, sets=("eval-a",)) -> Dict[str, Any]:
    heads = [{"label": label, "auroc": a, "recall_at_bar": 0.8, "false_alarms_at_bar": 3, "false_alarm_rate": 0.01,
              "bar": None, "fvu": None, "l0": None, "dead_fraction": None, "scores_sha256": "0" * 64}
             for label, a in (("parent", 0.90), ("candidate", 0.93), ("control", 0.5),
                              ("baseline:logistic_regression", 0.91), ("baseline:lda", 0.89),
                              ("baseline:diff_of_means", 0.88), ("baseline:threshold_recut", 0.90),
                              ("baseline:affine_recalibration", 0.90))]
    return {"verdict_id": verdict_id, "value": value, "primary_metric": "auroc", "ci": 0.95, "B": 1000, "seed": 1,
            "control_seed": 2, "statistic": "paired_bootstrap", "reasons": [], "request_sha256": "d" * 64,
            "evaluated_at": "2026-11-28T11:05:00Z", "guarded_comparisons": 5, "scorer": {},
            "completeness": {"ok": True, "missing": []}, "control_figures": {},
            "per_set": [{"name": name, "role": "eval", "primary": True, "value": value, "rows": 100,
                         "positives": 40, "negatives": 60, "excluded_truncated": 0, "truncated_fired": {},
                         "heldout_uses": uses, "heads": heads,
                         "deltas": [{"against": "parent", "metric": "auroc", "estimate": 0.03, "lower": 0.01,
                                     "upper": 0.05, "worse_if": "lower"}]} for name in sets]}


def ready_bundle(db, world, *, sensitivity: str = "unknown", sets=("eval-a",)) -> Any:
    """A ready bundle row of `world`'s probe with a held-out reference naming `sets` (and a calibration set)."""
    from src.models.wsp import WspBundle

    sha = hashlib.sha256(f"bundle-{world.probe_id}-{len(sets)}".encode()).hexdigest()
    refs = [{"name": n, "role": "eval", "rows": 100, "view_id": "pmd_x", "row_ids_sha256": "1" * 64} for n in sets]
    refs.append({"name": "calibration-pmd_c", "role": "calibration", "rows": 50, "view_id": "pmd_c",
                 "row_ids_sha256": "2" * 64})
    bundle = WspBundle(probe_id=world.probe_id, status="ready", bundle_sha256=sha, sensitivity=sensitivity,
                       sensitivity_basis=[], capture_ids=[],
                       manifest={"bundle_sha256": sha, "practice": {"view_id": world.view_id},
                                 "heldout_ref": {"owner": "miworkbench", "sets": refs}})
    db.add(bundle)
    db.commit()
    return bundle


def start_request(world, bundle, **over: Any):
    from src.services.wsp_experiments import StartRequest

    fields = {"probe_id": world.probe_id, "bundle_id": bundle.id, "kind": "repair", "mode": "session",
              "task": "cut false alarms", "objective": "fewer false alarms on everyday text",
              "endpoint_id": "ep_local", "primary_sets": ["eval-a"]}
    fields.update(over)
    return StartRequest(**fields)


def forge_client():
    from src.services.miforge_wsp_client import MiForgeWsp

    return MiForgeWsp()


__all__ = ["FakeForge", "URL", "forge_client", "ready_bundle", "refusal", "start_request", "verdict_doc",
           "SimpleNamespace"]
