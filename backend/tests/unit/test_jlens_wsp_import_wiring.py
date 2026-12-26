"""056 FTASKS 3.3 / 5.2 (import side): `import_jlens_wsp_candidate` is reachable, asserted on the LIVE registries with
payload and call count — the route on the real app, the tool on the real built MCP server, the approval class in the
live action table, the task in Celery's registry and routes.

Controls (0xcc/reviews/056_implementation_controls_2026-12-20.md, control 7): remove the router's include line → the
route tests red; remove `jlens_wsp_import` from `CATEGORY_MODULES["wsp"]` → the tool tests red; remove the action from
`WSP_ACTIONS` → `test_the_approval_class_is_live` red; remove the Celery route → `test_the_task_is_registered` red;
remove the route's `approval_gated(...)` → `test_the_mcp_pod_without_an_approval_is_refused` red.
"""
from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import httpx
import pytest

from src.core.approval_payload import APPROVAL_REQUEST_HEADER, canonical_payload
from src.mcp_server.client import AGENT_HEADER, AGENT_NAME
from src.mcp_server.config import MCPSettings

ROUTE = "/api/v1/jlens/wsp/candidates/import"
TOOL = "import_jlens_wsp_candidate"
RUN_DOC = {"run_id": "wsp_0000000a0001", "candidate_id": "wspc_00000000a001", "verdict": {"value": "improved"},
           "request": {"bundle": {"bundle_id": "wsb_00000000a001"}}}
BODY = {"run_document": RUN_DOC, "patch_manifest": {"patch_sha256": "b" * 64}, "edit_npz_b64": "QUJDRA==",
        "band_prompts": ["The capital of France is", "Two plus two is"], "gpu": "auto"}


@pytest.fixture
def route_world(monkeypatch):
    """Records every `check_lens` the route makes and every task it sends (`gpu_delay`)."""
    from src.api.v1.endpoints import jlens as jlens_endpoints
    from src.services import gpu_dispatch, jlens_wsp_import, wsp_import
    from src.workers import jlens_progress

    state = SimpleNamespace(checked=[], sent=[], rows=[], refuse=None)
    parent = SimpleNamespace(slug="tiny-model", model_slug="tiny-model")

    def check_lens(db, service, *, run_document, patch_manifest, edit_npz, acknowledgement=None):
        state.checked.append({"run_document": run_document, "patch_manifest": patch_manifest, "edit_npz": edit_npz,
                              "acknowledgement": acknowledgement})
        if state.refuse:
            raise wsp_import.ImportRefused(state.refuse, "refused by the test")
        return SimpleNamespace(parent=parent, derived_slug="tiny-model@wsp-bbbbbbbb", path="partial",
                               full_reasons=[], edited_layers=[1],
                               candidate_facts=lambda: {"verdict": "improved", "acquisition": False,
                                                        "out_of_scope": False, "relative_l2": 0.01,
                                                        "tensor_class": "internal"})

    def gpu_delay(task, gpu_request=None):
        def send(**kwargs):
            state.sent.append((task.name, kwargs))
            return SimpleNamespace(id="t_import")
        return send

    async def model_for_lens(db, ref):
        return SimpleNamespace(id="m_tiny")

    monkeypatch.setattr(jlens_wsp_import, "check_lens", check_lens)
    monkeypatch.setattr(gpu_dispatch, "gpu_delay", gpu_delay)
    monkeypatch.setattr(jlens_endpoints, "_model_for_lens", model_for_lens)
    monkeypatch.setattr(jlens_progress, "open_row", lambda *a, **k: state.rows.append((a, k)) or "tq_1")
    return state


async def _post(body, headers=None):
    from src.main import app

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app, raise_app_exceptions=False),
                                 base_url="http://t") as client:
        return await client.post(ROUTE, json=body, headers=headers or {})


def test_route_is_served():
    from src.main import app

    paths = app.openapi()["paths"]
    assert "post" in paths.get(ROUTE, {}), sorted(p for p in paths if "/wsp" in p)


def test_the_operator_call_checks_once_and_queues_one_import(route_world):
    response = asyncio.run(_post(BODY))
    assert response.status_code == 202, response.text
    answer = response.json()
    assert answer["task_id"] == "t_import" and answer["derived_slug"] == "tiny-model@wsp-bbbbbbbb"
    assert answer["gate_path"] == "partial" and answer["tensor_class"] == "internal"
    assert len(route_world.checked) == 1 and route_world.checked[0]["edit_npz"] == b"ABCD"
    assert len(route_world.sent) == 1
    name, kwargs = route_world.sent[0]
    assert name == "src.workers.jlens_wsp_import_tasks.import_jlens_wsp_candidate"
    assert kwargs["model_id"] == "m_tiny" and kwargs["band_prompts"] == BODY["band_prompts"]
    assert kwargs["run_document"] == RUN_DOC and kwargs["edit_npz_b64"] == "QUJDRA=="
    assert kwargs["decided_by"] == "operator" and kwargs["approval_id"] is None
    assert [r[0][0] for r in route_world.rows] == ["jlens_wsp_import"]


def test_a_refused_check_queues_nothing(route_world):
    route_world.refuse = "jlens_wsp_derived_id_taken"
    response = asyncio.run(_post(BODY))
    assert response.status_code == 409 and response.json()["detail"]["code"] == "jlens_wsp_derived_id_taken"
    assert route_world.sent == [] and route_world.rows == []


def test_the_mcp_pod_without_an_approval_is_refused(route_world):
    response = asyncio.run(_post(BODY, {AGENT_HEADER: AGENT_NAME}))
    assert response.status_code == 403, response.text
    assert route_world.checked == [] and route_world.sent == []


def test_the_approval_class_is_live():
    from src.api.v1.endpoints.mcp_approvals import APPROVABLE_TOOLS, CALLER_TOOLS, Execution
    from src.mcp_server.tool_classes import TOOL_CLASSES

    assert APPROVABLE_TOOLS[TOOL] == (Execution.CALLER, None)
    assert TOOL in CALLER_TOOLS
    assert TOOL_CLASSES[TOOL].decide_in == "miworkbench"


def test_the_task_is_registered():
    from src.core.celery_app import celery_app

    name = "src.workers.jlens_wsp_import_tasks.import_jlens_wsp_candidate"
    celery_app.loader.import_default_modules()
    assert name in celery_app.tasks
    assert celery_app.amqp.router.route({}, name)["queue"].name == "extraction"


# ── the tool, on the live server ────────────────────────────────────────────────────────────────────────────────


class _Backend:
    def __init__(self, approval=None):
        self.calls = []
        self.approval = approval

    def handler(self, request: httpx.Request) -> httpx.Response:
        """Each answer as miWorkbench sends it, completed from its route's contract entry (046 FTASKS 7.3)."""
        from tests.support.miserver_fakes import complete_response

        return complete_response(request, self._answer(request))

    def _answer(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content) if request.content else None
        path = request.url.path.removeprefix("/api/v1")
        self.calls.append({"method": request.method, "path": path, "json": body,
                           "approval_header": request.headers.get(APPROVAL_REQUEST_HEADER)})
        if request.method == "POST" and path == "/mcp/approvals":
            return httpx.Response(201, json={"id": "apr_1", "status": "pending"})
        if request.method == "GET" and path == "/mcp/approvals/apr_1":
            return httpx.Response(200, json=self.approval)
        if request.method == "POST" and path == "/jlens/wsp/candidates/import":
            return httpx.Response(202, json={"task_id": "t_1", "status": "importing"})
        return httpx.Response(500, json={"detail": f"unexpected {request.method} {path}"})


def _server(backend: _Backend, categories: str = "read,wsp"):
    from src.mcp_server.server import build_server

    mcp, client = build_server(MCPSettings(tool_categories=categories, allow_anonymous=True), stdio=True)
    asyncio.run(client.close())
    client._http = httpx.AsyncClient(transport=httpx.MockTransport(backend.handler),  # noqa: SLF001
                                     base_url="http://t/api/v1", headers={AGENT_HEADER: AGENT_NAME})
    return mcp


def _call(mcp, args):
    return asyncio.run(mcp._tool_manager.call_tool(TOOL, args, context=None))  # noqa: SLF001


ARGS = {"run_document": RUN_DOC, "patch_manifest": {"patch_sha256": "b" * 64}, "edit_npz_b64": "QUJDRA==",
        "band_prompts": BODY["band_prompts"]}
FILED = canonical_payload("POST", ROUTE, {}, {}, BODY)


def test_the_tool_is_in_the_wsp_category_of_the_live_server():
    names = {t.name for t in _server(_Backend())._tool_manager.list_tools()}  # noqa: SLF001
    assert TOOL in names


def test_first_call_files_one_approval_with_the_routes_payload():
    backend = _Backend()
    result = _call(_server(backend), ARGS)
    assert result["status"] == "pending_approval"
    assert [(c["method"], c["path"]) for c in backend.calls] == [("POST", "/mcp/approvals")]
    assert backend.calls[0]["json"] == {"tool_name": TOOL, "payload": FILED}


def test_approved_recall_calls_the_route_once_with_the_id():
    backend = _Backend(approval={"id": "apr_1", "tool_name": TOOL, "payload": FILED, "status": "approved",
                                 "reason": None})
    result = _call(_server(backend), {**ARGS, "approval_request_id": "apr_1"})
    assert result["status"] == "importing"
    route_calls = [c for c in backend.calls if c["path"] == "/jlens/wsp/candidates/import"]
    assert len(route_calls) == 1
    assert route_calls[0]["json"] == BODY and route_calls[0]["approval_header"] == "apr_1"


# ── 056 merge (2026-12-21): a dense layer's patch goes by candidate id, never in the body or the Celery message ──────

CID = RUN_DOC["candidate_id"]
BY_ID = {k: v for k, v in BODY.items() if k != "edit_npz_b64"} | {"candidate_id": CID}


def test_the_route_fetches_the_arrays_by_candidate_id_and_queues_the_id(route_world, monkeypatch):
    from src.services import jlens_wsp_import

    fetched = []
    monkeypatch.setattr(jlens_wsp_import, "candidate_arrays",
                        lambda cid, run_document: fetched.append((cid, run_document)) or b"DENSE")
    response = asyncio.run(_post(BY_ID))
    assert response.status_code == 202, response.text
    assert fetched == [(CID, RUN_DOC)]
    assert len(route_world.checked) == 1 and route_world.checked[0]["edit_npz"] == b"DENSE"
    assert len(route_world.sent) == 1
    _, kwargs = route_world.sent[0]
    assert kwargs["candidate_id"] == CID and kwargs["edit_npz_b64"] is None


def test_the_tool_by_candidate_id_sends_the_id_not_the_arrays(monkeypatch):
    from src.mcp_server.tools import jlens_wsp_import as tool_module

    resolved = []

    async def resolve(url, candidate_id, given):
        resolved.append(candidate_id)
        return {"summary": {"run_id": RUN_DOC["run_id"], "bundle_base_sha256": None, "patch_sha256": "b" * 64},
                "run_document": RUN_DOC, "patch_manifest": {"patch_sha256": "b" * 64}, "edit_npz_b64": None}

    monkeypatch.setattr(tool_module, "resolve_candidate_documents", resolve)
    monkeypatch.setattr(tool_module, "candidate_mismatch", lambda *a, **k: None)
    from src.mcp_server.server import build_server

    backend = _Backend()
    mcp, client = build_server(MCPSettings(tool_categories="read,wsp", allow_anonymous=True,
                                           miforge_api_url_override="http://forge"), stdio=True)
    asyncio.run(client.close())
    client._http = httpx.AsyncClient(transport=httpx.MockTransport(backend.handler),  # noqa: SLF001
                                     base_url="http://t/api/v1", headers={AGENT_HEADER: AGENT_NAME})
    result = _call(mcp, {"candidate_id": CID, "band_prompts": BODY["band_prompts"]})
    assert result.get("status") == "pending_approval", result
    assert resolved == [CID]  # the documents-only resolver: the arrays are the backend's fetch
    filed = backend.calls[0]["json"]["payload"]
    assert filed == canonical_payload("POST", ROUTE, {}, {}, BY_ID)


def test_the_worker_fetches_the_arrays_by_candidate_id(monkeypatch):
    """The Celery message carries the id; the worker fetches `edit.npz` itself, once, and imports those bytes."""
    from contextlib import contextmanager
    from unittest.mock import MagicMock

    from src.core import database
    from src.services import jlens_model_registry, jlens_wsp_import
    from src.workers import jlens_progress
    from src.workers.jlens_wsp_import_tasks import import_jlens_wsp_candidate_task as task

    db = MagicMock()
    db.query.return_value.filter.return_value.first.return_value = SimpleNamespace(id="m_tiny")

    @contextmanager
    def fake_db():
        yield db

    fetched, imported = [], []
    monkeypatch.setattr(database, "get_sync_db", fake_db)
    monkeypatch.setattr(jlens_model_registry, "estimate_weights_mb", lambda record: 1)
    monkeypatch.setattr(jlens_model_registry, "load_for_readout",
                        lambda record, placement=None: SimpleNamespace(d_model=4, n_vocab=50))
    monkeypatch.setattr(jlens_progress, "place_on_card", lambda *a, **k: None)
    monkeypatch.setattr(jlens_progress, "release_card", lambda placement: None)
    monkeypatch.setattr(jlens_progress, "update_row", lambda *a, **k: None)
    monkeypatch.setattr(jlens_wsp_import, "candidate_arrays",
                        lambda cid, run_document: fetched.append(cid) or b"DENSE")
    monkeypatch.setattr(jlens_wsp_import, "import_lens_candidate",
                        lambda db, service, **kw: imported.append(kw["edit_npz"]) or {"slug": "x"})
    monkeypatch.setattr(task, "update_state", MagicMock())
    result = task.run(model_id="m_tiny", run_document=RUN_DOC, patch_manifest={}, edit_npz_b64=None,
                      band_prompts=["p"], candidate_id=CID)
    assert result == {"slug": "x"} and fetched == [CID] and imported == [b"DENSE"]


# ── 2026-12-23 parity: the tool imports by experiment_id, as the UI does ─────────────────────────────────────────

EXP = "wsx_aaaaaaaa0001"
BY_EXPERIMENT = {"band_prompts": BODY["band_prompts"], "gpu": "auto", "experiment_id": EXP}


class _ExperimentBackend(_Backend):
    def __init__(self, approval=None, status="verdicted"):
        super().__init__(approval)
        self.status = status

    def _answer(self, request: httpx.Request) -> httpx.Response:
        if request.method == "GET" and request.url.path.endswith(f"/wsp/experiments/{EXP}"):
            self.calls.append({"method": "GET", "path": f"/wsp/experiments/{EXP}", "json": None,
                               "approval_header": None})
            return httpx.Response(200, json={"id": EXP, "status": self.status,
                                             "jobs": {"evaluation": None, "import": None},
                                             "miforge": {"reachable": True, "reason": None}})
        return super()._answer(request)


def test_the_tool_by_experiment_id_files_the_routes_payload():
    backend = _ExperimentBackend()
    result = _call(_server(backend), {"experiment_id": EXP, "band_prompts": BODY["band_prompts"]})
    assert result["status"] == "pending_approval", result
    assert [(c["method"], c["path"]) for c in backend.calls] == [("GET", f"/wsp/experiments/{EXP}"),
                                                                ("POST", "/mcp/approvals")]
    assert backend.calls[1]["json"] == {"tool_name": TOOL,
                                        "payload": canonical_payload("POST", ROUTE, {}, {}, BY_EXPERIMENT)}


def test_the_approved_experiment_recall_sends_only_the_experiment():
    filed = canonical_payload("POST", ROUTE, {}, {}, BY_EXPERIMENT)
    backend = _ExperimentBackend(approval={"id": "apr_1", "tool_name": TOOL, "payload": filed, "status": "approved",
                                           "reason": None})
    result = _call(_server(backend), {"experiment_id": EXP, "band_prompts": BODY["band_prompts"],
                                      "approval_request_id": "apr_1"})
    assert result["status"] == "importing", result
    route_calls = [c for c in backend.calls if c["path"] == "/jlens/wsp/candidates/import"]
    assert len(route_calls) == 1 and route_calls[0]["json"] == BY_EXPERIMENT
    assert route_calls[0]["approval_header"] == "apr_1"


@pytest.mark.parametrize("beside", [{"candidate_id": CID}, {"run_document": RUN_DOC},
                                    {"edit_npz_b64": "QUJDRA=="}])
def test_experiment_id_excludes_the_candidate_and_documents(beside):
    backend = _ExperimentBackend()
    result = _call(_server(backend), {"experiment_id": EXP, "band_prompts": ["p"], **beside})
    assert result["refused"] == "experiment_excludes_documents" and result["arguments"] == list(beside)
    assert backend.calls == []


def test_an_unverdicted_experiment_is_refused_before_filing():
    backend = _ExperimentBackend(status="running")
    result = _call(_server(backend), {"experiment_id": EXP, "band_prompts": ["p"]})
    assert result["refused"] == "experiment_not_verdicted"
    assert [c["path"] for c in backend.calls] == [f"/wsp/experiments/{EXP}"]
