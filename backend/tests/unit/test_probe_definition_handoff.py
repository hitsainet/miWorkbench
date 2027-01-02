"""A built probe definition reaches miServer without passing through the agent (ENH-006 G17).

Three gaps, found moving the D123 Llama probe (504,520 bytes) into miServer on 2026-11-03:

(a) `miserver_import_probe` took the document inline or from a HuggingFace repo, so an agent had to
    paste half a megabyte or publish a DLP probe publicly. It now takes `mistudio_probe_id`: since 069
    (I69-D8/D9) the MCP server posts miWorkbench's `/probe-monitors/probes/{id}/send-to-miserver`, and
    miWorkbench posts its built document (and a v2 weights file) to miServer itself.
(b) `build_probe_definition` answered a Celery id, and `get_task_status` reads the task queue,
    which had no row: 404. The route now opens a `task_queue` row and the task moves it
    (running → completed, or failed with a refusal's reason or the exception).
(c) The import's answer carried miServer's id as `id`, so `.probe_id` read null. A copy is added.

Payload and call counts are asserted for the by-id path; the one-call inline path is pinned
in `test_reachability.EXPECTED_CALLS`.
"""
from __future__ import annotations

import asyncio
import tempfile
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock  # the health gate only; no client is a mock (046 3.4)

import pytest

from src.mcp_server.client import BackendError
from src.mcp_server.tools import miserver_probes as probe_tools
from tests.support.external_ctx import make_ctx

PM = "pm_8b2c68df722a"
def _document() -> dict:
    """A whole `mistudio.probe-definition/v1` document, as miWorkbench's `GET …/definition` answers it (046 P7: the
    route is documented as that schema, which the fake check holds the fake to), naming this probe."""
    import json
    from pathlib import Path

    from tests.support.answer_samples import sample

    schema = json.loads((Path(__file__).resolve().parents[3] / "docs" / "schemas" / "probe-definition-v1.json")
                        .read_text(encoding="utf-8"))
    document = sample(schema, schema)
    document["provenance"]["probe_id"] = PM
    return document


DOC = _document()
ROW_ID = {"id": "pr_d9a97e20b7a4"}
ROW = ROW_ID


SEND = "/api/v1/probe-monitors/probes/{}/send-to-miserver"


def send_report(document=DOC, *, import_answer=None, head_state="ready", weights_answer=None, bytes_sent=0,
                weights_seconds=None, weights_bytes_per_s=None, **sidecar):
    """miWorkbench's `POST …/send-to-miserver` answer (`ProbeSendReport`); `sidecar` sets the 070 follow-up's
    steer-parity keys (`steer_parity_file`, `steer_parity_state`, `steer_parity_answer`, `steer_parity_bytes_sent`,
    `steer_parity_seconds`, `steer_parity_bytes_per_s`, `next`), each null or 0 when not given, as the route sends."""
    imported = dict(import_answer) if import_answer is not None else {"id": ROW["id"], "name": "ssn"}
    return {"probe_id": PM, "miserver_probe_id": imported.get("id"), "definition_kind": document.get("kind"),
            "head_state": head_state, "bytes_sent": bytes_sent, "import_answer": imported,
            "weights_answer": weights_answer, "weights_seconds": weights_seconds,
            "weights_bytes_per_s": weights_bytes_per_s,
            **{"steer_parity_file": None, "steer_parity_state": None, "steer_parity_answer": None,
               "steer_parity_bytes_sent": 0, "steer_parity_seconds": None, "steer_parity_bytes_per_s": None,
               "next": None, **sidecar}}


def _register(*, miworkbench_answer=None, miworkbench_error=None, miserver_answer=None, off_contract=None):
    """The real clients over per-route fakes (046 FTASKS 3.4): miServer's answers in its contract shape (the fake
    check judges them), miWorkbench's `GET …/definition` answering the document, or an error status, or nothing at
    all (`down`, the client's `BackendError(0)`). Returns `(mcp, miserver_backend, miworkbench_backend, gate)`."""
    import httpx
    from mcp.server.mcpserver import MCPServer

    from src.mcp_server.client import MiWorkbenchClient
    from src.mcp_server.miserver_client import MiServerClient
    from tests.support.mcp_drive import RouteBackend
    from tests.support.miserver_fakes import answer, data_of

    row = dict(miserver_answer) if miserver_answer is not None else {**data_of("POST /api/probes/import"), **ROW_ID}
    ms = RouteBackend()
    for path in ("/api/probes/import", "/api/probes/hub/import"):
        ms.answer("POST", path, answer("POST " + path, **row))
    wb = RouteBackend()
    if isinstance(miworkbench_error, BackendError) and miworkbench_error.status_code == 0:
        wb.down = True
    elif miworkbench_error is not None:
        wb.answer("POST", SEND, {"detail": miworkbench_error.detail}, status=miworkbench_error.status_code)
    else:
        wb.answer("POST", SEND, miworkbench_answer if miworkbench_answer is not None else send_report())
    miserver = MiServerClient("http://millm.test")
    miserver._http = httpx.AsyncClient(base_url="http://millm.test", transport=httpx.MockTransport(ms.handler))  # noqa: SLF001
    miworkbench = MiWorkbenchClient("http://miworkbench.test")
    from tests.support.mcp_drive import transport_for

    miworkbench._http = httpx.AsyncClient(base_url="http://miworkbench.test/api/v1",  # noqa: SLF001
                                          transport=transport_for(wb.handler, off_contract))
    gate = MagicMock()
    gate.check = AsyncMock(return_value=(True, None))
    mcp = MCPServer("test")
    probe_tools.register(mcp, miserver, gate, make_ctx(miworkbench))
    return mcp, ms, wb, gate


def _posts(backend) -> list:
    return [(p, body) for m, p, body in backend.calls if m == "POST"]


def _gets(backend) -> list:
    return [p for m, p, _b in backend.calls if m == "GET" and not p.endswith("/health")]


def _sends(backend) -> list:
    return [(p, body) for m, p, body in backend.calls if m == "POST"]


def _call(registered, **kwargs):
    mcp = registered[0]
    fn = mcp._tool_manager._tools["miserver_import_probe"].fn
    return asyncio.run(fn(**kwargs))


class TestImportByMiWorkbenchId:
    def test_ONE_miWorkbench_send_and_no_direct_miServer_post(self):
        registered = _register()
        _mcp, miserver, miworkbench, _gate = registered
        out = _call(registered, mistudio_probe_id=PM)
        assert _sends(miworkbench) == [(SEND.format(PM), {"on_conflict": "rename"})]
        assert _gets(miworkbench) == [] and _posts(miserver) == []
        assert out["probe_id"] == out["id"] == ROW["id"]
        assert "head" not in out, "the document must not come back through the agent"

    def test_on_conflict_travels(self):
        registered = _register()
        _call(registered, mistudio_probe_id=PM, on_conflict="fail")
        assert _sends(registered[2]) == [(SEND.format(PM), {"on_conflict": "fail"})]

    def test_not_built_is_a_refusal_with_the_build_call_and_posts_nothing(self):
        registered = _register(miworkbench_error=BackendError(
            409, f"probe {PM} has no built definition; POST to this path to build one"))
        out = _call(registered, mistudio_probe_id=PM)
        assert out["refused"] == "definition_not_built"
        assert "no built definition" in out["reason"]
        assert [n["tool"] for n in out["next"]] == ["build_probe_definition"]
        assert out["next"][0]["arguments"] == {"probe_id": PM}
        assert _posts(registered[1]) == []

    def test_miWorkbench_down_is_unavailable_and_posts_nothing(self):
        registered = _register(miworkbench_error=BackendError(503, "down"))
        out = _call(registered, mistudio_probe_id=PM)
        assert out["unavailable"] == "miworkbench" and "nothing was imported" in out["reason"]
        assert _posts(registered[1]) == []

    def test_miWorkbench_unreachable_status_0_is_unavailable_and_posts_nothing(self):
        """`MiWorkbenchClient` raises `BackendError(0, …)` on a refused connection, the real shape of
        "miWorkbench down". Read as the 404 branch it told the agent the probe does not exist."""
        registered = _register(miworkbench_error=BackendError(0, "miWorkbench backend unreachable: refused"))
        out = _call(registered, mistudio_probe_id=PM)
        assert out.get("unavailable") == "miworkbench", out
        assert "error" not in out and "nothing was imported" in out["reason"]
        assert _posts(registered[1]) == []

    @pytest.mark.parametrize("bad", ["../probe-monitors/runs", "pm_8b2c/../x", "pm_1?detail=full", "PM_8B2C",
                                     "pm_8B2C68DF722A", "pm_", "pmr_8b2c68df722a", " pm_8b2c68df722a",
                                     "pm_8b2c68df722a\n", "pm_8b2c%2F", "", "   "])
    def test_an_invalid_id_is_refused_by_name_before_any_request(self, bad):
        """NIT 7: the id goes into a URL path, so it is checked against what ids look like first."""
        registered = _register()
        out = _call(registered, mistudio_probe_id=bad)
        assert "pm_ and lowercase hex" in out["error"].replace("`", ""), out
        assert "nothing was sent" in out["error"]
        assert _sends(registered[2]) == [] and _posts(registered[1]) == []
        assert registered[3].check.await_count == 0, "an argument error must not consult the gate"

    def test_the_pattern_accepts_every_id_the_generator_makes(self):
        """The check must never refuse a real id: pinned against the generator, not a hand-written example."""
        import re

        from src.mcp_server.patterns import PROBE_MONITOR_ID
        from src.models.probe_monitor import _pm_id

        made = [_pm_id() for _ in range(200)]
        assert all(re.fullmatch(PROBE_MONITOR_ID, pid) for pid in made), made
        registered = _register()
        _call(registered, mistudio_probe_id=made[0])
        assert [p for p, _ in _sends(registered[2])] == [SEND.format(made[0])]

    def test_an_unknown_probe_is_an_error_and_posts_nothing(self):
        registered = _register(miworkbench_error=BackendError(404, f"Probe {PM} not found"))
        out = _call(registered, mistudio_probe_id=PM)
        assert "error" in out and _posts(registered[1]) == []

    def test_a_non_document_answer_posts_nothing(self):
        registered = _register(miworkbench_answer=["not", "a", "document"],
                               off_contract="a non-document answer the route cannot give, to prove nothing is posted")
        out = _call(registered, mistudio_probe_id=PM)
        assert out["unavailable"] == "miworkbench" and _posts(registered[1]) == []

    @pytest.mark.parametrize("extra", [{"definition": DOC}, {"repo_id": "o/r", "filename": "a.probe.json"}])
    def test_two_sources_are_refused_before_anything_is_sent(self, extra):
        registered = _register()
        out = _call(registered, mistudio_probe_id=PM, **extra)
        assert "exactly ONE" in out["error"]
        assert _sends(registered[2]) == [] and _posts(registered[1]) == []
        assert registered[3].check.await_count == 0, "an argument error must not consult the gate"

    def test_no_source_names_all_three(self):
        out = _call(_register())
        assert "mistudio_probe_id" in out["error"] and "definition" in out["error"]

    def test_the_parameter_is_in_the_live_registry(self, monkeypatch):
        """Through the real built server, not this module's `register`."""
        from tests.unit.test_mcp_miserver_probe_results import MiServerStub, _server

        mcp = _server(MiServerStub(), monkeypatch)
        tools = {t.name: t for t in asyncio.run(mcp.list_tools())}
        assert "mistudio_probe_id" in tools["miserver_import_probe"].input_schema["properties"]


class TestTheAnswerCarriesProbeId:
    def test_inline_import(self):
        out = _call(_register(), definition=DOC)
        assert out["probe_id"] == ROW["id"] and out["id"] == ROW["id"]

    def test_hub_import(self):
        out = _call(_register(), repo_id="o/r", filename="a.probe.json")
        assert out["probe_id"] == ROW["id"]

    def test_a_present_probe_id_is_not_overwritten_and_a_non_row_is_untouched(self):
        assert probe_tools.with_probe_id({"id": "a", "probe_id": "b"}) == {"id": "a", "probe_id": "b"}
        assert probe_tools.with_probe_id({"refused": "x"}) == {"refused": "x"}
        assert probe_tools.with_probe_id(["x"]) == ["x"]


# ── (b) the build is pollable ──────────────────────────────────────────────────────────────────


def _quiet_route(monkeypatch):
    from src.api.v1.endpoints import probe_monitors as ep

    async def no_refusal(_pid):
        return None

    monkeypatch.setattr(ep, "refuse_precision_mismatch", no_refusal)
    monkeypatch.setattr(ep, "refuse_render_mismatch", no_refusal)
    return ep


@pytest.mark.asyncio
async def test_the_build_route_answers_a_task_queue_id_get_task_status_reads(
        client, async_session, monkeypatch):
    from tests.unit.test_probe_report_summary import _world

    probe_id = await _world(async_session)
    ep = _quiet_route(monkeypatch)
    sent = []

    def dispatch(task, *, gpu_request, kwargs, task_id):
        sent.append((task.name, gpu_request, kwargs, task_id))
        return MagicMock(id=task_id)

    monkeypatch.setattr(ep, "dispatch_gpu_task", dispatch)
    r = await client.post(f"/api/v1/probe-monitors/probes/{probe_id}/definition", json={})
    assert r.status_code == 202, r.text
    body = r.json()
    assert len(sent) == 1
    name, gpu_request, kwargs, celery_id = sent[0]
    assert (name, gpu_request) == ("src.workers.probe_monitor_tasks.build_probe_definition", "auto")
    assert kwargs == {"probe_id": probe_id, "acknowledge_below_rung2": None, "actor": "operator",
                      "vector_count": 16, "seed": 1337}
    assert body["task_id"] == celery_id
    assert body["task_queue_id"] and body["task_queue_id"].startswith("tq_")
    row = await client.get(f"/api/v1/task-queue/{body['task_queue_id']}")
    assert row.status_code == 200, row.text
    data = row.json()["data"]
    assert (data["task_type"], data["entity_id"], data["entity_type"], data["status"], data["task_id"]) == (
        "probe_definition_build", probe_id, "probe_monitor", "queued", celery_id)


@pytest.mark.asyncio
async def test_an_agents_build_is_recorded_as_the_agents(client, async_session, monkeypatch):
    """070 F-6: the below-rung-2 acknowledgement travels in the document as `by`. A build asked for by the MCP server
    was signed "operator", so weak evidence an agent accepted read as the operator's own acceptance."""
    from tests.unit.test_probe_report_summary import _world

    probe_id = await _world(async_session)
    ep = _quiet_route(monkeypatch)
    sent = []
    monkeypatch.setattr(ep, "dispatch_gpu_task",
                        lambda task, *, gpu_request, kwargs, task_id: sent.append(kwargs) or MagicMock(id=task_id))
    r = await client.post(f"/api/v1/probe-monitors/probes/{probe_id}/definition", json={},
                          headers={"X-MiStudio-Agent": "mcp"})
    if r.status_code == 202 and not sent:      # the approval gate filed a request instead of dispatching
        pytest.fail(f"nothing was dispatched: {r.text}")
    assert r.status_code == 202, r.text
    assert sent[0]["actor"] == "mcp"


@pytest.mark.asyncio
async def test_the_row_exists_before_any_worker_can_see_the_task(client, async_session, monkeypatch):
    """MINOR 5: dispatched first, a build refused in its first milliseconds could write its terminal
    state before the row was inserted, and `update_row` does not retry: "queued" forever. At the
    moment of dispatch the row must already be committed, under the id the task is sent with."""
    from tests.unit.test_probe_report_summary import _world

    probe_id = await _world(async_session)
    ep = _quiet_route(monkeypatch)
    seen_at_dispatch = []

    def dispatch(task, *, gpu_request, kwargs, task_id):
        seen_at_dispatch.append(_row(task_id))      # a separate connection: only committed rows
        return MagicMock(id=task_id)

    monkeypatch.setattr(ep, "dispatch_gpu_task", dispatch)
    r = await client.post(f"/api/v1/probe-monitors/probes/{probe_id}/definition", json={})
    assert r.status_code == 202, r.text
    assert seen_at_dispatch == [("queued", None, False)]


@pytest.mark.asyncio
async def test_a_row_that_cannot_be_written_refuses_and_dispatches_nothing(client, async_session, monkeypatch):
    """Never `task_queue_id: null` silently: an unpollable build is refused before it is sent."""
    from src.workers import jlens_progress
    from tests.unit.test_probe_report_summary import _world

    probe_id = await _world(async_session)
    ep = _quiet_route(monkeypatch)
    sent = []
    monkeypatch.setattr(ep, "dispatch_gpu_task", lambda *a, **k: sent.append(k) or MagicMock(id="x"))
    monkeypatch.setattr(jlens_progress, "open_row", lambda *a, **k: None)
    r = await client.post(f"/api/v1/probe-monitors/probes/{probe_id}/definition", json={})
    assert r.status_code == 503, r.text
    assert "nothing was dispatched" in r.json()["detail"]
    assert sent == []


@pytest.mark.asyncio
async def test_a_dispatch_that_fails_fails_its_row(client, async_session, monkeypatch):
    """The row was opened first, so a broker that refuses the send must not leave it waiting."""
    from tests.unit.test_probe_report_summary import _world

    probe_id = await _world(async_session)
    ep = _quiet_route(monkeypatch)
    ids = []

    def dispatch(task, *, gpu_request, kwargs, task_id):
        ids.append(task_id)
        raise ConnectionError("broker refused")

    monkeypatch.setattr(ep, "dispatch_gpu_task", dispatch)
    with pytest.raises(ConnectionError):
        await client.post(f"/api/v1/probe-monitors/probes/{probe_id}/definition", json={})
    status, error, _ = _row(ids[0])
    assert status == "failed" and error == "not dispatched: ConnectionError: broker refused"


def _row(task_id):
    from src.core.database import get_sync_db
    from src.models.task_queue import TaskQueue

    with get_sync_db() as db:
        row = db.query(TaskQueue).filter(TaskQueue.task_id == task_id).one()
        return row.status, row.error_message, row.started_at is not None


def _open(task_id):
    from src.workers import jlens_progress

    assert jlens_progress.open_row(jlens_progress.PROBE_DEFINITION_BUILD, PM, task_id, None,
                                   "probe_monitor")


def _run_task(monkeypatch, task_id, outcome):
    """Run the real task wrapper with a request id; the build itself is replaced."""
    from src.workers import probe_monitor_tasks as tasks

    from src.services import task_results

    kept = Path(tempfile.mkdtemp(prefix="task-results-"))
    monkeypatch.setattr(task_results, "results_dir", lambda: kept)
    seen = []

    def fake_build(self, probe_id, **kw):
        seen.append(probe_id)
        assert _row(task_id)[0] == "running", "the row must read running while the build works"
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome

    monkeypatch.setattr(tasks, "_build_definition", fake_build)
    task = tasks.build_probe_definition
    task.push_request(id=task_id)
    try:
        return task.run(probe_id=PM), seen
    finally:
        task.pop_request()


@pytest.mark.asyncio
async def test_a_completed_build_completes_its_row(async_session, monkeypatch):
    _open("celery-ok")
    result, seen = _run_task(monkeypatch, "celery-ok", {"status": "completed", "probe_id": PM})
    assert seen == [PM] and result["status"] == "completed"
    assert _row("celery-ok") == ("completed", None, True)


@pytest.mark.asyncio
async def test_a_stale_build_says_so_on_its_row(client, async_session, monkeypatch):
    """070 F-6: the row of a build invalidated on arrival read `completed` with `result: null`, so the only trace of
    `built_stale` was a worker log line. The poll answers what the task returned, without the server's file path."""
    _open("celery-stale")
    _run_task(monkeypatch, "celery-stale", {"status": "built_stale", "probe_id": PM, "path": "/data/x.json",
                                            "moved": ["decision"], "next": [{"tool": "build_probe_definition"}]})
    rows = await client.get("/api/v1/task-queue/lookup/celery-stale")
    assert rows.status_code == 200, rows.text
    row_id = _row_id("celery-stale")
    data = (await client.get(f"/api/v1/task-queue/{row_id}")).json()["data"]
    assert data["status"] == "completed"
    assert data["result"] == {"status": "built_stale", "probe_id": PM, "moved": ["decision"],
                              "next": [{"tool": "build_probe_definition"}]}


def _row_id(task_id):
    from src.core.database import get_sync_db
    from src.models.task_queue import TaskQueue

    with get_sync_db() as db:
        return db.query(TaskQueue).filter(TaskQueue.task_id == task_id).one().id


@pytest.mark.asyncio
async def test_a_refused_build_fails_its_row_with_the_reason(async_session, monkeypatch):
    _open("celery-refused")
    _run_task(monkeypatch, "celery-refused", {"status": "refused", "http_status": 422,
                                              "reason": "probe is below rung 2"})
    status, error, _ = _row("celery-refused")
    assert status == "failed" and error == "refused (422): probe is below rung 2"


@pytest.mark.asyncio
async def test_a_crashed_build_fails_its_row_and_still_raises(async_session, monkeypatch):
    _open("celery-crash")
    with pytest.raises(RuntimeError):
        _run_task(monkeypatch, "celery-crash", RuntimeError("CUDA out of memory"))
    status, error, _ = _row("celery-crash")
    assert status == "failed" and error == "RuntimeError: CUDA out of memory"


@pytest.mark.asyncio
async def test_an_operator_cancel_still_fails_the_row(async_session, monkeypatch):
    """MINOR 3: `OperatorCancelled` is a BaseException, deliberately. Caught as `Exception` it escaped
    the handler and left the row `running` until the janitor, over an hour later."""
    from src.core.cancellation import OperatorCancelled

    _open("celery-base")
    with pytest.raises(OperatorCancelled):
        _run_task(monkeypatch, "celery-base", OperatorCancelled("jlens_task", "celery-base"))
    status, error, _ = _row("celery-base")
    assert status == "failed" and error == "OperatorCancelled: jlens_task:celery-base cancelled"
