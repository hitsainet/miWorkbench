"""Part C gap 3 (2026-12-13): `get_task_status` on a J-Lens acquisition did not return its result. A J-space task's
dict result is now kept by `jlens_progress.owns_its_failure` (`services.task_results`) and `GET /task-queue/{id}`
answers it as `result`, which `get_task_status` relays.

Controls: drop the `task_results.write` call from the wrapper -> red; drop the `data["result"] = ...` line from the
route -> red.
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

ACQUIRED = {"model": "meta-llama/Llama-3.1-8B-Instruct", "lens_id": "llama-3.1-8b-instruct@neuronpedia",
            "published": True, "weight_identity": "unverified", "bytes_identical": True,
            "validation": {"passed": True, "serviceable": True, "results": []}}


@pytest.fixture
def data_dir(tmp_path, monkeypatch):
    from src.core.config import settings

    monkeypatch.setattr(settings, "data_dir", tmp_path, raising=False)
    return tmp_path


def _run(fn, task_id="c-acq-1", **kw):
    return fn(SimpleNamespace(request=SimpleNamespace(id=task_id)), **kw)


def test_the_real_acquire_task_is_wrapped():
    from src.workers.jlens_acquire_tasks import acquire_jlens_artifact
    from src.workers.jlens_progress import OWNERSHIP_MARKER

    assert getattr(acquire_jlens_artifact.run, OWNERSHIP_MARKER, False) is True


def test_the_wrapper_keeps_a_successful_result(data_dir):
    from src.services import task_results
    from src.workers.jlens_progress import owns_its_failure

    calls = []

    @owns_its_failure
    def task(self):
        calls.append(1)
        return dict(ACQUIRED)

    assert _run(task) == ACQUIRED and calls == [1]
    assert task_results.read("c-acq-1") == ACQUIRED


@pytest.mark.parametrize("status", ["skipped", "cancelled", "failed"])
def test_a_return_without_building_is_not_kept(data_dir, status):
    from src.services import task_results
    from src.workers.jlens_progress import owns_its_failure

    @owns_its_failure
    def task(self):
        return {"status": status}

    _run(task)
    assert task_results.read("c-acq-1") is None


def test_a_large_result_keeps_its_scalars(data_dir):
    from src.services import task_results

    big = {"lens_id": "x@y", "bytes_identical": True, "tokens": ["t" * 100] * 5000}
    assert task_results.write("big-1", big)
    kept = task_results.read("big-1")
    assert kept["lens_id"] == "x@y" and kept["omitted"] is True and kept["omitted_keys"] == ["tokens"]


def test_an_unsafe_task_id_is_never_a_path(data_dir):
    from src.services import task_results

    assert task_results.write("../../etc/x", {"a": 1}) is False
    assert task_results.read("../x") is None


@pytest.mark.parametrize("status, expected", [("completed", ACQUIRED), ("running", None)])
def test_the_route_answers_the_kept_result(data_dir, monkeypatch, status, expected):
    from datetime import datetime, timezone

    from src.api.v1.endpoints import task_queue as route
    from src.services import task_results

    task_results.write("c-acq-1", ACQUIRED)
    now = datetime.now(timezone.utc)
    row = SimpleNamespace(id="tq_1", task_id="c-acq-1", task_type="jlens_acquire", entity_id="m_1",
                          entity_type="model", status=status, progress=100.0, error_message=None,
                          retry_params={}, retry_count=0, gpu_uuid=None, gpu_uuids=None, created_at=now,
                          started_at=now, completed_at=now, updated_at=now)

    async def get_task_by_id(db, task_queue_id):
        return row

    async def get_entity_info(db, entity_id, entity_type):
        return None

    monkeypatch.setattr(route.TaskQueueService, "get_task_by_id", get_task_by_id)
    monkeypatch.setattr(route.TaskQueueService, "get_entity_info", get_entity_info)
    body = asyncio.run(route.get_task("tq_1", db=None))
    assert body["data"]["result"] == expected
    from src.schemas.task_queue import TaskQueueResponse

    assert TaskQueueResponse(**body).data.result == expected


def test_get_task_status_relays_the_result(data_dir):
    from tests.unit.test_mcp_gpu_ops import Recorder, _call

    from mcp.server.mcpserver import MCPServer

    from src.mcp_server.config import MCPSettings
    from src.mcp_server.tools import jobs
    from tests.support.fake_clients import workbench_over

    rec = Recorder({"/task-queue/lookup/c-acq-1": {"found": [{"table": "task_queue", "row_id": "tq_1",
                                                              "status": "completed"}]},
                    "/task-queue/tq_1": {"data": {"id": "tq_1", "status": "completed", "result": ACQUIRED}}})
    mcp = MCPServer("t")
    jobs.register(mcp, workbench_over(rec, complete=True), MCPSettings(auth_token="x" * 32, _env_file=None))
    out = _call(mcp._tool_manager, "get_task_status", task_id="c-acq-1")  # noqa: SLF001
    assert [c[1] for c in rec.calls] == ["/task-queue/lookup/c-acq-1", "/task-queue/tq_1"]
    assert out["data"]["result"]["bytes_identical"] is True
