"""
Pytest configuration and shared fixtures.

This module configures pytest for async testing and provides
common fixtures used across the test suite.
"""

import asyncio
import os
import socket
from typing import AsyncGenerator, Generator

import pytest
import pytest_asyncio
from httpx import AsyncClient, ASGITransport
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine, async_sessionmaker
from sqlalchemy.pool import NullPool


# Per-worker isolation for parallel runs. MUST run before the `src` imports
# below: `src/core/database.py` builds its engine at import time from
# `settings.database_url`, so a rewrite performed any later reaches a fixture's
# own engine and never `AsyncSessionLocal`. The logic lives in its own module so
# it can be unit-tested — see tests/support/xdist_isolation.py and
# tests/unit/test_xdist_worker_isolation.py.
from tests.support.test_databases import apply_dev_database_redirect as _redirect_dev_database
from tests.support.test_databases import apply_required_settings_from_dotenv as _export_required_settings
from tests.support.xdist_isolation import isolate as _isolate_xdist_worker

# ⚠ FIRST: a plain shell reads `backend/.env`, which names the DEV database `mistudio`; the app's own  # p9: keep, frozen database or role name (DR-19)
# engines (`SyncSessionLocal`) would be built on it (OSD-57, review R1). Before the per-worker suffix.
_redirect_dev_database()
# A workstation holds the required Settings values only in `.env`; CI exports them. Export them here so a test that
# builds `Settings(_env_file=None)` sees on a workstation what it sees on CI (debt 2026-12-26).
_export_required_settings()
_isolate_xdist_worker()

# 046: test-only answer checks, installed BEFORE the app is imported (FTDD §6.1). The fake check wraps the three MCP
# clients and judges every fake answer against its route's contract entry (046 WT3).
import tests.support.contract_fakes as _contract_fakes  # noqa: E402,F401  (installs)
# 046 WT2: every 2xx answer a covered route gives is checked against miWorkbench's committed answer contract.
import tests.support.answer_middleware as _answer_middleware  # noqa: E402,F401  (installs)
# Train W-4: every error answer's code is checked against the error-code registry (called by the answer middleware).
import tests.support.error_code_check as _error_code_check  # noqa: E402

from src.core.config import settings
from src.main import app


@pytest.fixture(autouse=True)
def _fake_answers_match_their_contracts():
    """046 FR-046.24: a fake answer its contract does not allow fails the test that gave it, even where the tool
    turned the check's exception into an error result."""
    # A failure already recorded here came from a module- or session-scoped fixture set up for this test; it is
    # reported, never wiped (review round 1, finding 3).
    earlier, _contract_fakes.FAILURES[:] = list(_contract_fakes.FAILURES), []
    if earlier:
        pytest.fail("fake backend answers that their contracts do not allow, recorded while a shared fixture was "
                    "built (046 FR-046.24):\n" + "\n".join(f"  {f}" for f in earlier[:10]), pytrace=False)
    yield
    failures, _contract_fakes.FAILURES[:] = list(_contract_fakes.FAILURES), []
    if failures:
        pytest.fail("fake backend answers that their contracts do not allow (046 FR-046.24):\n"
                    + "\n".join(f"  {f}" for f in failures[:10]), pytrace=False)


@pytest.fixture(autouse=True)
def _answers_match_their_contract():
    """046 FR-046.12: an answer a covered route gave off its contract fails the test that produced it, even where the
    caller swallowed nothing and the client saw a 2xx. A failure recorded before this test's setup (a shared fixture's
    call) is reported, never wiped."""
    earlier, _answer_middleware.FAILURES[:] = list(_answer_middleware.FAILURES), []
    if earlier:
        pytest.fail("answers off their contract, recorded while a shared fixture was built (046 FR-046.12):\n"
                    + "\n".join(f"  {f}" for f in earlier[:10]), pytrace=False)
    yield
    failures, _answer_middleware.FAILURES[:] = list(_answer_middleware.FAILURES), []
    if failures:
        pytest.fail("answers off their contract (046 FR-046.12):\n" + "\n".join(f"  {f}" for f in failures[:10]),
                    pytrace=False)


#: Names only the cluster or its LAN resolves. Tests write them freely; a CI runner inside the cluster, or a
#: workstation beside it, resolves them to the live apps.
CLUSTER_NAMES = (".svc", ".cluster.local", ".hitsai.local")


@pytest.fixture(autouse=True)
def no_live_cluster(request, monkeypatch):
    """No test reaches a live app by name, wherever it runs. On 2026-12-30 a miForge test on a cluster-hosted runner
    read the live miServer. The opt-in live checks (`tests/integration`) are the exception."""
    if "integration" not in request.node.path.parts:
        real = socket.getaddrinfo

        def refuse(host, *args, **kwargs):
            name = host.decode() if isinstance(host, bytes) else host
            if isinstance(name, str) and name.rstrip(".").endswith(CLUSTER_NAMES):
                raise socket.gaierror(socket.EAI_NONAME, f"tests do not reach the cluster: {name}")
            return real(host, *args, **kwargs)

        monkeypatch.setattr(socket, "getaddrinfo", refuse)
    yield


# pytest-asyncio is auto-configured via pyproject.toml asyncio_mode="auto"


@pytest.fixture(scope="session")
def event_loop() -> Generator[asyncio.AbstractEventLoop, None, None]:
    """
    Create an event loop for the test session.

    This fixture ensures all async tests share the same event loop
    throughout the test session, preventing event loop conflicts.
    """
    loop = asyncio.get_event_loop_policy().new_event_loop()
    yield loop
    loop.close()


@pytest_asyncio.fixture(scope="function")
async def async_engine():
    """
    Create an async database engine for testing.

    Uses NullPool to prevent connection pooling issues during tests.
    Each test gets a fresh engine instance.
    """
    # Use test database URL if available, otherwise use main database
    database_url = str(settings.database_url)
    if "postgresql" in database_url and "test" not in database_url:
        # Append '_test' to database name for testing
        database_url = database_url.rsplit("/", 1)[0] + "/mistudio_test"

    engine = create_async_engine(
        database_url,
        echo=settings.is_development,
        poolclass=NullPool,  # Disable connection pooling for tests
    )

    from tests.support import schema_reset

    async with engine.begin() as conn:
        await schema_reset.rebuild(conn)

    yield engine

    # Teardown: tables first (depend on enums), then enums (no CASCADE).
    async with engine.begin() as conn:
        await schema_reset.drop(conn)

    await engine.dispose()


@pytest_asyncio.fixture(scope="function")
async def async_session(async_engine) -> AsyncGenerator[AsyncSession, None]:
    """
    Create an async database session for testing.

    Provides a clean database session for each test function.
    Automatically rolls back after each test to maintain isolation.

    Usage:
        async def test_something(async_session):
            result = await async_session.execute(...)
    """
    async_session_maker = async_sessionmaker(
        async_engine,
        class_=AsyncSession,
        expire_on_commit=False,
    )

    async with async_session_maker() as session:
        yield session
        await session.rollback()


@pytest_asyncio.fixture(scope="function")
async def client(async_session: AsyncSession) -> AsyncGenerator[AsyncClient, None]:
    """
    Create an async HTTP client for testing API endpoints.

    Provides a test client that uses the test database session
    via dependency override.

    Usage:
        async def test_something(client: AsyncClient):
            response = await client.get("/api/v1/health")
    """
    from src.core.deps import get_db

    async def override_get_db():
        yield async_session

    app.dependency_overrides[get_db] = override_get_db

    # Use ASGITransport for httpx 0.26+ compatibility
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        yield ac

    app.dependency_overrides.clear()


@pytest.fixture(scope="session")
def anyio_backend():
    """
    Configure anyio backend for pytest-asyncio.

    Returns 'asyncio' to ensure all async tests use asyncio.
    """
    return "asyncio"


# Mock fixtures for external dependencies

@pytest.fixture
def mock_redis(mocker):
    """
    Mock Redis client for testing.

    Provides a mock Redis client that simulates Redis operations
    without requiring an actual Redis server.

    Usage:
        def test_something(mock_redis):
            mock_redis.get.return_value = b"test_value"
    """
    return mocker.MagicMock()


@pytest.fixture
def mock_celery(mocker):
    """
    Mock Celery app for testing.

    Provides a mock Celery app that simulates task queueing
    without requiring an actual Celery worker.

    Usage:
        def test_something(mock_celery):
            mock_celery.send_task.return_value.id = "task-123"
    """
    return mocker.MagicMock()


@pytest.fixture
def mock_websocket_manager(mocker):
    """
    Mock WebSocket manager for testing.

    Provides a mock WebSocketManager that simulates WebSocket
    operations without requiring actual WebSocket connections.

    Usage:
        async def test_something(mock_websocket_manager):
            await mock_websocket_manager.emit_event(...)
    """
    manager = mocker.AsyncMock()
    manager.emit_event = mocker.AsyncMock()
    manager.broadcast = mocker.AsyncMock()
    return manager


# Utility fixtures

@pytest.fixture
def sample_dataset_data():
    """
    Provide sample dataset data for testing.

    Returns a dictionary with valid dataset fields.
    """
    return {
        "name": "Test Dataset",
        "source": "HuggingFace",
        "repo_id": "test/dataset",
        "size_bytes": 1000000,
        "status": "ready",
        "metadata": {
            "splits": ["train", "validation", "test"],
            "features": {"text": "string"},
        }
    }


@pytest.fixture
def sample_model_data():
    """
    Provide sample model data for testing.

    Returns a dictionary with valid model fields.
    """
    return {
        "name": "Test Model",
        "repo_id": "test/model",
        "architecture": "GPT-2",
        "params_count": 124000000,
        "quantization": "FP16",
        "status": "ready",
        "num_layers": 12,
        "hidden_dim": 768,
        "num_heads": 12,
        "metadata": {
            "vocab_size": 50257,
            "max_position_embeddings": 1024,
        }
    }


@pytest.fixture
def sample_training_data():
    """
    Provide sample training data for testing.

    Returns a dictionary with valid training configuration.
    """
    return {
        "encoder_type": "sparse",
        "hyperparameters": {
            "learningRate": 0.0001,
            "batchSize": 256,
            "l1Coefficient": 0.001,
            "expansionFactor": 8,
            "trainingSteps": 10000,
            "trainingLayers": [6],
            "optimizer": "AdamW",
            "lrSchedule": "cosine",
            "ghostGradPenalty": True,
        },
        "status": "initializing",
        "current_step": 0,
        "total_steps": 10000,
        "progress": 0.0,
    }

@pytest.fixture(scope="session", autouse=True)
def _host_memory_is_not_a_test_input():
    """Every test reads the same free host memory, whatever machine it runs on.

    A probe run refuses to start when its forecast does not fit (ENH-006 D116 G10), and the forecast
    always holds 6 GiB of allowances. CI runners have about 5 GiB free, so 70 tests that run a tiny
    real pipeline failed there and passed on a workstation. Session scope, because module-scoped
    fixtures run those pipelines before any function-scoped patch. A test about memory patches
    `psutil.virtual_memory` itself or passes `available_bytes`, and either still wins.
    """
    import psutil

    real = psutil.virtual_memory
    patch = pytest.MonkeyPatch()
    patch.setattr(psutil, "virtual_memory", lambda: real()._replace(available=64 * 1024 ** 3))
    yield
    patch.undo()


@pytest.fixture(autouse=True)
def _gpu_start_preflight_only_where_asked(request, monkeypatch):
    """The GPU-start preflight (`services.gpu_start_preflight`, 2026-12-21) refuses a gated GPU start whose ids name no
    ready rows. Hundreds of gate, approval and tool tests file such starts with fixture ids that name no rows, to prove
    the gate's MECHANICS; the preflight is emptied for them. A test that exercises it is marked
    `@pytest.mark.gpu_start_preflight` (`test_gpu_start_preflight.py`), which keeps the live registry."""
    if request.node.get_closest_marker("gpu_start_preflight"):
        return
    from src.services import gpu_start_preflight

    monkeypatch.setattr(gpu_start_preflight, "PREFLIGHTS", {})


@pytest.fixture(autouse=True)
def _no_live_redis_for_progress_markers(monkeypatch):
    """Unit tests never reach a real Redis for the janitor progress markers.

    `job_progress.progress_stalled_seconds` is supporting evidence for the
    stuck-job reapers. Left unstubbed it connects to whatever Redis the
    environment points at, so markers written by one test run leak into the
    next and a janitor test's verdict depends on run order — three NLP and
    three tokenization tests flipped exactly that way.

    Returning None means "no evidence", which is precisely the fallback the
    gate is designed for, so every janitor test written before the gate keeps
    its original clock-based semantics. A test that wants to exercise the gate
    patches `progress_stalled_seconds` in its own module, as
    test_cleanup_stuck_extractions.py does.
    """
    monkeypatch.setattr(
        "src.workers.job_progress._client", lambda: None, raising=False
    )


@pytest.fixture(autouse=True)
def _no_live_broker_for_gpu_queues(monkeypatch):
    """Unit tests never reach the broker's Redis through the GPU queue helpers.

    Multi-GPU Phase 3 marks a job waiting for a GPU (and parks hand-offs) in the
    Celery broker's Redis, which in development is the live stack's database 0.
    A per-card test that hands a job off would otherwise write there. Unpatched,
    the client raises: a mark logs and is skipped, a waiting check spares the job.
    A test that exercises the Redis side patches ``redis_client`` or passes a fake
    client, as test_gpu_worker_queues.py and test_gpu_waiting_jobs_are_not_reaped.py do.
    """

    def no_broker():
        raise ConnectionError("unit tests do not reach the broker's Redis")

    monkeypatch.setattr("src.services.gpu_worker_queues.redis_client", no_broker, raising=False)


@pytest.fixture(autouse=True)
def _no_live_broker_for_task_liveness(monkeypatch):
    """Unit tests never read or write the task-liveness stamps in the live broker.

    False_Reap fix #1 (2026-10-16) makes every janitor consult a Redis stamp keyed
    by Celery task id. Unpatched, a janitor test would read whatever the live dev
    stack's Redis holds. Raising here makes `has_live_stamp` return None — "no
    evidence" — so every janitor test keeps its original semantics; a test that
    exercises the stamp patches `task_liveness._client` itself, as
    test_task_liveness_wrapper.py does.
    """

    def no_broker():
        raise ConnectionError("unit tests do not reach the broker's Redis")

    monkeypatch.setattr("src.workers.task_liveness._client", no_broker, raising=False)


class _EmptyBroker:
    """A broker with nothing on it, for `gpu_queue_state`: enough for `list_active_jobs` to read no messages."""

    def scan_iter(self, **_):
        return iter(())

    def zrange(self, *_, **__):
        return []

    def hgetall(self, *_):
        return {}


@pytest.fixture(autouse=True)
def _each_test_its_own_steering_limit(monkeypatch):
    """Every test starts with a steering rate limiter no earlier test has spent.

    The steering endpoints share ONE module-wide limiter (5 calls a minute per client) that answers 429 ahead of
    every other step. Within one xdist worker, tests that call those handlers spend it for the tests after them,
    so an expectation that holds alone turned into a 429 on CI's faster shard (run 43983730350, gate row 32).
    A module not yet imported needs nothing: its limiter is created fresh when it is."""
    import sys

    steering = sys.modules.get("src.api.v1.endpoints.steering")
    if steering is not None:
        monkeypatch.setattr(steering, "_rate_limiter",
                            steering.RateLimiter(steering.RATE_LIMIT_REQUESTS, steering.RATE_LIMIT_WINDOW))


@pytest.fixture(autouse=True)
def _no_live_broker_for_gpu_queue_state(monkeypatch):
    """Unit tests never read the live broker's queues into an answer. Empty rather than raising, so `errors` stays
    honest for a test that asserts it is empty; a test of the broker side patches `_client` itself."""
    monkeypatch.setattr("src.services.gpu_queue_state._client", _EmptyBroker, raising=False)


@pytest.fixture(autouse=True)
def _no_live_broker_for_task_completion(monkeypatch):
    """Unit tests never read or write the completed-task stamps in the live broker. Raising makes `completed_at` read
    None and `record_completed` skip, so a GPU task under test runs as it did; a test of the stamp patches `_client`."""

    def no_broker():
        raise ConnectionError("unit tests do not reach the broker's Redis")

    monkeypatch.setattr("src.workers.task_completion._client", no_broker, raising=False)


@pytest.fixture(autouse=True)
def _a_roomy_checkpoint_volume(request, monkeypatch):
    """A unit test's verdict must not depend on how full the machine happens to be.

    ``TrainingService.create_training`` refuses a run whose checkpoints will not
    fit (services/checkpoint_disk), so every test that creates a training quietly
    acquired a dependency on the host's free space. ``MIN_RESERVE_BYTES`` alone
    puts a 5 GiB floor under the smallest one, and the 16k template forecasts
    ~223 GiB. Seven test files call ``create_training``; six never mention the
    disk and passed only because this workstation had room. On a full developer
    machine or a small CI runner they fail together, for a reason that has
    nothing to do with what any of them asserts.

    Stubbing the ONE function that touches the filesystem keeps the real rule in
    play: the adapter, the policy load, the forecast, the reserve and the verdict
    all still run, so the create-time gate is EXERCISED rather than bypassed.
    That is why this patches ``free_bytes_for`` and not ``checkpoint_disk_verdict``
    — patching the adapter would make the one test that drives a real refusal
    (test_r2d_16k_template_contract.py) pass without the gate ever executing.

    A test that wants a different volume sets its own value on top: the test body
    runs after this fixture, so its patch wins and is undone first. A test that
    must read the real volume carries ``@pytest.mark.real_checkpoint_disk``,
    which both checkpoint-disk test modules apply at module level.
    """
    if request.node.get_closest_marker("real_checkpoint_disk"):
        return
    monkeypatch.setattr("src.services.checkpoint_disk.free_bytes_for", lambda _path: 8 * 1024**4)


# =============================================================================
# THE RUN ALWAYS STATES ITS OWN TOTALS
# =============================================================================


def pytest_terminal_summary(terminalreporter, exitstatus, config):
    """Print the outcome counts unconditionally, at every verbosity.

    `addopts` in pyproject.toml carried `-q`, and the test command recorded in
    CLAUDE.md added another. Two `-q` is `-qq`, and at that verbosity pytest
    drops its own `N passed in Xs` line — so the documented way to run this
    suite produced output with NO totals in it. A run that will not say what it
    counted cannot support a claim that it is green, and on 2026-09-07 that
    cost three full re-runs and a wrong diagnosis (the missing line was blamed
    on the `[Emergency GPU Cleanup]` atexit handler, which only ever writes to
    stderr and had nothing to do with it).

    The doubled `-q` is fixed at the source, but a flag anyone can pass should
    not be able to hide the result again. `write_line` goes straight to the
    terminal writer and ignores verbosity, so this line survives `-qq`, and it
    is the number to quote.
    """
    stats = getattr(terminalreporter, "stats", {}) or {}

    def n(key: str) -> int:
        return len(stats.get(key, ()))

    # 'error' covers collection AND fixture errors; both are failures to run,
    # and reporting only 'failed' would call a suite green that never executed.
    parts = [
        f"{n('passed')} passed",
        f"{n('failed')} failed",
        f"{n('error')} errors",
        f"{n('skipped')} skipped",
    ]
    for key, label in (("xfailed", "xfailed"), ("xpassed", "xpassed")):
        if n(key):
            parts.append(f"{n(key)} {label}")

    terminalreporter.write_line(
        f"SUITE TOTALS: {' | '.join(parts)} (exit status {exitstatus})"
    )
    # 046 WT3: the fake check's counts, per product (a product with no contract yet is skipped, never silently).
    terminalreporter.write_line(_contract_fakes.summary())
    terminalreporter.write_line(_answer_middleware.summary())
    terminalreporter.write_line(_error_code_check.summary())
    _write_observed_error_codes()


def _write_observed_error_codes() -> None:
    """With `MIWORKBENCH_ERROR_CODES_OBSERVED=<path>`, the session's observed error codes are written there (the W-4
    record's runtime column; on the controller under xdist, after every worker's counts are merged)."""
    path = os.environ.get("MIWORKBENCH_ERROR_CODES_OBSERVED")
    if path:
        import json as _json

        with open(path, "w", encoding="utf-8") as out:
            _json.dump({"observed": _error_code_check.OBSERVED, "relayed": _error_code_check.RELAYED}, out,
                       indent=1, sort_keys=True)


def pytest_sessionfinish(session):
    """Under xdist, a worker hands its fake-check counts to the controller (`pytest_testnodedown`)."""
    workeroutput = getattr(session.config, "workeroutput", None)
    if workeroutput is not None:
        workeroutput["contract_fakes"] = {"checked": dict(_contract_fakes.CHECKED),
                                          "skipped": dict(_contract_fakes.SKIPPED)}
        workeroutput["answer_middleware"] = dict(_answer_middleware.CHECKED)
        workeroutput["error_code_check"] = {"observed": _error_code_check.OBSERVED,
                                            "relayed": dict(_error_code_check.RELAYED)}


@pytest.hookimpl(optionalhook=True)
def pytest_testnodedown(node, error):
    counts = getattr(node, "workeroutput", {}).get("contract_fakes") or {}
    _contract_fakes.CHECKED.update(counts.get("checked") or {})
    _contract_fakes.SKIPPED.update(counts.get("skipped") or {})
    for key, n in (getattr(node, "workeroutput", {}).get("answer_middleware") or {}).items():
        _answer_middleware.CHECKED[key] = _answer_middleware.CHECKED.get(key, 0) + n
    errors = getattr(node, "workeroutput", {}).get("error_code_check") or {}
    for code, by_status in (errors.get("observed") or {}).items():
        mine = _error_code_check.OBSERVED.setdefault(code, {})
        for status, n in by_status.items():
            mine[status] = mine.get(status, 0) + n
    for app_name, n in (errors.get("relayed") or {}).items():
        _error_code_check.RELAYED[app_name] = _error_code_check.RELAYED.get(app_name, 0) + n


# =============================================================================
# CI SHARDS: EACH TEST FILE RUNS IN EXACTLY ONE `backend-tests.yml` SHARD
# =============================================================================


def pytest_ignore_collect(collection_path, config):
    """With `CI_SHARD=<i>/<n>` set, skip every test file another shard owns.

    Unset (every local run, every other job) this ignores nothing. The split and its
    proof live in tests/support/ci_shard.py and tests/unit/test_ci_shards.py.
    """
    from pathlib import Path

    from tests.support import ci_shard

    return ci_shard.ignore(collection_path, config, Path(__file__).resolve().parent)
