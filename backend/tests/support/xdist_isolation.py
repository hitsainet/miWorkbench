"""Per-worker isolation for parallel runs, extracted so it can be tested.

`conftest.py` calls this before it imports anything from `src`. It lives in its
own module because the repo's recurring failure is a decision buried where no
test can reach it — the fix that works is to extract the decision into a small
pure function, unit-test it, and have the caller do nothing but call it.

MEASURED (2026-09-25, `tests/unit`, 7,510 tests):

| run                                      | wall    |
|------------------------------------------|---------|
| serial                                   | 16m22s  |
| `-n 8` (xdist default `--dist load`)     | 36m03s  |
| `-n 4 --dist loadfile`, threads pinned   | 4m56s   |

The 8-worker run was **2.2x slower than serial**, so parallelism alone is not the
win; the distribution mode and the thread pinning are. `--dist loadfile` keeps a
file's tests on one worker, so module-level imports are paid once per file
instead of scattered across workers, and pinning BLAS to one thread per worker
stops four torch stacks each trying to use every core.
"""
from __future__ import annotations

import os
from typing import Mapping, MutableMapping, Optional

#: Suffixed per worker. Each gets its own database because `async_engine` is
#: function-scoped and drops every table on teardown, so two workers sharing one
#: database delete each other's schema mid-test.
ISOLATED_URL_VARS = ("DATABASE_URL", "DATABASE_URL_SYNC")

#: NOT suffixed. One shared database kept at alembic head for the schema guards
#: to compare against; tests only read it. Suffixing it would point every worker
#: at a database that was never migrated, and the guards would refuse — which
#: reads as a schema failure rather than as a setup mistake.
SHARED_URL_VARS = ("SCHEMA_CHECK_DATABASE_URL",)

#: One thread per worker. Without this, every worker's torch/numpy stack sizes
#: its pools to the whole machine.
THREAD_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")


def worker_database_url(url: Optional[str], worker: str) -> Optional[str]:
    """The database url this worker should use, or the url unchanged.

    Idempotent: applying it twice does not stack suffixes, which matters because
    conftest can be imported more than once in a session.
    """
    if not url or not worker:
        return url
    suffix = f"_{worker}"
    return url if url.endswith(suffix) else url + suffix


def plan_worker_environment(env: Mapping[str, str]) -> dict[str, str]:
    """What must change in the environment for this worker. Empty when serial.

    Pure: takes an environment, returns the overrides. The caller applies them.
    """
    worker = env.get("PYTEST_XDIST_WORKER", "")
    if not worker:
        return {}

    overrides: dict[str, str] = {}
    for var in ISOLATED_URL_VARS:
        isolated = worker_database_url(env.get(var), worker)
        if isolated and isolated != env.get(var):
            overrides[var] = isolated
    for var in THREAD_VARS:
        if not env.get(var):          # never override a value the operator set
            overrides[var] = "1"
    return overrides


def libpq_dsn(url: str) -> str:
    """Strip a SQLAlchemy driver suffix, because psycopg2 takes a libpq URI.

    CI sets `DATABASE_URL_SYNC=postgresql+psycopg2://…` while this workstation
    sets plain `postgresql://…`, so passing the url straight to
    `psycopg2.connect` works locally and fails only in CI — the shape of bug
    this repo keeps paying for. Normalising here means provisioning behaves the
    same in both places.
    """
    scheme, separator, rest = url.partition("://")
    return f"{scheme.split('+', 1)[0]}{separator}{rest}"


def provision(sync_url: str) -> None:
    """Create this worker's database if it does not exist.

    Postgres has no CREATE DATABASE IF NOT EXISTS, and doing it here rather than
    in a documented setup step is what keeps a parallel run working on a fresh
    clone and in CI without an extra job step.
    """
    import psycopg2
    from psycopg2 import errors as pg_errors

    base, _, dbname = libpq_dsn(sync_url).rpartition("/")
    connection = psycopg2.connect(f"{base}/postgres")
    try:
        connection.autocommit = True
        with connection.cursor() as cursor:
            try:
                cursor.execute(f'CREATE DATABASE "{dbname}"')
            except pg_errors.DuplicateDatabase:
                pass
    finally:
        connection.close()


#: The lock connection of this worker's claimed database; open for the life of the process, so the claim ends only
#: when the worker does (debt B item 3, 2026-12-15).
_CLAIM_CONNECTION = None

#: How many runs may share one Postgres server at once before a worker refuses to start.
MAX_CONCURRENT_RUNS = 16


def claim_key(dbname: str) -> str:
    return f"miworkbench-test-db:{dbname}"


def renamed(url: str, dbname: str) -> str:
    base, _, _ = url.rpartition("/")
    return f"{base}/{dbname}"


def claim(sync_url: str) -> str:
    """The worker database this process may use, held by a session advisory lock until the process exits.

    Two suites run at once on one Postgres server (two builders, a review beside a build) used to give their workers
    the SAME names (`<db>_gw0`..`_gw3`), so one run's `async_engine` teardown dropped the tables of a test the other
    run was in the middle of: "relation does not exist" and duplicate `pg_type` errors, 15 of them in
    test_jlens_handoff_routes.py on 2026-12-14 (debt B item 3). The first of `<db>_gwN`, `<db>_gwN_2`, ... whose lock
    is free is taken; a crashed run's lock is released by Postgres with its connection, so no name stays taken.
    """
    global _CLAIM_CONNECTION
    import psycopg2

    base, _, dbname = libpq_dsn(sync_url).rpartition("/")
    connection = psycopg2.connect(f"{base}/postgres")
    connection.autocommit = True
    for n in range(1, MAX_CONCURRENT_RUNS + 1):
        candidate = dbname if n == 1 else f"{dbname}_{n}"
        with connection.cursor() as cursor:
            cursor.execute("SELECT pg_try_advisory_lock(hashtextextended(%s, 0))", (claim_key(candidate),))
            if cursor.fetchone()[0]:
                _CLAIM_CONNECTION = connection
                return renamed(sync_url, candidate)
    connection.close()
    raise RuntimeError(f"{MAX_CONCURRENT_RUNS} test runs already hold {dbname} and its alternates on this server")


def isolate(env: Optional[MutableMapping[str, str]] = None) -> dict[str, str]:
    """Apply the plan to the environment and provision the database.

    Returns the overrides applied, so a caller (or a test) can see what happened.
    Must run BEFORE `src.core.database` is imported: that module builds its
    engine at import time from `settings.database_url`, so a rewrite performed
    later reaches a fixture's own engine but never `AsyncSessionLocal` — the
    split that once pointed the two halves of the suite at two databases.
    """
    environment = os.environ if env is None else env
    overrides = plan_worker_environment(environment)
    if "DATABASE_URL_SYNC" in overrides:
        claimed = claim(overrides["DATABASE_URL_SYNC"])
        dbname = claimed.rpartition("/")[2]
        for var in ISOLATED_URL_VARS:
            if var in overrides:
                overrides[var] = renamed(overrides[var], dbname)
    environment.update(overrides)
    if "DATABASE_URL_SYNC" in overrides:
        provision(overrides["DATABASE_URL_SYNC"])
    return overrides
