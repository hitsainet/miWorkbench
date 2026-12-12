"""The covered-route cases' database (046 P8): the schema built once per process, emptied between tests.

The suite's `async_engine` (tests/conftest.py) drops and recreates every table and enum for every test, which costs
6 to 19 s per test on this schema, more than a case itself. These modules only add and read rows, so they share one
schema and start each test with every table emptied (`_empty`). The schema is
rebuilt (`schema_reset.rebuild`, the suite's own) unless its marker (a comment on the first table) carries the
models' `schema_reset.fingerprint()`: a first run, another module's teardown, or a schema an older checkout built
(a missing column) all rebuild, so a test here never runs on a stale or partial schema. The
app's own engine reads the same database.
"""
from __future__ import annotations

import pytest_asyncio
from sqlalchemy.ext.asyncio import create_async_engine
from sqlalchemy.pool import NullPool

from src.core.config import settings
from tests.support import schema_reset


def _database_url() -> str:
    url = str(settings.database_url)
    if "postgresql" in url and "test" not in url:
        url = url.rsplit("/", 1)[0] + "/mistudio_test"  # as tests/conftest.py's `async_engine`
    return url


@pytest_asyncio.fixture(scope="function")
async def async_engine():
    """Overrides tests/conftest.py's for these modules: the models' tables, every one empty
    (`schema_reset.built_once_then_emptied`, shared with test_rest_gpu_gate.py since review W-2)."""
    engine = create_async_engine(_database_url(), poolclass=NullPool)
    async with engine.begin() as conn:
        await schema_reset.built_once_then_emptied(conn)
    yield engine
    # No teardown drop: the next test here empties the tables, and the suite's own fixture drops and rebuilds them.
    await engine.dispose()
