"""Revision f069a0b10001 (069 task 3.4): upgrade and downgrade round trip on a scratch database.

Replayed by the revision's own functions over a stand-in `probe_monitors` table (only the columns it touches); the
shipped schema against the ORM is the schema guards' job.
"""
from __future__ import annotations

import importlib.util
import pathlib

import pytest
from alembic.migration import MigrationContext
from alembic.operations import Operations
from sqlalchemy import create_engine, inspect, text

from tests.support.test_databases import sync_test_url

FILE = pathlib.Path(__file__).resolve().parents[2] / "alembic" / "versions" / "f069a0b10001_probe_architecture.py"


def _load():
    spec = importlib.util.spec_from_file_location("rev_f069a0b10001", FILE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _engine():
    url = sync_test_url().replace("+psycopg2", "")
    server, name = url.rsplit("/", 1)
    name = name.split("?")[0] + "_069_architecture_migration"
    admin = create_engine(server + "/postgres", isolation_level="AUTOCOMMIT")
    try:
        with admin.connect() as conn:
            if not conn.execute(text("SELECT 1 FROM pg_database WHERE datname = :n"), {"n": name}).scalar():
                conn.execute(text('CREATE DATABASE "' + name + '"'))
    finally:
        admin.dispose()
    return create_engine(server + "/" + name)


def _run(conn, step):
    with Operations.context(MigrationContext.configure(conn)):
        step()


@pytest.fixture
def engine():
    engine = _engine()
    with engine.begin() as c:
        c.execute(text("DROP TABLE IF EXISTS probe_monitors CASCADE"))
        c.execute(text("CREATE TABLE probe_monitors (id VARCHAR(36) PRIMARY KEY)"))
        c.execute(text("INSERT INTO probe_monitors VALUES ('old')"))
    try:
        yield engine
    finally:
        with engine.begin() as c:
            c.execute(text("DROP TABLE IF EXISTS probe_monitors CASCADE"))
        engine.dispose()


def test_it_revises_the_056_head():
    rev = _load()
    assert (rev.revision, rev.down_revision) == ("f069a0b10001", "e056a0b10001")


def test_existing_rows_read_linear_and_downgrade_drops_both(engine):
    rev = _load()
    with engine.begin() as c:
        _run(c, rev.upgrade)
    cols = {c["name"]: c for c in inspect(engine).get_columns("probe_monitors")}
    assert cols["architecture"]["nullable"] is False
    assert cols["architecture_params"]["nullable"] is True
    with engine.begin() as c:
        assert c.execute(text("SELECT architecture, architecture_params FROM probe_monitors")).one() == ("linear", None)
        c.execute(text("INSERT INTO probe_monitors (id) VALUES ('new')"))
        assert c.execute(text("SELECT architecture FROM probe_monitors WHERE id='new'")).scalar() == "linear"
    with engine.begin() as c:
        _run(c, rev.downgrade)
    cols = {c["name"] for c in inspect(engine).get_columns("probe_monitors")}
    assert cols == {"id"}
