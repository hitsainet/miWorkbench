"""Revision e018a0570001 (feature 057, FTDD section 2): upgrade and downgrade round trip on a scratch database.

Replayed by the revision's own functions over stand-in tables (only the columns it touches); the shipped schema
against the ORM is the schema guards' job.
"""
from __future__ import annotations

import importlib.util
import pathlib

import pytest
from alembic.migration import MigrationContext
from alembic.operations import Operations
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.exc import IntegrityError

from tests.support.test_databases import sync_test_url

FILE = pathlib.Path(__file__).resolve().parents[2] / "alembic" / "versions" / \
    "e018a0570001_math_fix_stamps_and_steering_scope.py"
STANDINS = ("cluster_profiles", "circuits", "probe_monitor_runs")


def _load():
    spec = importlib.util.spec_from_file_location("rev_e018a0570001", FILE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _engine():
    url = sync_test_url().replace("+psycopg2", "")
    server, name = url.rsplit("/", 1)
    name = name.split("?")[0] + "_057_foundations_migration"
    admin = create_engine(server + "/postgres", isolation_level="AUTOCOMMIT")
    try:
        with admin.connect() as conn:
            if not conn.execute(text("SELECT 1 FROM pg_database WHERE datname = :n"), {"n": name}).scalar():
                conn.execute(text('CREATE DATABASE "' + name + '"'))
    finally:
        admin.dispose()
    return create_engine(server + "/" + name)


def _drop(c):
    c.execute(text("DROP TABLE IF EXISTS math_fix_stamps CASCADE"))
    for t in STANDINS:
        c.execute(text(f'DROP TABLE IF EXISTS "{t}" CASCADE'))


def _run(conn, step):
    with Operations.context(MigrationContext.configure(conn)):
        step()


def _cols(engine, table):
    return {c["name"]: c for c in inspect(engine).get_columns(table)}


@pytest.fixture
def engine():
    engine = _engine()
    with engine.begin() as c:
        _drop(c)
        for t in STANDINS:
            c.execute(text(f'CREATE TABLE "{t}" (id VARCHAR(36) PRIMARY KEY)'))
            c.execute(text(f"INSERT INTO \"{t}\" VALUES ('old')"))
    try:
        yield engine
    finally:
        with engine.begin() as c:
            _drop(c)
        engine.dispose()


def test_it_revises_the_016_head():
    rev = _load()
    assert (rev.revision, rev.down_revision) == ("e018a0570001", "e016a0060001")


def test_upgrade_adds_everything_and_existing_rows_read_all(engine):
    rev = _load()
    with engine.begin() as c:
        _run(c, rev.upgrade)
    assert "math_fix_stamps" in inspect(engine).get_table_names()
    for t in ("cluster_profiles", "circuits"):
        col = _cols(engine, t)["steering_scope"]
        assert col["nullable"] is False and "all" in str(col["default"])
    assert _cols(engine, "probe_monitor_runs")["split_audit"]["nullable"] is True
    with engine.begin() as c:
        assert c.execute(text("SELECT steering_scope FROM circuits")).scalar() == "all"
        assert c.execute(text("SELECT steering_scope FROM cluster_profiles")).scalar() == "all"
        assert c.execute(text("SELECT split_audit FROM probe_monitor_runs")).scalar() is None
        c.execute(text("INSERT INTO math_fix_stamps (artifact_kind, artifact_id, fixes) "
                       "VALUES ('training', 't', '[\"057.l1_default\"]')"))
    with pytest.raises(IntegrityError), engine.begin() as c:
        c.execute(text("INSERT INTO math_fix_stamps (artifact_kind, artifact_id, fixes) VALUES ('training', 't', '[]')"))


def test_round_trip(engine):
    rev = _load()
    with engine.begin() as c:
        _run(c, rev.upgrade)
    with engine.begin() as c:
        _run(c, rev.downgrade)
    assert "math_fix_stamps" not in inspect(engine).get_table_names()
    assert "steering_scope" not in _cols(engine, "circuits") and "steering_scope" not in _cols(engine, "cluster_profiles")
    assert "split_audit" not in _cols(engine, "probe_monitor_runs")
    with engine.connect() as c:
        assert c.execute(text("SELECT id FROM circuits")).scalar() == "old", "no row is touched"
    with engine.begin() as c:
        _run(c, rev.upgrade)
    assert "math_fix_stamps" in inspect(engine).get_table_names()
