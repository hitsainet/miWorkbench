"""Revision f070b0a10002 (070 debt, D48): `probe_monitor_evaluations.n_positive_path` — it revises 070's head, adds
the ORM's column (nullable, String(1000)) and the downgrade removes it.

Replayed by the revision's own functions on a scratch database over a stand-in `probe_monitor_evaluations`; the shipped
schema against a database migrated to head is the schema guards' job.
"""
from __future__ import annotations

import importlib.util
import pathlib

import pytest
from alembic.migration import MigrationContext
from alembic.operations import Operations
from sqlalchemy import create_engine, inspect, text

from src.models.probe_monitor import ProbeMonitorEvaluation
from tests.support.test_databases import sync_test_url

FILE = pathlib.Path(__file__).resolve().parents[2] / "alembic" / "versions" / "f070b0a10002_evaluation_n_positive_path.py"
TABLE = "probe_monitor_evaluations"


def _load():
    spec = importlib.util.spec_from_file_location("rev_f070b0a10002", FILE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def engine():
    url = sync_test_url().replace("+psycopg2", "")
    server, name = url.rsplit("/", 1)
    name = name.split("?")[0] + "_070_n_positive_migration"
    admin = create_engine(server + "/postgres", isolation_level="AUTOCOMMIT")
    try:
        with admin.connect() as conn:
            if not conn.execute(text("SELECT 1 FROM pg_database WHERE datname = :n"), {"n": name}).scalar():
                conn.execute(text('CREATE DATABASE "' + name + '"'))
    finally:
        admin.dispose()
    engine = create_engine(server + "/" + name)
    with engine.begin() as c:
        c.execute(text(f"DROP TABLE IF EXISTS {TABLE} CASCADE"))
        c.execute(text(f"CREATE TABLE {TABLE} (id VARCHAR(36) PRIMARY KEY, scores_path VARCHAR(1000))"))
    try:
        yield engine
    finally:
        with engine.begin() as c:
            c.execute(text(f"DROP TABLE IF EXISTS {TABLE} CASCADE"))
        engine.dispose()


def _run(conn, step):
    with Operations.context(MigrationContext.configure(conn)):
        step()


def test_it_revises_the_070_head():
    rev = _load()
    assert (rev.revision, rev.down_revision) == ("f070b0a10002", "f070b0a10001")


def test_round_trip_matches_the_orm_column(engine):
    rev = _load()
    with engine.begin() as c:
        _run(c, rev.upgrade)
    [migrated] = [col for col in inspect(engine).get_columns(TABLE) if col["name"] == "n_positive_path"]
    declared = ProbeMonitorEvaluation.__table__.columns["n_positive_path"]
    assert migrated["nullable"] is True and declared.nullable is True
    assert migrated["type"].length == declared.type.length == 1000
    with engine.begin() as c:
        _run(c, rev.downgrade)
    assert "n_positive_path" not in {col["name"] for col in inspect(engine).get_columns(TABLE)}
