"""Revision f070b0a10001 (070 task 9.1): `probe_barrier_acceptances` — round trip, the ORM's columns, the foreign key's
ON DELETE CASCADE and the `(probe_id, created_at)` index.

Replayed by the revision's own functions on a scratch database over a stand-in `probe_monitors` (the one table it
references); the shipped schema against a database migrated to head is the schema guards' job.
"""
from __future__ import annotations

import importlib.util
import pathlib

import pytest
from alembic.migration import MigrationContext
from alembic.operations import Operations
from sqlalchemy import create_engine, inspect, text

from src.models.probe_barrier_acceptance import ProbeBarrierAcceptance
from tests.support.test_databases import sync_test_url

FILE = pathlib.Path(__file__).resolve().parents[2] / "alembic" / "versions" / "f070b0a10001_barrier_acceptances.py"
TABLE = "probe_barrier_acceptances"


def _load():
    spec = importlib.util.spec_from_file_location("rev_f070b0a10001", FILE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _engine():
    url = sync_test_url().replace("+psycopg2", "")
    server, name = url.rsplit("/", 1)
    name = name.split("?")[0] + "_070_barrier_acceptance_migration"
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


def _drop(c):
    c.execute(text(f"DROP TABLE IF EXISTS {TABLE} CASCADE"))
    c.execute(text("DROP TABLE IF EXISTS probe_monitors CASCADE"))


@pytest.fixture
def engine():
    engine = _engine()
    with engine.begin() as c:
        _drop(c)
        c.execute(text("CREATE TABLE probe_monitors (id VARCHAR(36) PRIMARY KEY)"))
        c.execute(text("INSERT INTO probe_monitors VALUES ('pm_1'), ('pm_2')"))
    try:
        yield engine
    finally:
        with engine.begin() as c:
            _drop(c)
        engine.dispose()


def test_it_revises_the_069_head():
    rev = _load()
    assert (rev.revision, rev.down_revision) == ("f070b0a10001", "f069a0b10001")


def test_round_trip_columns_cascade_and_index(engine):
    rev = _load()
    with engine.begin() as c:
        _run(c, rev.upgrade)
    found = inspect(engine)
    migrated = {col["name"]: col["nullable"] for col in found.get_columns(TABLE)}
    declared = {col.name: col.nullable for col in ProbeBarrierAcceptance.__table__.columns}
    assert migrated == declared
    [fk] = found.get_foreign_keys(TABLE)
    assert (fk["referred_table"], fk["constrained_columns"], fk["options"].get("ondelete")) == (
        "probe_monitors", ["probe_id"], "CASCADE")
    indexes = {ix["name"]: ix["column_names"] for ix in found.get_indexes(TABLE)}
    assert indexes == {"ix_probe_barrier_acceptances_probe_created": ["probe_id", "created_at"]}
    assert {ix.name for ix in ProbeBarrierAcceptance.__table__.indexes} == set(indexes)
    with engine.begin() as c:
        c.execute(text(f"INSERT INTO {TABLE} (id, probe_id, status, config, rule, rule_digest, weights_sha256, "
                       "created_at, updated_at) VALUES ('pba_000000000001', 'pm_1', 'pending', '{{}}', 'r', 'd', 'w', "
                       "now(), now()), ('pba_000000000002', 'pm_2', 'pending', '{{}}', 'r', 'd', 'w', now(), now())"
                       .replace("{{}}", "{}")))
        c.execute(text("DELETE FROM probe_monitors WHERE id = 'pm_1'"))
        assert c.execute(text(f"SELECT id FROM {TABLE}")).scalars().all() == ["pba_000000000002"]
    with engine.begin() as c:
        _run(c, rev.downgrade)
    assert TABLE not in inspect(engine).get_table_names()
