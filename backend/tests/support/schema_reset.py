"""The test schema's lifecycle, shared by tests/conftest.py's `async_engine` (a fresh schema per test) and the
covered-route cases' (tests/unit/covered_routes/conftest.py: one schema per process, emptied between tests)."""
from __future__ import annotations

from sqlalchemy import text

# PostgreSQL enum types required by models that use create_type=False. These are NOT created by
# Base.metadata.create_all (create_type=False), so the fixture must manage their lifecycle explicitly. Values must
# match the model definitions exactly (label_source_enum includes 'enhanced_llm').
ENUMS = [
    ("export_status", ["pending", "computing", "packaging", "completed", "failed", "cancelled"]),
    ("label_source_enum", ["auto", "user", "llm", "local_llm", "openai", "enhanced_llm", "mcp_agent"]),
    ("analysis_type_enum", ["logit_lens", "correlations", "ablation", "nlp_analysis"]),
    ("extraction_status_enum", ["queued", "loading", "extracting", "saving", "completed", "failed", "cancelled"]),
]


async def drop(conn) -> None:
    """Tables first (they depend on the enums), then the enums, WITHOUT CASCADE: a CASCADE here would drop
    dependent tables out from under drop_all, causing "table does not exist" on the next drop_all/create_all."""
    from src.core.database import Base

    await conn.run_sync(Base.metadata.drop_all)
    for name, _ in ENUMS:
        await conn.execute(text(f"DROP TYPE IF EXISTS {name};"))


async def rebuild(conn) -> None:
    """A clean slate (leftovers of an interrupted teardown dropped first: this prevents the pg_type unique-index race
    on CREATE TYPE), then the enums, then the tables."""
    from src.core.database import Base

    await drop(conn)
    for name, values in ENUMS:
        values_str = ", ".join(f"'{v}'" for v in values)
        await conn.execute(text(f"CREATE TYPE {name} AS ENUM ({values_str});"))
    await conn.run_sync(Base.metadata.create_all)


def fingerprint(metadata=None) -> str:
    """A digest of the schema `rebuild` creates: every table's and index's DDL as PostgreSQL compiles it, and the
    enums. A column, type, default, constraint or index added to a model changes it, so a database built from an
    older checkout of the models never passes for a current one (046 P8: a check of table NAMES alone ran a
    rebased tree on a schema missing `probe_monitors.layer_meaning_changed`, and every case answered 500)."""
    import hashlib
    import json

    from sqlalchemy.dialects import postgresql
    from sqlalchemy.schema import CreateIndex, CreateTable

    if metadata is None:
        from src.core.database import Base

        metadata = Base.metadata
    dialect = postgresql.dialect()
    parts = [json.dumps(ENUMS)]
    for table in metadata.sorted_tables:
        parts.append(str(CreateTable(table).compile(dialect=dialect)))
        parts.extend(sorted(str(CreateIndex(index).compile(dialect=dialect)) for index in table.indexes))
    return hashlib.sha256("\n".join(parts).encode()).hexdigest()


#: The marker tag of the shared schema (covered-route cases, test_rest_gpu_gate.py): one schema both reuse.
SHARED_TAG = "emptied-between-tests"


async def built_once_then_emptied(conn, tag: str = SHARED_TAG) -> None:
    """One schema per process, emptied between tests (046 P8's covered-route cases; review W-2's gate guard): the
    models' tables are reused when the marker comment on the first table carries `tag` and the models'
    `fingerprint()`, else rebuilt by `rebuild` and marked. A schema another module's teardown dropped or rebuilt, or
    one an older checkout built, never carries the marker, so a test never runs on a stale or partial schema."""
    from src.core.database import Base

    marker = f'"{Base.metadata.sorted_tables[0].name}"'
    wanted = f"{tag} schema {fingerprint()}"
    rows = await conn.execute(text("SELECT tablename FROM pg_tables WHERE schemaname = current_schema()"))
    same_tables = {r[0] for r in rows} == {t.name for t in Base.metadata.sorted_tables}
    built_as = (await conn.execute(text(f"SELECT obj_description('{marker}'::regclass, 'pg_class')"))).scalar() \
        if same_tables else None
    if built_as != wanted:
        await rebuild(conn)
        await conn.execute(text(f"COMMENT ON TABLE {marker} IS '{wanted}'"))
    else:
        await empty(conn)


async def empty(conn) -> None:
    """Every table's rows deleted, dependents first, in one transaction. A `DELETE` per table, not a `TRUNCATE`: a
    `TRUNCATE` gives every table and index a new file (4.5 s for the whole schema here, 0.8 s for the dozen
    append-only tables alone), a `DELETE` of a few rows does not. The append-only tables refuse a row `DELETE` by
    trigger, so their user triggers are off for the transaction's own delete and back on before it commits."""
    from src.core.database import Base

    await conn.execute(text("SET LOCAL lock_timeout = '30s'"))
    guarded = {r[0] for r in await conn.execute(text(
        "SELECT DISTINCT c.relname FROM pg_trigger t JOIN pg_class c ON c.oid = t.tgrelid "
        "WHERE NOT t.tgisinternal AND c.relnamespace = current_schema()::regnamespace"))}
    for table in reversed(Base.metadata.sorted_tables):
        if table.name in guarded:
            await conn.execute(text(f'ALTER TABLE "{table.name}" DISABLE TRIGGER USER'))
        await conn.execute(table.delete())
        if table.name in guarded:
            await conn.execute(text(f'ALTER TABLE "{table.name}" ENABLE TRIGGER USER'))
