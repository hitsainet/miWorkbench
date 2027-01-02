"""The remediation's three columns match their migration in type, nullability and comment (review R1-C).

`test_orm_matches_migrated_schema.py` is the general drift guard, and it did not
notice the ORM declaring `trainings.current_fvu_centred` an INTEGER over a DOUBLE
PRECISION column (mutation C35 survived it). An integer column would round every
FVU to 0 or 1 on write — a silent loss of the one number the column exists for —
so these three are checked here directly against the MIGRATED database.

NEGATIVE CONTROL (applied alone, this file run, restored, sha256 verified):
  C35 `current_fvu_centred = Column(Integer, ...)` in models/training.py -> RED here.

It reads `SCHEMA_CHECK_DATABASE_URL` only (`migrated_url()`). It used to fall back to `DATABASE_URL_SYNC`, the test
database every DB fixture drops and rebuilds from the ORM: an ORM-vs-ORM comparison that also failed intermittently when
it reflected mid-rebuild (debt 2026-12-26).
"""

import pytest
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

from src.models.training import Training
from src.models.training_metric import TrainingMetric
from tests.support.test_databases import migrated_url

COLUMNS = [
    (TrainingMetric, "fvu_centred", sa.Float),
    (Training, "current_fvu_centred", sa.Float),
    (Training, "evaluation", postgresql.JSONB),
]


@pytest.fixture(scope="module")
def inspector():
    engine = sa.create_engine(migrated_url())
    try:
        yield sa.inspect(engine)
    finally:
        engine.dispose()


@pytest.mark.parametrize("model, name, kind", COLUMNS, ids=[c[1] for c in COLUMNS])
def test_the_orm_column_is_the_migrated_column(inspector, model, name, kind):
    table = model.__table__.name
    reflected = {c["name"]: c for c in inspector.get_columns(table)}
    assert name in reflected, f"{table}.{name} is not in the migrated database"
    column = model.__table__.c[name]

    assert isinstance(column.type, kind), f"ORM {table}.{name} is {column.type!r}"
    assert isinstance(reflected[name]["type"], kind), f"migrated {table}.{name} is {reflected[name]['type']!r}"
    assert column.nullable is True and reflected[name]["nullable"] is True
    assert column.comment and reflected[name]["comment"] == column.comment
