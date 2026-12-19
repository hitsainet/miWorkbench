"""jlens 050 debt: refuse TRUNCATE on the append-only jlens_override_events

Revision ID: e016a0050002
Revises: e016c0540002
Create Date: 2026-12-13

The row-level trigger of `e016a0050001` refuses UPDATE and DELETE but does not fire on TRUNCATE. A statement-level
BEFORE TRUNCATE trigger calls the same function. `down_revision` read with `alembic heads` on 2026-12-13: one head,
`e016c0540002`.
"""

from alembic import op

revision = "e016a0050002"
down_revision = "e016c0540002"
branch_labels = None
depends_on = None

#: ⚠ FROZEN COPY of `models.jlens_override.NO_TRUNCATE_DDL`; pinned equal by `test_jlens_overrides.py`.
NO_TRUNCATE_DDL = """
CREATE TRIGGER trg_jlens_override_events_no_truncate
BEFORE TRUNCATE ON jlens_override_events
FOR EACH STATEMENT EXECUTE FUNCTION jlens_override_events_append_only()
"""


def upgrade() -> None:
    op.execute(NO_TRUNCATE_DDL)


def downgrade() -> None:
    op.execute("DROP TRIGGER IF EXISTS trg_jlens_override_events_no_truncate ON jlens_override_events")
