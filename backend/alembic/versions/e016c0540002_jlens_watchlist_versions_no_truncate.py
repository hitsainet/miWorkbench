"""jlens 054 debt: refuse TRUNCATE on the append-only jlens_watchlist_versions

Revision ID: e016c0540002
Revises: e016a0550001
Create Date: 2026-12-13

The row-level trigger of `e016c0540001` refuses UPDATE and DELETE but does not fire on TRUNCATE, which emptied the
table in one statement. A statement-level BEFORE TRUNCATE trigger calls the same function, so the refusal names the
table and `TRUNCATE`. `down_revision` read with `alembic heads` on 2026-12-13: one head, `e016a0550001`.
"""

from alembic import op

revision = "e016c0540002"
down_revision = "e016a0550001"
branch_labels = None
depends_on = None

#: ⚠ FROZEN COPY of `models.jlens_records.VERSION_NO_TRUNCATE_DDL`; pinned equal by `test_jlens_watchlists.py`.
VERSION_NO_TRUNCATE_DDL = """
CREATE TRIGGER trg_jlens_watchlist_versions_no_truncate
BEFORE TRUNCATE ON jlens_watchlist_versions
FOR EACH STATEMENT EXECUTE FUNCTION jlens_watchlist_versions_append_only()
"""


def upgrade() -> None:
    op.execute(VERSION_NO_TRUNCATE_DDL)


def downgrade() -> None:
    op.execute("DROP TRIGGER IF EXISTS trg_jlens_watchlist_versions_no_truncate ON jlens_watchlist_versions")
