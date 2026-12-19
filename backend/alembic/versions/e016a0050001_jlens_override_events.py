"""jlens override events: the operator's standing overrides of a blocked J-lens gate, append-only

Revision ID: e016a0050001
Revises: a5e7c2d9f013
Create Date: 2026-12-09

050 P4 (FR-050.13 to FR-050.17; FTDD 4.5; ENH-016 D20). One new table, `jlens_override_events`: a grant or a
revocation per row, `origin` CHECK = 'operator', non-empty `reason`, an index on (lens_sha256, path_class,
decided_at) for the latest-row read. APPEND-ONLY (ORM refusal + trigger). No column on an existing table.

`down_revision` re-read on 2026-12-09 with `alembic heads`: one head, `a5e7c2d9f013`.
"""

from alembic import op
import sqlalchemy as sa

revision = "e016a0050001"
down_revision = "a5e7c2d9f013"
branch_labels = None
depends_on = None

#: ⚠ FROZEN COPY of `models.jlens_override.APPEND_ONLY_DDL`; pinned equal by `test_jlens_overrides.py`.
APPEND_ONLY_DDL = (
    """
CREATE OR REPLACE FUNCTION jlens_override_events_append_only() RETURNS trigger AS $$
BEGIN
    RAISE EXCEPTION '% is append-only (% refused)', TG_TABLE_NAME, TG_OP;
END;
$$ LANGUAGE plpgsql
""",
    """
CREATE TRIGGER trg_jlens_override_events_append_only
BEFORE UPDATE OR DELETE ON jlens_override_events
FOR EACH ROW EXECUTE FUNCTION jlens_override_events_append_only()
""",
)


def upgrade() -> None:
    op.create_table(
        "jlens_override_events",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("event", sa.String(8), nullable=False),
        sa.Column("approval_id", sa.String(36), nullable=False),
        sa.Column("lens_sha256", sa.String(64), nullable=False),
        sa.Column("path_class", sa.String(32), nullable=False),
        sa.Column("slug", sa.Text(), nullable=False),
        sa.Column("reason", sa.Text(), nullable=False),
        sa.Column("origin", sa.String(16), nullable=False),
        sa.Column("decided_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("requested_by", sa.String(64), nullable=True),
        sa.CheckConstraint("event IN ('grant', 'revoke')", name="ck_jlens_override_events_event"),
        sa.CheckConstraint("origin = 'operator'", name="ck_jlens_override_events_origin_operator"),
        sa.CheckConstraint("length(btrim(reason)) > 0", name="ck_jlens_override_events_reason"),
    )
    op.create_index("ix_jlens_override_events_lens_class", "jlens_override_events",
                    ["lens_sha256", "path_class", "decided_at"])
    for statement in APPEND_ONLY_DDL:
        op.execute(statement)


def downgrade() -> None:
    op.execute("DROP TRIGGER IF EXISTS trg_jlens_override_events_append_only ON jlens_override_events")
    op.drop_index("ix_jlens_override_events_lens_class", table_name="jlens_override_events")
    op.drop_table("jlens_override_events")
    op.execute("DROP FUNCTION IF EXISTS jlens_override_events_append_only()")
