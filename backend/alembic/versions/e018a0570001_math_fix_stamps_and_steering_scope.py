"""057 (ENH-018) foundations: math_fix_stamps, steering_scope on profiles and circuits, probe run split_audit

Revision ID: e018a0570001
Revises: e016a0060001
Create Date: 2026-12-16

FTDD 057 section 2. Additive only; no existing number is rewritten in either direction (E1, IC-5).

- ``math_fix_stamps``: one row per artifact, the ENH-018 fix ids it was computed under. Unique on
  ``(artifact_kind, artifact_id)``; no foreign keys (the kinds span many tables).
- ``cluster_profiles.steering_scope`` and ``circuits.steering_scope``: string, not null, server default ``'all'``.
  Existing rows read ``all``, today's behaviour (E5). A constant server default is a catalog-only change in
  Postgres 11+, so the ALTER does not rewrite either table.
- ``probe_monitor_runs.split_audit``: JSONB, nullable. NULL = not audited (runs before 057).
"""

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision = "e018a0570001"
down_revision = "e016a0060001"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "math_fix_stamps",
        sa.Column("id", sa.BigInteger(), primary_key=True, autoincrement=True),
        sa.Column("artifact_kind", sa.String(64), nullable=False),
        sa.Column("artifact_id", sa.String(255), nullable=False),
        sa.Column("fixes", postgresql.JSONB(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.UniqueConstraint("artifact_kind", "artifact_id", name="uq_math_fix_stamps_artifact"),
    )
    op.add_column("cluster_profiles",
                  sa.Column("steering_scope", sa.String(16), nullable=False, server_default="all"))
    op.add_column("circuits", sa.Column("steering_scope", sa.String(16), nullable=False, server_default="all"))
    op.add_column("probe_monitor_runs", sa.Column("split_audit", postgresql.JSONB(), nullable=True))


def downgrade() -> None:
    op.drop_column("probe_monitor_runs", "split_audit")
    op.drop_column("circuits", "steering_scope")
    op.drop_column("cluster_profiles", "steering_scope")
    op.drop_table("math_fix_stamps")
