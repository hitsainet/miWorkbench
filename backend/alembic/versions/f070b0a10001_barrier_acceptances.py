"""070 (ENH-019) task 9.1: barrier probes' steering acceptances

Revision ID: f070b0a10001
Revises: f069a0b10001
Create Date: 2026-12-27

WHY: a barrier probe can steer (`mi.barrier-steer/1`), but α is not a free knob: miServer accepts it only inside the
range a steering acceptance measured on miWorkbench (D9, D070-11). An acceptance is a GPU run with its own lifecycle
(pending → running → completed | failed | cancelled), its own per-α results and its own provenance (the head file's
SHA-256, the rule and the rule-case digest the builder matches before carrying it onto a definition, D070-12), so it
is a table, following the `jlens_steering_comparisons` precedent (FTDD T5), not JSONB on the probe.

* `probe_barrier_acceptances` (ids `pba_<12 hex>`): FK `probe_id` → `probe_monitors.id` ON DELETE CASCADE (an
  acceptance is about one stored head; it means nothing once the probe is gone); index `(probe_id, created_at)` for
  "newest first per probe", the only read path (list route and `select_acceptance`).

No data migration: no acceptance existed before 070. The downgrade drops the index and the table; that loses every
recorded acceptance, so a definition built afterwards carries `steering: null` until an acceptance is run again.
"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "f070b0a10001"
down_revision: Union[str, None] = "f069a0b10001"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

TABLE = "probe_barrier_acceptances"
INDEX = "ix_probe_barrier_acceptances_probe_created"


def upgrade() -> None:
    op.create_table(
        TABLE,
        sa.Column("id", sa.String(length=36), primary_key=True),
        sa.Column("probe_id", sa.String(length=36), sa.ForeignKey("probe_monitors.id", ondelete="CASCADE"),
                  nullable=False),
        sa.Column("status", sa.String(length=16), nullable=False),
        sa.Column("stage", sa.String(length=64), nullable=True),
        sa.Column("progress", sa.Float(), nullable=True),
        sa.Column("progress_detail", postgresql.JSONB(), nullable=True),
        sa.Column("error_message", sa.Text(), nullable=True),
        sa.Column("celery_task_id", sa.String(length=155), nullable=True),
        sa.Column("gpu_request", sa.String(length=64), nullable=True),
        sa.Column("gpu_uuid", sa.String(length=64), nullable=True),
        sa.Column("gpu_uuids", postgresql.JSONB(), nullable=True),
        sa.Column("config", postgresql.JSONB(), nullable=False),
        sa.Column("results", postgresql.JSONB(), nullable=True),
        sa.Column("recommended_alpha", sa.Float(), nullable=True),
        sa.Column("alpha_range", postgresql.JSONB(), nullable=True),
        sa.Column("rule", sa.String(length=64), nullable=False),
        sa.Column("rule_digest", sa.String(length=64), nullable=False),
        sa.Column("weights_sha256", sa.String(length=64), nullable=False),
        sa.Column("environment", postgresql.JSONB(), nullable=True),
        sa.Column("artifact_dir", sa.String(length=1000), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("completed_at", sa.DateTime(timezone=True), nullable=True),
    )
    op.create_index(INDEX, TABLE, ["probe_id", "created_at"])


def downgrade() -> None:
    op.drop_index(INDEX, table_name=TABLE)
    op.drop_table(TABLE)
