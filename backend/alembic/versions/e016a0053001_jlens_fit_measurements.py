"""jlens fit measurements: measured time, card peak and host peak of each fit, beside what was quoted

Revision ID: e016a0053001
Revises: e016a0050001
Create Date: 2026-12-12

053 (FR-1, FR-2; BR-109). One new table, `jlens_fit_measurements`, written by the fit task for every fit that ran to the
end (kind `fit` or `measure_only`). No column on an existing table.

`down_revision` re-read on 2026-12-12 with `alembic heads`: one head, `e016a0050001`.
"""

from alembic import op
import sqlalchemy as sa

revision = "e016a0053001"
down_revision = "e016a0050001"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "jlens_fit_measurements",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("kind", sa.String(16), nullable=False),
        sa.Column("task_id", sa.String(255), nullable=True),
        sa.Column("model_id", sa.String(255), nullable=False),
        sa.Column("repo_id", sa.Text(), nullable=False),
        sa.Column("lens_id", sa.Text(), nullable=True),
        sa.Column("layers", sa.JSON(), nullable=False),
        sa.Column("layers_to_target", sa.Integer(), nullable=False),
        sa.Column("d_model", sa.Integer(), nullable=False),
        sa.Column("n_prompts", sa.Integer(), nullable=False),
        sa.Column("max_seq_len", sa.Integer(), nullable=False),
        sa.Column("recipe", sa.JSON(), nullable=False),
        sa.Column("seconds_total", sa.Float(), nullable=False),
        sa.Column("seconds_per_prompt", sa.Float(), nullable=False),
        sa.Column("card_peak_allocated_bytes", sa.BigInteger(), nullable=True),
        sa.Column("card_peak_reserved_bytes", sa.BigInteger(), nullable=True),
        sa.Column("host_peak_rss_bytes", sa.BigInteger(), nullable=True),
        sa.Column("gpu_uuid", sa.String(64), nullable=True),
        sa.Column("gpu_name", sa.Text(), nullable=True),
        sa.Column("quoted", sa.JSON(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint("kind IN ('fit', 'measure_only')", name="ck_jlens_fit_measurements_kind"),
    )
    op.create_index("ix_jlens_fit_measurements_model_created", "jlens_fit_measurements", ["model_id", "created_at"])


def downgrade() -> None:
    op.drop_index("ix_jlens_fit_measurements_model_created", table_name="jlens_fit_measurements")
    op.drop_table("jlens_fit_measurements")
