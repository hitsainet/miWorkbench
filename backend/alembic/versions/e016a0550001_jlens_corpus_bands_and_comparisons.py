"""jlens corpus bands and steering comparisons

Revision ID: e016a0550001
Revises: e016c0540001
Create Date: 2026-12-12

ENH-016 055 (FR-1, FR-4; FTID §1 `<055a>`). Two new tables, no column on an existing one:
`jlens_corpus_bands` (a target model's fit-corpus character band, both tokenizer revisions required) and
`jlens_steering_comparisons` (a J-lens against SAE steering comparison run and its per-concept results).

`down_revision` re-read on 2026-12-12 with `alembic heads`: one head, `e016a0050001`. Another ENH-016 builder adding
a migration off the same head must rebase onto this one (or this onto it) at integration.
"""

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import JSONB

revision = "e016a0550001"
down_revision = "e016c0540001"  # train 2: chained after 054 (both were off e016a0050001)
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "jlens_corpus_bands",
        sa.Column("id", sa.String(40), primary_key=True),
        sa.Column("reference_model", sa.Text(), nullable=False),
        sa.Column("reference_revision", sa.Text(), nullable=False),
        sa.Column("reference_band", JSONB(), nullable=False),
        sa.Column("target_model", sa.Text(), nullable=False),
        sa.Column("target_revision", sa.Text(), nullable=False),
        sa.Column("target_band", JSONB(), nullable=False),
        sa.Column("source", JSONB(), nullable=False),
        sa.Column("n_texts", sa.Integer(), nullable=False),
        sa.Column("ratio_reference", sa.Float(), nullable=False),
        sa.Column("ratio_target", sa.Float(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint("length(btrim(reference_revision)) > 0", name="ck_jlens_corpus_bands_ref_rev"),
        sa.CheckConstraint("length(btrim(target_revision)) > 0", name="ck_jlens_corpus_bands_target_rev"),
        sa.CheckConstraint("n_texts > 0", name="ck_jlens_corpus_bands_n_texts"),
    )
    op.create_index("ix_jlens_corpus_bands_target", "jlens_corpus_bands", ["target_model", "created_at"])
    op.create_table(
        "jlens_steering_comparisons",
        sa.Column("id", sa.String(40), primary_key=True),
        sa.Column("status", sa.String(16), nullable=False),
        sa.Column("task_id", sa.String(64), nullable=True),
        sa.Column("model_id", sa.String(64), nullable=False),
        sa.Column("lens_id", sa.Text(), nullable=True),
        sa.Column("lens_sha256", sa.String(64), nullable=True),
        sa.Column("gate", JSONB(), nullable=True),
        sa.Column("gate_decision", sa.Text(), nullable=True),
        sa.Column("override", JSONB(), nullable=True),
        sa.Column("sae_id", sa.String(64), nullable=False),
        sa.Column("layer", sa.Integer(), nullable=False),
        sa.Column("grid", JSONB(), nullable=False),
        sa.Column("prompts_sha256", sa.String(64), nullable=False),
        sa.Column("neutral_sha256", sa.String(64), nullable=False),
        sa.Column("neutral_source", JSONB(), nullable=True),
        sa.Column("control_seed", sa.Integer(), nullable=False),
        sa.Column("concepts", JSONB(), nullable=False),
        sa.Column("results", JSONB(), nullable=True),
        sa.Column("error", sa.Text(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("completed_at", sa.DateTime(timezone=True), nullable=True),
    )
    op.create_index("ix_jlens_steering_comparisons_created", "jlens_steering_comparisons", ["created_at"])


def downgrade() -> None:
    op.drop_index("ix_jlens_steering_comparisons_created", table_name="jlens_steering_comparisons")
    op.drop_table("jlens_steering_comparisons")
    op.drop_index("ix_jlens_corpus_bands_target", table_name="jlens_corpus_bands")
    op.drop_table("jlens_corpus_bands")
