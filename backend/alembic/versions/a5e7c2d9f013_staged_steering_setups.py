"""Staged steering setups: a Steering-page configuration an agent (or the UI) stages for the page to apply

Revision ID: a5e7c2d9f013
Revises: f015a1c2d3e4
Create Date: 2026-12-05

One new table, nothing existing changes. Purely additive; the downgrade drops exactly what this adds.
"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "a5e7c2d9f013"
down_revision: Union[str, None] = "f015a1c2d3e4"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "staged_steering_setups",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column("model_id", sa.String(255), nullable=False),
        sa.Column("sae_id", sa.String(255), nullable=False),
        sa.Column("sae_name", sa.String(255), nullable=False),
        sa.Column("layer", sa.Integer(), nullable=False),
        sa.Column("features", postgresql.JSONB(), nullable=False),
        sa.Column("prompts", postgresql.JSONB(), nullable=False),
        sa.Column("prompt_template_id", sa.String(64), nullable=True),
        sa.Column("prompt_template_name", sa.String(255), nullable=True),
        sa.Column("generation_params", postgresql.JSONB(), nullable=False),
        sa.Column("combined_mode", sa.Boolean(), nullable=False),
        sa.Column("steering_on", sa.Boolean(), nullable=False),
        sa.Column("staged_by", sa.String(32), nullable=False),
        sa.Column("note", sa.Text(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("applied_at", sa.DateTime(timezone=True), nullable=True),
    )
    op.create_index(op.f("ix_staged_steering_setups_sae_id"), "staged_steering_setups", ["sae_id"])
    op.create_index(op.f("ix_staged_steering_setups_created_at"), "staged_steering_setups", ["created_at"])


def downgrade() -> None:
    op.drop_index(op.f("ix_staged_steering_setups_created_at"), table_name="staged_steering_setups")
    op.drop_index(op.f("ix_staged_steering_setups_sae_id"), table_name="staged_steering_setups")
    op.drop_table("staged_steering_setups")
