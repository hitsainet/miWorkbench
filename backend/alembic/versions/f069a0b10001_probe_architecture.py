"""069 (ENH-019) task 3.4: a probe records its head's architecture

Revision ID: f069a0b10001
Revises: e056a0b10001
Create Date: 2026-12-27

Until 069 every probe head was linear, so nothing recorded the architecture. 069 adds a second registered type
(`mlp`), and the loader, builder and send path must know which head a stored safetensors file holds before they
read it (FR-069.7).

* `probe_monitors.architecture` String(32) NOT NULL, server default `'linear'`: every existing row reads `linear`,
  which is exactly what it is. No data migration.
* `probe_monitors.architecture_params` JSONB NULL: the resolved parameters of a non-linear head (`MlpParams`,
  training-only fields included). NULL for linear.

`probe_monitor_runs.config` (JSONB) carries the requested architecture with no schema change.
The downgrade drops both columns; a non-linear probe then loses its type, so downgrade only before any MLP probe
exists (its stored file would be read as linear and refused by the shape check).
"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "f069a0b10001"
down_revision: Union[str, None] = "e056a0b10001"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column("probe_monitors", sa.Column("architecture", sa.String(length=32), nullable=False,
                                              server_default=sa.text("'linear'")))
    op.add_column("probe_monitors", sa.Column("architecture_params", postgresql.JSONB(), nullable=True))


def downgrade() -> None:
    op.drop_column("probe_monitors", "architecture_params")
    op.drop_column("probe_monitors", "architecture")
