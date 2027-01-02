"""070 (ENH-019, debt D48): a barrier evaluation's positive-token counts get their own column

Revision ID: f070b0a10002
Revises: f070b0a10001
Create Date: 2026-12-28

WHY: a barrier probe's evaluation records, per row, how many token scores were positive (−B > 0); the breakdown's
token coverage per group reads them (FR-070.6). The builder first wrote them as a `{stem}__n_positive.npy` file found
by NAME beside the scores, invisible to every reader that walks an evaluation's columns (its five siblings,
`scores_path` … `truncated_path`, are each a column). `probe_monitor_evaluations.n_positive_path` is the sixth:
NULL for every head but `barrier_mlp`, and for a barrier evaluation whose counts were not recorded (token coverage is
then not given).

No data migration: 070 is not deployed anywhere before this revision, so no sidecar file exists to adopt. The
downgrade drops the column; a barrier evaluation then shows no token coverage until it is evaluated again (its file
stays on disk, unreferenced).
"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "f070b0a10002"
down_revision: Union[str, None] = "f070b0a10001"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

TABLE = "probe_monitor_evaluations"
COLUMN = "n_positive_path"


def upgrade() -> None:
    op.add_column(TABLE, sa.Column(COLUMN, sa.String(length=1000), nullable=True))


def downgrade() -> None:
    op.drop_column(TABLE, COLUMN)
