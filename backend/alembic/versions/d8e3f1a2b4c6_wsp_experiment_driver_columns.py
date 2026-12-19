"""ENH-010 044 FR-12 (train W-2): the experiment driver's own columns on `wsp_experiments`

Revision ID: d8e3f1a2b4c6
Revises: c7d2e4f9a1b3
Create Date: 2026-11-28

`<044b>` (`408803691ec6`) made the table with no writer. The driver (`services/wsp_experiments.py`, FTASKS 13.2) needs
four more facts on the row, each nullable or defaulted, so every existing row (there are none in production: nothing
wrote the table) stays valid:

* `origin` — `miworkbench` when this app started the run through miForge (FR-12), `miforge` when the run was started in
  miForge on one of this app's bundles and found by the experiments listing (the WSP runs of FU-7a were all started
  that way, and a page that showed only its own would show none of them).
* `start_body` — exactly the body sent to miForge's `POST /api/v1/wsp/runs`, kept because the start is sent only once
  the bundle's import into miForge completes, which is a later step than the request that asked for it.
* `run` — the cached miForge run row (status, stop reason, outcome, candidate id, usage, live progress), refreshed by
  each read: what the page shows while the run is in miForge's hands.
* `evaluation_task_id` — the Celery id (and `task_queue` row key) of the `evaluate_wsp_experiment` task that calls
  miForge's `evaluate` for the experiment's candidate.

Purely additive; the downgrade drops exactly what this adds.
"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "d8e3f1a2b4c6"
down_revision: Union[str, None] = "c7d2e4f9a1b3"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column("wsp_experiments", sa.Column("origin", sa.String(length=16), nullable=False,
                                               server_default="miworkbench"))
    op.add_column("wsp_experiments", sa.Column("start_body", postgresql.JSONB(astext_type=sa.Text()), nullable=True))
    op.add_column("wsp_experiments", sa.Column("run", postgresql.JSONB(astext_type=sa.Text()), nullable=True))
    op.add_column("wsp_experiments", sa.Column("evaluation_task_id", sa.String(length=64), nullable=True))


def downgrade() -> None:
    op.drop_column("wsp_experiments", "evaluation_task_id")
    op.drop_column("wsp_experiments", "run")
    op.drop_column("wsp_experiments", "start_body")
    op.drop_column("wsp_experiments", "origin")
