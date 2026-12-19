"""task_queue: progress_detail (a running J-Lens fit's convergence, readable from the task record)

Revision ID: e016a0060001
Revises: f1a2b3c4d5e6
Create Date: 2026-12-15

A J-Lens fit published its convergence (prompts seen, the stop rule's running-mean change, the threshold, the
projection) only in its Celery state, so `get_task_status` and `GET /task-queue/{id}` answered a percentage and a page
reload lost "delta vs threshold". ``progress_detail`` holds that reading on the row (``jlens_fit_tasks``,
``services/fit_convergence.py``).

Nullable JSON, no default and no backfill: NULL means "has not reported", the truth for every existing row. Same type
family as ``retry_params``/``gpu_uuids`` on this table. ``down_revision`` read with ``alembic heads`` on 2026-12-15: one
head, ``f1a2b3c4d5e6``.
"""

from alembic import op
import sqlalchemy as sa

revision = "e016a0060001"
down_revision = "f1a2b3c4d5e6"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("task_queue", sa.Column("progress_detail", sa.JSON(), nullable=True))


def downgrade() -> None:
    op.drop_column("task_queue", "progress_detail")
