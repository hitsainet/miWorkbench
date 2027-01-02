"""056 (ENH-016) task 1.3: a WSP bundle can be built for a J-Lens lens or watchlist, not only a probe

Revision ID: e056a0b10001
Revises: e018a0570001
Create Date: 2026-12-20

`wsp_bundles.probe_id` was NOT NULL: every bundle was a probe's. A `jlens_layers` bundle is cut from a lens and a
`jlens_watchlist` bundle from a watchlist version (miForge 025's kinds), neither of which is a probe.

* `wsp_bundles.probe_id` becomes nullable (the foreign key and its cascade are unchanged: a probe bundle still goes
  with its probe).
* `wsp_bundles.lens_slug` (the lens id the bundle was cut from) and `wsp_bundles.watchlist_version_id` (the 054
  watchlist version, for a watchlist bundle), both nullable, no foreign key (a lens is a directory, not a row).
* `wsp_bundles.model_id` (the model row the bundle's practice and held-out residuals came from), nullable.
* A check: a bundle names a probe, or a lens, never neither.

Additive apart from the relaxed NOT NULL. The downgrade fails, by design, while a lens bundle exists.
"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "e056a0b10001"
down_revision: Union[str, None] = "e018a0570001"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column("wsp_bundles", sa.Column("lens_slug", sa.String(length=256), nullable=True))
    op.add_column("wsp_bundles", sa.Column("watchlist_version_id", sa.String(length=36), nullable=True))
    op.add_column("wsp_bundles", sa.Column("model_id", sa.String(length=255), nullable=True))
    op.alter_column("wsp_bundles", "probe_id", existing_type=sa.String(length=36), nullable=True)
    op.create_check_constraint("ck_wsp_bundles_probe_or_lens", "wsp_bundles",
                               "probe_id IS NOT NULL OR lens_slug IS NOT NULL")
    op.create_index("ix_wsp_bundles_lens_slug", "wsp_bundles", ["lens_slug"])


def downgrade() -> None:
    op.drop_index("ix_wsp_bundles_lens_slug", table_name="wsp_bundles")
    op.drop_constraint("ck_wsp_bundles_probe_or_lens", "wsp_bundles", type_="check")
    op.alter_column("wsp_bundles", "probe_id", existing_type=sa.String(length=36), nullable=False)
    op.drop_column("wsp_bundles", "model_id")
    op.drop_column("wsp_bundles", "watchlist_version_id")
    op.drop_column("wsp_bundles", "lens_slug")
