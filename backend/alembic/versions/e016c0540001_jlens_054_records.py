"""jlens 054 records: swap demos and runs, watchlists with append-only versions, calibrations, annotation verdicts,
and the lens binding on jlens_feature_annotations

Revision ID: e016c0540001
Revises: e016a0053001
Create Date: 2026-12-12

Feature 054 (ENH-016), FTID <054a>, <054b>, <054c> in one revision. Six new tables; two nullable columns on
`jlens_feature_annotations` (`lens_slug`, `lens_sha256`; owned by 054 per FTASKS 0.3 / R5). `jlens_watchlist_versions`
is APPEND-ONLY (ORM refusal + trigger).

`down_revision` re-read on 2026-12-12 with `alembic heads`: one head, `e016a0050001`. ⚠ ENH-016 B5 builds in parallel;
if it adds a revision on the same head, re-point one of the two at merge.
"""

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import JSONB

revision = "e016c0540001"
down_revision = "e016a0053001"  # train 2: chained after 053's measurements (both were off e016a0050001)
branch_labels = None
depends_on = None

#: ⚠ FROZEN COPY of `models.jlens_records.VERSION_APPEND_ONLY_DDL`; pinned equal by `test_jlens_watchlists.py`.
VERSION_APPEND_ONLY_DDL = (
    """
CREATE OR REPLACE FUNCTION jlens_watchlist_versions_append_only() RETURNS trigger AS $$
BEGIN
    RAISE EXCEPTION '% is append-only (% refused)', TG_TABLE_NAME, TG_OP;
END;
$$ LANGUAGE plpgsql
""",
    """
CREATE TRIGGER trg_jlens_watchlist_versions_append_only
BEFORE UPDATE OR DELETE ON jlens_watchlist_versions
FOR EACH ROW EXECUTE FUNCTION jlens_watchlist_versions_append_only()
""",
)


def _ts(name: str, nullable: bool = False) -> sa.Column:
    return sa.Column(name, sa.DateTime(timezone=True), nullable=nullable)


def upgrade() -> None:
    op.create_table(
        "jlens_swap_demos",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("name", sa.String(255), nullable=False),
        sa.Column("model_id", sa.String(255), nullable=False),
        sa.Column("lens_slug", sa.String(255), nullable=False),
        sa.Column("lens_sha256", sa.String(64), nullable=False),
        sa.Column("pair_source", JSONB, nullable=False),
        sa.Column("layers", JSONB, nullable=True),
        sa.Column("bases", JSONB, nullable=False),
        sa.Column("positions", JSONB, nullable=False),
        sa.Column("alpha", sa.Float(), nullable=False),
        sa.Column("control_seed", sa.Integer(), nullable=False),
        _ts("created_at"),
    )
    op.create_index("ix_jlens_swap_demos_model_id", "jlens_swap_demos", ["model_id"])
    op.create_index("ix_jlens_swap_demos_lens_slug", "jlens_swap_demos", ["lens_slug"])
    op.create_table(
        "jlens_swap_demo_runs",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("demo_id", sa.String(36), sa.ForeignKey("jlens_swap_demos.id", ondelete="CASCADE"), nullable=False),
        sa.Column("lens_slug", sa.String(255), nullable=False),
        sa.Column("lens_sha256", sa.String(64), nullable=False),
        sa.Column("method", JSONB, nullable=False),
        sa.Column("dispatches", JSONB, nullable=False),
        sa.Column("gate", JSONB, nullable=True),
        _ts("created_at"),
    )
    op.create_index("ix_jlens_swap_demo_runs_demo_id", "jlens_swap_demo_runs", ["demo_id"])
    op.create_table(
        "jlens_watchlists",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("name", sa.String(255), nullable=False),
        _ts("created_at"),
    )
    op.create_table(
        "jlens_watchlist_versions",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("watchlist_id", sa.String(36), sa.ForeignKey("jlens_watchlists.id"), nullable=False),
        sa.Column("number", sa.Integer(), nullable=False),
        sa.Column("lens_slug", sa.String(255), nullable=False),
        sa.Column("lens_sha256", sa.String(64), nullable=False),
        sa.Column("scoring_definition", sa.Text(), nullable=False),
        sa.Column("window_aggregation", sa.String(8), nullable=False),
        sa.Column("concepts", JSONB, nullable=False),
        sa.Column("control_set", JSONB, nullable=False),
        sa.Column("layers", JSONB, nullable=True),
        sa.Column("concept_selection", JSONB, nullable=False),
        sa.Column("warnings", JSONB, nullable=False),
        sa.Column("calibration_id", sa.String(36), nullable=True),
        _ts("created_at"),
        sa.UniqueConstraint("watchlist_id", "number", name="uq_jlens_watchlist_version"),
    )
    op.create_index("ix_jlens_watchlist_versions_watchlist_id", "jlens_watchlist_versions", ["watchlist_id"])
    for statement in VERSION_APPEND_ONLY_DDL:
        op.execute(statement)
    op.create_table(
        "jlens_watchlist_calibrations",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("watchlist_id", sa.String(36), sa.ForeignKey("jlens_watchlists.id"), nullable=False),
        sa.Column("from_version_id", sa.String(36), nullable=False),
        sa.Column("lens_slug", sa.String(255), nullable=False),
        sa.Column("lens_sha256", sa.String(64), nullable=False),
        sa.Column("status", sa.String(16), nullable=False),
        sa.Column("task_id", sa.String(155), nullable=True),
        sa.Column("source", JSONB, nullable=False),
        sa.Column("target_fpr", sa.Float(), nullable=False),
        sa.Column("scope", sa.String(16), nullable=False),
        sa.Column("window_aggregation", sa.String(8), nullable=False),
        sa.Column("split_counts", JSONB, nullable=True),
        sa.Column("leakage_check", JSONB, nullable=True),
        sa.Column("per_concept", JSONB, nullable=True),
        sa.Column("check4", JSONB, nullable=True),
        sa.Column("warnings", JSONB, nullable=False),
        sa.Column("result_version_id", sa.String(36), nullable=True),
        sa.Column("error", sa.Text(), nullable=True),
        _ts("created_at"),
        _ts("completed_at", nullable=True),
    )
    op.create_index("ix_jlens_watchlist_calibrations_watchlist_id", "jlens_watchlist_calibrations", ["watchlist_id"])
    op.create_table(
        "jlens_annotation_verdicts",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("sae_id", sa.String(255), nullable=False),
        sa.Column("feature_index", sa.Integer(), nullable=False),
        sa.Column("surface", sa.String(16), nullable=False),
        sa.Column("lens_type", sa.String(32), nullable=False),
        sa.Column("dataset_version", sa.String(255), nullable=False),
        sa.Column("run_id", sa.String(255), nullable=True),
        sa.Column("rubric", sa.String(255), nullable=True),
        sa.Column("judges", JSONB, nullable=False),
        sa.Column("verdict", sa.String(64), nullable=True),
        sa.Column("reviewed_label", sa.String(500), nullable=True),
        sa.Column("lexical_disagreement", sa.Float(), nullable=True),
        sa.Column("warnings", JSONB, nullable=False),
        _ts("imported_at"),
        sa.UniqueConstraint("sae_id", "feature_index", "surface", "lens_type", "dataset_version",
                            name="uq_jlens_annotation_verdict"),
    )
    op.create_index("ix_jlens_annotation_verdicts_sae_id", "jlens_annotation_verdicts", ["sae_id"])
    op.add_column("jlens_feature_annotations", sa.Column("lens_slug", sa.String(255), nullable=True))
    op.add_column("jlens_feature_annotations", sa.Column("lens_sha256", sa.String(64), nullable=True))


def downgrade() -> None:
    op.drop_column("jlens_feature_annotations", "lens_sha256")
    op.drop_column("jlens_feature_annotations", "lens_slug")
    op.drop_table("jlens_annotation_verdicts")
    op.drop_table("jlens_watchlist_calibrations")
    op.execute("DROP TRIGGER IF EXISTS trg_jlens_watchlist_versions_append_only ON jlens_watchlist_versions")
    op.execute("DROP FUNCTION IF EXISTS jlens_watchlist_versions_append_only()")
    op.drop_table("jlens_watchlist_versions")
    op.drop_table("jlens_watchlists")
    op.drop_table("jlens_swap_demo_runs")
    op.drop_table("jlens_swap_demos")
