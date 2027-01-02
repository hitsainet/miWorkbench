"""Feature 054 (ENH-016): swap-demonstration recipes and runs, saved watchlists with append-only versions, watchlist
calibration records, and judge verdicts imported beside J-space annotations.

LENS IDENTITY. Every record names its lens by `lens_slug` (the artifact's identifier: today its slug, after ENH-016
B5 the lens id `<model-slug>@<variant>`) AND `lens_sha256` (the digest of the lens file the record was made with). A
model slug is never the identity: one model may carry several lenses.

PRIVACY. No row text is stored by the calibration record: only row-id digests, counts and figures.
"""
from __future__ import annotations

import uuid

from sqlalchemy import Column, DateTime, Float, ForeignKey, Integer, String, Text, UniqueConstraint, event, text
from sqlalchemy.dialects.postgresql import JSONB

from ..core.clock import utc_now
from ..core.database import Base


def _id(prefix: str):
    return lambda: f"{prefix}_{uuid.uuid4().hex[:12]}"


class JLensSwapDemo(Base):
    """A replayable swap-demonstration recipe (FR-2, PD-054-2)."""

    __tablename__ = "jlens_swap_demos"

    id = Column(String(36), primary_key=True, default=_id("jsd"))
    name = Column(String(255), nullable=False)
    model_id = Column(String(255), nullable=False, index=True)
    lens_slug = Column(String(255), nullable=False, index=True)
    lens_sha256 = Column(String(64), nullable=False)
    #: {"kind": "inline"|"dataset"|"midataworks", ...}; inline pairs are stored here (a demo is replayable alone).
    pair_source = Column(JSONB, nullable=False)
    #: Null: the lens's workspace band (resolved at run time and recorded on the run).
    layers = Column(JSONB, nullable=True)
    bases = Column(JSONB, nullable=False)
    positions = Column(JSONB, nullable=False)
    alpha = Column(Float, nullable=False, default=1.0)
    control_seed = Column(Integer, nullable=False, default=0)
    created_at = Column(DateTime(timezone=True), nullable=False, default=utc_now)


class JLensSwapDemoRun(Base):
    """One replay of a demo: per answer group, basis and direction, the intervention task it dispatched."""

    __tablename__ = "jlens_swap_demo_runs"

    id = Column(String(36), primary_key=True, default=_id("jsr"))
    demo_id = Column(String(36), ForeignKey("jlens_swap_demos.id", ondelete="CASCADE"), nullable=False, index=True)
    lens_slug = Column(String(255), nullable=False)
    lens_sha256 = Column(String(64), nullable=False)
    #: The corrected method, restated: swap formula, positions, layers (band), alpha, control construction.
    method = Column(JSONB, nullable=False)
    #: [{group, basis, direction, direction_token, target_token, n_trials, task_id}]
    dispatches = Column(JSONB, nullable=False)
    gate = Column(JSONB, nullable=True)
    created_at = Column(DateTime(timezone=True), nullable=False, default=utc_now)


class JLensWatchlist(Base):
    __tablename__ = "jlens_watchlists"

    id = Column(String(36), primary_key=True, default=_id("jwl"))
    name = Column(String(255), nullable=False)
    created_at = Column(DateTime(timezone=True), nullable=False, default=utc_now)


class JLensWatchlistVersion(Base):
    """An immutable watchlist version bound to one lens digest (FR-3). Append-only: the ORM refuses an update or a
    delete, and on PostgreSQL a trigger does too."""

    __tablename__ = "jlens_watchlist_versions"
    __table_args__ = (UniqueConstraint("watchlist_id", "number", name="uq_jlens_watchlist_version"),)

    id = Column(String(36), primary_key=True, default=_id("jwv"))
    watchlist_id = Column(String(36), ForeignKey("jlens_watchlists.id"), nullable=False, index=True)
    number = Column(Integer, nullable=False)
    lens_slug = Column(String(255), nullable=False)
    lens_sha256 = Column(String(64), nullable=False)
    scoring_definition = Column(Text, nullable=False)
    window_aggregation = Column(String(8), nullable=False, default="mean")
    #: [{token, threshold, calibration_id|null}]
    concepts = Column(JSONB, nullable=False)
    control_set = Column(JSONB, nullable=False)
    layers = Column(JSONB, nullable=True)
    #: {"kind": "typed_by_hand"} or {"kind": "dataset_version", "version": ..., "row_ids_sha256": ...}
    concept_selection = Column(JSONB, nullable=False)
    warnings = Column(JSONB, nullable=False)
    calibration_id = Column(String(36), nullable=True)
    created_at = Column(DateTime(timezone=True), nullable=False, default=utc_now)


class JLensWatchlistCalibration(Base):
    """What a calibration measured (FR-4). Figures and digests only; never row text."""

    __tablename__ = "jlens_watchlist_calibrations"

    id = Column(String(36), primary_key=True, default=_id("jwc"))
    watchlist_id = Column(String(36), ForeignKey("jlens_watchlists.id"), nullable=False, index=True)
    from_version_id = Column(String(36), nullable=False)
    lens_slug = Column(String(255), nullable=False)
    lens_sha256 = Column(String(64), nullable=False)
    status = Column(String(16), nullable=False, default="queued")
    task_id = Column(String(155), nullable=True)
    source = Column(JSONB, nullable=False)
    target_fpr = Column(Float, nullable=False)
    scope = Column(String(16), nullable=False, default="all")
    window_aggregation = Column(String(8), nullable=False, default="mean")
    split_counts = Column(JSONB, nullable=True)
    leakage_check = Column(JSONB, nullable=True)
    per_concept = Column(JSONB, nullable=True)
    check4 = Column(JSONB, nullable=True)
    warnings = Column(JSONB, nullable=False)
    result_version_id = Column(String(36), nullable=True)
    error = Column(Text, nullable=True)
    created_at = Column(DateTime(timezone=True), nullable=False, default=utc_now)
    completed_at = Column(DateTime(timezone=True), nullable=True)


class JLensAnnotationVerdict(Base):
    """A judge verdict imported beside an annotation (FR-5, PD-054-11). Never written into a feature's label."""

    __tablename__ = "jlens_annotation_verdicts"
    __table_args__ = (
        UniqueConstraint("sae_id", "feature_index", "surface", "lens_type", "dataset_version",
                         name="uq_jlens_annotation_verdict"),
    )

    id = Column(String(36), primary_key=True, default=_id("jav"))
    sae_id = Column(String(255), nullable=False, index=True)
    feature_index = Column(Integer, nullable=False)
    surface = Column(String(16), nullable=False)
    lens_type = Column(String(32), nullable=False)
    dataset_version = Column(String(255), nullable=False)
    run_id = Column(String(255), nullable=True)
    rubric = Column(String(255), nullable=True)
    judges = Column(JSONB, nullable=False)
    verdict = Column(String(64), nullable=True)
    reviewed_label = Column(String(500), nullable=True)
    lexical_disagreement = Column(Float, nullable=True)
    warnings = Column(JSONB, nullable=False)
    imported_at = Column(DateTime(timezone=True), nullable=False, default=utc_now)


class JLensWatchlistVersionImmutable(RuntimeError):
    """`jlens_watchlist_version_immutable`: a watchlist version is never changed; make a new one."""


@event.listens_for(JLensWatchlistVersion, "before_update")
def _refuse_version_update(mapper, connection, target):  # noqa: ARG001
    raise JLensWatchlistVersionImmutable("jlens_watchlist_versions is append-only: make a new version")


@event.listens_for(JLensWatchlistVersion, "before_delete")
def _refuse_version_delete(mapper, connection, target):  # noqa: ARG001
    raise JLensWatchlistVersionImmutable("jlens_watchlist_versions is append-only: make a new version")


#: ⚠ The migration carries a FROZEN copy (`test_jlens_watchlists.py` pins them equal).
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

#: 054 debt: a row-level trigger does not fire on TRUNCATE, which emptied the append-only table in one statement. A
#: statement-level BEFORE TRUNCATE trigger refuses it (the same function names the table and `TRUNCATE`). The test reset
#: (`tests/support/schema_reset.empty`) deletes with user triggers off, so it is untouched.
#: ⚠ Migration `e016c0540002` carries a FROZEN copy (`test_jlens_watchlists.py` pins them equal).
VERSION_NO_TRUNCATE_DDL = """
CREATE TRIGGER trg_jlens_watchlist_versions_no_truncate
BEFORE TRUNCATE ON jlens_watchlist_versions
FOR EACH STATEMENT EXECUTE FUNCTION jlens_watchlist_versions_append_only()
"""


def _install(target, connection, **kw):  # noqa: ARG001
    if connection.dialect.name == "postgresql":
        for statement in VERSION_APPEND_ONLY_DDL:
            connection.execute(text(statement))
        connection.execute(text(VERSION_NO_TRUNCATE_DDL))


event.listen(JLensWatchlistVersion.__table__, "after_create", _install)
