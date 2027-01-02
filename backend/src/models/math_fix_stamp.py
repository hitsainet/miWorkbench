"""Fix stamps (feature 057, FR-057.39, FTDD section 3).

One row per stored artifact: the ENH-018 fix ids it was computed under. No foreign keys, because the kinds span many
tables; a deleted artifact leaves an orphan stamp that the re-run list ignores. Written only by producers on
completion (IC-5: labels, not rewrites).
"""
from __future__ import annotations

from sqlalchemy import BigInteger, Column, DateTime, String, UniqueConstraint, func
from sqlalchemy.dialects.postgresql import JSONB

from ..core.database import Base


class MathFixStamp(Base):
    __tablename__ = "math_fix_stamps"
    __table_args__ = (UniqueConstraint("artifact_kind", "artifact_id", name="uq_math_fix_stamps_artifact"),)

    id = Column(BigInteger, primary_key=True, autoincrement=True)
    artifact_kind = Column(String(64), nullable=False)
    artifact_id = Column(String(255), nullable=False)
    fixes = Column(JSONB, nullable=False, default=list)
    created_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now())
