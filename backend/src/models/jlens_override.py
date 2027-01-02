"""J-lens override events (050 FR-050.13 to FR-050.17; FTDD 4.5; ENH-016 D20).

`jlens_override_events` is APPEND-ONLY: a grant or a revocation is a row, never updated or deleted, refused by the ORM
and by a database trigger. The standing state of `(lens_sha256, path_class)` is derived: its latest row is a grant.
`origin` is always 'operator' (an agent never decides; its request waits in the approvals queue), `reason` is never
empty, and `approval_id` is the approval the grant came from (a UI acknowledgement gets one from the same id space).
"""
from __future__ import annotations

import uuid

from sqlalchemy import CheckConstraint, Column, DateTime, Index, String, Text, event, text

from ..core.clock import utc_now
from ..core.database import Base


class JLensOverrideEvent(Base):
    __tablename__ = "jlens_override_events"

    id = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    event = Column(String(8), nullable=False)
    approval_id = Column(String(36), nullable=False)
    lens_sha256 = Column(String(64), nullable=False)
    path_class = Column(String(32), nullable=False)
    slug = Column(Text, nullable=False)
    reason = Column(Text, nullable=False)
    origin = Column(String(16), nullable=False, default="operator")
    decided_at = Column(DateTime(timezone=True), nullable=False, default=utc_now)
    requested_by = Column(String(64), nullable=True)

    __table_args__ = (
        CheckConstraint("event IN ('grant', 'revoke')", name="ck_jlens_override_events_event"),
        CheckConstraint("origin = 'operator'", name="ck_jlens_override_events_origin_operator"),
        CheckConstraint("length(btrim(reason)) > 0", name="ck_jlens_override_events_reason"),
        Index("ix_jlens_override_events_lens_class", "lens_sha256", "path_class", "decided_at"),
    )


class JLensOverrideIsAppendOnly(RuntimeError):
    """Raised when code tries to change or remove an override event."""


@event.listens_for(JLensOverrideEvent, "before_update")
def _refuse_update(mapper, connection, target):  # noqa: ARG001
    raise JLensOverrideIsAppendOnly("jlens_override_events is append-only")


@event.listens_for(JLensOverrideEvent, "before_delete")
def _refuse_delete(mapper, connection, target):  # noqa: ARG001
    raise JLensOverrideIsAppendOnly("jlens_override_events is append-only")


#: ⚠ The migration carries a FROZEN copy (`test_jlens_overrides.py` pins them equal).
APPEND_ONLY_DDL = (
    """
CREATE OR REPLACE FUNCTION jlens_override_events_append_only() RETURNS trigger AS $$
BEGIN
    RAISE EXCEPTION '% is append-only (% refused)', TG_TABLE_NAME, TG_OP;
END;
$$ LANGUAGE plpgsql
""",
    """
CREATE TRIGGER trg_jlens_override_events_append_only
BEFORE UPDATE OR DELETE ON jlens_override_events
FOR EACH ROW EXECUTE FUNCTION jlens_override_events_append_only()
""",
)

#: 050 debt: the row-level trigger does not fire on TRUNCATE. A statement-level BEFORE TRUNCATE trigger refuses it.
#: ⚠ Migration `e016a0050002` carries a FROZEN copy (`test_jlens_overrides.py` pins them equal).
NO_TRUNCATE_DDL = """
CREATE TRIGGER trg_jlens_override_events_no_truncate
BEFORE TRUNCATE ON jlens_override_events
FOR EACH STATEMENT EXECUTE FUNCTION jlens_override_events_append_only()
"""


def _install(target, connection, **kw):  # noqa: ARG001
    if connection.dialect.name == "postgresql":
        for statement in APPEND_ONLY_DDL:
            connection.execute(text(statement))
        connection.execute(text(NO_TRUNCATE_DDL))


event.listen(JLensOverrideEvent.__table__, "after_create", _install)
