"""A fake session's side of ``math_fix_stamps.stamp_sync`` (057 FTDD section 3).

The training worker stamps its row in the transaction that marks it complete. Unit tests that drive the worker
through an in-memory session mix this in, so the stamp is recorded (``session.stamps``) and can be asserted,
rather than the call being skipped. Any other ``execute`` is refused loudly: a new database call in a path these
fakes drive must be modelled on purpose, not swallowed.
"""
from __future__ import annotations

from types import SimpleNamespace

from sqlalchemy.dialects import postgresql
from sqlalchemy.sql.dml import Insert
from sqlalchemy.sql.selectable import Select


class StampingSession:
    """Mixin: ``execute`` for the two statements ``stamp_sync`` issues, plus ``flush``."""

    @property
    def stamps(self) -> dict:
        if not hasattr(self, "_fake_stamps"):
            self._fake_stamps = {}
        return self._fake_stamps

    def execute(self, statement, *args, **kwargs):
        table = getattr(statement, "table", None)
        if isinstance(statement, Insert) and getattr(table, "name", None) == "math_fix_stamps":
            params = statement.compile(dialect=postgresql.dialect()).params
            self.stamps[(params["artifact_kind"], params["artifact_id"])] = list(params["fixes"])
            return SimpleNamespace(scalar=lambda: None)
        if isinstance(statement, Select) and any(
                getattr(f, "name", None) == "math_fix_stamps" for f in statement.get_final_froms()):
            where = statement.whereclause.compile(dialect=postgresql.dialect()).params
            key = (where.get("artifact_kind_1"), where.get("artifact_id_1"))
            found = self.stamps.get(key)
            return SimpleNamespace(scalar=lambda: found)
        raise NotImplementedError(f"this fake session does not model: {statement}")

    def flush(self):
        pass
