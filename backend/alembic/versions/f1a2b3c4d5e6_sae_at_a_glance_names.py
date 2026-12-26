"""SAE names: rename machine-made names to the at-a-glance form (operator request 2026-12-14)

Revision ID: f1a2b3c4d5e6
Revises: e016a0050002
Create Date: 2026-12-14

Renames ONLY rows whose name the old code made by itself (``sae_naming.is_machine_generated_name``:
the Hub filepath or ``<repo-name>/<filepath>``, or ``SAE from train_<hex> (L<n>-<hook>)``). A name a
person set is never replaced, and neither is a row already marked ``name_source: operator``. A
person's name with the training-import suffix appended twice keeps the person's words and loses only
the extra suffix (review 2026-12-14). The old name is kept in ``sae_metadata.previous_name`` and the
written one in ``sae_metadata.backfilled_name``; downgrade restores only a row whose name is still
the one written here (an SAE renamed since keeps its new name). Idempotent: a new name matches none
of the old patterns, so a second run changes nothing. DB-backed test: test_sae_names_migration.py.
``down_revision`` read with ``alembic heads`` on 2026-12-14: one head, ``e016a0050002``.

The naming code is imported, not frozen: this is a one-time data rename and every name it writes is
recorded beside the old one, so a later change to the format cannot corrupt anything here.
"""

import json

import sqlalchemy as sa
from alembic import op

revision = "f1a2b3c4d5e6"
down_revision = "e016a0050002"
branch_labels = None
depends_on = None

_SELECT = sa.text(
    "SELECT s.id, s.name, s.source, s.hf_repo_id, s.hf_filepath, s.training_id, s.model_name, s.layer, "
    "s.hook_type, s.n_features, s.architecture, s.sae_metadata, m.repo_id AS model_repo_id "
    "FROM external_saes s LEFT JOIN models m ON m.id = s.model_id"
)
_UPDATE = sa.text("UPDATE external_saes SET name = :name, sae_metadata = CAST(:meta AS JSONB) WHERE id = :id")


def planned_renames(rows):
    """[(id, old_name, new_name, new_metadata)] for the rows the backfill renames. Pure; tested directly."""
    from src.services.sae_naming import default_sae_name, is_machine_generated_name, repair_duplicated_suffix

    out = []
    for row in rows:
        row = dict(row)
        meta = dict(row.get("sae_metadata") or {})
        if meta.get("name_source") == "operator":
            continue
        repaired = repair_duplicated_suffix(row.get("name"))
        if repaired:
            new, source = repaired, "operator"  # the words are the person's: only the extra suffix goes
        elif is_machine_generated_name(row.get("name"), row.get("hf_repo_id"), row.get("hf_filepath")):
            new, source = default_sae_name(row, model_repo_id=row.get("model_repo_id"))[:255], "auto"
        else:
            continue
        if not new or new == row["name"]:
            continue
        out.append((row["id"], row["name"], new, {
            **meta, "previous_name": row["name"], "backfilled_name": new, "name_source": source}))
    return out


def upgrade() -> None:
    bind = op.get_bind()
    rows = [r._mapping for r in bind.execute(_SELECT)]
    for sae_id, _old, new, meta in planned_renames(rows):
        bind.execute(_UPDATE, {"id": sae_id, "name": new, "meta": json.dumps(meta)})


def downgrade() -> None:
    bind = op.get_bind()
    for r in bind.execute(sa.text("SELECT id, name, sae_metadata FROM external_saes")).fetchall():
        meta = dict(r.sae_metadata or {})
        if meta.get("previous_name") and meta.get("backfilled_name") == r.name:
            old = meta.pop("previous_name")
            meta.pop("backfilled_name")
            meta.pop("name_source", None)
            bind.execute(_UPDATE, {"id": r.id, "name": old, "meta": json.dumps(meta)})
